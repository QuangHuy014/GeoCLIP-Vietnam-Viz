# ==============================================================================
# MODULE: GeoCLIP-HCMC Fine-Tuned Location & Image MLP Encoders
# RESPONSIBILITY: High-frequency multi-scale RFF capsules (1..8192) warm-started
#                 from pretrained GeoCLIP + StandaloneImageEncoder-compatible MLP
# ==============================================================================

import math
import os
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gis.projections import A1, A2, A3, A4, SF
from src.gis.rff_layers import GaussianEncoding


def equal_earth_projection_device_safe(L: torch.Tensor) -> torch.Tensor:
    """
    Device-safe Equal Earth projection (CPU and CUDA) matching src.gis.projections.equal_earth_projection
    exact math without creating stray CPU torch.tensor(3.0) inside CUDA forward passes.
    """
    if not isinstance(L, torch.Tensor):
        L = torch.tensor(L, dtype=torch.float32)

    is_1d = L.dim() == 1
    if is_1d:
        L = L.unsqueeze(0)

    L = L.float()
    latitude = L[:, 0]
    longitude = L[:, 1]

    if torch.any(latitude < -90.0) or torch.any(latitude > 90.0):
        raise ValueError(f"Latitude out of bounds [-90, 90]: {latitude}")
    if torch.any(longitude < -180.0) or torch.any(longitude > 180.0):
        raise ValueError(f"Longitude out of bounds [-180, 180]: {longitude}")

    latitude_rad = torch.deg2rad(latitude)
    longitude_rad = torch.deg2rad(longitude)

    sqrt3 = math.sqrt(3.0)
    sin_theta = (sqrt3 / 2.0) * torch.sin(latitude_rad)
    theta = torch.asin(torch.clamp(sin_theta, -1.0, 1.0))
    denominator = 3.0 * (9.0 * A4 * theta**8 + 7.0 * A3 * theta**6 + 3.0 * A2 * theta**2 + A1)
    x = (2.0 * sqrt3 * longitude_rad * torch.cos(theta)) / denominator
    y = A4 * theta**9 + A3 * theta**7 + A2 * theta**3 + A1 * theta
    result = (torch.stack((x, y), dim=1) * SF) / 180.0

    if is_1d:
        result = result.squeeze(0)
    return result


class SeededLocationCapsule(nn.Module):
    """GeoCLIP LocationEncoderCapsule with deterministic RFF seed support."""

    def __init__(self, sigma: float, seed: Optional[int] = None):
        super().__init__()
        rff_encoding = GaussianEncoding(sigma=sigma, input_size=2, encoded_size=256, seed=seed)
        self.km = sigma
        self.capsule = nn.Sequential(
            rff_encoding,
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(1024, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.capsule(x))


class HCMCGeoLocationEncoder(nn.Module):
    """
    Multi-scale GeoCLIP LocationEncoder extended with fine-grained HCMC capsules:
      - Base pretrained scales: sigma = [1.0, 16.0, 256.0] (LocEnc0..2)
      - HCMC street/district scales: sigma = [2048.0, 8192.0] (LocEnc3..4)
    """

    def __init__(
        self,
        sigmas: Sequence[float] = (1.0, 16.0, 256.0, 2048.0, 8192.0),
        base_weights_path: Optional[str] = None,
        hcmc_weights_path: Optional[str] = None,
        seed: int = 42,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.sigma = [float(s) for s in sigmas]
        self.n = len(self.sigma)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")

        for i, s in enumerate(self.sigma):
            cap = SeededLocationCapsule(sigma=s, seed=seed + i)
            self.add_module(f"LocEnc{i}", cap)

        if hcmc_weights_path and os.path.exists(hcmc_weights_path):
            sd = torch.load(hcmc_weights_path, map_location="cpu", weights_only=True)
            self.load_state_dict(sd, strict=True)
        elif base_weights_path and os.path.exists(base_weights_path):
            self.load_from_base_weights(base_weights_path)

        self.to(self.device_name)

    def load_from_base_weights(self, base_weights_path: str) -> None:
        """
        Warm-start LocEnc0..2 from pretrained global GeoCLIP weights and initialize
        extra high-frequency capsule heads near zero so initial predictions match base GeoCLIP.
        """
        base_sd = torch.load(base_weights_path, map_location="cpu", weights_only=True)
        cur_sd = self.state_dict()
        loaded_keys = set()
        for k, v in base_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v
                loaded_keys.add(k)
        self.load_state_dict(cur_sd, strict=True)

        # Near-zero init on newly added capsule heads (LocEnc3+)
        for i in range(self.n):
            prefix = f"LocEnc{i}."
            if any(k.startswith(prefix) for k in loaded_keys):
                continue
            cap: SeededLocationCapsule = self._modules[f"LocEnc{i}"]
            for m in cap.head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=1e-3)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, location: torch.Tensor) -> torch.Tensor:
        dev = next(self.parameters()).device
        if not isinstance(location, torch.Tensor):
            location = torch.as_tensor(location, dtype=torch.float32, device=dev)
        else:
            location = location.to(device=dev, dtype=torch.float32)
        if location.dim() == 1:
            location = location.unsqueeze(0)
        v_2d = equal_earth_projection_device_safe(location)
        out = torch.zeros((v_2d.shape[0], 512), dtype=torch.float32, device=dev)
        for i in range(self.n):
            out = out + self._modules[f"LocEnc{i}"](v_2d)
        return out


class TrainableImageEncoderMLP(nn.Module):
    """
    Drop-in wrapper around StandaloneImageEncoder's nn.Sequential(Linear(768,768), ReLU, Linear(768,512)).
    Keeps state_dict keys identical ("mlp.0.*", "mlp.2.*" / inner Sequential "0.*", "2.*")
    so saved `mlp.state_dict()` loads with strict=True inside StandaloneImageEncoder.
    """

    def __init__(self, base_mlp_weights_path: Optional[str] = None, dropout_p: float = 0.1):
        super().__init__()
        self.dropout_p = float(dropout_p)
        self.mlp = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, 512),
        )
        if base_mlp_weights_path and os.path.exists(base_mlp_weights_path):
            sd = torch.load(base_mlp_weights_path, map_location="cpu", weights_only=True)
            self.mlp.load_state_dict(sd, strict=True)

    def forward(self, clip_proj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.mlp[0](clip_proj.float()))
        if self.dropout_p > 0.0:
            h = F.dropout(h, p=self.dropout_p, training=self.training)
        return self.mlp[2](h)
