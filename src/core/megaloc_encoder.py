# ==============================================================================
# MODULE: Offline MegaLoc (DINOv2-ViT-B/14 + SALAD) VPR Encoder & PCA-512
# RESPONSIBILITY: Extract 8448-D VPR descriptors offline, fit chunked PCA
#                 whitening (8448 -> 512), and project to L2-normalized fp16
# ==============================================================================

import gc
import json
import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.megaloc_arch import MegaLoc

MEGALOC_INPUT_SIZE: Tuple[int, int] = (322, 322)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
MEGALOC_FEAT_DIM: int = 8448
DEFAULT_PCA_DIM: int = 512

_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)


def preprocess_megaloc_pil(image: Image.Image, size: Tuple[int, int] = MEGALOC_INPUT_SIZE) -> torch.Tensor:
    """Chuẩn hóa ảnh PIL theo chuẩn MegaLoc: EXIF-transpose RGB -> Resize [322, 322] -> ImageNet norm (thuần PyTorch)."""
    im = ImageOps.exif_transpose(image)
    if im.mode != "RGB":
        im = im.convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    t = (t - _MEAN_T) / _STD_T
    t = F.interpolate(t.unsqueeze(0), size=(int(size[0]), int(size[1])), mode="bilinear", align_corners=False, antialias=True).squeeze(0)
    return t


def _load_megaloc_state_dict(weights_path: str) -> Dict[str, torch.Tensor]:
    if weights_path.lower().endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(weights_path)
    obj = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    return obj


class MegaLocEncoder(nn.Module):
    """
    Offline Visual Place Recognition Encoder (MegaLoc: DINOv2-ViT-B/14 + SALAD -> 8448-D L2-normalized).
    Ưu tiên nạp trọng số cục bộ hoặc HuggingFace cache (local_files_only=True khi offline=True).
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        root_dir: Optional[str] = None,
        offline: bool = True,
        device: Optional[str] = None,
        custom_model: Optional[nn.Module] = None,
        lora_weights_path: Optional[str] = None,
        merge_lora: bool = True,
    ):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feat_dim = MEGALOC_FEAT_DIM
        self.weight_source = "custom"
        self.lora_loaded = False

        if custom_model is not None:
            self.model = custom_model.to(self.device)
            if lora_weights_path:
                from src.core.megaloc_lora import load_megaloc_lora
                load_megaloc_lora(self.model, lora_weights_path, merge=merge_lora)
                self.lora_loaded = True
            self.model.eval()
            return

        model = MegaLoc(feat_dim=MEGALOC_FEAT_DIM)
        resolved = self._resolve_weights_file(weights_path=weights_path, root_dir=root_dir, offline=offline)
        if resolved is not None:
            sd = _load_megaloc_state_dict(resolved)
            model.load_state_dict(sd, strict=True)
            del sd
            gc.collect()
            self.weight_source = resolved
            if lora_weights_path:
                from src.core.megaloc_lora import load_megaloc_lora
                load_megaloc_lora(model, lora_weights_path, merge=merge_lora)
                self.lora_loaded = True
            self.model = model.to(self.device)
            self.model.eval()
            return

        if offline:
            raise FileNotFoundError(
                "MegaLoc weights not found locally/cache in offline mode. "
                "Provide weights/megaloc/model.safetensors or cache gberton/MegaLoc."
            )

        # Fallback online cuối cùng qua torch.hub
        hub_model = torch.hub.load("gmberton/MegaLoc", "get_trained_model")
        self.weight_source = "torch_hub:gmberton/MegaLoc"
        if lora_weights_path:
            from src.core.megaloc_lora import load_megaloc_lora
            load_megaloc_lora(hub_model, lora_weights_path, merge=merge_lora)
            self.lora_loaded = True
        self.model = hub_model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_weights_file(
        weights_path: Optional[str],
        root_dir: Optional[str],
        offline: bool,
    ) -> Optional[str]:
        if weights_path and os.path.exists(weights_path):
            return weights_path

        base = root_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for rel in (
            os.path.join("weights", "megaloc", "model.safetensors"),
            os.path.join("weights", "megaloc", "megaloc_state_dict.pt"),
        ):
            cand = os.path.join(base, rel)
            if os.path.exists(cand) and os.path.getsize(cand) > 10_000_000:
                return cand

        try:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(
                repo_id="gberton/MegaLoc",
                filename="model.safetensors",
                local_files_only=offline,
            )
        except Exception:
            return None

    def preprocess_batch(self, images: Sequence[Image.Image]) -> torch.Tensor:
        if not images:
            return torch.empty((0, 3, MEGALOC_INPUT_SIZE[0], MEGALOC_INPUT_SIZE[1]), dtype=torch.float32)
        return torch.stack([preprocess_megaloc_pil(im) for im in images], dim=0)

    def encode_tensor(self, pixel_values: torch.Tensor, use_amp: Optional[bool] = None) -> torch.Tensor:
        pix = pixel_values.to(self.device, non_blocking=True)
        amp = (self.device.startswith("cuda")) if use_amp is None else bool(use_amp and self.device.startswith("cuda"))
        with torch.inference_mode():
            if amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = self.model(pix)
            else:
                feats = self.model(pix)
            feats = F.normalize(feats.float(), p=2, dim=-1)
        return feats

    def encode_pil(self, image: Image.Image) -> np.ndarray:
        t = preprocess_megaloc_pil(image).unsqueeze(0)
        vecs = self.encode_tensor(t).detach().cpu().numpy().astype(np.float32)
        return vecs[0]

    def encode_pil_batch(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.zeros((0, self.feat_dim), dtype=np.float32)
        parts = []
        for i in range(0, len(images), batch_size):
            batch_t = self.preprocess_batch(images[i : i + batch_size])
            feats = self.encode_tensor(batch_t).detach().cpu().numpy().astype(np.float32)
            parts.append(feats)
        return np.concatenate(parts, axis=0)


def fit_pca_whitening(
    X_ref: np.ndarray,
    out_dim: int = DEFAULT_PCA_DIM,
    whiten: bool = True,
    eps: float = 1e-5,
    chunk_size: int = 4096,
) -> Dict[str, Any]:
    """
    Fit PCA Whitening (8448 -> 512) tiết kiệm RAM bằng covariance tích lũy theo chunk
    (hoặc SVD trực tiếp nếu số mẫu N <= D).
    """
    n_samples, feat_dim = X_ref.shape
    if n_samples < 2:
        raise ValueError("Need at least 2 reference vectors to fit PCA")
    target_dim = min(int(out_dim), feat_dim, n_samples)

    # 1. Tính mean theo chunk fp64 để chính xác tuyệt đối với mảng fp16 lớn
    sum_acc = np.zeros((feat_dim,), dtype=np.float64)
    for start in range(0, n_samples, chunk_size):
        sum_acc += np.asarray(X_ref[start : start + chunk_size], dtype=np.float64).sum(axis=0)
    mean = (sum_acc / float(n_samples)).astype(np.float32)

    if n_samples <= feat_dim:
        Xc = np.asarray(X_ref, dtype=np.float32) - mean[None, :]
        _, s_vals, vt = np.linalg.svd(Xc, full_matrices=False)
        eigvals_all = (s_vals ** 2) / max(1, n_samples - 1)
        eigvals = eigvals_all[:target_dim].astype(np.float32)
        components = vt[:target_dim].T.astype(np.float32)  # [D, out_dim]
        total_var = float(np.sum(eigvals_all))
    else:
        cov = np.zeros((feat_dim, feat_dim), dtype=np.float64)
        for start in range(0, n_samples, chunk_size):
            xb = np.asarray(X_ref[start : start + chunk_size], dtype=np.float32) - mean[None, :]
            cov += (xb.T @ xb).astype(np.float64)
        cov /= float(max(1, n_samples - 1))
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals_sorted = np.maximum(evals[order], 0.0)
        eigvals = evals_sorted[:target_dim].astype(np.float32)
        components = evecs[:, order[:target_dim]].astype(np.float32)
        total_var = float(np.sum(evals_sorted))

    if whiten:
        scales = (1.0 / np.sqrt(np.maximum(eigvals, eps) + eps)).astype(np.float32)
    else:
        scales = np.ones((target_dim,), dtype=np.float32)

    retained = float(np.sum(eigvals) / max(total_var, 1e-12))
    return {
        "mean": mean.astype(np.float16),
        "components": components.astype(np.float16),
        "scales": scales.astype(np.float32),
        "out_dim": int(target_dim),
        "explained_variance_ratio": round(retained, 6),
    }


def project_pca_whitening(
    X: np.ndarray,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
    pca_scales: Optional[np.ndarray] = None,
    as_fp16: bool = False,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Chiếu [N, 8448] -> PCA-512 Whitening -> chuẩn hóa L2 theo từng vector."""
    if X.ndim == 1:
        X = X[None, :]
    n_samples = X.shape[0]
    out_dim = pca_components.shape[1]
    out_dtype = np.float16 if as_fp16 else np.float32
    if n_samples == 0:
        return np.zeros((0, out_dim), dtype=out_dtype)

    mean_f = np.asarray(pca_mean, dtype=np.float32)
    comp_f = np.asarray(pca_components, dtype=np.float32)
    scales_f = np.asarray(pca_scales, dtype=np.float32) if pca_scales is not None else None

    out = np.empty((n_samples, out_dim), dtype=out_dtype)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        xb = np.asarray(X[start:end], dtype=np.float32) - mean_f[None, :]
        proj = xb @ comp_f
        if scales_f is not None:
            proj = proj * scales_f[None, :]
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        proj = proj / np.maximum(norms, 1e-12)
        out[start:end] = proj.astype(out_dtype)
    return out


def save_pca_artifacts(out_dir: str, pca_dict: Dict[str, Any]) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    p_mean = os.path.join(out_dir, "pca_mean.npy")
    p_comp = os.path.join(out_dir, "pca_components.npy")
    p_scales = os.path.join(out_dir, "pca_scales.npy")
    np.save(p_mean, np.asarray(pca_dict["mean"], dtype=np.float16))
    np.save(p_comp, np.asarray(pca_dict["components"], dtype=np.float16))
    np.save(p_scales, np.asarray(pca_dict["scales"], dtype=np.float32))
    return {"pca_mean": p_mean, "pca_components": p_comp, "pca_scales": p_scales}


def load_pca_artifacts(pca_dir: str) -> Dict[str, np.ndarray]:
    return {
        "mean": np.load(os.path.join(pca_dir, "pca_mean.npy"), allow_pickle=False),
        "components": np.load(os.path.join(pca_dir, "pca_components.npy"), allow_pickle=False),
        "scales": np.load(os.path.join(pca_dir, "pca_scales.npy"), allow_pickle=False),
    }


def project_with_artifacts(X: np.ndarray, pca_artifacts: Dict[str, np.ndarray], as_fp16: bool = False) -> np.ndarray:
    return project_pca_whitening(
        X=X,
        pca_mean=pca_artifacts["mean"],
        pca_components=pca_artifacts["components"],
        pca_scales=pca_artifacts.get("scales"),
        as_fp16=as_fp16,
    )
