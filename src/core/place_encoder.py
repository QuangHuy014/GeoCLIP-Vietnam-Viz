# ==============================================================================
# MODULE: V5 Place Encoder — one interface over candidate retrieval backbones
# RESPONSIBILITY: Turn PIL images into L2-normalized float32 descriptors for
#                 POI gallery retrieval. Backends (chosen by benchmark, GĐ 2):
#                   clip_vitl14   openai/clip-vit-large-patch14   (768-D, cached locally)
#                   megaloc       gberton/MegaLoc DINOv2-B + SALAD (8448-D, cached locally)
#                   megaloc_lora  MegaLoc + team LoRA (weights/lamdong_v5/megaloc_lora_poi.pt,
#                                 override with env V5_MEGALOC_LORA)
#                   dinov2_vitb14 facebook/dinov2-base   CLS ‖ mean-patch (1536-D)
#                   dinov2_vitl14 facebook/dinov2-large  CLS ‖ mean-patch (2048-D)
#                   siglip2_b16   google/siglip2-base-patch16-224 (768-D)
#                   siglip2_so400m google/siglip2-so400m-patch14-384 (1152-D)
#                 Optional test-time augmentation: mean of original + horizontal flip.
# ==============================================================================

import os
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

BACKBONES: Dict[str, Dict[str, Any]] = {
    "clip_vitl14": {"hf_id": "openai/clip-vit-large-patch14", "dim": 768},
    "megaloc": {"hf_id": "gberton/MegaLoc", "dim": 8448},
    # MegaLoc + LoRA fine-tuned on the Lam Dong POI gallery (training/train_poi_retrieval.py)
    "megaloc_lora": {"hf_id": "gberton/MegaLoc", "dim": 8448},
    "dinov2_vitb14": {"hf_id": "facebook/dinov2-base", "dim": 1536},
    "dinov2_vitl14": {"hf_id": "facebook/dinov2-large", "dim": 2048},
    "siglip2_b16": {"hf_id": "google/siglip2-base-patch16-224", "dim": 768},
    "siglip2_so400m": {"hf_id": "google/siglip2-so400m-patch14-384", "dim": 1152},
}


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class PlaceEncoder:
    """encoder = PlaceEncoder("clip_vitl14"); vecs = encoder.embed(list_of_pil)"""

    def __init__(self, backbone: str, device: Optional[str] = None, tta_flip: bool = False,
                 encode_fn: Optional[Callable[[Sequence[Image.Image]], np.ndarray]] = None):
        if backbone not in BACKBONES and encode_fn is None:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
        self.backbone = backbone
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tta_flip = tta_flip
        self.dim = BACKBONES.get(backbone, {}).get("dim")
        self._encode = encode_fn or self._build(backbone)

    # -- backends --------------------------------------------------------------
    def _build(self, name: str) -> Callable[[Sequence[Image.Image]], np.ndarray]:
        # no global torch.set_grad_enabled(False): it would silently break training in the same process
        if name == "clip_vitl14":
            from src.core.image_encoder import StandaloneImageEncoder
            enc = StandaloneImageEncoder(offline=_offline(), device=self.device)

            def _clip(imgs: Sequence[Image.Image]) -> np.ndarray:
                px = enc.image_processor(images=list(imgs), return_tensors="pt")["pixel_values"].to(enc.device)
                return F.normalize(enc._extract_clip_projected(px).float(), dim=-1).cpu().numpy()
            return _clip

        if name in ("megaloc", "megaloc_lora"):
            from src.core.megaloc_encoder import MegaLocEncoder
            lora = None
            if name == "megaloc_lora":
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                lora = os.environ.get("V5_MEGALOC_LORA") or os.path.join(root, "weights", "lamdong_v5", "megaloc_lora_poi.pt")
                if not os.path.exists(lora):
                    raise FileNotFoundError(f"LoRA checkpoint not found: {lora}")
            enc = MegaLocEncoder(offline=_offline(), device=self.device, lora_weights_path=lora, merge_lora=True)
            return lambda imgs: enc.encode_pil_batch(list(imgs), batch_size=16)

        from transformers import AutoImageProcessor, AutoModel
        hf_id = BACKBONES[name]["hf_id"]
        proc = AutoImageProcessor.from_pretrained(hf_id, local_files_only=_offline())
        model = AutoModel.from_pretrained(hf_id, local_files_only=_offline()).to(self.device).eval()
        use_half = self.device.startswith("cuda")
        if use_half:
            model = model.half()

        if name.startswith("dinov2"):
            def _dino(imgs: Sequence[Image.Image]) -> np.ndarray:
                px = proc(images=list(imgs), return_tensors="pt")["pixel_values"].to(self.device)
                if use_half:
                    px = px.half()
                h = model(pixel_values=px).last_hidden_state.float()
                cls, patch = h[:, 0], h[:, 1:].mean(dim=1)
                return torch.cat([F.normalize(cls, dim=-1), F.normalize(patch, dim=-1)], dim=-1).cpu().numpy()
            return _dino

        def _siglip(imgs: Sequence[Image.Image]) -> np.ndarray:
            px = proc(images=list(imgs), return_tensors="pt")["pixel_values"].to(self.device)
            if use_half:
                px = px.half()
            z = model.get_image_features(pixel_values=px)
            if not isinstance(z, torch.Tensor):
                z = getattr(z, "image_embeds", getattr(z, "pooler_output", z[0]))
            return z.float().cpu().numpy()
        return _siglip

    # -- public API ------------------------------------------------------------
    def embed(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        out: List[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            with torch.inference_mode():
                z = l2n(self._encode(batch))
                if self.tta_flip:
                    z = l2n(z + l2n(self._encode([ImageOps.mirror(im) for im in batch])))
            out.append(z.astype(np.float32))
        if not out:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        return np.concatenate(out, axis=0)
