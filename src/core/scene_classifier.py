# ==============================================================================
# MODULE: Places365 ResNet18 Scene Classifier Adapter (P3-02, P3-04)
# RESPONSIBILITY: Offline, weights_only=True ResNet18 inference + uncertainty signals
# ==============================================================================

import hashlib
import json
import math
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image

from src.core.image_input import decode_image_bytes, preprocess_for_places365

NUM_PLACES365_CLASSES = 365


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_places365_labels(labels_path: str) -> Tuple[str, ...]:
    """
    Parse official categories_places365.txt format: '/a/airfield 0' -> 'airfield'.
    Verifies exact 365 contiguous indices 0..364 with no duplicates.
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Places365 labels file not found: {labels_path}")

    labels: List[str] = []
    seen = set()
    with open(labels_path, "r", encoding="utf-8") as f:
        for expected_idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Malformed label line at index {expected_idx}: {line!r}")
            raw_cat, idx_str = parts
            if int(idx_str) != expected_idx:
                raise ValueError(
                    f"Label index mismatch: expected {expected_idx}, got {idx_str}"
                )
            if not raw_cat.startswith("/") or len(raw_cat) < 4 or raw_cat[2] != "/":
                raise ValueError(f"Unexpected Places365 category format: {raw_cat!r}")
            clean_label = raw_cat[3:]
            if clean_label in seen:
                raise ValueError(f"Duplicate Places365 label: {clean_label!r}")
            seen.add(clean_label)
            labels.append(clean_label)

    if len(labels) != NUM_PLACES365_CLASSES:
        raise ValueError(
            f"Expected {NUM_PLACES365_CLASSES} labels, found {len(labels)} in {labels_path}"
        )
    return tuple(labels)


def _extract_clean_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    """Extract state_dict and strip DataParallel 'module.' prefix safely."""
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        raw_sd = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        raw_sd = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(checkpoint).__name__}")

    if not isinstance(raw_sd, dict) or not raw_sd:
        raise ValueError("Checkpoint state_dict is empty or not a dict.")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise ValueError(f"Invalid state_dict entry for key {k!r}")
        new_k = k[len("module."):] if k.startswith("module.") else k
        if new_k in cleaned:
            raise ValueError(f"Duplicate key after stripping module. prefix: {new_k}")
        cleaned[new_k] = v
    return cleaned


class SceneClassifier:
    """
    Local offline adapter for CSAILVision/places365 ResNet18 (365 scenes).
    Never downloads weights at runtime and strictly enforces weights_only=True.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        labels_path: Optional[str] = None,
        manifest_path: Optional[str] = None,
        device: Optional[str] = None,
        min_top1_confidence: float = 0.15,
        max_normalized_entropy: float = 0.85,
    ):
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        places_dir = os.path.join(root_dir, "weights", "places365")

        self.weights_path = weights_path or os.path.join(places_dir, "resnet18_places365_state_dict.pt")
        self.labels_path = labels_path or os.path.join(places_dir, "categories_places365.txt")
        self.manifest_path = manifest_path or os.path.join(places_dir, "model_manifest.json")

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for SceneClassifier but CUDA is not available.")
            self.device = device

        self.min_top1_confidence = min_top1_confidence
        self.max_normalized_entropy = max_normalized_entropy

        self.labels: Tuple[str, ...] = load_places365_labels(self.labels_path)
        self.model: Optional[torch.nn.Module] = None
        self.status: str = "UNAVAILABLE"
        self.unavailable_reason: Optional[str] = None
        self.checkpoint_sha256: Optional[str] = None

        self._try_load_model()

    def _verify_manifest_checksum(self, actual_sha: str) -> None:
        if not self.manifest_path or not os.path.exists(self.manifest_path):
            return
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        expected_sha = (manifest.get("checkpoint") or {}).get("sha256")
        if expected_sha and expected_sha != "PENDING_PROVISION" and expected_sha.lower() != actual_sha.lower():
            raise ValueError(
                f"Checkpoint SHA256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

    def _try_load_model(self) -> None:
        if not os.path.exists(self.weights_path):
            self.status = "UNAVAILABLE"
            self.unavailable_reason = f"MISSING_WEIGHTS: {self.weights_path}"
            return

        try:
            actual_sha = sha256_file(self.weights_path)
            self._verify_manifest_checksum(actual_sha)

            # Security requirement: strictly weights_only=True, never disable pickle safety in runtime
            checkpoint = torch.load(
                self.weights_path,
                map_location=self.device,
                weights_only=True,
            )
            state_dict = _extract_clean_state_dict(checkpoint)

            model = models.resnet18(weights=None, num_classes=NUM_PLACES365_CLASSES)
            missing, unexpected = model.load_state_dict(state_dict, strict=True)
            if missing or unexpected:
                raise RuntimeError(f"Strict load error missing={missing}, unexpected={unexpected}")

            model.to(self.device)
            model.eval()
            for p in model.parameters():
                p.requires_grad = False

            self.model = model
            self.checkpoint_sha256 = actual_sha
            self.status = "AVAILABLE"
            self.unavailable_reason = None
        except Exception as exc:
            self.model = None
            self.status = "UNAVAILABLE"
            self.unavailable_reason = f"LOAD_FAILED: {type(exc).__name__}: {exc}"

    def predict_tensor(
        self,
        batch_tensor: torch.Tensor,
        top_k: int = 5,
        mapped_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        if self.model is None or self.status != "AVAILABLE":
            return {
                "status": "UNAVAILABLE",
                "reason": self.unavailable_reason or "MODEL_NOT_LOADED",
                "top_scenes": [],
                "probs": None,
                "mapped_mass": None,
                "margin": None,
                "entropy": None,
                "normalized_entropy": None,
            }

        if batch_tensor.ndim != 4 or batch_tensor.shape[1:] != (3, 224, 224):
            raise ValueError(
                f"Expected tensor shape (B, 3, 224, 224), got {tuple(batch_tensor.shape)}"
            )

        x = batch_tensor.to(self.device, dtype=torch.float32)
        with torch.inference_mode():
            logits = self.model(x)

        if logits.ndim != 2 or logits.shape[1] != NUM_PLACES365_CLASSES:
            raise RuntimeError(
                f"Unexpected logits shape {tuple(logits.shape)}, expected (B, {NUM_PLACES365_CLASSES})"
            )
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits produced by SceneClassifier.")

        probs_batch = F.softmax(logits, dim=1)
        probs = probs_batch[0]

        k = max(1, min(int(top_k), NUM_PLACES365_CLASSES))
        top_vals, top_idxs = torch.topk(probs, k=k)
        top_scenes = [
            {
                "label": self.labels[int(idx)],
                "scene_idx": int(idx),
                "scene_score": round(float(val), 6),
            }
            for val, idx in zip(top_vals.tolist(), top_idxs.tolist())
        ]

        sorted_top2 = torch.topk(probs, k=2).values.tolist()
        margin = float(sorted_top2[0] - sorted_top2[1])
        entropy = float(-torch.sum(probs * torch.log(probs.clamp(min=1e-12))).item())
        norm_entropy = entropy / math.log(NUM_PLACES365_CLASSES)

        mapped_mass: Optional[float] = None
        if mapped_indices is not None:
            if len(mapped_indices) == 0:
                mapped_mass = 0.0
            else:
                idx_tensor = torch.tensor(list(mapped_indices), dtype=torch.long, device=probs.device)
                mapped_mass = float(probs.index_select(0, idx_tensor).sum().item())

        status = "AVAILABLE"
        if float(sorted_top2[0]) < self.min_top1_confidence or norm_entropy > self.max_normalized_entropy:
            status = "UNCERTAIN"

        return {
            "status": status,
            "reason": None,
            "top_scenes": top_scenes,
            "probs": probs.detach().cpu(),
            "mapped_mass": round(mapped_mass, 6) if mapped_mass is not None else None,
            "margin": round(margin, 6),
            "entropy": round(entropy, 6),
            "normalized_entropy": round(norm_entropy, 6),
        }

    def predict_image(
        self,
        image: Image.Image,
        top_k: int = 5,
        mapped_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        tensor = preprocess_for_places365(image)
        return self.predict_tensor(tensor, top_k=top_k, mapped_indices=mapped_indices)

    def predict_bytes(
        self,
        raw_bytes: bytes,
        top_k: int = 5,
        mapped_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        img = decode_image_bytes(raw_bytes)
        return self.predict_image(img, top_k=top_k, mapped_indices=mapped_indices)


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_INSTANCES: Dict[Tuple[str, str, str], SceneClassifier] = {}


def get_scene_classifier(
    weights_path: Optional[str] = None,
    labels_path: Optional[str] = None,
    manifest_path: Optional[str] = None,
    device: Optional[str] = None,
) -> SceneClassifier:
    """Lazy thread-safe singleton loader so ResNet18 is not loaded repeatedly."""
    key = (weights_path or "", labels_path or "", device or "")
    with _SINGLETON_LOCK:
        if key not in _SINGLETON_INSTANCES:
            _SINGLETON_INSTANCES[key] = SceneClassifier(
                weights_path=weights_path,
                labels_path=labels_path,
                manifest_path=manifest_path,
                device=device,
            )
        return _SINGLETON_INSTANCES[key]
