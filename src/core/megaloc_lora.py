# ==============================================================================
# MODULE: Pure-PyTorch LoRA Adapter for MegaLoc (DINOv2 last 4 Transformer blocks)
# RESPONSIBILITY: Wrap blocks[-4:].attn.{qkv, proj} with low-rank adaptation,
#                 unfreeze SALAD feature head safely (~1.8M trainable params),
#                 and support save/load/zero-overhead merge for CPU inference
# ==============================================================================

import math
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper over a frozen nn.Linear layer (pure PyTorch, 0 peft dependency)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        lora_alpha: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)

        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Keep LoRA delta numerically stable even under fp16 AMP
        x_d = self.lora_dropout(x)
        delta = F.linear(F.linear(x_d.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Gộp hẳn delta trọng số vào base nn.Linear để suy luận CPU không tốn thêm latency."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged.weight.copy_(self.base.weight + delta_w.to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def apply_megaloc_lora(
    model: nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    dropout: float = 0.1,
    num_last_blocks: int = 4,
    unfreeze_agg_head: bool = True,
) -> Dict[str, Any]:
    """
    Đóng băng toàn bộ trọng số gốc của MegaLoc, gắn LoRA vào qkv & proj của `num_last_blocks`
    block Transformer cuối DINOv2 (blocks.8..11) và mở train nhẹ phần `aggregator.agg` (~1.48M)
    cùng `backbone.norm` (~1.5K). Giữ nguyên `aggregator.linear` (140M params) đóng băng để
    file checkpoint giữ siêu nhẹ (~7 MB).
    """
    for p in model.parameters():
        p.requires_grad = False

    blocks = getattr(getattr(model, "backbone", None), "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise ValueError("Model does not expose backbone.blocks for LoRA injection")

    n_blocks = len(blocks)
    start_idx = max(0, n_blocks - int(num_last_blocks))
    wrapped_names: List[str] = []

    for idx in range(start_idx, n_blocks):
        blk = blocks[idx]
        attn = getattr(blk, "attn", None)
        if attn is None:
            continue
        for attr in ("qkv", "proj"):
            layer = getattr(attn, attr, None)
            if isinstance(layer, nn.Linear):
                setattr(attn, attr, LoRALinear(layer, r=r, lora_alpha=lora_alpha, dropout=dropout))
                wrapped_names.append(f"backbone.blocks.{idx}.attn.{attr}")
            elif isinstance(layer, LoRALinear):
                for p in (layer.lora_A, layer.lora_B):
                    p.requires_grad = True
                wrapped_names.append(f"backbone.blocks.{idx}.attn.{attr}")

    norm = getattr(model.backbone, "norm", None)
    if norm is not None:
        for p in norm.parameters():
            p.requires_grad = True

    if unfreeze_agg_head and hasattr(model, "aggregator") and hasattr(model.aggregator, "agg"):
        for p in model.aggregator.agg.parameters():
            p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "r": int(r),
        "lora_alpha": int(lora_alpha),
        "dropout": float(dropout),
        "num_last_blocks": int(num_last_blocks),
        "target_block_indices": list(range(start_idx, n_blocks)),
        "unfreeze_agg_head": bool(unfreeze_agg_head),
        "wrapped_layers": wrapped_names,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
    }


def merge_megaloc_lora(model: nn.Module) -> int:
    """Gộp toàn bộ LoRALinear về nn.Linear thuần để suy luận với chi phí 0%."""
    merged_count = 0
    blocks = getattr(getattr(model, "backbone", None), "blocks", None)
    if blocks is None:
        return 0
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        if attn is None:
            continue
        for attr in ("qkv", "proj"):
            layer = getattr(attn, attr, None)
            if isinstance(layer, LoRALinear):
                setattr(attn, attr, layer.to_merged_linear())
                merged_count += 1
    return merged_count


def extract_megaloc_lora_checkpoint(
    model: nn.Module,
    lora_config: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Chỉ trích xuất các tensor trainable/LoRA để lưu checkpoint siêu gọn (~7 MB)."""
    full_sd = model.state_dict()
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    # Bao gồm cả buffer nếu nằm trong module được mở train (vd: running stats nếu có)
    delta_sd = {k: v.detach().cpu().clone() for k, v in full_sd.items() if k in trainable_names}
    return {
        "schema_version": "hcmc_v3_megaloc_lora_v1.0",
        "lora_config": {
            "r": int(lora_config["r"]),
            "lora_alpha": int(lora_config["lora_alpha"]),
            "dropout": float(lora_config.get("dropout", 0.1)),
            "num_last_blocks": int(lora_config["num_last_blocks"]),
            "unfreeze_agg_head": bool(lora_config.get("unfreeze_agg_head", True)),
        },
        "delta_state_dict": delta_sd,
        "meta": dict(extra_meta or {}),
    }


def save_megaloc_lora(
    model: nn.Module,
    out_path: str,
    lora_config: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload = extract_megaloc_lora_checkpoint(model, lora_config=lora_config, extra_meta=extra_meta)
    torch.save(payload, out_path)
    return out_path


def load_megaloc_lora(
    model: nn.Module,
    ckpt_path: str,
    merge: bool = True,
) -> Dict[str, Any]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload["lora_config"]
    apply_megaloc_lora(
        model,
        r=int(cfg["r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        dropout=float(cfg.get("dropout", 0.1)),
        num_last_blocks=int(cfg["num_last_blocks"]),
        unfreeze_agg_head=bool(cfg.get("unfreeze_agg_head", True)),
    )
    missing, unexpected = model.load_state_dict(payload["delta_state_dict"], strict=False)
    # Chỉ chấp nhận missing là các tham số gốc đã đóng băng (không được thiếu key LoRA/agg)
    bad_missing = [k for k in missing if "lora_" in k or k.startswith("aggregator.agg.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"Invalid LoRA checkpoint keys: bad_missing={bad_missing}, unexpected={unexpected}")
    if merge:
        merge_megaloc_lora(model)
    return payload
