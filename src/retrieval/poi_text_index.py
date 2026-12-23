# ==============================================================================
# MODULE: POI Text Prompt Generator & CLIP Text Feature Helpers (P4-02)
# RESPONSIBILITY: Deterministic CLIP text prompt construction from Catalog V2
# ==============================================================================

import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def clean_prompt_text(text: Optional[str]) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).strip()
    return re.sub(r"\s+", " ", s)


def load_prompt_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = config_path or os.path.join(root_dir, "configs", "places365", "text_prompts.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_poi_prompt(
    record: Dict[str, Any],
    prompt_cfg: Dict[str, Any],
    template_mode: Optional[str] = None,
) -> str:
    """
    Build deterministic CLIP text prompt for one POI record.
    Strictly forbids GPS, address, province/district, or generic template descriptions.
    """
    mode = template_mode or prompt_cfg.get("default_template_mode", "name_category_trusted_desc")
    templates = prompt_cfg["templates"]
    if mode not in templates:
        raise ValueError(f"Unknown template_mode: {mode!r}")

    name = clean_prompt_text(record.get("name") or record.get("name_raw"))
    category = clean_prompt_text(record.get("category") or "unknown").lower()
    cat_en = clean_prompt_text(record.get("category_label_en"))

    if mode == "category_only":
        if category in ("unknown", "") or not cat_en:
            return "a photo of a public place in Vietnam"
        return templates["category_only"].format(category_label_en=cat_en)

    if category in ("unknown", "") or not cat_en:
        base = prompt_cfg["unknown_category_template"].format(name=name or "unnamed place")
    else:
        base = templates[mode].format(
            category_label_en=cat_en,
            name=name or "unnamed place",
        )

    if mode == "name_category_trusted_desc":
        if record.get("description_kind") == "DESCRIPTIVE":
            desc = clean_prompt_text(record.get("description"))
            if desc:
                base = f"{base}, {desc}"

    return re.sub(r"\s+", " ", base).strip()


def extract_projected_text_features(clip_model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Extract L2-normalized projected CLIP text features [B, D_text]
    compatible with transformers CLIPModel output formats.
    """
    out = clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
    if not isinstance(out, torch.Tensor):
        out = getattr(out, "text_embeds", getattr(out, "pooler_output", out[0]))
    return F.normalize(out.float(), p=2, dim=-1)


def build_unique_prompt_table(
    records: List[Dict[str, Any]],
    prompt_cfg: Dict[str, Any],
    template_mode: Optional[str] = None,
) -> Tuple[List[str], List[int], List[str]]:
    """
    Build prompt per record and deduplicate identical prompt strings for batch encoding.
    Returns:
      - unique_prompts: list of unique prompt strings
      - row_to_unique_idx: list of length len(records) mapping each POI row to unique_prompts index
      - row_prompts: full list of prompts aligned 1-to-1 with records
    """
    unique_prompts: List[str] = []
    prompt_to_idx: Dict[str, int] = {}
    row_to_unique_idx: List[int] = []
    row_prompts: List[str] = []

    for rec in records:
        p = build_poi_prompt(rec, prompt_cfg, template_mode=template_mode)
        row_prompts.append(p)
        if p not in prompt_to_idx:
            prompt_to_idx[p] = len(unique_prompts)
            unique_prompts.append(p)
        row_to_unique_idx.append(prompt_to_idx[p])

    return unique_prompts, row_to_unique_idx, row_prompts
