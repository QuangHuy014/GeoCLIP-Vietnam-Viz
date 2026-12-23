# ==============================================================================
# MODULE: Multi-Signal Rank Fusion A0 / T / A / B (P4-07)
# RESPONSIBILITY: Fuse GeoCLIP, CLIP text RRF, and Places365 soft category compatibility
# ==============================================================================

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from src.retrieval.image_to_poi import compute_tied_midranks

VALID_VARIANTS = {"A0", "T", "A", "B"}


def load_ranking_config(path: Optional[str] = None) -> Dict[str, Any]:
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg_path = path or os.path.join(root_dir, "configs", "places365", "ranking_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def fuse_and_rank(
    records: List[Dict[str, Any]],
    poi_ids: List[str],
    geo_scores: List[float],
    text_scores: List[float],
    variant: str = "B",
    scene_result: Optional[Dict[str, Any]] = None,
    scene_compat: Optional[Dict[str, Any]] = None,
    rrf_k: int = 60,
    w_geo: float = 0.5,
    w_text: float = 0.5,
    alpha: float = 0.15,
    neutral_categories: Optional[set] = None,
    top_n: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute full-catalog deterministic ranking for variant in {'A0', 'T', 'A', 'B'}.
    - A0: GeoCLIP-only
    - T: CLIP text-only
    - A: Normalized weighted RRF of geo + text
    - B: (1 - alpha_eff) * A + alpha_eff * C_i (with safe fallback to A if scene uninformative/unavailable)
    """
    v = variant.upper()
    if v not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {sorted(VALID_VARIANTS)}")

    n = len(records)
    if not (n == len(poi_ids) == len(geo_scores) == len(text_scores)):
        raise ValueError("Input lengths mismatch in fuse_and_rank")
    if n == 0:
        return {"variant": v, "alpha_effective": 0.0, "warnings": ["EMPTY_CATALOG"], "ranked": []}

    if abs((w_geo + w_text) - 1.0) > 1e-6:
        raise ValueError(f"w_geo + w_text must equal 1.0, got {w_geo + w_text}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    neutral_cats = neutral_categories or {"unknown", "other"}
    geo_arr = np.asarray(geo_scores, dtype=np.float64)
    text_arr = np.asarray(text_scores, dtype=np.float64)

    rank_geo = np.asarray(compute_tied_midranks(geo_scores, poi_ids), dtype=np.float64)
    rank_text = np.asarray(compute_tied_midranks(text_scores, poi_ids), dtype=np.float64)
    score_a = w_geo * ((rrf_k + 1.0) / (rrf_k + rank_geo)) + w_text * ((rrf_k + 1.0) / (rrf_k + rank_text))

    warnings: List[str] = []
    alpha_eff = 0.0
    cat_scores: Dict[str, float] = {}

    if v == "B":
        scene_status = (scene_result or {}).get("status", "UNAVAILABLE")
        compat_info = scene_compat or {"informative": False, "scores": {}}
        if scene_status != "AVAILABLE":
            warnings.append("SCENE_UNAVAILABLE_FALLBACK_A")
        elif not compat_info.get("informative", False):
            warnings.append("SCENE_UNINFORMATIVE_FALLBACK_A")
        else:
            alpha_eff = float(alpha)
            cat_scores = compat_info.get("scores", {})

    if v == "A0":
        final_arr = geo_arr
    elif v == "T":
        final_arr = text_arr
    elif v == "A" or (v == "B" and alpha_eff == 0.0):
        final_arr = score_a
    else:
        c_arr = score_a.copy()
        for i, rec in enumerate(records):
            cat = str(rec.get("category") or "unknown").lower()
            if cat not in neutral_cats and cat in cat_scores:
                c_arr[i] = float(cat_scores[cat])
        final_arr = (1.0 - alpha_eff) * score_a + alpha_eff * c_arr

    # Select candidate subset safely (exact parity with full sort including ties)
    if top_n is not None and 0 < top_n < n:
        k_sub = min(n, max(top_n + 64, top_n * 2))
        part_idxs = np.argpartition(-final_arr, k_sub - 1)[:k_sub]
        cutoff = float(np.min(final_arr[part_idxs]))
        cand_idxs = np.flatnonzero(final_arr >= cutoff - 1e-12).tolist()
    else:
        cand_idxs = list(range(n))

    order = sorted(cand_idxs, key=lambda i: (-float(final_arr[i]), poi_ids[i]))
    if top_n is not None and top_n > 0:
        order = order[:top_n]

    ranked = []
    for pos, idx in enumerate(order):
        rec = records[idx]
        cat = str(rec.get("category") or "unknown").lower()
        reasons: List[str] = []
        if v == "A0":
            reasons.append("GEO_SIMILARITY")
        elif v == "T":
            reasons.append("SEMANTIC_CATEGORY")
        elif v == "A" or (v == "B" and alpha_eff == 0.0):
            if rank_geo[idx] <= 200:
                reasons.append("GEO_SIMILARITY")
            if rank_text[idx] <= 200:
                reasons.append("SEMANTIC_CATEGORY")
            if not reasons:
                reasons.append("HYBRID_RANK_FUSION")
        else:
            if rank_geo[idx] <= 200:
                reasons.append("GEO_SIMILARITY")
            if rank_text[idx] <= 200:
                reasons.append("SEMANTIC_CATEGORY")
            if cat not in neutral_cats and float(cat_scores.get(cat, 0.0)) > 0.0:
                reasons.append("SCENE_COMPATIBILITY")
            if not reasons:
                reasons.append("HYBRID_RANK_FUSION")

        ranked.append({
            "rank": pos + 1,
            "poi_id": rec["poi_id"],
            "record": rec,
            "ranking_score": round(float(final_arr[idx]), 6),
            "geo_score": round(float(geo_arr[idx]), 6),
            "text_score": round(float(text_arr[idx]), 6),
            "geo_rank": float(rank_geo[idx]),
            "text_rank": float(rank_text[idx]),
            "reason_codes": reasons,
        })

    return {
        "variant": v,
        "alpha_effective": alpha_eff,
        "warnings": warnings,
        "ranked": ranked,
    }
