# ==============================================================================
# MODULE: Evidence & Abstention Policy (P4-08)
# RESPONSIBILITY: Honest SUGGESTIONS_ONLY vs UNKNOWN output without fake confidence
# ==============================================================================

from typing import Any, Dict, List


def apply_abstention_policy(
    fusion_out: Dict[str, Any],
    geo_scores: List[float],
    text_scores: List[float],
    ranking_cfg: Dict[str, Any],
    top_k: int = 5,
    scene_categories: List[Dict[str, Any]] = None,
    ood_guard_result: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Apply evidence / abstention rules on ranked full-catalog output.
    P4 thresholds are explicitly marked UNVALIDATED_P4_PREVIEW until tuned on P5 dev split.
    """
    k = max(1, min(int(top_k), 5))
    ranked = fusion_out.get("ranked", [])
    warnings: List[str] = list(fusion_out.get("warnings", []))
    ab_cfg = ranking_cfg.get("abstention", {})
    threshold_status = ab_cfg.get("threshold_status", "UNVALIDATED_P4_PREVIEW")
    if threshold_status != "VALIDATED_P5":
        warnings.append("PREVIEW_UNVALIDATED_THRESHOLDS")

    if ood_guard_result and ood_guard_result.get("is_ood"):
        warnings.extend(ood_guard_result.get("reasons", []))
        return {
            "status": "UNKNOWN",
            "candidates": [],
            "scene_categories": scene_categories or [],
            "expected_error_meters": None,
            "warnings": sorted(set(warnings)),
        }

    if not ranked or not geo_scores or not text_scores:
        warnings.append("NO_CANDIDATES")
        return {
            "status": "UNKNOWN",
            "candidates": [],
            "scene_categories": scene_categories or [],
            "expected_error_meters": None,
            "warnings": sorted(set(warnings)),
        }

    geo_max = max(geo_scores)
    text_max = max(text_scores)
    ood_geo = float(ab_cfg.get("ood_combined_max_geo", 0.05))
    ood_text = float(ab_cfg.get("ood_combined_max_text", 0.14))

    variant = fusion_out.get("variant", "B")
    abstain = False
    if variant == "A0" and geo_max < ood_geo:
        abstain = True
        warnings.append("LOW_GEO_EVIDENCE")
    elif variant == "T" and text_max < ood_text:
        abstain = True
        warnings.append("LOW_SEMANTIC_EVIDENCE")
    elif variant in ("A", "B") and geo_max < ood_geo and text_max < ood_text:
        abstain = True
        warnings.append("LOW_EVIDENCE_OOD")

    if abstain:
        return {
            "status": "UNKNOWN",
            "candidates": [],
            "scene_categories": scene_categories or [],
            "expected_error_meters": None,
            "warnings": sorted(set(warnings)),
        }

    top_items = ranked[:k]
    candidates = []
    seen_ids = set()
    seen_norm_names = set()
    has_multi_branch = False
    has_unresolved_admin = False

    for item in top_items:
        rec = item["record"]
        pid = rec["poi_id"]
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        norm_name = rec.get("name_norm") or rec.get("name", "").lower()
        if norm_name in seen_norm_names:
            has_multi_branch = True
        seen_norm_names.add(norm_name)

        if rec.get("admin_status") == "UNRESOLVED":
            has_unresolved_admin = True

        lat = float(rec["lat"])
        lon = float(rec["lon"])
        candidates.append({
            "rank": len(candidates) + 1,
            "poi_id": pid,
            "name": rec["name"],
            "category": rec["category"],
            "category_label": rec.get("category_raw") or rec["category"],
            "province": rec.get("province"),
            "district": rec.get("district"),
            "admin_status": rec.get("admin_status", "UNRESOLVED"),
            "lat": lat,
            "lon": lon,
            "address": rec.get("address"),
            "description": rec.get("description") if rec.get("description_kind") == "DESCRIPTIVE" else None,
            "source": rec.get("source_dataset", "vietnam_landmarks_csv"),
            "source_id": rec.get("source_id"),
            "map_url": f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}",
            "ranking_score": item["ranking_score"],
            "identity_confidence": None,
            "reason_codes": item["reason_codes"],
        })

    warnings.append("LOCATION_NOT_CONFIRMED")
    if has_unresolved_admin:
        warnings.append("ADMIN_UNRESOLVED")
    if has_multi_branch:
        warnings.append("MULTI_BRANCH_BRAND_AMBIGUITY")

    return {
        "status": "SUGGESTIONS_ONLY",
        "candidates": candidates,
        "scene_categories": scene_categories or [],
        "expected_error_meters": None,
        "warnings": sorted(set(warnings)),
    }
