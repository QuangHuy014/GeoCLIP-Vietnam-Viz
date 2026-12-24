# ==============================================================================
# MODULE: Public Response Sanitizer & Selected Place Payload Builder (V3-5d)
# RESPONSIBILITY: Strip internal scoring, reason codes, cluster tags, and model
#                 diagnostics before exposing predictions to end-users or BE/FE.
# ==============================================================================

import uuid
from typing import Any, Dict, List, Optional

from src.retrieval.address_formatter import OfflineDistrictResolver, format_poi_address_fields


PUBLIC_ROOT_KEYS = (
    "request_id",
    "status_code",
    "status_message",
    "estimated_radius_text",
    "candidates",
)
# Present only when the V5 engine (Lâm Đồng) answered: additive, nullable for BE/FE
OPTIONAL_PUBLIC_ROOT_KEYS = ("confidence_level", "confidence_label")
# V5 only when the signboard text names a known area ("Xã Xuân Trường, TP. Đà Lạt"): additive string
AREA_HINT_PUBLIC_KEY = "area_hint"

PUBLIC_CANDIDATE_KEYS = (
    "rank",
    "poi_id",
    "name",
    "category_label",
    "address",
    "district",
    "province",
    "lat",
    "lon",
    "map_url",
)
OPTIONAL_PUBLIC_CANDIDATE_KEYS = ("confidence_pct",)

# Exhaustive blacklist checked recursively in security tests
FORBIDDEN_INTERNAL_KEYS = frozenset({
    "reason_codes",
    "combined_score",
    "ranking_score",
    "text_sim",
    "text_sim_raw",
    "visual_anchor_sim",
    "ocr_match_score",
    "scene_compat",
    "scene_match_level",
    "hypothesis_id",
    "hypothesis_sim",
    "hypothesis_source",
    "hypothesis_lat",
    "hypothesis_lon",
    "distance_to_pred_m",
    "search_radius_km",
    "source_dataset",
    "category",
    "arbiter_decision",
    "vpr_evidence",
    "geoclip_evidence",
    "ocr_evidence",
    "ood_signals",
    "scene_categories",
    "warnings",
    "candidate_diversity_mode",
    "spatial_hypotheses",
    "hcmc_prediction",
    "base_prediction",
    "v5_evidence",
    "p_not_in_list",
    "p_region",
    "region_threshold",
})

# V5 engine (Lam Dong) 3-tier confidence -> public status code (contract values unchanged)
V5_STATUS_TO_CODE = {"V5_HIGH": "MATCHED", "V5_MEDIUM": "SUGGESTIONS", "V5_LOW": "SUGGESTIONS"}


def _friendly_radius_text(raw_result: Dict[str, Any]) -> Optional[str]:
    unc = raw_result.get("uncertainty") or {}
    meters = unc.get("expected_error_meters", raw_result.get("expected_error_meters"))
    if meters is None:
        return None
    m = int(meters)
    if m <= 120:
        return "Độ chính xác cao (khu vực rất gần ~100 m)"
    if m <= 600:
        return f"Bán kính lân cận (~{m} m)"
    if m <= 1500:
        return f"Khu vực phường/xã/quận (~{m / 1000.0:.1f} km)"
    prov_hint = str(raw_result.get("province") or ("Tỉnh Lâm Đồng" if "lamdong" in str(raw_result.get("scope") or "").lower() else "TP. Hồ Chí Minh"))
    return f"Khu vực rộng {prov_hint} (~{m / 1000.0:.1f} km)"


def _map_status(raw_status: str, has_candidates: bool, raw_message: Optional[str] = None) -> tuple[str, str]:
    st = str(raw_status or "").upper()
    if st in V5_STATUS_TO_CODE and has_candidates:
        return V5_STATUS_TO_CODE[st], str(raw_message or "Gợi ý các địa điểm phù hợp nhất — hãy chọn địa điểm đúng với ảnh của bạn.")
    if st == "UNKNOWN" or not has_candidates:
        return (
            "NOT_FOUND",
            "Chưa nhận diện được địa điểm phù hợp tại Việt Nam. Hãy thử ảnh rõ cảnh quan hoặc biển hiệu hơn.",
        )
    if st in ("CONFIRMED_OCR_MATCH", "CONFIRMED_VPR_MATCH", "CONFIRMED_LOCAL_AREA"):
        return (
            "MATCHED",
            "Đã xác định được khu vực khớp với hình ảnh. Bạn có thể chọn địa điểm chính xác nhất bên dưới.",
        )
    return (
        "SUGGESTIONS",
        "Gợi ý các địa điểm phù hợp nhất — hãy chọn địa điểm đúng với ảnh của bạn.",
    )


def sanitize_candidate_public(
    cand: Dict[str, Any],
    rank_override: Optional[int] = None,
    resolver: Optional[OfflineDistrictResolver] = None,
    default_province: str = "TP. Hồ Chí Minh",
) -> Dict[str, Any]:
    """Return strictly allowlisted public fields for a single POI candidate."""
    la = round(float(cand["lat"]), 6)
    lo = round(float(cand["lon"]), 6)
    addr_fields = format_poi_address_fields(cand, resolver=resolver, default_province=default_province)
    map_url = str(cand.get("map_url") or cand.get("gmaps_url") or f"https://www.google.com/maps?q={la:.6f},{lo:.6f}")

    out = {
        "rank": int(rank_override if rank_override is not None else cand.get("rank", 1)),
        "poi_id": str(cand.get("poi_id") or ""),
        "name": str(cand.get("name") or "Địa điểm"),
        "category_label": str(cand.get("category_label") or "Địa điểm tham quan"),
        "address": addr_fields["address"],
        "district": addr_fields["district"],
        "province": addr_fields["province"],
        "lat": la,
        "lon": lo,
        "map_url": map_url,
    }
    if cand.get("confidence_pct") is not None:  # V5: calibrated % shown to the user (rounded integer)
        out["confidence_pct"] = max(0, min(100, int(cand["confidence_pct"])))
    return out


def sanitize_public_response(
    raw_result: Dict[str, Any],
    resolver: Optional[OfflineDistrictResolver] = None,
) -> Dict[str, Any]:
    """
    Produce a production-safe response containing ONLY user-facing fields.
    Completely strips reason_codes, similarity scores, cluster IDs, model evidence,
    and OOD diagnostics so outsiders cannot scrape or reverse-engineer the system.
    """
    scope = str(raw_result.get("scope") or "").lower()
    if raw_result.get("province"):
        default_prov = str(raw_result["province"])
    elif "lamdong" in scope:
        default_prov = "Tỉnh Lâm Đồng"
    elif scope == "vietnam_poi_v2":
        default_prov = "Việt Nam"
    else:
        default_prov = "TP. Hồ Chí Minh"
    raw_cands = list(raw_result.get("candidates") or [])
    clean_cands: List[Dict[str, Any]] = [
        sanitize_candidate_public(c, rank_override=i, resolver=resolver, default_province=default_prov)
        for i, c in enumerate(raw_cands[:5], start=1)
    ]

    status_code, status_message = _map_status(raw_result.get("status", ""), bool(clean_cands),
                                              raw_result.get("status_message"))
    radius_text = None if status_code == "NOT_FOUND" else _friendly_radius_text(raw_result)

    out = {
        "request_id": str(raw_result.get("request_id") or uuid.uuid4()),
        "status_code": status_code,
        "status_message": status_message,
        "estimated_radius_text": radius_text,
        "candidates": clean_cands,
    }
    conf = raw_result.get("confidence") if isinstance(raw_result.get("confidence"), dict) else None
    if conf and clean_cands and conf.get("level") in ("HIGH", "MEDIUM", "LOW"):
        out["confidence_level"] = conf["level"]
        out["confidence_label"] = str(conf.get("label") or conf["level"])
    hint = raw_result.get("area_hint")
    if isinstance(hint, dict) and hint.get("label") and clean_cands:
        out[AREA_HINT_PUBLIC_KEY] = str(hint["label"])
    return out


def build_selected_place_payload(
    candidate: Dict[str, Any],
    request_id: Optional[str] = None,
    resolver: Optional[OfflineDistrictResolver] = None,
) -> Dict[str, Any]:
    """
    Build the clean user-confirmed place payload ready for BE/FE travel itinerary
    integration after the user clicks 'Chọn địa điểm này'.
    """
    clean = sanitize_candidate_public(candidate, resolver=resolver)
    payload = {
        "request_id": str(request_id or uuid.uuid4()),
        "selection_source": "user_top5_pick",
        "selected_rank": clean["rank"],
        "poi_id": clean["poi_id"],
        "name": clean["name"],
        "category_label": clean["category_label"],
        "address": clean["address"],
        "district": clean["district"],
        "province": clean["province"],
        "lat": clean["lat"],
        "lon": clean["lon"],
        "map_url": clean["map_url"],
    }
    return payload
