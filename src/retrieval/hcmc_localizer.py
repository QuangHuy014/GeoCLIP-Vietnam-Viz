# ==============================================================================
# MODULE: GeoCLIP-HCMC Localizer & POI Snapper (Stage 4 — Test & Evaluation)
# RESPONSIBILITY: Combine OOD Guard 2A -> GeoCLIP-HCMC coordinates + cluster
#                 confidence -> Places365 scene prior + HCMC OSM/Catalog POIs
# ==============================================================================

import csv
import hashlib
import json
import math
import os
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from src.core.hcmc_location_encoder import HCMCGeoLocationEncoder, TrainableImageEncoderMLP
from src.core.image_input import InvalidImageError, decode_image_bytes, preprocess_for_places365, strip_pil_metadata
from src.core.ocr_extractor import SignboardOCRExtractor
from src.gis.distance_metrics import haversine_distance
from src.retrieval.address_formatter import OfflineDistrictResolver, OfflineRegionAdminResolver, format_poi_address_fields
from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
from src.retrieval.poi_text_index import build_poi_prompt, extract_projected_text_features, load_prompt_config
from src.retrieval.region_config import load_region_config, resolve_region_paths


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_name(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return s


_BRIDGE_KEEP_KEYWORDS: Tuple[str, ...] = (
    "cầu",
    "bridge",
    "hầm",
    "cảng",
    "bến",
    "vượt",
    "rạch",
    "đường sắt",
    "viaduct",
    "overpass",
)
_STREET_ALLEY_NOISE_RE = re.compile(
    r"^(?:hẻm\b|đường\s+(?:số|cao tốc|song hành|kp)\b|đường\s+[a-z0-9]{1,3}\b|nhánh\b|dự án\b|quốc lộ\b|tỉnh lộ\b|hương lộ\b)",
    re.IGNORECASE,
)


_GENERIC_SHORT_NOISE_NAMES: Set[str] = {
    "cầu", "chợ", "công viên", "đình", "chùa", "đường", "hẻm",
    "hotel", "restaurant", "cafe", "homestay", "resort", "hostel",
    "khách sạn", "nhà nghỉ", "quán cà phê", "nhà hàng",
    "coffee plantation", "ar ti so", "selfy", "stop 2", "1019",
}

CATEGORY_FILTER_SETS: Dict[str, Set[str]] = {
    "landmark": {
        "landmark", "viewpoint", "park", "religious", "museum",
        "public_space", "attraction", "market", "architecture", "entertainment",
    },
    "cafe": {"cafe"},
    "lodging": {"hotel_or_resort", "hotel", "resort", "homestay", "hostel"},
}


def normalize_category_filter(category_filter: Optional[str]) -> Optional[Set[str]]:
    if not category_filter:
        return None
    cf = str(category_filter).strip().lower()
    if cf in ("all", "tất cả", ""):
        return None
    if cf in ("landmark", "attraction", "tham quan", "dia danh"):
        return CATEGORY_FILTER_SETS["landmark"]
    if cf in ("cafe", "coffee", "cà phê", "quan nuoc"):
        return CATEGORY_FILTER_SETS["cafe"]
    if cf in ("lodging", "hotel", "homestay", "hotel_or_resort", "khách sạn"):
        return CATEGORY_FILTER_SETS["lodging"]
    return {cf}


def is_valid_landmark_poi(rec: Dict[str, Any]) -> bool:
    """
    Filter out plain street/alley road segments and cryptic short OSM/catalog noise
    (e.g. 'fpt', 'Cầu', 'Voi', '157') while keeping genuine landmarks.
    """
    name = str(rec.get("name") or "").strip()
    if not name or name.isdigit():
        return False
    name_l = name.lower()
    if name_l in _GENERIC_SHORT_NOISE_NAMES:
        return False
    cat_raw = str(rec.get("category_raw") or "")
    cat = str(rec.get("category") or "").lower()
    if cat in ("landmark", "attraction") and len(name) <= 3:
        return False
    if cat_raw == "Cầu / Công trình giao thông" or (cat == "landmark" and rec.get("source_dataset") == "osm_overpass_hcmc"):
        if _STREET_ALLEY_NOISE_RE.match(name_l):
            return False
        if cat_raw == "Cầu / Công trình giao thông" and not any(kw in name_l for kw in _BRIDGE_KEEP_KEYWORDS):
            return False
    return True


def estimate_uncertainty_radius_m(
    status: str,
    vpr_top1_sim: Optional[float] = None,
    cluster_radius_m: Optional[int] = None,
    cluster_spread_km: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Return calibrated uncertainty radius (meters) and human-readable accuracy tier."""
    st = str(status or "").upper()
    if st == "UNKNOWN":
        return None
    if st == "CONFIRMED_OCR_MATCH":
        return {"expected_error_meters": 50, "error_tier_label": "Street-Level (Khớp biển hiệu OCR)"}
    if st == "CONFIRMED_VPR_MATCH":
        rad = max(100, min(250, int(cluster_radius_m or 150) + 50))
        return {"expected_error_meters": rad, "error_tier_label": "Street-Level (Hội tụ MegaLoc đa-sequence)"}
    if st == "CONFIRMED_LOCAL_AREA":
        return {"expected_error_meters": 500, "error_tier_label": "Neighborhood-Level (GeoCLIP hội tụ chặt)"}

    if vpr_top1_sim is not None:
        if float(vpr_top1_sim) >= 0.45:
            return {"expected_error_meters": 400, "error_tier_label": "Neighborhood-Level (MegaLoc sim cao)"}
        if float(vpr_top1_sim) >= 0.25:
            return {"expected_error_meters": 1000, "error_tier_label": "Ward/Area-Level (Ước lượng khu vực)"}
        return {"expected_error_meters": 2500, "error_tier_label": "District/Multi-Cluster (Độ bất định rộng)"}

    if cluster_spread_km is not None:
        rad_gc = int(round(max(500.0, min(5000.0, float(cluster_spread_km) * 1000.0))))
        return {"expected_error_meters": rad_gc, "error_tier_label": "Regional GeoCLIP-HCMC"}
    return {"expected_error_meters": 2500, "error_tier_label": "District/Multi-Cluster (Độ bất định rộng)"}


def load_curated_venues_csv(csv_path: Optional[str], default_province: str = "Tỉnh Lâm Đồng") -> List[Dict[str, Any]]:
    """Load curated hospitality & iconic tourism venues CSV into standard POI record dicts."""
    if not csv_path or not os.path.exists(csv_path):
        return []
    cat_label_map = {
        "cafe": ("food_drink", "coffee shop or cafe", "Quán cà phê"),
        "hotel_or_resort": ("lodging", "hotel or resort accommodation", "Khách sạn / Nghỉ dưỡng"),
        "homestay": ("lodging", "homestay or guesthouse", "Homestay"),
        "landmark": ("culture", "famous landmark and scenic spot", "Danh lam thắng cảnh"),
        "viewpoint": ("nature_recreation", "scenic viewpoint", "Điểm ngắm cảnh thiên nhiên"),
        "park": ("nature_recreation", "park or garden attraction", "Công viên / Vườn hoa"),
        "religious": ("culture", "temple, pagoda, or church", "Di tích tôn giáo"),
        "market": ("commerce", "traditional market", "Chợ truyền thống"),
        "museum": ("culture", "cultural museum", "Bảo tàng"),
        "public_space": ("culture", "public square", "Quảng trường / Không gian công cộng"),
    }
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            la_s, lo_s = raw.get("lat"), raw.get("lon")
            if not la_s or not lo_s:
                continue
            cat = str(raw.get("category") or "landmark").strip().lower()
            cat_grp, cat_en, cat_raw = cat_label_map.get(cat, ("culture", "tourist landmark", "Địa điểm du lịch"))
            slug = str(raw.get("venue_slug") or name).strip()
            poi_id = str(raw.get("poi_id") or f"curated_{hashlib.sha256(slug.encode('utf-8')).hexdigest()[:12]}")
            addr = str(raw.get("address") or "").strip() or None
            dist = str(raw.get("district") or "").strip() or None
            prov = str(raw.get("province") or default_province).strip() or default_province
            aliases = [a.strip() for a in str(raw.get("aliases") or "").split("|") if a.strip()]
            rows.append({
                "poi_id": poi_id,
                "name": name,
                "name_norm": _normalize_name(name),
                "name_raw": name,
                "aliases": aliases,
                "category": cat,
                "category_group": cat_grp,
                "category_label_en": cat_en,
                "category_raw": cat_raw,
                "lat": round(float(la_s), 6),
                "lon": round(float(lo_s), 6),
                "province": prov,
                "province_raw": prov,
                "district": dist,
                "ward": None,
                "street": None,
                "street_norm": "",
                "address": addr,
                "address_source": "curated_venues_csv" if addr else None,
                "admin_status": "ALIAS_NORMALIZED",
                "description": f"{cat_raw} tại {prov}",
                "description_kind": "DESCRIPTIVE" if dist else "GENERIC_TEMPLATE",
                "metadata_quality": "CURATED_VERIFIED",
                "source_dataset": "curated_venues_csv",
                "source_id": slug,
                "record_status": "ACTIVE",
            })
    return rows


def load_hcmc_combined_pois(
    osm_pois_jsonl: str,
    catalog_subset_jsonl: Optional[str] = None,
    dedup_radius_m: float = 40.0,
    exclude_street_bridge_noise: bool = False,
    curated_venues_csv: Optional[str] = None,
    default_province: str = "TP. Hồ Chí Minh",
) -> List[Dict[str, Any]]:
    """
    Merge curated tourism/hospitality venues, OSM landmarks, and Catalog V2 subset,
    deduplicating identical normalized names within 40m (prioritizing curated -> OSM -> Catalog).
    """
    records: List[Dict[str, Any]] = []
    seen_ids = set()
    by_name: Dict[str, List[Dict[str, Any]]] = {}

    def _ingest_rec(rec: Dict[str, Any]) -> None:
        if exclude_street_bridge_noise and not is_valid_landmark_poi(rec):
            return
        pid = str(rec["poi_id"])
        if pid in seen_ids:
            return
        n_key = _normalize_name(rec.get("name_norm") or rec.get("name") or "")
        la, lo = float(rec["lat"]), float(rec["lon"])
        existing_list = by_name.get(n_key, [])
        if n_key and any(haversine_distance((la, lo), (float(e["lat"]), float(e["lon"]))) * 1000.0 <= dedup_radius_m for e in existing_list):
            return
        seen_ids.add(pid)
        records.append(rec)
        if n_key:
            by_name.setdefault(n_key, []).append(rec)

    for rec in load_curated_venues_csv(curated_venues_csv, default_province=default_province):
        _ingest_rec(rec)

    for source_path in (osm_pois_jsonl, catalog_subset_jsonl):
        if not source_path or not os.path.exists(source_path):
            continue
        with open(source_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                _ingest_rec(json.loads(s))
    return records


def compute_weighted_centroid_and_spread(
    top_coords: Sequence[Tuple[float, float]],
    top_sims: Sequence[float],
) -> Tuple[float, float, float]:
    """
    Compute softmax-weighted geographic centroid from Top-K gallery grid hits and
    max Haversine spread (km) from Top-1 hit to diagnose spatial convergence.
    """
    if not top_coords:
        raise ValueError("top_coords cannot be empty")
    sims = np.asarray(top_sims, dtype=np.float64)
    # Scale similarity slightly so high-confidence hits dominate centroid cleanly
    weights = np.exp((sims - sims.max()) * 20.0)
    weights = weights / np.sum(weights)
    coords_arr = np.asarray(top_coords, dtype=np.float64)
    lat_c = float(np.sum(weights * coords_arr[:, 0]))
    lon_c = float(np.sum(weights * coords_arr[:, 1]))

    top1 = (float(coords_arr[0, 0]), float(coords_arr[0, 1]))
    spread_km = 0.0
    for c in coords_arr[1:]:
        d = haversine_distance(top1, (float(c[0]), float(c[1])))
        if d > spread_km:
            spread_km = d
    return round(lat_c, 6), round(lon_c, 6), round(float(spread_km), 3)


def snap_pois_around_point(
    pred_lat: float,
    pred_lon: float,
    z_clip: torch.Tensor,
    poi_records: List[Dict[str, Any]],
    poi_coords_rad: np.ndarray,
    clip_model: Optional[Any],
    tokenizer: Optional[Any],
    prompt_cfg: Optional[Dict[str, Any]],
    scene_compat: Optional[Dict[str, Any]] = None,
    radii_km: Sequence[float] = (1.2, 2.5, 5.0),
    top_k: int = 5,
    visual_anchor_scores: Optional[Dict[str, float]] = None,
    ocr_poi_scores: Optional[Dict[str, float]] = None,
    corridor_poi_ids: Optional[Set[str]] = None,
    max_candidates: int = 80,
    text_vec_cache: Optional[Dict[str, torch.Tensor]] = None,
    exclude_poi_ids: Optional[Set[str]] = None,
    exclude_norm_names: Optional[Set[str]] = None,
    dedup_by_name: bool = True,
    district_resolver: Optional[Union[OfflineDistrictResolver, OfflineRegionAdminResolver]] = None,
    default_province: str = "TP. Hồ Chí Minh",
    category_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Filter region POIs within adaptive spatial radius of predicted point,
    applying street-noise filtering, Places365 scene relevance & mismatch penalties,
    optional category filtering (landmark/cafe/lodging), name deduplication,
    plus Visual Anchor / OCR / calibrated CLIP text scoring.
    """
    if not poi_records:
        return []

    ex_set = set(exclude_poi_ids or ())
    ex_names = {_normalize_name(n) for n in (exclude_norm_names or ()) if _normalize_name(n)}
    va_map = visual_anchor_scores or {}
    ocr_map = ocr_poi_scores or {}
    corr_set = set(corridor_poi_ids or ())
    cat_allow_set = normalize_category_filter(category_filter)

    eligible_mask = np.asarray(
        [
            (str(r["poi_id"]) not in ex_set)
            and (_normalize_name(r.get("name_norm") or r.get("name") or "") not in ex_names)
            and (cat_allow_set is None or str(r.get("category") or "").lower() in cat_allow_set)
            and (is_valid_landmark_poi(r) or str(r["poi_id"]) in ocr_map or str(r["poi_id"]) in va_map)
            for r in poi_records
        ],
        dtype=bool,
    )
    if not np.any(eligible_mask) and cat_allow_set is not None:
        # Fallback if a strict category filter had zero matches in the whole region
        eligible_mask = np.asarray(
            [
                (str(r["poi_id"]) not in ex_set)
                and (_normalize_name(r.get("name_norm") or r.get("name") or "") not in ex_names)
                and (is_valid_landmark_poi(r) or str(r["poi_id"]) in ocr_map or str(r["poi_id"]) in va_map)
                for r in poi_records
            ],
            dtype=bool,
        )
    if not np.any(eligible_mask):
        return []

    lat1 = math.radians(pred_lat)
    lon1 = math.radians(pred_lon)
    dlat = poi_coords_rad[:, 0] - lat1
    dlon = poi_coords_rad[:, 1] - lon1
    a = np.sin(dlat * 0.5) ** 2 + math.cos(lat1) * np.cos(poi_coords_rad[:, 0]) * np.sin(dlon * 0.5) ** 2
    dists_km = 6371.0088 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))

    cand_indices: Optional[np.ndarray] = None
    used_radius = radii_km[-1]
    for r_km in radii_km:
        idxs = np.where((dists_km <= r_km) & eligible_mask)[0]
        if len(idxs) >= max(top_k, 8) or r_km == radii_km[-1]:
            cand_indices = idxs
            used_radius = r_km
            break

    if cand_indices is None or len(cand_indices) == 0:
        elig_idx = np.where(eligible_mask)[0]
        cand_indices = elig_idx[np.argsort(dists_km[elig_idx])[:15]]

    scene_scores_map: Dict[str, float] = {}
    scene_informative = False
    max_scene_score = 0.0
    if scene_compat and scene_compat.get("informative"):
        scene_informative = True
        scene_scores_map = {str(k).lower(): float(v) for k, v in (scene_compat.get("scores") or {}).items()}
        max_scene_score = max(scene_scores_map.values(), default=0.0)

    public_cats = {"landmark", "park", "market", "public_space", "religious", "architecture", "museum"}

    if len(cand_indices) > max_candidates:
        # Prioritize Places365 scene-matching POIs and public landmarks over random neighboring venues
        eff_dists = []
        for idx_raw in cand_indices:
            i_int = int(idx_raw)
            rec_cat = str(poi_records[i_int].get("category") or "").lower()
            sc_val = float(scene_scores_map.get(rec_cat, 0.0)) if scene_informative else 0.0
            bonus_km = 0.50 if sc_val >= 0.40 else (0.15 if rec_cat in public_cats else 0.0)
            eff_dists.append(float(dists_km[i_int]) - bonus_km)
        sub_order = np.argsort(np.asarray(eff_dists, dtype=np.float64))[:max_candidates]
        cand_indices = cand_indices[sub_order]

    # Always include top-3 visual anchor POIs + OCR-matched / street-corridor POIs (excluding already selected POIs)
    extra_pids: Set[str] = set()
    if va_map:
        extra_pids.update(pid for pid, _ in sorted(va_map.items(), key=lambda kv: -kv[1])[:3] if pid not in ex_set)
    if ocr_map:
        extra_pids.update(pid for pid, _ in sorted(ocr_map.items(), key=lambda kv: -kv[1])[:5] if pid not in ex_set)
    if corr_set:
        corr_dists = [
            (float(dists_km[i]), r["poi_id"])
            for i, r in enumerate(poi_records)
            if r["poi_id"] in corr_set and eligible_mask[i]
        ]
        corr_dists.sort(key=lambda x: x[0])
        extra_pids.update(pid for _, pid in corr_dists[:10])
    if extra_pids:
        cand_set = set(int(i) for i in cand_indices)
        extra_idxs = [
            i
            for i, r in enumerate(poi_records)
            if eligible_mask[i] and r["poi_id"] in extra_pids and i not in cand_set and str(r["poi_id"]) not in ex_set
        ]
        if extra_idxs:
            cand_indices = np.concatenate([cand_indices, np.asarray(extra_idxs, dtype=cand_indices.dtype)])

    local_recs = [poi_records[int(i)] for i in cand_indices]
    local_dists = dists_km[cand_indices]

    text_sims = np.zeros(len(local_recs), dtype=np.float32)
    if text_vec_cache is not None and local_recs:
        dev = z_clip.device
        missing_idxs: List[int] = []
        vecs_out: List[Optional[torch.Tensor]] = []
        for idx_r, rec in enumerate(local_recs):
            cached = text_vec_cache.get(str(rec["poi_id"]))
            if cached is not None:
                vecs_out.append(cached.to(dev).float())
            else:
                vecs_out.append(None)
                missing_idxs.append(idx_r)
        if missing_idxs and clip_model is not None and tokenizer is not None and prompt_cfg is not None:
            miss_recs = [local_recs[i] for i in missing_idxs]
            prompts = [build_poi_prompt(r, prompt_cfg, template_mode="name_category_trusted_desc") for r in miss_recs]
            with torch.inference_mode():
                tok = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
                m_vecs = extract_projected_text_features(clip_model, tok["input_ids"].to(dev), tok["attention_mask"].to(dev))
            for pos_m, orig_i in enumerate(missing_idxs):
                v = m_vecs[pos_m].detach().cpu()
                text_vec_cache[str(local_recs[orig_i]["poi_id"])] = v
                vecs_out[orig_i] = m_vecs[pos_m].float()
        if all(v is not None for v in vecs_out):
            t_vecs = torch.stack([v for v in vecs_out if v is not None], dim=0)
            with torch.inference_mode():
                zc = F.normalize(z_clip.reshape(1, -1).float(), p=2, dim=-1)
                text_sims = (zc @ t_vecs.T).squeeze(0).detach().cpu().numpy()
    elif clip_model is not None and tokenizer is not None and prompt_cfg is not None:
        prompts = [build_poi_prompt(r, prompt_cfg, template_mode="name_category_trusted_desc") for r in local_recs]
        with torch.inference_mode():
            tok = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
            dev = z_clip.device
            t_vecs = extract_projected_text_features(clip_model, tok["input_ids"].to(dev), tok["attention_mask"].to(dev))
            zc = F.normalize(z_clip.reshape(1, -1).float(), p=2, dim=-1)
            text_sims = (zc @ t_vecs.T).squeeze(0).detach().cpu().numpy()

    scored_rows = []
    strict_scene_gate = bool(scene_informative and max_scene_score >= 0.45)

    hospitality_cats = {"cafe", "hotel_or_resort", "hotel", "resort", "homestay", "hostel", "restaurant"}
    is_hospitality_scene = any(float(scene_scores_map.get(hc, 0.0)) >= 0.40 for hc in hospitality_cats) if scene_informative else False

    for rec, d_km, t_raw in zip(local_recs, local_dists, text_sims):
        cat = str(rec.get("category") or "unknown").lower()
        geo_prox = math.exp(-float(d_km) / 1.0)
        clip_text_cal = min(1.0, max(0.0, (float(t_raw) - 0.16) / 0.14)) if float(t_raw) > 0.0 else 0.0
        scene_bonus = float(scene_scores_map.get(cat, 0.0)) if scene_informative else 0.0
        # Do not let public landmark bonus override a strong cafe/hotel scene match
        public_bonus = 0.14 if (cat in public_cats and not is_hospitality_scene and cat_allow_set is None) else 0.0
        hospitality_bonus = 0.10 if (is_hospitality_scene and cat in hospitality_cats and scene_bonus >= 0.40) else 0.0
        va_sim = float(va_map.get(rec["poi_id"], 0.0))
        va_boost = max(0.0, (va_sim - 0.58) / 0.30) * 0.65 if va_sim > 0.58 else 0.0
        ocr_sc = float(ocr_map.get(rec["poi_id"], 0.0))
        ocr_boost = (1.50 * (ocr_sc / 100.0)) if ocr_sc >= 85.0 else 0.0
        in_corridor = rec["poi_id"] in corr_set
        corr_boost = 0.35 if in_corridor else 0.0

        scene_penalty = 0.0
        scene_match_level = "NEUTRAL"
        if strict_scene_gate:
            if scene_bonus >= 0.40:
                scene_match_level = "MATCH"
            elif scene_bonus < 0.12 and ocr_sc < 85.0 and va_sim < 0.70:
                scene_penalty = 0.24
                scene_match_level = "MISMATCH"

        combined = (
            0.36 * geo_prox
            + 0.22 * clip_text_cal
            + 0.34 * scene_bonus
            + public_bonus
            + hospitality_bonus
            + va_boost
            + ocr_boost
            + corr_boost
            - scene_penalty
        )
        reasons = ["GEOCLIP_HCMC_LOCAL_PROXIMITY"]
        if ocr_sc >= 85.0:
            reasons.append("OCR_POI_MATCH")
        if in_corridor:
            reasons.append("OCR_STREET_CORRIDOR_MATCH")
        if va_sim >= 0.70:
            reasons.append("VISUAL_ANCHOR_MATCH")
        if clip_text_cal >= 0.55:
            reasons.append("SEMANTIC_NAME_MATCH")
        if scene_bonus >= 0.40:
            reasons.append("PLACES365_SCENE_MATCH")
        if scene_penalty > 0.0:
            reasons.append("SCENE_MISMATCH_PENALTY")

        la = float(rec["lat"])
        lo = float(rec["lon"])
        addr_fields = format_poi_address_fields(rec, resolver=district_resolver, default_province=default_province)
        raw_dist_str = str(rec.get("district") or "").strip()
        keep_raw_dist = bool(
            raw_dist_str
            and not raw_dist_str.isdigit()
            and "district" not in raw_dist_str.lower()
            and "," not in raw_dist_str
        )
        scored_rows.append(
            {
                "poi_id": rec["poi_id"],
                "name": rec["name"],
                "category": cat,
                "category_label": rec.get("category_raw") or cat,
                "district": raw_dist_str if keep_raw_dist else (addr_fields["district"] or None),
                "province": addr_fields["province"],
                "address": addr_fields["address"],
                "lat": la,
                "lon": lo,
                "distance_to_pred_m": int(round(float(d_km) * 1000.0)),
                "search_radius_km": float(used_radius),
                "text_sim": round(float(t_raw), 4),
                "visual_anchor_sim": round(va_sim, 4) if va_sim > 0.0 else None,
                "ocr_match_score": round(ocr_sc, 2) if ocr_sc > 0.0 else None,
                "scene_compat": round(scene_bonus, 4),
                "scene_match_level": scene_match_level,
                "combined_score": round(float(combined), 4),
                "source_dataset": rec.get("source_dataset"),
                "map_url": f"https://www.google.com/maps?q={la:.6f},{lo:.6f}",
                "reason_codes": reasons,
            }
        )

    scored_rows.sort(key=lambda x: (-x["combined_score"], x["distance_to_pred_m"], x["poi_id"]))
    limit = max(1, min(int(top_k), 5))
    if dedup_by_name or ex_names:
        seen_names: Set[str] = set(ex_names)
        out: List[Dict[str, Any]] = []
        for item in scored_rows:
            n_key = _normalize_name(item.get("name") or "")
            if n_key and n_key in seen_names:
                continue
            out.append(item)
            if dedup_by_name and n_key:
                seen_names.add(n_key)
            if len(out) >= limit:
                break
    else:
        out = scored_rows[:limit]
    for idx, item in enumerate(out, start=1):
        item["rank"] = idx
    return out


class HCMCLocalizer:
    """
    Regional GeoCLIP Localizer reusing shared CLIP + Places365 + OOD Guard 2A from an active
    VietnamPOIRetrievalService so RAM footprint stays minimal across multiple regions.
    """

    def __init__(
        self,
        shared_service: Any,
        hcmc_weights_dir: Optional[str] = None,
        osm_pois_jsonl: Optional[str] = None,
        catalog_subset_jsonl: Optional[str] = None,
        verify_checksums: bool = True,
        load_base_for_compare: bool = True,
        enable_ocr: bool = False,
        ocr_extractor: Optional[SignboardOCRExtractor] = None,
        ocr_matcher: Optional[OCRPOIMatcher] = None,
        region_config: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        self.service = shared_service
        root = shared_service.root_dir

        # Resolve region config cleanly (defaults to 'hcmc' for backward compatibility)
        self.region_cfg: Optional[Dict[str, Any]] = None
        self.region_paths: Dict[str, Any] = {}
        if region_config is not None:
            self.region_cfg = load_region_config(region_config, root_dir=root)
        else:
            default_hcmc_cfg = os.path.join(root, "configs", "regions", "hcmc.json")
            if os.path.exists(default_hcmc_cfg):
                self.region_cfg = load_region_config(default_hcmc_cfg, root_dir=root)

        if self.region_cfg is not None:
            self.region_paths = resolve_region_paths(root, self.region_cfg)
            self.region_id = str(self.region_cfg.get("region_id") or "hcmc").lower()
            self.province_name = str(self.region_cfg.get("province_name") or "TP. Hồ Chí Minh")
        else:
            self.region_id = "hcmc"
            self.province_name = "TP. Hồ Chí Minh"

        self.scope_geoclip = "geoclip_hcmc_v1" if self.region_id == "hcmc" else f"geoclip_{self.region_id}_v1"
        self.scope_v3 = "hcmc_v3" if self.region_id == "hcmc" else f"{self.region_id}_v3"

        af = self.region_paths.get("artifacts_filenames") or {}
        self.hcmc_dir = hcmc_weights_dir or self.region_paths.get("geoclip_weights_dir") or os.path.join(root, "weights", "geoclip_hcmc")
        manifest_name = af.get("geoclip_manifest", "model_manifest.json")
        manifest_path = os.path.join(self.hcmc_dir, manifest_name)
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Missing GeoCLIP region manifest at {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        mlp_name = af.get("geoclip_mlp", f"image_encoder_mlp_{self.region_id}.pth")
        loc_name = af.get("geoclip_loc", f"location_encoder_{self.region_id}.pth")
        coords_name = af.get("geoclip_coords", f"{self.region_id}_gps_coords.npy")
        emb_name = af.get("geoclip_emb", f"{self.region_id}_geo_embeddings.npy")

        mlp_path = os.path.join(self.hcmc_dir, mlp_name)
        loc_path = os.path.join(self.hcmc_dir, loc_name)
        coords_path = os.path.join(self.hcmc_dir, coords_name)
        emb_path = os.path.join(self.hcmc_dir, emb_name)

        for p in (mlp_path, loc_path, coords_path, emb_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing GeoCLIP-{self.region_id} artifact: {p}")

        if verify_checksums:
            exp = self.manifest.get("artifacts", {})
            for fname, fpath in (
                (mlp_name, mlp_path),
                (coords_name, coords_path),
                (emb_name, emb_path),
            ):
                if exp.get(fname) and exp[fname].lower() != _sha256_file(fpath).lower():
                    raise RuntimeError(f"Checksum mismatch for GeoCLIP-{self.region_id} artifact: {fname}")

        self.device = shared_service.device
        self.hcmc_img_mlp = TrainableImageEncoderMLP(base_mlp_weights_path=mlp_path, dropout_p=0.0).to(self.device)
        self.hcmc_img_mlp.eval()

        self.gps_coords = np.load(coords_path, allow_pickle=False).astype(np.float32)
        gal_arr = np.load(emb_path, allow_pickle=False).astype(np.float32)
        self.gal_emb = torch.from_numpy(gal_arr).to(self.device)

        osm_path = osm_pois_jsonl or self.region_paths.get("osm_pois_jsonl") or os.path.join(root, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        sub_path = catalog_subset_jsonl or self.region_paths.get("catalog_subset_jsonl") or os.path.join(root, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
        curated_path = self.region_paths.get("curated_venues_csv")
        self.poi_records = load_hcmc_combined_pois(
            osm_path,
            sub_path,
            curated_venues_csv=curated_path,
            default_province=self.province_name,
        )
        if self.region_cfg is not None:
            self.district_resolver = OfflineRegionAdminResolver(self.region_cfg, self.poi_records)
        else:
            self.district_resolver = OfflineDistrictResolver(self.poi_records)
        if self.poi_records:
            coords_deg = np.asarray([[float(r["lat"]), float(r["lon"])] for r in self.poi_records], dtype=np.float64)
            self.poi_coords_rad = np.radians(coords_deg)
        else:
            self.poi_coords_rad = np.zeros((0, 2), dtype=np.float64)

        self.prompt_cfg = load_prompt_config(os.path.join(root, "configs", "places365", "text_prompts.json"))
        clip_name = self.manifest.get("clip_model_name", "openai/clip-vit-large-patch14")
        self.tokenizer = AutoProcessor.from_pretrained(clip_name, local_files_only=shared_service.offline).tokenizer

        self.base_loc_gal_emb: Optional[torch.Tensor] = None
        if load_base_for_compare:
            base_loc_path = os.path.join(root, "weights", "location_encoder_weights.pth")
            if os.path.exists(base_loc_path):
                base_loc = HCMCGeoLocationEncoder(
                    sigmas=(1.0, 16.0, 256.0),
                    base_weights_path=base_loc_path,
                    device=self.device,
                )
                base_loc.eval()
                parts = []
                coords_t = torch.from_numpy(self.gps_coords).float()
                with torch.inference_mode():
                    for start in range(0, len(coords_t), 4096):
                        b = coords_t[start : start + 4096].to(self.device)
                        parts.append(F.normalize(base_loc(b).float(), p=2, dim=-1))
                self.base_loc_gal_emb = torch.cat(parts, dim=0)

        # Optional lightweight Visual Centroid Anchors (~0.5-4 MB, 0 .jpg files; optional Dual CLIP+DINOv2)
        self.visual_anchor_vecs: Optional[torch.Tensor] = None
        self.visual_anchor_vpr_vecs: Optional[np.ndarray] = None
        self.visual_anchor_rows: List[Dict[str, Any]] = []
        va_npy_name = af.get("visual_anchors_npy", f"{self.region_id}_visual_anchors.npy")
        va_vpr_name = af.get("visual_anchors_vpr_npy", f"{self.region_id}_visual_anchors_vpr.npy")
        va_meta_name = af.get("visual_anchors_meta", f"{self.region_id}_visual_anchors_meta.json")
        va_npy = os.path.join(self.hcmc_dir, va_npy_name)
        va_vpr = os.path.join(self.hcmc_dir, va_vpr_name)
        va_meta = os.path.join(self.hcmc_dir, va_meta_name)
        if os.path.exists(va_npy) and os.path.exists(va_meta):
            with open(va_meta, "r", encoding="utf-8") as f:
                vm = json.load(f)
            if verify_checksums:
                exp_sha = (vm.get("artifacts") or {}).get(va_npy_name)
                if exp_sha and exp_sha.lower() != _sha256_file(va_npy).lower():
                    raise RuntimeError(f"Checksum mismatch for {va_npy_name}")
            va_arr = np.load(va_npy, allow_pickle=False).astype(np.float32)
            if va_arr.ndim == 2 and va_arr.shape[0] > 0:
                self.visual_anchor_vecs = torch.from_numpy(va_arr).to(self.device)
                self.visual_anchor_rows = list(vm.get("anchors") or [])
            if os.path.exists(va_vpr):
                if verify_checksums:
                    exp_vpr_sha = (vm.get("artifacts") or {}).get(va_vpr_name)
                    if exp_vpr_sha and exp_vpr_sha.lower() != _sha256_file(va_vpr).lower():
                        raise RuntimeError(f"Checksum mismatch for {va_vpr_name}")
                vpr_arr = np.load(va_vpr, allow_pickle=False).astype(np.float32)
                if vpr_arr.ndim == 2 and vpr_arr.shape[0] == va_arr.shape[0]:
                    self.visual_anchor_vpr_vecs = vpr_arr

        self.ocr_extractor: Optional[SignboardOCRExtractor] = ocr_extractor
        self.ocr_matcher: Optional[OCRPOIMatcher] = ocr_matcher
        if enable_ocr:
            if self.ocr_extractor is None:
                self.ocr_extractor = SignboardOCRExtractor(lazy_init=True)
            if self.ocr_matcher is None:
                self.ocr_matcher = OCRPOIMatcher(self.poi_records)

    def _score_visual_anchors(
        self,
        z_clip: torch.Tensor,
        z_clip_crop: Optional[torch.Tensor] = None,
        q_vpr_pca: Optional[np.ndarray] = None,
        z_clip_extra_crops: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[Dict[str, float], List[Tuple[float, Dict[str, Any]]]]:
        if self.visual_anchor_vecs is None or not self.visual_anchor_rows:
            return {}, []
        with torch.inference_mode():
            zc = F.normalize(z_clip.reshape(1, -1).float(), p=2, dim=-1)
            sims = (zc @ self.visual_anchor_vecs.T).squeeze(0).detach().cpu().numpy()
            if z_clip_crop is not None:
                zc_c = F.normalize(z_clip_crop.reshape(1, -1).float(), p=2, dim=-1)
                sims_c = (zc_c @ self.visual_anchor_vecs.T).squeeze(0).detach().cpu().numpy()
                sims = np.maximum(sims, 0.97 * sims_c)
            # V4-4 Multi-Crop Background Extraction: occlusion-resistant views for
            # check-in portraits (center-masked / upper band / architectural strips).
            # Slightly stronger discount than the legacy top crop so a lone strip can
            # never dominate a clean full-scene match.
            for z_extra in (z_clip_extra_crops or []):
                if z_extra is None:
                    continue
                ze = F.normalize(z_extra.reshape(1, -1).float(), p=2, dim=-1)
                sims_e = (ze @ self.visual_anchor_vecs.T).squeeze(0).detach().cpu().numpy()
                sims = np.maximum(sims, 0.955 * sims_e)

        vpr_sims: Optional[np.ndarray] = None
        if (
            self.visual_anchor_vpr_vecs is not None
            and q_vpr_pca is not None
            and len(self.visual_anchor_vpr_vecs) == len(sims)
        ):
            qv = np.asarray(q_vpr_pca, dtype=np.float32).reshape(-1)
            if qv.shape[0] == self.visual_anchor_vpr_vecs.shape[1]:
                q_norm = float(np.linalg.norm(qv))
                if q_norm > 1e-8:
                    vpr_sims = self.visual_anchor_vpr_vecs @ (qv / q_norm)

        score_by_poi: Dict[str, float] = {}
        ranked: List[Tuple[float, Dict[str, Any]]] = []
        for row in self.visual_anchor_rows:
            s_idx = int(row["vec_start"])
            e_idx = int(row["vec_end"])
            if e_idx <= s_idx:
                continue
            sub = np.sort(sims[s_idx:e_idx])[::-1]
            # Multi-view consensus: 60% best matching angle + 40% second best (or same if 1 view)
            top1_v = float(sub[0])
            top2_v = float(sub[1]) if len(sub) >= 2 else top1_v
            clip_agg = 0.60 * top1_v + 0.40 * top2_v
            agg = clip_agg
            if vpr_sims is not None:
                vsub = np.sort(vpr_sims[s_idx:e_idx])[::-1]
                v_top1 = float(vsub[0])
                v_top2 = float(vsub[1]) if len(vsub) >= 2 else v_top1
                vpr_agg = 0.65 * v_top1 + 0.35 * v_top2
                # Dual-Embedding Fusion: strong architectural/decor DINOv2 similarity boosts true view matches
                agg = clip_agg + 0.35 * max(0.0, vpr_agg - 0.16)
            score_by_poi[str(row["poi_id"])] = agg
            ranked.append((agg, row))
        ranked.sort(key=lambda x: -x[0])
        return score_by_poi, ranked

    def predict_pil(
        self,
        clean_rgb_image: Image.Image,
        top_k: int = 5,
        skip_ood_guard: bool = False,
        use_ocr: Optional[bool] = None,
        ocr_max_side: int = 1024,
    ) -> Dict[str, Any]:
        img = strip_pil_metadata(clean_rgb_image)
        pixel_values = self.service.image_encoder.preprocess_image(img)

        run_ocr = (
            (self.ocr_extractor is not None and self.ocr_matcher is not None)
            if use_ocr is None
            else (bool(use_ocr) and self.ocr_extractor is not None and self.ocr_matcher is not None)
        )
        ocr_lines: List[Dict[str, Any]] = []
        if run_ocr:
            ocr_lines = self.ocr_extractor.extract_lines_detailed(img, max_side=ocr_max_side, min_conf=0.45)

        with torch.inference_mode():
            clip_proj = self.service.image_encoder._extract_clip_projected(pixel_values)
            z_clip = F.normalize(clip_proj.float(), p=2, dim=-1)
            z_geo_base_raw = self.service.image_encoder.mlp(clip_proj)
            z_geo_base = F.normalize(z_geo_base_raw.float(), p=2, dim=-1)
            z_geo_hcmc = F.normalize(self.hcmc_img_mlp(clip_proj).float(), p=2, dim=-1)

            # Check OOD Guard 2A against catalog max signals cleanly when enabled
            ood_result = None
            if not skip_ood_guard and self.service.ood_guard is not None:
                from src.retrieval.image_to_poi import compute_full_catalog_scores
                text_t, geo_t = compute_full_catalog_scores(
                    z_clip=z_clip,
                    z_geo=z_geo_base,
                    text_matrix=self.service.index.text_matrix,
                    geo_matrix=self.service.index.geo_matrix,
                    chunk_size=self.service.chunk_size,
                )
                cat_text_max = float(text_t.max().item()) if len(text_t) else 0.0
                cat_geo_max = float(geo_t.max().item()) if len(geo_t) else 0.0
            else:
                cat_text_max, cat_geo_max = 0.5, 0.5

        scene_tensor = preprocess_for_places365(img)
        scene_result = self.service.scene_classifier.predict_tensor(
            scene_tensor,
            top_k=3,
            mapped_indices=self.service.mapped_scene_indices,
        )
        scene_compat = None
        if scene_result["status"] == "AVAILABLE":
            scene_compat = self.service.scene_mapper.compute_compatibility(
                scene_result["probs"], self.service.scene_classifier.labels
            )

        va_scores_by_poi, va_ranked = self._score_visual_anchors(z_clip)
        va_top1_sim = va_ranked[0][0] if va_ranked else 0.0
        va_top2_sim = va_ranked[1][0] if len(va_ranked) >= 2 else 0.0
        va_margin = va_top1_sim - va_top2_sim
        # Require clear margin (>=0.04) so visually generic parks/buildings cannot false-confirm
        va_strong_global = (va_top1_sim >= 0.78 and va_margin >= 0.04) or (va_top1_sim >= 0.86 and va_margin >= 0.025)

        ocr_pre_match: Optional[Dict[str, Any]] = None
        if run_ocr:
            ocr_pre_match = self.ocr_matcher.match_detailed(ocr_lines, ref_coords=None)

        ood_override_note = None
        if not skip_ood_guard and self.service.ood_guard is not None:
            ood_result = self.service.ood_guard.evaluate(
                z_clip=z_clip,
                z_geo=z_geo_base,
                cat_text_max=cat_text_max,
                cat_geo_max=cat_geo_max,
                scene_result=scene_result,
            )
            if ood_result.get("is_ood"):
                reasons_set = set(ood_result.get("reasons", []))
                ocr_unique_poi = (ocr_pre_match or {}).get("confirmed_poi") if (ocr_pre_match or {}).get("unique_location") else None
                ocr_strong_local = bool(ocr_unique_poi and float(ocr_unique_poi["ocr_score"]) >= 92.0)
                # Override ONLY foreign-geo false positives on verified Saigon landmarks / clear HCMC OCR POI
                if reasons_set == {"OOD_OUTSIDE_VIETNAM_GEO"} and (va_strong_global or ocr_strong_local):
                    ood_override_note = "HCMC_OCR_CONFIRMED" if ocr_strong_local else "HCMC_VISUAL_ANCHOR_CONFIRMED"
                else:
                    out_unk = {
                        "request_id": str(uuid.uuid4()),
                        "status": "UNKNOWN",
                        "scope": self.scope_geoclip,
                        "region_id": self.region_id,
                        "province": self.province_name,
                        "scene_categories": scene_result.get("top_scenes", []),
                        "warnings": sorted(reasons_set),
                        "ood_signals": ood_result.get("signals"),
                        "hcmc_prediction": None,
                        "base_prediction": None,
                        "candidates": [],
                    }
                    if run_ocr:
                        out_unk["ocr_evidence"] = {
                            "raw_lines": ocr_lines,
                            "clean_text": " ".join(x["text"] for x in ocr_lines),
                            "matched_poi": None,
                            "street_matches": [],
                        }
                    return out_unk

        with torch.inference_mode():
            sims_hcmc = (z_geo_hcmc @ self.gal_emb.T).squeeze(0)
            top10 = torch.topk(sims_hcmc, k=min(10, len(sims_hcmc)))
            t10_coords = [(float(self.gps_coords[i, 0]), float(self.gps_coords[i, 1])) for i in top10.indices.tolist()]
            t10_sims = [float(v) for v in top10.values.tolist()]

            base_pred = None
            if self.base_loc_gal_emb is not None:
                sims_base = (z_geo_base @ self.base_loc_gal_emb.T).squeeze(0)
                b_idx = int(sims_base.argmax().item())
                base_pred = {
                    "lat": round(float(self.gps_coords[b_idx, 0]), 6),
                    "lon": round(float(self.gps_coords[b_idx, 1]), 6),
                    "sim": round(float(sims_base[b_idx].item()), 4),
                    "map_url": f"https://www.google.com/maps?q={float(self.gps_coords[b_idx, 0]):.6f},{float(self.gps_coords[b_idx, 1]):.6f}",
                }

        c_lat, c_lon, spread_km = compute_weighted_centroid_and_spread(t10_coords[:5], t10_sims[:5])
        top1_lat, top1_lon = t10_coords[0]
        top1_sim = t10_sims[0]

        warnings: List[str] = []
        if ood_override_note:
            warnings.append(ood_override_note)

        # Re-run OCR spatial arbitration with GeoCLIP-HCMC coordinates when available
        ocr_match = (
            self.ocr_matcher.match_detailed(ocr_lines, ref_coords=(top1_lat, top1_lon))
            if run_ocr
            else None
        )
        ocr_confirmed_poi = (ocr_match or {}).get("confirmed_poi")
        ocr_poi_scores: Dict[str, float] = {}
        corridor_poi_ids: Set[str] = set()
        if ocr_match:
            for pm in ocr_match.get("poi_matches") or []:
                ocr_poi_scores[str(pm["poi_id"])] = float(pm["ocr_score"])
            corridor_poi_ids = set(ocr_match.get("corridor_poi_ids") or [])

        # Fuse OCR + Visual Anchor consensus with GeoCLIP-HCMC predicted center
        snap_lat, snap_lon = top1_lat, top1_lon
        anchor_confirmed = False
        ocr_confirmed = False
        if ocr_confirmed_poi is not None:
            snap_lat = float(ocr_confirmed_poi["lat"])
            snap_lon = float(ocr_confirmed_poi["lon"])
            ocr_confirmed = True
            warnings.append("OCR_POI_MATCH")
        elif ocr_match and ocr_match.get("street_matches"):
            warnings.append("OCR_STREET_CORRIDOR")

        if not ocr_confirmed and va_ranked:
            top_va_row = va_ranked[0][1]
            va_lat, va_lon = float(top_va_row["lat"]), float(top_va_row["lon"])
            dist_va_to_geo = haversine_distance((va_lat, va_lon), (top1_lat, top1_lon))
            if va_strong_global or (va_top1_sim >= 0.70 and va_margin >= 0.02 and dist_va_to_geo <= 4.0):
                snap_lat, snap_lon = va_lat, va_lon
                anchor_confirmed = True
                warnings.append("VISUAL_ANCHOR_MATCH")

        if ocr_confirmed:
            status = "CONFIRMED_OCR_MATCH"
        elif anchor_confirmed or (spread_km <= 1.25 and top1_sim >= 0.45):
            status = "CONFIRMED_LOCAL_AREA"
            if not anchor_confirmed:
                warnings.append("HCMC_AREA_TIGHT_CONVERGENCE")
        else:
            status = "SUGGESTIONS_ONLY"
            warnings.append("HCMC_AREA_UNCERTAIN_SPREAD")

        candidates = snap_pois_around_point(
            pred_lat=snap_lat,
            pred_lon=snap_lon,
            z_clip=z_clip,
            poi_records=self.poi_records,
            poi_coords_rad=self.poi_coords_rad,
            clip_model=self.service.image_encoder.CLIP,
            tokenizer=self.tokenizer,
            prompt_cfg=self.prompt_cfg,
            scene_compat=scene_compat,
            top_k=top_k,
            visual_anchor_scores=va_scores_by_poi,
            ocr_poi_scores=ocr_poi_scores,
            corridor_poi_ids=corridor_poi_ids,
            district_resolver=self.district_resolver,
            default_province=self.province_name,
        )

        out: Dict[str, Any] = {
            "request_id": str(uuid.uuid4()),
            "status": status,
            "scope": self.scope_geoclip,
            "region_id": self.region_id,
            "province": self.province_name,
            "uncertainty": estimate_uncertainty_radius_m(status, cluster_spread_km=spread_km),
            "scene_categories": scene_result.get("top_scenes", []),
            "warnings": sorted(set(warnings)),
            "hcmc_prediction": {
                "top1_lat": round(snap_lat, 6),
                "top1_lon": round(snap_lon, 6),
                "raw_geoclip_lat": round(top1_lat, 6),
                "raw_geoclip_lon": round(top1_lon, 6),
                "centroid_lat": c_lat,
                "centroid_lon": c_lon,
                "top1_sim": round(top1_sim, 4),
                "visual_anchor_top1_sim": round(va_top1_sim, 4) if va_ranked else None,
                "cluster_spread_km": spread_km,
                "map_url": f"https://www.google.com/maps?q={snap_lat:.6f},{snap_lon:.6f}",
            },
            "base_prediction": base_pred,
            "candidates": candidates,
        }
        if run_ocr and ocr_match is not None:
            out["ocr_evidence"] = {
                "raw_lines": ocr_lines,
                "clean_text": " ".join(x["text"] for x in ocr_lines),
                "matched_poi": ocr_confirmed_poi,
                "ambiguous_multi_branch": bool(ocr_match.get("ambiguous_multi_branch")),
                "arbitrated_by_coords": bool(ocr_match.get("arbitrated_by_coords")),
                "street_matches": [
                    {
                        "street_display": s["street_display"],
                        "street_norm": s["street_norm"],
                        "poi_count": s["poi_count"],
                        "corridor_bbox": s["corridor_bbox"],
                    }
                    for s in (ocr_match.get("street_matches") or [])
                ],
            }
        return out

    def predict_bytes(
        self,
        raw_bytes: bytes,
        top_k: int = 5,
        skip_ood_guard: bool = False,
        use_ocr: Optional[bool] = None,
    ) -> Dict[str, Any]:
        clean_img = decode_image_bytes(raw_bytes)
        return self.predict_pil(clean_img, top_k=top_k, skip_ood_guard=skip_ood_guard, use_ocr=use_ocr)


RegionalLocalizer = HCMCLocalizer
