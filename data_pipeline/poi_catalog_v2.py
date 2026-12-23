# ==============================================================================
# MODULE: POI Catalog V2 Builder & Normalizer (P2-V)
# RESPONSIBILITY: Deterministic normalization, ID generation, taxonomy/admin/source audit
# ==============================================================================

import csv
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.gis.distance_metrics import haversine_distance


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = unicodedata.normalize("NFC", str(text)).strip()
    return re.sub(r"\s+", " ", s)


def normalize_match_name(text: Any) -> str:
    s = canonicalize_text(text).replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    ascii_s = "".join(c for c in nfkd if not unicodedata.combining(c))
    ascii_s = re.sub(r"[^a-zA-Z0-9\s]", " ", ascii_s.lower())
    return re.sub(r"\s+", " ", ascii_s).strip()


def make_deterministic_poi_id(
    name_norm: str,
    category_raw: str,
    lat: float,
    lon: float,
) -> str:
    lat_str = f"{lat:.6f}"
    lon_str = f"{lon:.6f}"
    payload = f"vn_poi_v2|{name_norm}|{category_raw}|{lat_str}|{lon_str}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"vnp2_{digest}"


def is_valid_coordinate(lat: Any, lon: Any) -> Tuple[bool, Optional[float], Optional[float]]:
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False, None, None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return False, None, None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return False, None, None
    if lat_f == 0.0 and lon_f == 0.0:
        return False, None, None
    return True, lat_f, lon_f


def classify_description(desc_raw: str, category_raw: str) -> str:
    if not desc_raw:
        return "MISSING"
    if category_raw and desc_raw.startswith(f"{category_raw} tại "):
        return "GENERIC_TEMPLATE"
    return "DESCRIPTIVE"


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_geojson_grid(geojson_path: str, cell_deg: float = 0.001) -> Tuple[Dict[Tuple[int, int], List[Dict[str, Any]]], int]:
    data = load_json(geojson_path)
    features = data.get("features", [])
    grid: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for idx, feat in enumerate(features):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        props = feat.get("properties") or {}
        names = [
            canonicalize_text(props.get("name")),
            canonicalize_text(props.get("name:vi")),
            canonicalize_text(props.get("name:en")),
        ]
        norm_names = {normalize_match_name(n) for n in names if n}
        if not norm_names:
            continue
        addr_full = canonicalize_text(props.get("addr:full"))
        if not addr_full:
            house = canonicalize_text(props.get("addr:housenumber"))
            street = canonicalize_text(props.get("addr:street"))
            city = canonicalize_text(props.get("addr:city"))
            parts = [p for p in [house, street, city] if p]
            addr_full = ", ".join(parts) if parts else ""
        item = {
            "gj_idx": idx,
            "osm_id": props.get("osm_id"),
            "osm_type": props.get("osm_type"),
            "norm_names": norm_names,
            "name": names[0] or names[1] or names[2],
            "lat": lat,
            "lon": lon,
            "address": addr_full or None,
        }
        cell = (int(math.floor(lat / cell_deg)), int(math.floor(lon / cell_deg)))
        grid[cell].append(item)
    return grid, len(features)


def match_poi_to_geojson(
    lat: float,
    lon: float,
    name_norm: str,
    grid: Dict[Tuple[int, int], List[Dict[str, Any]]],
    cell_deg: float = 0.001,
    max_dist_m: float = 50.0,
) -> Tuple[str, List[Dict[str, Any]]]:
    if not name_norm:
        return "UNMATCHED", []
    cx = int(math.floor(lat / cell_deg))
    cy = int(math.floor(lon / cell_deg))
    matches = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for cand in grid.get((cx + dx, cy + dy), ()):
                if name_norm in cand["norm_names"]:
                    dist_m = haversine_distance((lat, lon), (cand["lat"], cand["lon"])) * 1000.0
                    if dist_m <= max_dist_m:
                        matches.append({**cand, "dist_m": round(dist_m, 2)})
    if len(matches) == 1:
        return "UNIQUE_CANDIDATE", matches
    if len(matches) > 1:
        return "AMBIGUOUS_MULTI_GJ", matches
    return "UNMATCHED", []


def build_catalog_v2(
    csv_path: str,
    taxonomy_path: str,
    admin_aliases_path: str,
    geojson_path: Optional[str] = None,
    match_geojson: bool = True,
) -> Dict[str, Any]:
    taxonomy_cfg = load_json(taxonomy_path)
    admin_cfg = load_json(admin_aliases_path)
    cat_mappings = taxonomy_cfg["mappings"]
    unresolved_set = set(admin_cfg.get("unresolved_values", []))
    aliases = {k.lower(): v for k, v in admin_cfg.get("aliases", {}).items()}

    df = pd.read_csv(csv_path, encoding="utf-8")
    input_rows = len(df)
    source_version = sha256_file(csv_path)[:12]

    gj_grid = None
    gj_total = 0
    if match_geojson and geojson_path and os.path.exists(geojson_path):
        gj_grid, gj_total = build_geojson_grid(geojson_path)

    records: List[Dict[str, Any]] = []
    seen_ids: Dict[str, int] = {}
    gj_match_counts: Dict[int, int] = defaultdict(int)
    prelim_matches: Dict[int, Tuple[str, List[Dict[str, Any]]]] = {}

    for row_idx, row in df.iterrows():
        name_raw = canonicalize_text(row.get("NAME"))
        cat_raw = canonicalize_text(row.get("CATEGORY"))
        prov_raw = canonicalize_text(row.get("PROVINCE"))
        desc_raw = canonicalize_text(row.get("DESCRIPTION"))
        valid_coord, lat_f, lon_f = is_valid_coordinate(row.get("LAT"), row.get("LON"))
        name_norm = normalize_match_name(name_raw)

        reason_codes: List[str] = []
        if not valid_coord:
            record_status = "QUARANTINED"
            reason_codes.append("INVALID_COORDINATE")
            poi_id = f"vnp2_invalid_{row_idx}"
        elif not name_raw:
            record_status = "QUARANTINED"
            reason_codes.append("MISSING_NAME")
            poi_id = f"vnp2_noname_{row_idx}"
        else:
            poi_id = make_deterministic_poi_id(name_norm, cat_raw, lat_f, lon_f)
            if poi_id in seen_ids:
                record_status = "EXCLUDED_DUPLICATE"
                reason_codes.append("ID_COLLISION_OR_EXACT_DUP")
                poi_id = f"{poi_id}_dup_{row_idx}"
            else:
                seen_ids[poi_id] = row_idx
                record_status = "ACTIVE"

        cat_info = cat_mappings.get(cat_raw)
        if cat_info:
            category = cat_info["category"]
            category_group = cat_info["category_group"]
            category_label_en = cat_info["category_label_en"]
        else:
            category = "unknown"
            category_group = "other"
            category_label_en = "unknown place"
            reason_codes.append("UNMAPPED_CATEGORY")

        desc_kind = classify_description(desc_raw, cat_raw)

        if prov_raw in unresolved_set:
            province = None
            admin_status = "UNRESOLVED"
        elif prov_raw.lower() in aliases:
            province = aliases[prov_raw.lower()]
            admin_status = "ALIAS_NORMALIZED"
        else:
            province = None
            admin_status = "UNRESOLVED"

        if gj_grid is not None and record_status == "ACTIVE":
            m_status, m_list = match_poi_to_geojson(lat_f, lon_f, name_norm, gj_grid)
            prelim_matches[row_idx] = (m_status, m_list)
            if m_status == "UNIQUE_CANDIDATE":
                gj_match_counts[m_list[0]["gj_idx"]] += 1

        records.append({
            "poi_id": poi_id,
            "source_row_id": int(row_idx),
            "source_dataset": "vietnam_landmarks_csv",
            "source_id": None,
            "source_version": source_version,
            "name": name_raw,
            "name_raw": name_raw,
            "name_norm": name_norm,
            "category": category,
            "category_raw": cat_raw,
            "category_group": category_group,
            "category_label_en": category_label_en,
            "lat": lat_f,
            "lon": lon_f,
            "province": province,
            "province_raw": prov_raw,
            "district": None,
            "ward": None,
            "admin_status": admin_status,
            "admin_version": admin_cfg["admin_version"],
            "description": desc_raw if desc_kind == "DESCRIPTIVE" else None,
            "description_raw": desc_raw,
            "description_kind": desc_kind,
            "address": None,
            "address_source": None,
            "metadata_quality": "DESCRIPTIVE" if desc_kind == "DESCRIPTIVE" else "BASIC_CATALOG",
            "record_status": record_status,
            "reason_codes": reason_codes,
        })

    source_match_rows: List[Dict[str, Any]] = []
    for rec in records:
        r_idx = rec["source_row_id"]
        if r_idx not in prelim_matches:
            continue
        m_status, m_list = prelim_matches[r_idx]
        if m_status == "UNIQUE_CANDIDATE":
            cand = m_list[0]
            if gj_match_counts[cand["gj_idx"]] == 1 and cand.get("osm_id"):
                rec["source_id"] = f"{cand.get('osm_type', 'unknown')}/{cand['osm_id']}"
                rec["source_dataset"] = "vietnam_landmarks_csv+hotosm_verified"
                if cand.get("address"):
                    rec["address"] = cand["address"]
                    rec["address_source"] = "hotosm_geojson_verified"
                final_status = "VERIFIED_UNIQUE_MATCH"
            else:
                final_status = "AMBIGUOUS_MULTI_CSV"
            source_match_rows.append({
                "source_row_id": r_idx,
                "poi_id": rec["poi_id"],
                "name": rec["name"],
                "match_status": final_status,
                "osm_type": cand.get("osm_type"),
                "osm_id": cand.get("osm_id"),
                "dist_m": cand.get("dist_m"),
                "address_attached": rec["address"] or "",
            })
        elif m_status == "AMBIGUOUS_MULTI_GJ":
            source_match_rows.append({
                "source_row_id": r_idx,
                "poi_id": rec["poi_id"],
                "name": rec["name"],
                "match_status": "AMBIGUOUS_MULTI_GJ",
                "osm_type": "",
                "osm_id": "",
                "dist_m": "",
                "address_attached": "",
            })

    # Near-duplicate review (same name_norm within 15m) without collapsing branches
    name_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec["record_status"] == "ACTIVE" and rec["name_norm"]:
            name_groups[rec["name_norm"]].append(rec)

    dedup_review_rows: List[Dict[str, Any]] = []
    for norm_name, grp in name_groups.items():
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                d_m = haversine_distance((grp[i]["lat"], grp[i]["lon"]), (grp[j]["lat"], grp[j]["lon"])) * 1000.0
                if d_m <= 15.0:
                    dedup_review_rows.append({
                        "name_norm": norm_name,
                        "poi_id_a": grp[i]["poi_id"],
                        "poi_id_b": grp[j]["poi_id"],
                        "cat_a": grp[i]["category_raw"],
                        "cat_b": grp[j]["category_raw"],
                        "dist_m": round(d_m, 2),
                        "decision": "KEPT_BOTH_ACTIVE_FOR_REVIEW",
                    })

    active_records = sorted(
        [r for r in records if r["record_status"] == "ACTIVE"],
        key=lambda x: x["poi_id"],
    )

    # Deterministic content hash (exclude source_row_id and timestamp so row-shuffle rebuilds match)
    canonical_bytes = "\n".join(
        json.dumps(
            {k: v for k, v in r.items() if k not in ("source_row_id", "source_version")},
            ensure_ascii=False,
            sort_keys=True,
        )
        for r in active_records
    ).encode("utf-8")
    catalog_hash = hashlib.sha256(canonical_bytes).hexdigest()
    catalog_version = f"v2_{catalog_hash[:12]}"

    return {
        "catalog_version": catalog_version,
        "catalog_content_sha256": catalog_hash,
        "input_rows": input_rows,
        "active_records": active_records,
        "all_records": records,
        "source_match_rows": source_match_rows,
        "dedup_review_rows": dedup_review_rows,
        "geojson_total_features": gj_total,
        "taxonomy_version": taxonomy_cfg["taxonomy_version"],
        "admin_version": admin_cfg["admin_version"],
    }
