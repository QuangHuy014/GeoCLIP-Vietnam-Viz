# ==============================================================================
# TOOL: Multi-Region OpenStreetMap & Catalog Subset Builder (LD-1)
# RESPONSIBILITY: Fetch named public landmarks & highland natural POIs
#                 (waterfalls, lakes, hills, passes, tea hills, stations, temples,
#                 markets, parks) for any Region Pack (e.g. `lamdong`) and export
#                 matching Catalog V2 subset without modifying vietnam_landmarks.csv.
# ==============================================================================

import argparse
from collections import Counter
import hashlib
import json
import os
import re
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.address_formatter import OfflineRegionAdminResolver, format_poi_address_fields
from src.retrieval.hcmc_localizer import is_valid_landmark_poi, load_hcmc_combined_pois
from src.retrieval.region_config import load_region_config, resolve_region_paths
from tools.build_hcmc_osm_pois import (
    classify_osm_tags,
    fetch_overpass_json,
    haversine_meters,
    normalize_vn_text,
)


def classify_region_osm_tags(tags: Dict[str, Any], region_id: str = "lamdong") -> Optional[Tuple[str, str, str, str]]:
    """
    Extend base OSM tag classifier with highland & scenic province categories
    (waterfalls, lakes, peaks, mountain passes, flower gardens, palaces, railway stations, tea hills).
    """
    base = classify_osm_tags(tags)
    if base is not None:
        return base

    name = str(tags.get("name") or "").strip()
    if not name:
        return None
    name_l = name.lower()

    waterway = str(tags.get("waterway") or "").lower()
    natural = str(tags.get("natural") or "").lower()
    water = str(tags.get("water") or "").lower()
    mountain_pass = str(tags.get("mountain_pass") or "").lower()
    railway = str(tags.get("railway") or "").lower()
    leisure = str(tags.get("leisure") or "").lower()
    tourism = str(tags.get("tourism") or "").lower()
    landuse = str(tags.get("landuse") or "").lower()
    crop = str(tags.get("crop") or "").lower()
    historic = str(tags.get("historic") or "").lower()
    amenity = str(tags.get("amenity") or "").lower()

    if waterway == "waterfall":
        return ("viewpoint", "nature_recreation", "waterfall and natural scenery", "Thác nước")
    if natural == "water" and (water in ("lake", "reservoir", "pond", "basin", "") and any(k in name_l for k in ("hồ", "lake", "đập", "suối", "tuyền lâm", "than thở", "xuân hương", "đan kia"))):
        return ("viewpoint", "nature_recreation", "lake or reservoir scenery", "Hồ / Đập nước")
    if natural in ("peak", "hill", "ridge", "cliff", "saddle") or mountain_pass == "yes" or "đèo " in name_l:
        if any(k in name_l for k in ("đèo", "pass")):
            return ("viewpoint", "nature_recreation", "scenic mountain pass", "Đèo / Cung đường cảnh quan")
        return ("viewpoint", "nature_recreation", "mountain peak or hill viewpoint", "Đồi / Đỉnh núi")
    if railway == "station":
        return ("landmark", "culture", "historic railway station", "Nhà ga lịch sử")
    if leisure in ("garden", "nature_reserve") or tourism == "theme_park":
        return ("park", "nature_recreation", "flower garden or eco park", "Công viên / Vườn hoa")
    if tourism == "zoo":
        return ("park", "nature_recreation", "zoo or ecological farm", "Vườn thú / Nông trại du lịch")
    if crop == "tea" or (landuse in ("farmland", "orchard", "meadow", "forest") and any(k in name_l for k in ("đồi chè", "vườn hoa", "làng hoa", "nông trại", "farm", "cù lần", "ma rừng", "thung lũng"))):
        return ("viewpoint", "nature_recreation", "tea hill or scenic farm", "Đồi chè / Nông trại du lịch")
    if historic or (tourism in ("museum", "gallery", "artwork") or (amenity in ("townhall", "university", "college") and any(k in name_l for k in ("dinh ", "bảo đại", "sư phạm", "lâm viên", "crazy house", "hằng nga")))):
        return ("landmark", "culture", "historic building or cultural landmark", "Dinh thự / Công trình kiến trúc")
    if amenity == "cafe" or (bool(tags.get("cuisine")) and "coffee" in str(tags.get("cuisine") or "").lower()):
        return ("cafe", "food_drink", "coffee shop or cafe", "Quán cà phê")
    if tourism in ("hotel", "resort"):
        return ("hotel_or_resort", "lodging", "hotel or resort accommodation", "Khách sạn / Nghỉ dưỡng")
    if tourism in ("guest_house", "hostel", "motel", "chalet"):
        return ("homestay", "lodging", "homestay or guesthouse", "Homestay / Nhà nghỉ")
    return None


def build_region_overpass_queries(region_cfg: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    Build zone-adapted Overpass QL queries covering dense urban cores and sparse
    highland scenic attractions cleanly without timing out on wilderness.
    """
    queries: List[Tuple[str, str]] = []
    bounds = region_cfg["bounds"]
    prov_bb = f"{float(bounds['lat_min'])},{float(bounds['lon_min'])},{float(bounds['lat_max'])},{float(bounds['lon_max'])}"

    # 1) Dense urban / resort zones (all cultural, commercial, park, monument, worship, bridge tags)
    for z in region_cfg.get("zones") or ():
        if z.get("mode") == "poi_centric_corridor":
            continue
        bb = f"{float(z['lat_min'])},{float(z['lon_min'])},{float(z['lat_max'])},{float(z['lon_max'])}"
        q_urban = f"""[out:json][timeout:95];
(
  nwr["leisure"~"^(park|garden|nature_reserve)$"]["name"]({bb});
  nwr["tourism"~"^(attraction|viewpoint|museum|theme_park|zoo|hotel|resort|guest_house|hostel|motel|chalet)$"]["name"]({bb});
  nwr["historic"]["name"]({bb});
  nwr["amenity"~"^(place_of_worship|marketplace|cafe)$"]["name"]({bb});
  nwr["place"="square"]["name"]({bb});
  nwr["railway"="station"]["name"]({bb});
  nwr["man_made"="bridge"]["name"]({bb});
  way["bridge"]["highway"]["name"]({bb});
  nwr["natural"~"^(water|peak|hill)$"]["name"]({bb});
  nwr["waterway"="waterfall"]["name"]({bb});
  nwr["crop"="tea"]["name"]({bb});
  nwr["mountain_pass"="yes"]["name"]({bb});
  nwr["name"~"^(Dinh |Thác |Hồ |Đồi |Đèo |Làng |Thung lũng |Vườn |Chợ |Chùa |Nhà thờ |Thiền viện )",i]({bb});
);
out center tags;
"""
        queries.append((str(z.get("zone_id") or "zone"), q_urban))

    # 2) Zone C corridor dense query (Duc Trong, Don Duong, Di Linh, Lam Ha, QL20)
    for z in region_cfg.get("zones") or ():
        if z.get("mode") != "poi_centric_corridor":
            continue
        bb_c = f"{float(z['lat_min'])},{float(z['lon_min'])},{float(z['lat_max'])},{float(z['lon_max'])}"
        q_corr = f"""[out:json][timeout:60];
(
  nwr["waterway"="waterfall"]["name"]({bb_c});
  nwr["mountain_pass"="yes"]["name"]({bb_c});
  nwr["tourism"~"^(attraction|viewpoint|museum|theme_park|zoo|hotel|resort|guest_house|chalet)$"]["name"]({bb_c});
  nwr["historic"]["name"]({bb_c});
  nwr["amenity"~"^(marketplace|place_of_worship|cafe)$"]["name"]({bb_c});
  nwr["leisure"~"^(park|garden)$"]["name"]({bb_c});
  nwr["natural"~"^(peak|water)$"]["name"]({bb_c});
  nwr["crop"="tea"]["name"]({bb_c});
);
out center tags;
"""
        queries.append((str(z.get("zone_id") or "corridor"), q_corr))

    # 3) Ultra-fast province-wide outer gems ONLY (waterfalls, mountain passes, stations, tea hills)
    q_prov_scenic = f"""[out:json][timeout:45];
(
  node["waterway"="waterfall"]["name"]({prov_bb});
  way["waterway"="waterfall"]["name"]({prov_bb});
  node["mountain_pass"="yes"]["name"]({prov_bb});
  node["railway"="station"]["name"]({prov_bb});
  nwr["crop"="tea"]["name"]({prov_bb});
  node["tourism"="theme_park"]["name"]({prov_bb});
);
out center tags;
"""
    queries.append(("province_scenic_indexed", q_prov_scenic))
    return queries


def parse_region_overpass_elements(
    elements: List[Dict[str, Any]],
    region_cfg: Dict[str, Any],
    dedup_radius_m: float = 80.0,
) -> List[Dict[str, Any]]:
    region_id = str(region_cfg["region_id"]).lower()
    prov_name = str(region_cfg["province_name"])
    bounds = region_cfg["bounds"]
    src_tag = f"osm_overpass_{region_id}"

    raw_records: List[Dict[str, Any]] = []
    seen_osm_ids = set()

    for el in elements:
        osm_type = str(el.get("type") or "")
        osm_id = el.get("id")
        if not osm_type or osm_id is None:
            continue
        source_id = f"{osm_type}/{osm_id}"
        if source_id in seen_osm_ids:
            continue
        seen_osm_ids.add(source_id)

        tags = el.get("tags") or {}
        mapped = classify_region_osm_tags(tags, region_id=region_id)
        if mapped is None:
            continue

        lat = el.get("lat")
        lon = el.get("lon")
        if lat is None or lon is None:
            center = el.get("center") or {}
            lat = center.get("lat")
            lon = center.get("lon")
        if lat is None or lon is None:
            continue
        lat_f, lon_f = float(lat), float(lon)
        if not (
            float(bounds["lat_min"]) <= lat_f <= float(bounds["lat_max"])
            and float(bounds["lon_min"]) <= lon_f <= float(bounds["lon_max"])
        ):
            continue

        name = unicodedata.normalize("NFC", str(tags.get("name") or "").strip())
        if len(name) < 2:
            continue
        name_norm = normalize_vn_text(name)
        if not name_norm:
            continue

        cat, cat_grp, cat_en, cat_raw = mapped
        district = tags.get("addr:district") or tags.get("addr:city") or tags.get("addr:county")
        ward = tags.get("addr:ward") or tags.get("addr:suburb") or tags.get("addr:quarter")
        street = tags.get("addr:street")
        housenumber = tags.get("addr:housenumber")
        addr_parts = [p for p in (housenumber, street, ward, district, prov_name) if p]
        address = ", ".join(addr_parts) if (street or district or ward) else None

        uid_hash = hashlib.sha256(f"{source_id}|{name_norm}".encode("utf-8")).hexdigest()[:16]
        poi_id = f"{region_id}_osm_{uid_hash}"
        desc = f"{cat_raw} tại {district or ward or prov_name}, {prov_name}" if (district or ward) else f"{cat_raw} tại {prov_name}"

        rec = {
            "poi_id": poi_id,
            "name": name,
            "name_norm": name_norm,
            "name_raw": name,
            "category": cat,
            "category_group": cat_grp,
            "category_label_en": cat_en,
            "category_raw": cat_raw,
            "lat": round(lat_f, 6),
            "lon": round(lon_f, 6),
            "province": prov_name,
            "province_raw": prov_name,
            "district": district,
            "ward": ward,
            "street": street,
            "street_norm": normalize_vn_text(street) if street else "",
            "address": address,
            "address_source": src_tag if address else None,
            "admin_status": "ALIAS_NORMALIZED",
            "description": desc,
            "description_kind": "DESCRIPTIVE" if (district or ward) else "GENERIC_TEMPLATE",
            "metadata_quality": "OSM_VERIFIED",
            "source_dataset": src_tag,
            "source_id": source_id,
            "record_status": "ACTIVE",
        }
        if is_valid_landmark_poi(rec):
            raw_records.append(rec)

    raw_records.sort(
        key=lambda r: (
            0 if r["address"] else 1,
            0 if r["category"] in ("viewpoint", "park", "landmark", "market", "religious") else 1,
            r["name_norm"],
            r["source_id"],
        )
    )

    deduped: List[Dict[str, Any]] = []
    by_name_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in raw_records:
        key = (rec["name_norm"], rec["category"])
        bucket = by_name_cat.get(key, [])
        if any(haversine_meters(rec["lat"], rec["lon"], ex["lat"], ex["lon"]) <= dedup_radius_m for ex in bucket):
            continue
        bucket.append(rec)
        by_name_cat[key] = bucket
        deduped.append(rec)

    deduped.sort(key=lambda r: r["poi_id"])
    return deduped


def extract_catalog_v2_region_subset(
    catalog_jsonl_path: str,
    region_cfg: Dict[str, Any],
    out_jsonl_path: str,
) -> int:
    bounds = region_cfg["bounds"]
    aliases = {str(a).lower() for a in (region_cfg.get("province_aliases") or ())}
    aliases.add(str(region_cfg.get("province_name") or "").lower())

    rows: List[Dict[str, Any]] = []
    with open(catalog_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            la, lo = float(r["lat"]), float(r["lon"])
            in_box = (
                float(bounds["lat_min"]) <= la <= float(bounds["lat_max"])
                and float(bounds["lon_min"]) <= lo <= float(bounds["lon_max"])
            )
            prov_l = str(r.get("province") or "").lower()
            if in_box or any(a and len(a) >= 5 and a in prov_l for a in aliases):
                rows.append(r)

    os.makedirs(os.path.dirname(out_jsonl_path), exist_ok=True)
    with open(out_jsonl_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_region_pois(region_id: str) -> Dict[str, Any]:
    region_cfg = load_region_config(region_id, root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, region_cfg)
    osm_out = paths["osm_pois_jsonl"]
    sub_out = paths["catalog_subset_jsonl"]
    out_dir = os.path.dirname(osm_out)
    os.makedirs(out_dir, exist_ok=True)

    all_elements: List[Dict[str, Any]] = []
    zone_raw_counts: Dict[str, int] = {}
    for z_id, q in build_region_overpass_queries(region_cfg):
        cache_fp = os.path.join(out_dir, f"_cache_overpass_{z_id}.json")
        if os.path.exists(cache_fp):
            print(f"[Overpass {region_id}] Loading cached '{z_id}'...")
            with open(cache_fp, "r", encoding="utf-8") as cf:
                payload = json.load(cf)
        else:
            print(f"[Overpass {region_id}] Querying '{z_id}'...")
            payload = fetch_overpass_json(q)
            with open(cache_fp, "w", encoding="utf-8") as cf:
                json.dump(payload, cf, ensure_ascii=False)
        els = payload.get("elements", [])
        zone_raw_counts[z_id] = len(els)
        all_elements.extend(els)

    # Remove temporary Overpass zone caches once all zones succeeded
    for z_id, _ in build_region_overpass_queries(region_cfg):
        cache_fp = os.path.join(out_dir, f"_cache_overpass_{z_id}.json")
        if os.path.exists(cache_fp):
            os.remove(cache_fp)

    osm_records = parse_region_overpass_elements(all_elements, region_cfg=region_cfg)
    with open(osm_out, "w", encoding="utf-8") as f:
        for rec in osm_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cat_v2_path = os.path.join(ROOT_DIR, "data", "poi_v2", "v2_8a77f63ed007", "catalog.jsonl")
    sub_count = extract_catalog_v2_region_subset(cat_v2_path, region_cfg=region_cfg, out_jsonl_path=sub_out)

    combined = load_hcmc_combined_pois(osm_out, sub_out, exclude_street_bridge_noise=True)
    resolver = OfflineRegionAdminResolver(region_cfg, combined)
    formatted_non_empty = sum(1 for r in combined if format_poi_address_fields(r, resolver=resolver)["address"].strip())

    with open(osm_out, "rb") as f:
        osm_sha = hashlib.sha256(f.read()).hexdigest()
    with open(sub_out, "rb") as f:
        sub_sha = hashlib.sha256(f.read()).hexdigest()

    manifest = {
        "schema_version": f"{region_id}_osm_overlay_v1.0",
        "region_id": region_id,
        "province_name": region_cfg["province_name"],
        "bounds": region_cfg["bounds"],
        "zone_raw_elements": zone_raw_counts,
        "osm_dedup_active_pois": len(osm_records),
        "catalog_v2_subset_pois": sub_count,
        "combined_clean_pois": len(combined),
        "combined_formatted_address_count": formatted_non_empty,
        "osm_category_counts": dict(Counter(r["category"] for r in osm_records).most_common()),
        "combined_category_counts": dict(Counter(r["category"] for r in combined).most_common()),
        "artifacts": {
            os.path.basename(osm_out): osm_sha,
            os.path.basename(sub_out): sub_sha,
        },
    }
    m_path = os.path.join(out_dir, f"{region_id}_osm_manifest.json")
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OSM Public/Scenic POI Overlay & Catalog Subset for a Region Pack")
    parser.add_argument("--region", default="lamdong", help="Region ID under configs/regions/ (default: lamdong)")
    args = parser.parse_args()
    m = build_region_pois(args.region)
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
