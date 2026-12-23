# ==============================================================================
# TOOL: HCMC OpenStreetMap Public POI Overlay Builder (GeoCLIP-HCMC Stage 1)
# RESPONSIBILITY: Fetch named parks, bridges, markets, monuments & piers in HCMC
#                 via Overpass API without modifying vietnam_landmarks.csv
# ==============================================================================

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (academic project; https://infinite-instinct-web.onrender.com/)"


def normalize_vn_text(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("đ", "d").replace("Đ", "D")
    s = re.sub(r"[^a-zA-Z0-9\s]", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def classify_osm_tags(tags: Dict[str, Any]) -> Optional[Tuple[str, str, str, str]]:
    """
    Map OSM tags to (category, category_group, category_label_en, category_raw).
    Returns None if the element is not a useful public landmark/venue POI.
    """
    name = str(tags.get("name") or "").strip()
    if not name:
        return None

    leisure = str(tags.get("leisure") or "").lower()
    man_made = str(tags.get("man_made") or "").lower()
    bridge = str(tags.get("bridge") or "").lower()
    amenity = str(tags.get("amenity") or "").lower()
    tourism = str(tags.get("tourism") or "").lower()
    historic = str(tags.get("historic") or "").lower()
    highway = str(tags.get("highway") or "").lower()
    railway = str(tags.get("railway") or "").lower()
    place = str(tags.get("place") or "").lower()
    waterway = str(tags.get("waterway") or "").lower()
    building = str(tags.get("building") or "").lower()
    landuse = str(tags.get("landuse") or "").lower()
    name_l = name.lower()

    if leisure == "park":
        return ("park", "nature_recreation", "urban park or public garden", "Công viên")
    if man_made == "bridge" or (bridge in ("yes", "viaduct", "suspension", "cable_stayed") and (highway != "footway" or railway)):
        return ("landmark", "culture", "bridge and urban landmark", "Cầu / Công trình giao thông")
    if amenity == "marketplace":
        return ("market", "commerce", "traditional market", "Chợ truyền thống")
    if amenity == "place_of_worship":
        return ("religious", "culture", "temple, pagoda, or church", "Di tích tôn giáo / Chùa / Nhà thờ")
    if tourism == "museum":
        return ("museum", "culture", "museum", "Bảo tàng")
    if tourism in ("attraction", "viewpoint") or historic:
        cat = "viewpoint" if tourism == "viewpoint" else "landmark"
        return (cat, "culture" if cat == "landmark" else "nature_recreation", "historic landmark or attraction", "Di tích / Điểm tham quan")
    if place == "square" or highway == "pedestrian" or man_made in ("pier", "quay"):
        return ("public_space", "culture", "public square or waterfront pier", "Quảng trường / Bến cảng / Phố đi bộ")
    if waterway == "dock" or amenity == "ferry_terminal":
        return ("public_space", "culture", "ferry pier or waterfront dock", "Bến tàu / Bến cảng")
    if (
        bool(building)
        or landuse == "residential"
        or place in ("neighbourhood", "quarter", "suburb")
    ) and any(kw in name_l for kw in ("cư xá", "chung cư", "khu dân cư", "thanh đa", "vinhomes", "landmark")):
        return ("architecture", "culture", "residential complex or apartment block", "Cư xá / Chung cư / Khu dân cư")
    return None


def build_overpass_query(bounds: Dict[str, float]) -> str:
    s = float(bounds["lat_min"])
    w = float(bounds["lon_min"])
    n = float(bounds["lat_max"])
    e = float(bounds["lon_max"])
    bb = f"{s},{w},{n},{e}"
    return f"""[out:json][timeout:90];
(
  nwr["leisure"="park"]["name"]({bb});
  nwr["man_made"="bridge"]["name"]({bb});
  way["bridge"]["highway"]["name"]({bb});
  way["bridge"]["railway"]["name"]({bb});
  nwr["railway"]["bridge"]["name"]({bb});
  nwr["amenity"="marketplace"]["name"]({bb});
  nwr["tourism"="attraction"]["name"]({bb});
  nwr["historic"]["name"]({bb});
  nwr["amenity"="place_of_worship"]["name"]({bb});
  nwr["place"="square"]["name"]({bb});
  nwr["man_made"="pier"]["name"]({bb});
  nwr["amenity"="ferry_terminal"]["name"]({bb});
  nwr["place"~"^(neighbourhood|quarter|suburb)$"]["name"~"Cư xá|Chung cư|Thanh Đa",i]({bb});
  nwr["name"~"^(Cư xá|Chung cư)",i]["building"]({bb});
  nwr["name"~"^(Cư xá|Chung cư)",i]["landuse"="residential"]({bb});
);
out center tags;
"""


def fetch_overpass_json(query: str, timeout: int = 95) -> Dict[str, Any]:
    encoded = urllib.parse.urlencode({"data": query}).encode("utf-8")
    last_err: Optional[Exception] = None
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(2):
            req = urllib.request.Request(
                endpoint,
                data=encoded,
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if "elements" in payload:
                    return payload
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


def parse_overpass_elements(
    elements: List[Dict[str, Any]],
    bounds: Dict[str, float],
    dedup_radius_m: float = 80.0,
) -> List[Dict[str, Any]]:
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
        mapped = classify_osm_tags(tags)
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
        lat_f = float(lat)
        lon_f = float(lon)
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
        district = tags.get("addr:district") or tags.get("addr:suburb")
        ward = tags.get("addr:ward") or tags.get("addr:quarter")
        street = tags.get("addr:street")
        housenumber = tags.get("addr:housenumber")
        addr_parts = [p for p in (housenumber, street, ward, district, "TP. Hồ Chí Minh") if p]
        address = ", ".join(addr_parts) if (street or district or ward) else None

        uid_hash = hashlib.sha256(f"{source_id}|{name_norm}".encode("utf-8")).hexdigest()[:16]
        poi_id = f"hcmc_osm_{uid_hash}"

        desc_parts = [cat_raw]
        if district:
            desc_parts.append(f"tại {district}, TP. Hồ Chí Minh")
        else:
            desc_parts.append("tại TP. Hồ Chí Minh")
        desc = " ".join(desc_parts)

        raw_records.append(
            {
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
                "province": "TP. Hồ Chí Minh",
                "province_raw": "TP. Hồ Chí Minh",
                "district": district,
                "ward": ward,
                "street": street,
                "street_norm": normalize_vn_text(street) if street else "",
                "address": address,
                "address_source": "osm_overpass_hcmc" if address else None,
                "admin_status": "ALIAS_NORMALIZED",
                "description": desc,
                "description_kind": "DESCRIPTIVE" if district else "GENERIC_TEMPLATE",
                "metadata_quality": "OSM_VERIFIED",
                "source_dataset": "osm_overpass_hcmc",
                "source_id": source_id,
                "record_status": "ACTIVE",
            }
        )

    # Sort deterministically, prefer node/way/relation with longer address/district first before spatial name dedup
    raw_records.sort(
        key=lambda r: (
            0 if r["address"] else 1,
            0 if r["category"] in ("park", "landmark", "market") else 1,
            r["name_norm"],
            r["source_id"],
        )
    )

    deduped: List[Dict[str, Any]] = []
    by_name_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in raw_records:
        key = (rec["name_norm"], rec["category"])
        bucket = by_name_cat.get(key, [])
        is_dup = any(
            haversine_meters(rec["lat"], rec["lon"], existing["lat"], existing["lon"]) <= dedup_radius_m
            for existing in bucket
        )
        if is_dup:
            continue
        bucket.append(rec)
        by_name_cat[key] = bucket
        deduped.append(rec)

    deduped.sort(key=lambda r: r["poi_id"])
    return deduped


def build_hcmc_osm_pois(
    config_path: str,
    out_dir: str,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    bounds = cfg["bounds"]

    query = build_overpass_query(bounds)
    payload = fetch_overpass_json(query)
    elements = payload.get("elements", [])
    records = parse_overpass_elements(elements, bounds=bounds)

    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, "hcmc_osm_pois.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cat_counts = dict(Counter(r["category"] for r in records).most_common())
    key_landmarks = [
        "thanh đa", "gia định", "con rùa", "bà chiểu",
        "tao đàn", "cầu mống", "bạch đằng", "ba son", "thủ thiêm",
    ]
    spot_hits = {}
    for kl in key_landmarks:
        matches = [r["name"] for r in records if kl in normalize_vn_text(r["name"]) or kl in r["name"].lower()]
        spot_hits[kl] = matches[:5]

    with open(jsonl_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()

    manifest = {
        "schema_version": "hcmc_osm_overlay_v1.0",
        "bounds": bounds,
        "raw_elements_fetched": len(elements),
        "dedup_active_pois": len(records),
        "category_counts": cat_counts,
        "key_landmark_spot_checks": spot_hits,
        "artifacts": {
            "hcmc_osm_pois.jsonl": sha,
        },
    }
    manifest_path = os.path.join(out_dir, "hcmc_osm_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HCMC OSM Public POI Overlay (bridges, parks, markets, landmarks)")
    parser.add_argument(
        "--config",
        default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(ROOT_DIR, "data", "hcmc_v1"),
    )
    args = parser.parse_args()
    manifest = build_hcmc_osm_pois(args.config, args.out_dir)
    print(f"[OSM HCMC] Active POIs: {manifest['dedup_active_pois']} | Categories: {manifest['category_counts']}")
    print(f"[OSM HCMC] Spot checks: {json.dumps(manifest['key_landmark_spot_checks'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
