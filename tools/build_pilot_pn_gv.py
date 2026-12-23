# ==============================================================================
# TOOL: Build Phu Nhuan & Go Vap Pilot Dataset (Stage 1)
# RESPONSIBILITY: Extract, normalize, deduplicate & index POIs into SQLite FTS5 + R-Tree
# ==============================================================================

import json
import math
import os
import sqlite3
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from data_pipeline.poi_schema import (
    POIRecord,
    detect_brand,
    infer_granularity,
    normalize_vi_text,
    strip_accents,
)

# Bounding box bao trùm Cụm Phú Nhuận & Gò Vấp (TP. Hồ Chí Minh)
PN_GV_BBOX = {
    "min_lat": 10.7850,
    "max_lat": 10.8600,
    "min_lon": 106.6300,
    "max_lon": 106.7050,
}

# Điểm neo chuẩn xác (Curated Pilot Anchors) cho Cụm Phú Nhuận - Gò Vấp
CURATED_PN_GV_ANCHORS: List[Dict] = [
    {
        "name": "Công viên Gia Định",
        "aliases": "Cong vien Gia Dinh, Gia Dinh Park, CV Gia Dinh, Hoang Minh Giam",
        "category": "Công viên cảnh quan",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 9",
        "street_number": "",
        "street_name": "Hoàng Minh Giám",
        "lat": 10.812640,
        "lon": 106.676520,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Công viên cây xanh lớn tại khu vực giáp ranh Phú Nhuận và Gò Vấp",
    },
    {
        "name": "Công viên Hoàng Văn Thụ",
        "aliases": "Cong vien Hoang Van Thu, CV Hoang Van Thu, Phan Dinh Giot",
        "category": "Công viên cảnh quan",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 2",
        "street_number": "",
        "street_name": "Phan Đình Giót",
        "lat": 10.801230,
        "lon": 106.666920,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Công viên đô thị gần vòng xoay Lăng Cha Cả và sân bay Tân Sơn Nhất",
    },
    {
        "name": "Công viên Làng Hoa Gò Vấp",
        "aliases": "Cong vien Lang Hoa, Lang Hoa Go Vap, Cay Tram, Le Van Tho",
        "category": "Công viên cảnh quan",
        "district_code": "GO_VAP",
        "district_name": "Gò Vấp",
        "ward_name": "Phường 8",
        "street_number": "",
        "street_name": "Lê Văn Thọ",
        "lat": 10.844210,
        "lon": 106.654810,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Công viên xanh nổi tiếng tại trung tâm quận Gò Vấp",
    },
    {
        "name": "Phê La - Phan Xích Long",
        "aliases": "Phe La Phan Xich Long, Phe La Phu Nhuan, Tra O Long Dac San Da Lat",
        "category": "Quán Cà phê / Check-in",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 2",
        "street_number": "195",
        "street_name": "Phan Xích Long",
        "lat": 10.799580,
        "lon": 106.688420,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Chi nhánh Phê La tại tuyến phố ẩm thực Phan Xích Long, Phú Nhuận",
    },
    {
        "name": "Phê La - Quang Trung Gò Vấp",
        "aliases": "Phe La Quang Trung, Phe La Go Vap, Tra O Long Phe La",
        "category": "Quán Cà phê / Check-in",
        "district_code": "GO_VAP",
        "district_name": "Gò Vấp",
        "ward_name": "Phường 10",
        "street_number": "272",
        "street_name": "Quang Trung",
        "lat": 10.829420,
        "lon": 106.671350,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Chi nhánh Phê La trên trục đường Quang Trung, Gò Vấp",
    },
    {
        "name": "Highlands Coffee - Phan Xích Long",
        "aliases": "Highlands Phan Xich Long, Highlands Coffee Phu Nhuan",
        "category": "Quán Cà phê / Check-in",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 2",
        "street_number": "193",
        "street_name": "Phan Xích Long",
        "lat": 10.799410,
        "lon": 106.688290,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Highlands Coffee tại phố ẩm thực Phan Xích Long, Phú Nhuận",
    },
    {
        "name": "Highlands Coffee - Nguyễn Kiệm",
        "aliases": "Highlands Nguyen Kiem, Highlands Go Vap, Highlands Gia Dinh",
        "category": "Quán Cà phê / Check-in",
        "district_code": "GO_VAP",
        "district_name": "Gò Vấp",
        "ward_name": "Phường 3",
        "street_number": "785",
        "street_name": "Nguyễn Kiệm",
        "lat": 10.816823,
        "lon": 106.664723,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Highlands Coffee khu vực Nguyễn Kiệm gần Công viên Gia Định",
    },
    {
        "name": "Highlands Coffee - Quang Trung",
        "aliases": "Highlands Quang Trung, Highlands Go Vap",
        "category": "Quán Cà phê / Check-in",
        "district_code": "GO_VAP",
        "district_name": "Gò Vấp",
        "ward_name": "Phường 10",
        "street_number": "19",
        "street_name": "Quang Trung",
        "lat": 10.831279,
        "lon": 106.676727,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Highlands Coffee trục đường Quang Trung, quận Gò Vấp",
    },
    {
        "name": "Phúc Long Coffee & Tea - Phổ Quang",
        "aliases": "Phuc Long Pho Quang, Phuc Long Phu Nhuan, Tra Sua Phuc Long",
        "category": "Quán Cà phê / Check-in",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 9",
        "street_number": "2",
        "street_name": "Phổ Quang",
        "lat": 10.808612,
        "lon": 106.671976,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Phúc Long Coffee & Tea trên đường Phổ Quang gần Công viên Gia Định",
    },
    {
        "name": "Phúc Long Coffee & Tea - Phan Xích Long",
        "aliases": "Phuc Long Phan Xich Long, Phuc Long Phu Nhuan",
        "category": "Quán Cà phê / Check-in",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 2",
        "street_number": "243",
        "street_name": "Phan Xích Long",
        "lat": 10.800250,
        "lon": 106.689150,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Phúc Long Coffee & Tea tại phố Phan Xích Long, Phú Nhuận",
    },
    {
        "name": "Katinat Saigon Kafe - Phan Xích Long",
        "aliases": "Katinat Phan Xich Long, Katinat Phu Nhuan",
        "category": "Quán Cà phê / Check-in",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 2",
        "street_number": "185",
        "street_name": "Phan Xích Long",
        "lat": 10.799120,
        "lon": 106.688080,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Chi nhánh Katinat trên tuyến đường Phan Xích Long, Phú Nhuận",
    },
    {
        "name": "Khách sạn Eastin Grand Hotel Saigon",
        "aliases": "Eastin Grand Hotel Saigon, Khach san Eastin Phu Nhuan, Nguyen Van Troi",
        "category": "Khách sạn / Nghỉ dưỡng",
        "district_code": "PHU_NHUAN",
        "district_name": "Phú Nhuận",
        "ward_name": "Phường 10",
        "street_number": "253",
        "street_name": "Nguyễn Văn Trỗi",
        "lat": 10.797860,
        "lon": 106.674610,
        "coverage_tier": "TIER_1_VERIFIED_IMAGES",
        "description": "Khách sạn 5 sao trên trục Nguyễn Văn Trỗi, quận Phú Nhuận",
    },
]

VALID_AMENITIES = {
    "restaurant": "Nhà hàng ẩm thực",
    "cafe": "Quán Cà phê / Check-in",
    "fast_food": "Quán ăn / Đồ ăn nhanh",
    "food_court": "Khu ẩm thực",
    "place_of_worship": "Di tích tôn giáo / Chùa / Đền",
    "marketplace": "Chợ truyền thống",
    "community_centre": "Trung tâm văn hóa",
    "park": "Công viên cảnh quan",
    "museum": "Bảo tàng lịch sử",
    "cinema": "Rạp chiếu phim",
}

VALID_TOURISM = {
    "attraction": "Điểm tham quan du lịch",
    "viewpoint": "Điểm ngắm cảnh",
    "museum": "Bảo tàng văn hóa",
    "hotel": "Khách sạn / Nghỉ dưỡng",
    "guest_house": "Homestay / Nhà nghỉ",
    "hostel": "Hostel / Lưu trú",
}


def _approx_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Khoảng cách nhanh mét trong phạm vi nội thành."""
    dlat = (lat2 - lat1) * 111320.0
    dlon = (lon2 - lon1) * 111320.0 * math.cos(math.radians((lat1 + lat2) * 0.5))
    return math.hypot(dlat, dlon)


def _infer_district(lat: float, lon: float, props: Dict) -> Tuple[str, str]:
    """Xác định Phú Nhuận vs Gò Vấp từ metadata hoặc ranh giới tọa độ xấp xỉ."""
    addr_text = strip_accents(
        " ".join(
            str(props.get(k) or "")
            for k in ("addr:district", "addr:suburb", "addr:city_district", "addr:full", "is_in")
        )
    )
    if "go vap" in addr_text:
        return "GO_VAP", "Gò Vấp"
    if "phu nhuan" in addr_text:
        return "PHU_NHUAN", "Phú Nhuận"
    # Ranh giới xấp xỉ phía Bắc đường Hoàng Minh Giám / Hồng Hà (~10.8145)
    if lat >= 10.8145:
        return "GO_VAP", "Gò Vấp"
    return "PHU_NHUAN", "Phú Nhuận"


def _make_record(idx: int, raw: Dict) -> POIRecord:
    name = raw["name"].strip()
    street_num = str(raw.get("street_number") or "").strip()
    street_name = str(raw.get("street_name") or "").strip()
    ward_name = str(raw.get("ward_name") or "").strip()
    district_code = raw["district_code"]
    district_name = raw["district_name"]
    category = raw["category"]
    aliases = str(raw.get("aliases") or "").strip()

    brand_code, brand_name = detect_brand(name, aliases)
    granularity, radius_m = infer_granularity(category, brand_code, name)

    addr_parts = [p for p in [f"{street_num} {street_name}".strip(), ward_name, district_name, "TP. Hồ Chí Minh"] if p]
    full_address = ", ".join(addr_parts)

    ocr_kw = " ".join(
        p for p in [
            normalize_vi_text(name),
            normalize_vi_text(aliases),
            normalize_vi_text(brand_name),
            normalize_vi_text(street_num),
            normalize_vi_text(street_name),
            normalize_vi_text(district_name),
        ] if p
    )

    return POIRecord(
        poi_id=f"HCM_{district_code}_{idx:05d}",
        region_code="SOUTH",
        province_code="HCM",
        province_name="TP. Hồ Chí Minh",
        district_code=district_code,
        district_name=district_name,
        ward_name=ward_name,
        name=name,
        normalized_name=normalize_vi_text(name),
        aliases=aliases,
        brand_code=brand_code,
        brand_name=brand_name,
        poi_granularity=granularity,
        category=category,
        lat=round(float(raw["lat"]), 6),
        lon=round(float(raw["lon"]), 6),
        street_number=street_num,
        street_name=street_name,
        full_address=full_address,
        spatial_radius_m=radius_m,
        coverage_tier=raw.get("coverage_tier", "TIER_2_TEXT_OCR"),
        ocr_keywords=ocr_kw,
        description=str(raw.get("description") or f"{category} tại {full_address}"),
    )


def extract_osm_pn_gv(geojson_path: str) -> List[Dict]:
    if not os.path.exists(geojson_path):
        print(f"[!] Không tìm thấy GeoJSON: {geojson_path}")
        return []

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    extracted: List[Dict] = []
    for feat in data.get("features", []):
        geom = feat.get("geometry", {})
        if geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates", [])
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        if not (
            PN_GV_BBOX["min_lat"] <= lat <= PN_GV_BBOX["max_lat"]
            and PN_GV_BBOX["min_lon"] <= lon <= PN_GV_BBOX["max_lon"]
        ):
            continue

        props = feat.get("properties", {})
        name = props.get("name") or props.get("name:vi") or props.get("name:en")
        if not name or len(str(name).strip()) < 2:
            continue
        name = str(name).strip()

        amenity = props.get("amenity")
        tourism = props.get("tourism")
        leisure = props.get("leisure")
        historic = props.get("historic")
        shop = props.get("shop")

        category: Optional[str] = None
        if leisure == "park":
            category = "Công viên cảnh quan"
        elif tourism in VALID_TOURISM:
            category = VALID_TOURISM[tourism]
        elif amenity in VALID_AMENITIES:
            category = VALID_AMENITIES[amenity]
        elif shop in ("coffee", "tea", "bakery", "beverages"):
            category = "Quán Cà phê / Check-in"
        elif historic:
            category = "Di tích lịch sử"

        if not category:
            continue

        dist_code, dist_name = _infer_district(lat, lon, props)
        extracted.append({
            "name": name,
            "aliases": str(props.get("alt_name") or props.get("name:en") or ""),
            "category": category,
            "district_code": dist_code,
            "district_name": dist_name,
            "ward_name": str(props.get("addr:ward") or props.get("addr:quarter") or ""),
            "street_number": str(props.get("addr:housenumber") or ""),
            "street_name": str(props.get("addr:street") or ""),
            "lat": lat,
            "lon": lon,
            "coverage_tier": "TIER_2_TEXT_OCR",
            "description": f"{category} tại {dist_name}, TP. Hồ Chí Minh",
        })

    return extracted


def deduplicate_pois(raw_items: List[Dict], radius_m: float = 30.0) -> List[Dict]:
    """
    Khử trùng lặp cùng tên/cùng brand trong bán kính 30m,
    ưu tiên giữ Curated Anchors (TIER_1) và giữ riêng các quán khác tên sát vách.
    """
    kept: List[Dict] = []
    for item in raw_items:
        norm = normalize_vi_text(item["name"])
        brand, _ = detect_brand(item["name"], item.get("aliases", ""))
        is_dup = False
        for existing in kept:
            ex_norm = normalize_vi_text(existing["name"])
            ex_brand, _ = detect_brand(existing["name"], existing.get("aliases", ""))
            same_identity = (norm == ex_norm) or (brand != "NONE" and brand == ex_brand)
            if same_identity and _approx_dist_m(item["lat"], item["lon"], existing["lat"], existing["lon"]) <= radius_m:
                is_dup = True
                break
        if not is_dup:
            kept.append(item)
    return kept


def write_sqlite_snapshot(records: List[POIRecord], sqlite_path: str) -> None:
    os.makedirs(os.path.dirname(sqlite_path), exist_ok=True)
    tmp_path = sqlite_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    con = sqlite3.connect(tmp_path)
    try:
        cur = con.cursor()
        cur.execute("""
            CREATE TABLE pois (
                rowid_num INTEGER PRIMARY KEY,
                poi_id TEXT UNIQUE NOT NULL,
                region_code TEXT NOT NULL,
                province_code TEXT NOT NULL,
                province_name TEXT NOT NULL,
                district_code TEXT NOT NULL,
                district_name TEXT NOT NULL,
                ward_name TEXT,
                name TEXT NOT NULL,
                normalized_name TEXT NOT NULL,
                aliases TEXT,
                brand_code TEXT NOT NULL,
                brand_name TEXT,
                poi_granularity TEXT NOT NULL,
                category TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                street_number TEXT,
                street_name TEXT,
                full_address TEXT,
                spatial_radius_m REAL NOT NULL,
                coverage_tier TEXT NOT NULL,
                ocr_keywords TEXT,
                description TEXT
            )
        """)
        cur.execute("""
            CREATE VIRTUAL TABLE pois_fts USING fts5(
                poi_id UNINDEXED,
                normalized_name,
                aliases,
                brand_name,
                street_name,
                district_name,
                ocr_keywords
            )
        """)
        cur.execute("""
            CREATE VIRTUAL TABLE pois_rtree USING rtree(
                id,
                min_lat, max_lat,
                min_lon, max_lon
            )
        """)
        cur.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")

        for idx, rec in enumerate(records, start=1):
            cur.execute("""
                INSERT INTO pois VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, (
                idx, rec.poi_id, rec.region_code, rec.province_code, rec.province_name,
                rec.district_code, rec.district_name, rec.ward_name,
                rec.name, rec.normalized_name, rec.aliases,
                rec.brand_code, rec.brand_name, rec.poi_granularity, rec.category,
                rec.lat, rec.lon, rec.street_number, rec.street_name, rec.full_address,
                rec.spatial_radius_m, rec.coverage_tier, rec.ocr_keywords, rec.description,
            ))
            cur.execute("""
                INSERT INTO pois_fts (rowid, poi_id, normalized_name, aliases, brand_name, street_name, district_name, ocr_keywords)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                idx, rec.poi_id, rec.normalized_name, normalize_vi_text(rec.aliases),
                normalize_vi_text(rec.brand_name), normalize_vi_text(rec.street_name),
                normalize_vi_text(rec.district_name), rec.ocr_keywords,
            ))
            # Chuyển mét -> độ xấp xỉ cho R-Tree bounding box
            deg_pad = max(0.0002, rec.spatial_radius_m / 111320.0)
            cur.execute(
                "INSERT INTO pois_rtree VALUES (?, ?, ?, ?, ?)",
                (idx, rec.lat - deg_pad, rec.lat + deg_pad, rec.lon - deg_pad, rec.lon + deg_pad),
            )

        meta = {
            "schema_version": "pilot_pn_gv_v1",
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_pois": str(len(records)),
            "districts": "PHU_NHUAN,GO_VAP",
        }
        cur.executemany("INSERT INTO metadata VALUES (?, ?)", list(meta.items()))
        con.commit()
    finally:
        con.close()

    if os.path.exists(sqlite_path):
        os.remove(sqlite_path)
    os.replace(tmp_path, sqlite_path)


def build_pilot_pn_gv(out_dir: Optional[str] = None) -> Tuple[str, str, int]:
    if out_dir is None:
        out_dir = os.path.join(root_dir, "data", "pilot_pn_gv")
    os.makedirs(out_dir, exist_ok=True)

    geojson_path = os.path.join(root_dir, "data", "hotosm_vnm_points_of_interest_points_geojson.geojson")
    osm_items = extract_osm_pn_gv(geojson_path)
    combined = list(CURATED_PN_GV_ANCHORS) + osm_items
    deduped = deduplicate_pois(combined, radius_m=30.0)
    records = [_make_record(i + 1, item) for i, item in enumerate(deduped)]

    sqlite_path = os.path.join(out_dir, "poi_pn_gv.sqlite")
    csv_path = os.path.join(out_dir, "poi_pn_gv.csv")

    write_sqlite_snapshot(records, sqlite_path)
    pd.DataFrame([r.to_dict() for r in records]).to_csv(csv_path, index=False, encoding="utf-8")

    return sqlite_path, csv_path, len(records)


if __name__ == "__main__":
    sq_path, c_path, total = build_pilot_pn_gv()
    print(f"[Pilot PN-GV] Built {total:,} POIs -> {sq_path} & {c_path}")
