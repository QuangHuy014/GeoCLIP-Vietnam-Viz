# ==============================================================================
# TOOL: Curate Core HCMC Anchor POIs for Targeted Collection & Visual Anchors
# RESPONSIBILITY: Select ~80-150 high-value HCMC parks, bridges, markets,
#                 churches, pagodas, museums & landmarks from OSM + Catalog V2
# ==============================================================================

import json
import os
import sys
from typing import Any, Dict, List, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from tools.build_hcmc_osm_pois import normalize_vn_text

# Priority curated list of iconic & district-level HCMC landmarks with clean Wikimedia queries
PRIORITY_ANCHORS: List[Tuple[str, str]] = [
    ("Cầu Kinh Thanh Đa", "Cau Thanh Da Ho Chi Minh"),
    ("Công viên Gia Định", "Cong vien Gia Dinh Ho Chi Minh"),
    ("Nhà thờ Đức Bà", "Notre-Dame Cathedral Basilica of Saigon"),
    ("Bưu điện Trung tâm Sài Gòn", "Saigon Central Post Office"),
    ("Chợ Bến Thành", "Ben Thanh Market"),
    ("Dinh Độc Lập", "Independence Palace Ho Chi Minh City"),
    ("Công viên Tao Đàn", "Tao Dan Park"),
    ("Hồ Con Rùa", "Ho Con Rua Ho Chi Minh"),
    ("Chợ Bà Chiểu", "Cho Ba Chieu"),
    ("Cầu Mống", "Cau Mong Ho Chi Minh"),
    ("Công viên Bến Bạch Đằng", "Bach Dang Wharf"),
    ("Cầu Ba Son", "Ba Son Bridge Ho Chi Minh"),
    ("Cầu Thủ Thiêm", "Thu Thiem Bridge"),
    ("Landmark 81", "Landmark 81 Ho Chi Minh"),
    ("Tòa tháp Bitexco Financial Tower", "Bitexco Financial Tower"),
    ("Bến Nhà Rồng", "Nha Rong Wharf"),
    ("Phố đi bộ Nguyễn Huệ", "Nguyen Hue Street Ho Chi Minh"),
    ("Nhà hát Thành phố", "Municipal Theatre Ho Chi Minh City"),
    ("Chợ Bình Tây", "Binh Tay Market"),
    ("Chợ Tân Định", "Tan Dinh Market"),
    ("Nhà thờ Tân Định", "Tan Dinh Church"),
    ("Chùa Vĩnh Nghiêm", "Vinh Nghiem Pagoda Ho Chi Minh"),
    ("Chùa Ngọc Hoàng", "Jade Emperor Pagoda"),
    ("Chùa Giác Lâm", "Giac Lam Pagoda"),
    ("Chùa Bà Thiên Hậu", "Thien Hau Temple Ho Chi Minh"),
    ("Thảo Cầm Viên Sài Gòn", "Saigon Zoo and Botanical Gardens"),
    ("Công viên Lê Văn Tám", "Le Van Tam Park"),
    ("Công viên 23 tháng 9", "23 September Park Ho Chi Minh"),
    ("Công viên Hoàng Văn Thụ", "Hoang Van Thu Park"),
    ("Công viên Lê Thị Riêng", "Le Thi Rieng Park"),
    ("Công viên Vinhomes Central Park", "Vinhomes Central Park"),
    ("Bảo tàng Chứng tích Chiến tranh", "War Remnants Museum"),
    ("Bảo tàng Mỹ thuật Thành phố Hồ Chí Minh", "Ho Chi Minh City Museum of Fine Arts"),
    ("Bảo tàng Lịch sử Thành phố Hồ Chí Minh", "Museum of Vietnamese History"),
    ("Bảo tàng Thành phố Hồ Chí Minh", "Ho Chi Minh City Museum"),
    ("Ủy ban Nhân dân Thành phố Hồ Chí Minh", "Ho Chi Minh City Hall"),
    ("Cầu Sài Gòn", "Saigon Bridge"),
    ("Cầu Phú Mỹ", "Phu My Bridge"),
    ("Cầu Bình Lợi", "Binh Loi Bridge"),
    ("Cầu Ánh Sao", "Starlight Bridge Ho Chi Minh"),
    ("Khu Du Lịch Bình Quới", "Binh Quoi Village"),
    ("Công viên Văn hóa Đầm Sen", "Dam Sen Cultural Park"),
    ("Công viên Văn hóa Suối Tiên", "Suoi Tien Theme Park"),
    ("Đường Sách", "Ho Chi Minh City Book Street"),
    ("Lăng Ông Bà Chiểu", "Lang Ong Ba Chieu"),
    ("Ga Sài Gòn", "Saigon Railway Station"),
    ("Sân bay Quốc tế Tân Sơn Nhất", "Tan Son Nhat International Airport"),
    ("Chùa Xá Lợi", "Xa Loi Pagoda"),
    ("Chùa Việt Nam Quốc Tự", "Viet Nam Quoc Tu"),
    ("Nhà thờ Huyện Sỹ", "Huyen Sy Church"),
    ("Nhà thờ Cha Tam", "Cha Tam Church"),
    ("Nhà thờ Chợ Quán", "Cho Quan Church"),
    ("Chợ An Đông", "An Dong Market"),
    ("Chợ Hoa Hồ Thị Kỷ", "Ho Thi Ky Flower Market"),
    ("Chợ Hạnh Thông Tây", "Hanh Thong Tay Market"),
    ("Cầu Chữ Y", "Chu Y Bridge Ho Chi Minh"),
    ("Cầu Nguyễn Văn Cừ", "Nguyen Van Cu Bridge"),
    ("Cầu Calmette", "Calmette Bridge"),
    ("Cầu Ông Lãnh", "Ong Lanh Bridge"),
    ("Công viên Bờ sông Sài Gòn", "Saigon Riverside Park Thu Thiem"),
]


def build_anchor_list(out_path: str) -> List[Dict[str, Any]]:
    osm_path = os.path.join(ROOT_DIR, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
    sub_path = os.path.join(ROOT_DIR, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
    all_pois = load_hcmc_combined_pois(osm_path, sub_path)

    by_norm: Dict[str, List[Dict[str, Any]]] = {}
    for p in all_pois:
        k = normalize_vn_text(p.get("name") or "")
        if k:
            by_norm.setdefault(k, []).append(p)

    anchors: List[Dict[str, Any]] = []
    seen_ids = set()

    for target_name, wiki_q in PRIORITY_ANCHORS:
        t_norm = normalize_vn_text(target_name)
        matched = None
        if t_norm in by_norm:
            # Prefer osm_overpass_hcmc or DESCRIPTIVE
            cands = sorted(
                by_norm[t_norm],
                key=lambda r: (0 if r.get("description_kind") == "DESCRIPTIVE" else 1, 0 if r.get("source_dataset") == "osm_overpass_hcmc" else 1),
            )
            matched = cands[0]
        else:
            # Partial match fallback
            for k, lst in by_norm.items():
                if t_norm in k or k in t_norm:
                    if len(k) >= 6:
                        matched = lst[0]
                        break
        if matched and matched["poi_id"] not in seen_ids:
            seen_ids.add(matched["poi_id"])
            anchors.append(
                {
                    "poi_id": matched["poi_id"],
                    "name": matched["name"],
                    "category": matched["category"],
                    "lat": float(matched["lat"]),
                    "lon": float(matched["lon"]),
                    "wiki_query": wiki_q,
                    "source_dataset": matched.get("source_dataset"),
                    "priority": True,
                }
            )

    # Also add top remaining OSM parks, markets, museums, and major landmarks (with long specific names) up to 100 anchors
    extras = [
        p
        for p in all_pois
        if p["poi_id"] not in seen_ids
        and p.get("source_dataset") == "osm_overpass_hcmc"
        and p.get("category") in ("park", "market", "museum", "public_space")
        and len(str(p.get("name") or "")) >= 8
    ]
    extras.sort(key=lambda r: (0 if r.get("address") else 1, r["name"]))
    for p in extras:
        if len(anchors) >= 90:
            break
        seen_ids.add(p["poi_id"])
        anchors.append(
            {
                "poi_id": p["poi_id"],
                "name": p["name"],
                "category": p["category"],
                "lat": float(p["lat"]),
                "lon": float(p["lon"]),
                "wiki_query": p["name"],
                "source_dataset": p.get("source_dataset"),
                "priority": False,
            }
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": "hcmc_anchor_pois_v1.0",
                "count": len(anchors),
                "priority_matched": sum(1 for a in anchors if a["priority"]),
                "anchors": anchors,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return anchors


def main() -> None:
    out_path = os.path.join(ROOT_DIR, "configs", "places365", "hcmc_anchor_pois.json")
    anchors = build_anchor_list(out_path)
    prio = [a["name"] for a in anchors if a["priority"]]
    print(f"[HCMC Anchors] Total={len(anchors)} (priority={len(prio)}) -> {out_path}")
    print("Sample priority anchors:", prio[:15])


if __name__ == "__main__":
    main()
