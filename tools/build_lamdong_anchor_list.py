# ==============================================================================
# TOOL: Curate Core Lam Dong Anchor POIs (LD-1 Visual Anchors & Focused Crawl)
# RESPONSIBILITY: Optionally enrich 5 missing iconic OSM landmarks by exact coords,
#                 then select ~70-80 high-value Lam Dong landmarks (Dalat, Bao Loc,
#                 QL20 corridor) into configs/places365/lamdong_anchor_pois.json
# ==============================================================================

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from typing import Any, Dict, List, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.hcmc_localizer import is_valid_landmark_poi, load_hcmc_combined_pois
from src.retrieval.ocr_poi_matcher import GENERIC_STOP_WORDS
from src.retrieval.region_config import load_region_config, resolve_region_paths
from tools.build_hcmc_osm_pois import fetch_overpass_json, haversine_meters, normalize_vn_text


# Targeted micro-radius checks ONLY for well-known icons that generic tag queries sometimes miss
_ICONIC_SEED_CHECKS: List[Tuple[str, float, float, int, Tuple[str, ...], str, str]] = [
    ("Nhà thờ Chính tòa Đà Lạt", 11.9369, 108.4384, 350, ("chính tòa", "chánh tòa", "con gà", "cathedral", "nicolas"), "religious", "Di tích tôn giáo / Chùa / Nhà thờ"),
    ("Chùa Linh Phước", 11.9447, 108.5008, 350, ("linh phước", "ve chai"), "religious", "Di tích tôn giáo / Chùa / Nhà thờ"),
    ("Trường Cao đẳng Sư phạm Đà Lạt", 11.9454, 108.4557, 350, ("sư phạm", "grand lycée"), "landmark", "Dinh thự / Công trình kiến trúc"),
    ("Đồi Thiên Phúc Đức", 11.9845, 108.4395, 450, ("thiên phúc đức",), "viewpoint", "Đồi / Đỉnh núi"),
    ("Tu viện Bát Nhã", 11.6105, 107.7610, 450, ("bát nhã",), "religious", "Di tích tôn giáo / Chùa / Nhà thờ"),
]

# Curated high-value landmarks spanning all 3 Lam Dong zones
PRIORITY_ANCHORS: List[Tuple[str, str]] = [
    # --- Zone A: Da Lat – Lac Duong – Tuyen Lam – Cau Dat ---
    ("Quảng trường Lâm Viên", "Lam Vien Square Da Lat"),
    ("Hồ Xuân Hương", "Xuan Huong Lake Da Lat"),
    ("Ga Đà Lạt", "Da Lat Railway Station"),
    ("Chợ Đà Lạt", "Da Lat Market"),
    ("Nhà thờ Chính tòa Đà Lạt", "Da Lat Cathedral"),
    ("Nhà thờ Domaine de Marie", "Domaine de Marie Da Lat"),
    ("Thiền Viện Trúc Lâm", "Truc Lam Monastery Da Lat"),
    ("Hồ Tuyền Lâm", "Tuyen Lam Lake"),
    ("Thác Datanla", "Datanla Waterfall"),
    ("Đèo Prenn", "Prenn Pass Da Lat"),
    ("Chùa Linh Phước", "Linh Phuoc Pagoda"),
    ("Trường Cao đẳng Sư phạm Đà Lạt", "Pedagogical College of Da Lat"),
    ("Biệt Thự Hằng Nga", "Hang Nga Guesthouse Crazy House"),
    ("Crazy House", "Crazy House Da Lat"),
    ("Dinh III Bảo Đại", "Bao Dai Summer Palace Da Lat"),
    ("Dinh Bao Dai 1", "Bao Dai Palace 1 Da Lat"),
    ("Dinh Toàn Quyền", "Dinh II Da Lat"),
    ("Đồi chè Cầu Đất", "Cau Dat Tea Hill Da Lat"),
    ("Vườn hoa thành phố Đà Lạt", "Dalat Flower Garden"),
    ("Thung lũng Tình Yêu", "Valley of Love Da Lat"),
    ("Hồ Than Thở", "Lake of Sighs Da Lat"),
    ("Đường hầm điêu khắc", "Clay Tunnel Da Lat"),
    ("Núi Lang Biang", "Lang Biang mountain"),
    ("Làng Cu Lần", "Cu Lan Village Da Lat"),
    ("Hồ Suối Vàng", "Suoi Vang Lake Da Lat"),
    ("Đồi Thiên Phúc Đức", "Thien Phuc Duc Hill Da Lat"),
    ("Da Phu hill", "Da Phu Hill Da Lat"),
    ("Ga Trại Mát", "Trai Mat Railway Station"),
    ("Đường Hầm Hỏa Xa Đà Lạt", "Trai Mat Da Lat"),
    ("XQ Da Lat Historical Village", "XQ Historical Village Da Lat"),
    ("Vườn hoa Trần Hưng Đạo", "Tran Hung Dao Da Lat"),
    ("Hồ Đa Thiện", "Da Thien Lake Da Lat"),
    ("cây thông Cô Đơn", "Lonely Pine Tree Suoi Vang Da Lat"),
    ("Chùa Thiên Vương Cổ Sát", "Thien Vuong Co Sat Pagoda Da Lat"),
    ("Chùa Linh Sơn", "Linh Son Pagoda Da Lat"),
    ("Bảo tàng Lâm Đồng", "Lam Dong Museum Da Lat"),
    ("Cung thiếu nhi Lâm Đồng", "Da Lat Children Palace"),
    ("Đèo Mimosa", "Mimosa Pass Da Lat"),
    ("Đồi Tỉnh Trưởng", "Da Lat"),
    ("Chợ Lạc Dương", "Lac Duong Lam Dong"),
    ("Thác Đạ Sar", "Da Sar Lac Duong"),
    # --- Zone B: Bao Loc – Dambri – Linh Quy Phap An ---
    ("Thác Đambri", "Dambri Waterfall Bao Loc"),
    ("Hồ Dambri", "Dambri Bao Loc"),
    ("Linh Quy Pháp Ấn", "Linh Quy Phap An Bao Loc"),
    ("Tu viện Bát Nhã", "Bat Nha Monastery Bao Loc"),
    ("Hồ Nam Phương", "Nam Phuong Lake Bao Loc"),
    ("Chợ Bảo Lộc", "Bao Loc Market"),
    ("Nhà thờ Bảo Lộc", "Bao Loc Church"),
    ("Bia chiến thắng Đèo Bảo Lộc", "Bao Loc Pass"),
    ("Đồi chè Tâm Châu", "Tam Chau Tea Hill Bao Loc"),
    ("Cầu Đại Nga", "Bao Loc Lam Dong"),
    # --- Zone C: QL20 Corridor – Duc Trong – Don Duong – Di Linh – Lam Ha ---
    ("Thác Pongour", "Pongour Waterfall Lam Dong"),
    ("Thác Voi", "Elephant Waterfall Nam Ban Lam Ha"),
    ("Linh Ẩn Tự", "Linh An Pagoda Nam Ban"),
    ("Thác Bảo Đại", "Bao Dai Waterfall Duc Trong"),
    ("Thác Bobla", "Bobla Waterfall Di Linh"),
    ("Đèo D'Ran", "Dran Pass Don Duong Lam Dong"),
    ("Samten Hills", "Samten Hills Dalat Don Duong"),
    ("Chợ Tu Tra", "Tu Tra Don Duong"),
    ("Chợ Liên Nghĩa", "Lien Nghia Duc Trong"),
    ("Hồ Kala", "Kala Lake Di Linh"),
    ("Sân bay Liên Khương", "Lien Khuong Airport"),
    ("Chùa Đại Tùng Lâm Hoa Sen", "Duc Trong Lam Dong"),
]


def enrich_missing_iconic_osm(osm_jsonl: str, region_cfg: Dict[str, Any]) -> int:
    existing_rows: List[Dict[str, Any]] = []
    with open(osm_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                existing_rows.append(json.loads(s))

    existing_norms = [normalize_vn_text(r.get("name") or "") for r in existing_rows]
    needed = []
    for default_name, la, lo, rad, kw_tuple, cat, cat_raw in _ICONIC_SEED_CHECKS:
        if any(any(normalize_vn_text(kw) in nm for kw in kw_tuple) for nm in existing_norms):
            continue
        needed.append((default_name, la, lo, rad, kw_tuple, cat, cat_raw))

    if not needed:
        return 0

    lines_q = "\n".join(f'  nwr(around:{rad},{la},{lo})["name"];' for _, la, lo, rad, _, _, _ in needed)
    q = f"[out:json][timeout:35];\n(\n{lines_q}\n);\nout center tags;"
    print(f"[Anchor Enrich] Fetching {len(needed)} missing iconic OSM POIs...")
    try:
        payload = fetch_overpass_json(q, timeout=40)
    except Exception as exc:
        print(f"[Anchor Enrich] Warning: micro-query skipped ({exc})")
        return 0

    added = 0
    seen_ids = {r["source_id"] for r in existing_rows if r.get("source_id")}
    for default_name, la, lo, _, kw_tuple, cat, cat_raw in needed:
        best_el = None
        for el in payload.get("elements", []):
            tags = el.get("tags") or {}
            nm = str(tags.get("name") or "").strip()
            if not nm:
                continue
            nm_l = nm.lower()
            if any(kw in nm_l for kw in kw_tuple):
                best_el = el
                break
        if best_el is None:
            continue
        sid = f"{best_el['type']}/{best_el['id']}"
        if sid in seen_ids:
            continue
        tags = best_el.get("tags") or {}
        nm = unicodedata.normalize("NFC", str(tags.get("name") or default_name).strip())
        nm_norm = normalize_vn_text(nm)
        ela = best_el.get("lat") or (best_el.get("center") or {}).get("lat") or la
        elo = best_el.get("lon") or (best_el.get("center") or {}).get("lon") or lo
        uid = hashlib.sha256(f"{sid}|{nm_norm}".encode("utf-8")).hexdigest()[:16]
        prov = region_cfg["province_name"]
        rec = {
            "poi_id": f"lamdong_osm_{uid}",
            "name": nm,
            "name_norm": nm_norm,
            "name_raw": nm,
            "category": cat,
            "category_group": "culture" if cat != "viewpoint" else "nature_recreation",
            "category_label_en": "iconic regional landmark",
            "category_raw": cat_raw,
            "lat": round(float(ela), 6),
            "lon": round(float(elo), 6),
            "province": prov,
            "province_raw": prov,
            "district": tags.get("addr:district") or tags.get("addr:city"),
            "ward": tags.get("addr:ward"),
            "street": tags.get("addr:street"),
            "street_norm": normalize_vn_text(tags.get("addr:street") or ""),
            "address": None,
            "address_source": None,
            "admin_status": "ALIAS_NORMALIZED",
            "description": f"{cat_raw} tại {prov}",
            "description_kind": "GENERIC_TEMPLATE",
            "metadata_quality": "OSM_VERIFIED",
            "source_dataset": "osm_overpass_lamdong",
            "source_id": sid,
            "record_status": "ACTIVE",
        }
        if is_valid_landmark_poi(rec):
            existing_rows.append(rec)
            seen_ids.add(sid)
            added += 1

    if added > 0:
        existing_rows.sort(key=lambda r: r["poi_id"])
        with open(osm_jsonl, "w", encoding="utf-8") as f:
            for r in existing_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return added


def build_lamdong_anchor_list(out_path: str, max_anchors: int = 80, skip_enrich: bool = False) -> Dict[str, Any]:
    region_cfg = load_region_config("lamdong", root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, region_cfg)
    osm_path = paths["osm_pois_jsonl"]
    sub_path = paths["catalog_subset_jsonl"]

    added = 0 if skip_enrich else enrich_missing_iconic_osm(osm_path, region_cfg)
    all_pois = load_hcmc_combined_pois(osm_path, sub_path, exclude_street_bridge_noise=True)

    by_norm: Dict[str, List[Dict[str, Any]]] = {}
    for p in all_pois:
        k = normalize_vn_text(p.get("name") or "")
        if not k or k in GENERIC_STOP_WORDS or len(k) < 5:
            continue
        by_norm.setdefault(k, []).append(p)

    anchors: List[Dict[str, Any]] = []
    seen_ids = set()
    priority_matched = 0

    for target_name, wiki_q in PRIORITY_ANCHORS:
        t_norm = normalize_vn_text(target_name)
        matched = None
        if t_norm in by_norm:
            cands = sorted(
                by_norm[t_norm],
                key=lambda r: (
                    0 if r.get("source_dataset") == "osm_overpass_lamdong" else 1,
                    0 if r.get("category") in ("viewpoint", "landmark", "religious", "park", "market", "museum") else 1,
                ),
            )
            matched = cands[0]
        else:
            # Strict forward substring match only (never let a short generic name hijack a long iconic target)
            for k, lst in by_norm.items():
                if len(t_norm) >= 7 and t_norm in k:
                    cands = sorted(
                        lst,
                        key=lambda r: (0 if r.get("source_dataset") == "osm_overpass_lamdong" else 1, len(r.get("name") or "")),
                    )
                    matched = cands[0]
                    break
        if matched and matched["poi_id"] not in seen_ids:
            seen_ids.add(matched["poi_id"])
            priority_matched += 1
            anchors.append({
                "poi_id": matched["poi_id"],
                "name": matched["name"],
                "category": matched["category"],
                "lat": float(matched["lat"]),
                "lon": float(matched["lon"]),
                "wiki_query": wiki_q,
                "source_dataset": matched.get("source_dataset"),
                "priority": True,
            })

    # Top up to target count (70-80) with clean OSM waterfalls, lakes, hills, parks, markets, museums
    extras = [
        p
        for p in all_pois
        if p["poi_id"] not in seen_ids
        and p.get("source_dataset") == "osm_overpass_lamdong"
        and p.get("category") in ("viewpoint", "park", "market", "museum", "landmark", "religious")
        and len(str(p.get("name") or "").strip()) >= 8
        and normalize_vn_text(p.get("name") or "") not in GENERIC_STOP_WORDS
        and not any(bad in str(p.get("name") or "").lower() for bad in ("selfy", "stop 2", "1019", "oxalat", "cafe", "đỉnh núi"))
    ]
    extras.sort(key=lambda r: (0 if r["category"] in ("viewpoint", "park", "museum", "market") else 1, r["name"]))
    for p in extras:
        if len(anchors) >= max_anchors:
            break
        seen_ids.add(p["poi_id"])
        anchors.append({
            "poi_id": p["poi_id"],
            "name": p["name"],
            "category": p["category"],
            "lat": float(p["lat"]),
            "lon": float(p["lon"]),
            "wiki_query": p["name"],
            "source_dataset": p.get("source_dataset"),
            "priority": False,
        })

    payload = {
        "schema_version": "lamdong_anchor_pois_v1.0",
        "region_id": "lamdong",
        "enriched_missing_osm": added,
        "count": len(anchors),
        "priority_matched": priority_matched,
        "anchors": anchors,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated Lam Dong anchor POI list (60-80 anchors)")
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, "configs", "places365", "lamdong_anchor_pois.json"))
    parser.add_argument("--max-anchors", type=int, default=80)
    parser.add_argument("--skip-enrich", action="store_true")
    args = parser.parse_args()
    res = build_lamdong_anchor_list(args.out, max_anchors=args.max_anchors, skip_enrich=args.skip_enrich)
    print(f"[LamDong Anchors] enriched_osm={res['enriched_missing_osm']} | count={res['count']} | priority_matched={res['priority_matched']}")
    print("[LamDong Anchors] All names:", [a["name"] for a in res["anchors"]])


if __name__ == "__main__":
    main()
