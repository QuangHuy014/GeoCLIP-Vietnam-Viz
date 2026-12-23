# ==============================================================================
# TOOL: Build Benchmark B-LD (Hard-20 Real-World Lam Dong Locations) for LD-1
# RESPONSIBILITY: Resolve exact 20 Lam Dong POIs spanning Dalat, Bao Loc, and
#                 QL20 corridor, collect 2 zero-leakage Wikimedia/Mapillary/KV
#                 photos each (outside `source/`), dedup with dHash & tag OCR.
# ==============================================================================

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

import easyocr
import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.evaluation.poi_v2_benchmark import compute_dhash, hamming_hex
from src.gis.distance_metrics import haversine_distance
from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from src.retrieval.region_config import load_region_config, resolve_region_paths
from tools.build_hcmc_hard20_eval import (
    USER_AGENT,
    _download_clean_jpeg,
    search_clean_wikimedia_for_hard20,
)
from tools.build_hcmc_osm_pois import normalize_vn_text
from training.collect_hcmc_mapillary_meta import fetch_mapillary_bbox
from training.collect_hcmc_poi_centric import load_excluded_eval_titles_and_urls
from training.hcmc_meta_utils import load_env_token


LAMDONG_HARD20_SPECS: List[Dict[str, Any]] = [
    {"idx": 1, "zone": "dalat_core", "tier": "medium_5_6", "name": "Quảng trường Lâm Viên", "needles": ["quang truong lam vien"], "wiki_queries": ["Quảng trường Lâm Viên", "Lam Vien Square Da Lat"]},
    {"idx": 2, "zone": "dalat_core", "tier": "medium_5_6", "name": "Hồ Xuân Hương", "needles": ["ho xuan huong"], "wiki_queries": ["Hồ Xuân Hương Đà Lạt", "Xuan Huong Lake"]},
    {"idx": 3, "zone": "dalat_core", "tier": "medium_5_6", "name": "Ga Đà Lạt", "needles": ["ga da lat"], "wiki_queries": ["Ga Đà Lạt", "Da Lat Railway Station"]},
    {"idx": 4, "zone": "dalat_core", "tier": "medium_5_6", "name": "Chợ Đà Lạt", "needles": ["cho da lat"], "wiki_queries": ["Chợ Đà Lạt", "Da Lat Market"]},
    {"idx": 5, "zone": "dalat_core", "tier": "medium_5_6", "name": "Nhà thờ Domaine de Marie", "needles": ["domaine de marie"], "wiki_queries": ["Domaine de Marie Da Lat", "Nhà thờ Domaine de Marie"]},
    {"idx": 6, "zone": "dalat_core", "tier": "medium_5_6", "name": "Thiền Viện Trúc Lâm", "needles": ["thien vien truc lam"], "wiki_queries": ["Thiền viện Trúc Lâm Đà Lạt", "Truc Lam Monastery Da Lat"]},
    {"idx": 7, "zone": "dalat_core", "tier": "hard_7_8", "name": "Hồ Tuyền Lâm", "needles": ["ho tuyen lam"], "wiki_queries": ["Hồ Tuyền Lâm", "Tuyen Lam Lake"]},
    {"idx": 8, "zone": "dalat_core", "tier": "hard_7_8", "name": "Thác Datanla", "needles": ["thac datanla"], "wiki_queries": ["Thác Datanla", "Datanla Waterfall"]},
    {"idx": 9, "zone": "dalat_core", "tier": "hard_7_8", "name": "Đồi chè Cầu Đất", "needles": ["doi che cau dat"], "wiki_queries": ["Đồi chè Cầu Đất", "Cau Dat Tea Hill"]},
    {"idx": 10, "zone": "dalat_core", "tier": "hard_7_8", "name": "Dinh III Bảo Đại", "needles": ["dinh iii bao dai"], "wiki_queries": ["Dinh III Bảo Đại", "Bao Dai Summer Palace Da Lat"]},
    {"idx": 11, "zone": "dalat_core", "tier": "hard_7_8", "name": "Núi Lang Biang", "needles": ["nui lang biang"], "wiki_queries": ["Lang Biang", "Núi Langbiang"]},
    {"idx": 12, "zone": "baoloc_core", "tier": "hard_7_8", "name": "Thác Đambri", "needles": ["thac dambri"], "wiki_queries": ["Thác Đambri", "Thác Đam Bri", "Dambri Waterfall"]},
    {"idx": 13, "zone": "baoloc_core", "tier": "very_hard_9_10", "name": "Bia chiến thắng Đèo Bảo Lộc", "needles": ["deo bao loc"], "wiki_queries": ["Đèo Bảo Lộc", "Bao Loc Pass"]},
    {"idx": 14, "zone": "baoloc_core", "tier": "hard_7_8", "name": "Chợ Bảo Lộc", "needles": ["cho bao loc"], "wiki_queries": ["Chợ Bảo Lộc", "Bao Loc"]},
    {"idx": 15, "zone": "dalat_core", "tier": "hard_7_8", "name": "Biệt Thự Hằng Nga", "needles": ["biet thu hang nga", "crazy house"], "wiki_queries": ["Crazy House Da Lat", "Biệt thự Hằng Nga", "Hang Nga Guesthouse"]},
    {"idx": 16, "zone": "ql20_corridor_landmarks", "tier": "hard_7_8", "name": "Thác Pongour", "needles": ["thac pongour"], "wiki_queries": ["Thác Pongour", "Pongour Waterfall"]},
    {"idx": 17, "zone": "ql20_corridor_landmarks", "tier": "hard_7_8", "name": "Thác Voi", "needles": ["thac voi"], "wiki_queries": ["Thác Voi Lâm Hà", "Elephant Falls Lam Dong", "Thác Voi Nam Ban"]},
    {"idx": 18, "zone": "ql20_corridor_landmarks", "tier": "very_hard_9_10", "name": "Đèo Prenn", "needles": ["deo prenn"], "wiki_queries": ["Đèo Prenn", "Prenn Pass"]},
    {"idx": 19, "zone": "ql20_corridor_landmarks", "tier": "very_hard_9_10", "name": "Đèo D'Ran", "needles": ["deo d ran"], "wiki_queries": ["Đèo D'Ran", "Dran Pass", "Don Duong Lam Dong"]},
    {"idx": 20, "zone": "dalat_core", "tier": "very_hard_9_10", "name": "Vườn hoa thành phố Đà Lạt", "needles": ["vuon hoa thanh pho da lat"], "wiki_queries": ["Vườn hoa Đà Lạt", "Dalat Flower Garden"]},
]


def resolve_lamdong_hard20_pois(poi_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    for spec in LAMDONG_HARD20_SPECS:
        matched = None
        for needle in spec["needles"]:
            cands = [r for r in poi_records if needle in normalize_vn_text(r.get("name") or "")]
            if cands:
                cands.sort(
                    key=lambda r: (
                        0 if normalize_vn_text(r["name"]) == needle else 1,
                        0 if str(r.get("source_dataset") or "").startswith("osm_overpass") else 1,
                        len(r["name"]),
                    )
                )
                matched = cands[0]
                break
        if matched is None:
            raise RuntimeError(f"Lam Dong Hard-20 POI missing from combined catalog: {spec['name']}")
        resolved.append({
            **spec,
            "poi_id": matched["poi_id"],
            "poi_name": matched["name"],
            "category": matched["category"],
            "lat": float(matched["lat"]),
            "lon": float(matched["lon"]),
            "source_dataset": matched.get("source_dataset"),
        })
    return resolved


def _fetch_kartaview_near(lat: float, lon: float, delta: float = 0.0045) -> List[Tuple[float, Dict[str, Any]]]:
    params = urllib.parse.urlencode({
        "nwLat": round(lat + delta, 6),
        "nwLng": round(lon - delta, 6),
        "seLat": round(lat - delta, 6),
        "seLng": round(lon + delta, 6),
        "join": "sequence",
        "itemsPerPage": 20,
    })
    url = f"https://api.kartaview.org/2.0/photo/?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if (data.get("status") or {}).get("apiCode") != 600:
            return []
        items = (data.get("result") or {}).get("data") or []
        with_dist = []
        for kv in items:
            try:
                d_m = haversine_distance((lat, lon), (float(kv.get("lat") or lat), float(kv.get("lng") or lon))) * 1000.0
            except Exception:
                d_m = 9999.0
            with_dist.append((d_m, kv))
        with_dist.sort(key=lambda x: x[0])
        return with_dist[:12]
    except Exception:
        return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Benchmark B-LD (Hard-20 Lam Dong Eval Manifest)")
    parser.add_argument("--out-dir", default=os.path.abspath(os.path.join(ROOT_DIR, "..", "eval_images", "lamdong_hard20_eval")))
    parser.add_argument("--max-per-loc", type=int, default=2)
    args = parser.parse_args()

    region_cfg = load_region_config("lamdong", root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, region_cfg)
    poi_records = load_hcmc_combined_pois(paths["osm_pois_jsonl"], paths["catalog_subset_jsonl"], exclude_street_bridge_noise=True)
    resolved = resolve_lamdong_hard20_pois(poi_records)
    print(f"[LamDong Hard-20 POIs Resolved] {len(resolved)}/20 confirmed in local catalog.")

    with open(os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"), "r", encoding="utf-8") as f:
        allowed_lic = {x.strip().lower() for x in json.load(f)["wikimedia"]["license_whitelist"]}

    excluded_titles, excluded_urls = load_excluded_eval_titles_and_urls(ROOT_DIR)
    mly_token = load_env_token("MAPILLARY_TOKEN", ROOT_DIR)

    manifest_csv = os.path.join(ROOT_DIR, "docs", "places365", "eval_manifest_lamdong_hard20.csv")
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    for stale in os.listdir(img_dir):
        if stale.lower().endswith((".jpg", ".jpeg", ".png")):
            os.remove(os.path.join(img_dir, stale))

    manifest_rows: List[Dict[str, Any]] = []
    seen_sha: Set[str] = set()
    seen_dhash: List[str] = []
    img_counter = 0

    reader = easyocr.Reader(["vi", "en"], gpu=False, verbose=False)

    def _save_eval_image(
        clean_bytes: bytes,
        im: Image.Image,
        sha: str,
        dh: str,
        item: Dict[str, Any],
        gt_lat: float,
        gt_lon: float,
        source_note: str,
    ) -> None:
        nonlocal img_counter, saved_here
        ocr_im = im.copy()
        ocr_im.thumbnail((960, 960))
        ocr_res = reader.readtext(np.array(ocr_im))
        ocr_txt = " ".join(x[1] for x in ocr_res if len(x) >= 3 and x[2] >= 0.45).strip()
        has_txt = len(normalize_vn_text(ocr_txt)) >= 5

        img_counter += 1
        uid = f"LD20_{img_counter:03d}"
        rel_path = f"images/{uid}.jpg"
        with open(os.path.join(args.out_dir, rel_path), "wb") as fout:
            fout.write(clean_bytes)

        manifest_rows.append({
            "eval_id": uid,
            "hard20_idx": item["idx"],
            "zone": item["zone"],
            "tier": item["tier"],
            "file_reference": rel_path,
            "known_poi_id": item["poi_id"],
            "poi_name_ref": item["poi_name"],
            "gt_category": item["category"],
            "gt_lat": gt_lat,
            "gt_lon": gt_lon,
            "has_readable_text": str(has_txt).lower(),
            "ocr_probe_sample": ocr_txt[:120],
            "source_note": source_note,
            "sha256": sha,
            "dhash": dh,
        })
        saved_here += 1

    for item in resolved:
        saved_here = 0
        used_seqs_here: Set[str] = set()

        # 1) Wikimedia Commons (geo-verified + exact phrase search, no overlap with existing eval URLs)
        hits = search_clean_wikimedia_for_hard20(
            queries=item["wiki_queries"],
            needles=item["needles"],
            lat=item["lat"],
            lon=item["lon"],
            allowed_lic=allowed_lic,
            excluded_titles=excluded_titles,
            excluded_urls=excluded_urls,
            max_results=8,
        )
        time.sleep(0.35)
        for h in hits:
            if saved_here >= args.max_per_loc:
                break
            dl = _download_clean_jpeg(h["image_url"])
            if not dl:
                continue
            clean_bytes, im = dl
            sha = hashlib.sha256(clean_bytes).hexdigest()
            dh = compute_dhash(im)
            if sha in seen_sha or any(hamming_hex(dh, x) <= 4 for x in seen_dhash):
                continue
            seen_sha.add(sha)
            seen_dhash.append(dh)
            excluded_urls.add(h["image_url"])
            src_tag = f"wikimedia_geo:{h['license']}" if h["geo_verified"] else f"wikimedia_title:{h['license']}"
            _save_eval_image(clean_bytes, im, sha, dh, item, item["lat"], item["lon"], src_tag)

        # 2) Mapillary within 1.2km (prefer distinct sequence_ids & closest coordinates)
        if saved_here < args.max_per_loc and mly_token:
            d = 0.011
            mly_items = fetch_mapillary_bbox(
                token=mly_token,
                south=item["lat"] - d,
                west=item["lon"] - d,
                north=item["lat"] + d,
                east=item["lon"] + d,
                fields="id,sequence,computed_geometry,geometry,is_pano,thumb_1024_url",
                limit=1500,
                max_pages=1,
            )
            ranked_mly: List[Tuple[float, str, str, float, float]] = []
            for it in mly_items:
                if it.get("is_pano"):
                    continue
                seq_raw = it.get("sequence")
                seq_id = str(seq_raw.get("id") if isinstance(seq_raw, dict) else (seq_raw or "")).strip()
                u = str(it.get("thumb_1024_url") or "").strip()
                if not u or u in excluded_urls:
                    continue
                coords = ((it.get("computed_geometry") or it.get("geometry") or {}).get("coordinates")) or [item["lon"], item["lat"]]
                mlat, mlon = float(coords[1]), float(coords[0])
                d_m = haversine_distance((item["lat"], item["lon"]), (mlat, mlon)) * 1000.0
                if d_m <= 1200.0:
                    ranked_mly.append((d_m, seq_id, u, mlat, mlon))
            ranked_mly.sort(key=lambda x: x[0])
            for allow_same_seq in (False, True):
                for d_m, seq_id, u, mlat, mlon in ranked_mly:
                    if saved_here >= args.max_per_loc:
                        break
                    if not allow_same_seq and seq_id and seq_id in used_seqs_here:
                        continue
                    dl = _download_clean_jpeg(u)
                    if not dl:
                        continue
                    clean_bytes, im = dl
                    sha = hashlib.sha256(clean_bytes).hexdigest()
                    dh = compute_dhash(im)
                    if sha in seen_sha or any(hamming_hex(dh, x) <= 4 for x in seen_dhash):
                        continue
                    seen_sha.add(sha)
                    seen_dhash.append(dh)
                    excluded_urls.add(u)
                    if seq_id:
                        used_seqs_here.add(seq_id)
                    _save_eval_image(clean_bytes, im, sha, dh, item, mlat, mlon, f"mapillary_seq:{seq_id}:{int(round(d_m))}m")

        # 3) KartaView fallback within 1.2km
        if saved_here < args.max_per_loc:
            kv_items = _fetch_kartaview_near(item["lat"], item["lon"], delta=0.011)[:6]
            for allow_same_seq in (False, True):
                for d_m, kv in kv_items:
                    if saved_here >= args.max_per_loc:
                        break
                    kv_seq = str((kv.get("sequence") or {}).get("id") or kv.get("sequenceId") or kv.get("sequence_id") or "").strip()
                    if not allow_same_seq and kv_seq and kv_seq in used_seqs_here:
                        continue
                    furl = str(
                        kv.get("fileurlLTh")
                        or kv.get("imageLthUrl")
                        or kv.get("fileurlProc")
                        or kv.get("fileurlTh")
                        or kv.get("fileurl")
                        or ""
                    ).strip()
                    if not furl or furl in excluded_urls:
                        continue
                    dl = _download_clean_jpeg(furl)
                    if not dl:
                        continue
                    clean_bytes, im = dl
                    sha = hashlib.sha256(clean_bytes).hexdigest()
                    dh = compute_dhash(im)
                    if sha in seen_sha or any(hamming_hex(dh, x) <= 4 for x in seen_dhash):
                        continue
                    seen_sha.add(sha)
                    seen_dhash.append(dh)
                    excluded_urls.add(furl)
                    if kv_seq:
                        used_seqs_here.add(kv_seq)
                    kv_lat = float(kv.get("lat") or item["lat"])
                    kv_lon = float(kv.get("lng") or item["lon"])
                    _save_eval_image(clean_bytes, im, sha, dh, item, kv_lat, kv_lon, f"kartaview:{kv_seq}:{int(round(d_m))}m")

        print(f"[{item['idx']:02d}/20] {item['poi_name']} ({item['zone']}) -> saved {saved_here}/{args.max_per_loc}", flush=True)

    fieldnames = [
        "eval_id", "hard20_idx", "zone", "tier", "file_reference", "known_poi_id",
        "poi_name_ref", "gt_category", "gt_lat", "gt_lon", "has_readable_text",
        "ocr_probe_sample", "source_note", "sha256", "dhash",
    ]
    os.makedirs(os.path.dirname(manifest_csv), exist_ok=True)
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\n[LamDong Hard-20 Complete] Total images={len(manifest_rows)} | OCR text imgs={sum(1 for r in manifest_rows if r['has_readable_text']=='true')} -> {manifest_csv}")


if __name__ == "__main__":
    main()
