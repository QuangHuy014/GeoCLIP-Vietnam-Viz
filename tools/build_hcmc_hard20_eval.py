# ==============================================================================
# TOOL: Build Benchmark B (Hard-20 Real-World HCMC Locations) for V3 Ablation
# RESPONSIBILITY: Resolve exact POIs for all 20 user locations, collect 0-leakage
#                 Wikimedia / Locked-Test images, and tag has_readable_text
# ==============================================================================

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import urllib.error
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

from src.core.image_input import InvalidImageError, decode_image_bytes
from src.evaluation.poi_v2_benchmark import compute_dhash, hamming_hex
from src.gis.distance_metrics import haversine_distance
from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from tools.build_hcmc_osm_pois import normalize_vn_text
from training.collect_hcmc_mapillary_meta import fetch_mapillary_bbox
from training.collect_hcmc_poi_centric import (
    _wiki_api_json,
    is_valid_wiki_imageinfo,
    load_excluded_eval_titles_and_urls,
)
from training.hcmc_meta_utils import load_env_token

USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/)"

HARD20_SPECS: List[Dict[str, Any]] = [
    {"idx": 1, "tier": "medium_5_6", "name": "Chợ Thị Nghè", "needles": ["cho thi nghe"], "wiki_queries": ["Chợ Thị Nghè", "Cho Thi Nghe", "Thi Nghe Market"]},
    {"idx": 2, "tier": "medium_5_6", "name": "Công viên Bình Phú", "needles": ["cong vien binh phu"], "wiki_queries": ["Công viên Bình Phú", "Cong vien Binh Phu", "Binh Phu Park"]},
    {"idx": 3, "tier": "hard_7_8", "name": "Công viên Tầm Vu", "needles": ["cong vien tam vu"], "wiki_queries": ["Công viên Tầm Vu", "Cong vien Tam Vu", "Tam Vu Park"]},
    {"idx": 4, "tier": "hard_7_8", "name": "Cầu Băng Ky", "needles": ["cau bang ky"], "wiki_queries": ["Cầu Băng Ky", "Cau Bang Ky", "Bang Ky Bridge"]},
    {"idx": 5, "tier": "very_hard_9_10", "name": "Công viên Chân Cầu Bình Lợi", "needles": ["cau binh loi", "cong vien binh loi"], "wiki_queries": ["Cầu Bình Lợi", "Cau Binh Loi", "Binh Loi Bridge"]},
    {"idx": 6, "tier": "very_hard_9_10", "name": "Cầu Rạch Lăng", "needles": ["cau rach lang"], "wiki_queries": ["Cầu Rạch Lăng", "Cau Rach Lang"]},
    {"idx": 7, "tier": "hard_7_8", "name": "Chợ Cây Quéo", "needles": ["cho cay queo"], "wiki_queries": ["Chợ Cây Quéo", "Cho Cay Queo"]},
    {"idx": 8, "tier": "hard_7_8", "name": "Chợ Bàu Cát", "needles": ["cho bau cat"], "wiki_queries": ["Chợ Bàu Cát", "Cho Bau Cat"]},
    {"idx": 9, "tier": "hard_7_8", "name": "Chợ Phạm Văn Hai", "needles": ["cho pham van hai"], "wiki_queries": ["Chợ Phạm Văn Hai", "Cho Pham Van Hai"]},
    {"idx": 10, "tier": "hard_7_8", "name": "Chợ Hoàng Hoa Thám", "needles": ["cho hoang hoa tham"], "wiki_queries": ["Chợ Hoàng Hoa Thám", "Cho Hoang Hoa Tham"]},
    {"idx": 11, "tier": "hard_7_8", "name": "Công viên Làng Hoa Gò Vấp", "needles": ["cong vien lang hoa"], "wiki_queries": ["Công viên Làng Hoa", "Cong vien Lang Hoa Go Vap"]},
    {"idx": 12, "tier": "hard_7_8", "name": "Công viên Đặng Thùy Trâm", "needles": ["cong vien dang thuy tram"], "wiki_queries": ["Công viên Đặng Thùy Trâm", "Cong vien Dang Thuy Tram"]},
    {"idx": 13, "tier": "hard_7_8", "name": "Công viên Phú Lâm", "needles": ["cong vien phu lam"], "wiki_queries": ["Công viên Phú Lâm", "Cong vien Phu Lam", "Phu Lam Park"]},
    {"idx": 14, "tier": "hard_7_8", "name": "Cầu Bùi Hữu Nghĩa", "needles": ["cau bui huu nghia"], "wiki_queries": ["Cầu Bùi Hữu Nghĩa", "Cau Bui Huu Nghia"]},
    {"idx": 15, "tier": "hard_7_8", "name": "Cầu Công Lý", "needles": ["cau cong ly"], "wiki_queries": ["Cầu Công Lý", "Cau Cong Ly"]},
    {"idx": 16, "tier": "hard_7_8", "name": "Cầu Rạch Đỉa", "needles": ["cau rach dia"], "wiki_queries": ["Cầu Rạch Đỉa", "Cau Rach Dia"]},
    {"idx": 17, "tier": "hard_7_8", "name": "Tu Viện Quảng Hương Già Lam", "needles": ["gia lam"], "wiki_queries": ["Chùa Già Lam", "Chua Gia Lam", "Quang Huong Gia Lam"]},
    {"idx": 18, "tier": "hard_7_8", "name": "Đình Bình Hòa", "needles": ["dinh binh hoa"], "wiki_queries": ["Đình Bình Hòa", "Dinh Binh Hoa"]},
    {"idx": 19, "tier": "very_hard_9_10", "name": "Cư xá Thanh Đa", "needles": ["cu xa thanh da"], "wiki_queries": ["Cư xá Thanh Đa", "Cu xa Thanh Da", "Thanh Da"]},
    {"idx": 20, "tier": "very_hard_9_10", "name": "Chung cư Cửu Long", "needles": ["chung cu cuu long"], "wiki_queries": ["Chung cư Cửu Long", "Chung cu Cuu Long"]},
]


def resolve_hard20_pois(poi_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    for spec in HARD20_SPECS:
        matched = None
        for needle in spec["needles"]:
            cands = [
                r
                for r in poi_records
                if needle in normalize_vn_text(r.get("name") or "")
            ]
            if cands:
                # Prefer OSM overpass / exact name match / landmark or park or architecture
                cands.sort(
                    key=lambda r: (
                        0 if normalize_vn_text(r["name"]) == needle else 1,
                        0 if r.get("source_dataset") == "osm_overpass_hcmc" else 1,
                        len(r["name"]),
                    )
                )
                matched = cands[0]
                break
        if matched is None:
            raise RuntimeError(f"Hard-20 POI missing from HCMC combined catalog: {spec['name']}")
        resolved.append(
            {
                **spec,
                "poi_id": matched["poi_id"],
                "poi_name": matched["name"],
                "category": matched["category"],
                "lat": float(matched["lat"]),
                "lon": float(matched["lon"]),
                "source_dataset": matched.get("source_dataset"),
            }
        )
    return resolved


_BAD_WIKI_TOKENS = (
    "election", "mapchart", "bản đồ", "ban do", "sơ đồ", "so do", "document",
    "manuscript", "letter", "archive", "phúc trình", "phuc trinh", "scan",
    "chart", "diagram", "logo", "coat of arms", "flag of", "seal of",
)


def _is_relevant_wiki_title(title: str, needles: List[str], geo_verified: bool) -> bool:
    t_norm = normalize_vn_text(title)
    if any(bad in t_norm or bad in title.lower() for bad in _BAD_WIKI_TOKENS):
        return False
    if geo_verified:
        return True
    return any(n in t_norm for n in needles)


def search_clean_wikimedia_for_hard20(
    queries: List[str],
    needles: List[str],
    lat: float,
    lon: float,
    allowed_lic: Set[str],
    excluded_titles: Set[str],
    excluded_urls: Set[str],
    max_results: int = 4,
) -> List[Dict[str, Any]]:
    candidates: Dict[str, Tuple[bool, float]] = {}  # title -> (geo_verified, dist_m)

    # 1) GeoSearch Commons within 450m (real geo-tagged photos of this exact place)
    try:
        geo_res = _wiki_api_json(
            {
                "action": "query",
                "list": "geosearch",
                "gsnamespace": 6,
                "gscoord": f"{lat}|{lon}",
                "gsradius": 450,
                "gslimit": 15,
                "format": "json",
            }
        )
        for gh in (geo_res.get("query") or {}).get("geosearch") or []:
            t = str(gh.get("title") or "").strip()
            if not t or t.lower() in excluded_titles:
                continue
            if _is_relevant_wiki_title(t, needles, geo_verified=True):
                candidates[t] = (True, float(gh.get("dist") or 0.0))
    except Exception:
        pass

    # 2) Exact quoted title/phrase search (only accept if title matches needle cleanly)
    for q in queries[:2]:
        try:
            s_res = _wiki_api_json(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": f'filetype:bitmap "{q}"',
                    "srnamespace": 6,
                    "srlimit": 12,
                    "format": "json",
                }
            )
            for sh in (s_res.get("query") or {}).get("search") or []:
                t = str(sh.get("title") or "").strip()
                if not t or t.lower() in excluded_titles or t in candidates:
                    continue
                if _is_relevant_wiki_title(t, needles, geo_verified=False):
                    candidates[t] = (False, 9999.0)
        except Exception:
            pass

    if not candidates:
        return []

    ordered_titles = [
        t for t, _ in sorted(candidates.items(), key=lambda kv: (0 if kv[1][0] else 1, kv[1][1]))
    ][:15]
    info_res = _wiki_api_json(
        {
            "action": "query",
            "titles": "|".join(ordered_titles),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1024,
            "format": "json",
        }
    )
    pages = (info_res.get("query") or {}).get("pages") or {}
    out: List[Dict[str, Any]] = []
    # Re-order returned pages to preserve geo-verified preference
    page_by_title = {
        str(p.get("title") or ""): (pid_str, p)
        for pid_str, p in pages.items()
        if int(pid_str) > 0
    }
    for title in ordered_titles:
        if title not in page_by_title:
            continue
        pid_str, page = page_by_title[title]
        if title.strip().lower() in excluded_titles:
            continue
        ii_list = page.get("imageinfo") or []
        if not ii_list:
            continue
        info = ii_list[0]
        desc_url = str(info.get("descriptionurl") or "").strip()
        if desc_url in excluded_urls:
            continue
        ok, lic, author = is_valid_wiki_imageinfo(title, info, allowed_lic)
        if not ok:
            continue
        w = int(info.get("thumbwidth") or info.get("width") or 0)
        h = int(info.get("thumbheight") or info.get("height") or 0)
        if w < 320 or h < 240:
            continue
        dl_url = str(info.get("thumburl") or info.get("url") or "").strip()
        if not dl_url:
            continue
        geo_flag, dist_m = candidates[title]
        out.append(
            {
                "pageid": str(pid_str),
                "title": title,
                "image_url": dl_url,
                "license": lic,
                "author": author,
                "width": w,
                "height": h,
                "geo_verified": geo_flag,
                "dist_m": dist_m,
            }
        )
        if len(out) >= max_results:
            break
    return out


def _download_clean_jpeg(url: str, timeout: int = 8) -> Optional[Tuple[bytes, Image.Image]]:
    for attempt in range(2):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            im = decode_image_bytes(raw)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            return buf.getvalue(), im
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
        except (InvalidImageError, Exception):
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Benchmark B (Hard-20 HCMC Eval Manifest)")
    parser.add_argument("--out-dir", default=os.path.abspath(os.path.join(ROOT_DIR, "..", "eval_images", "hcmc_hard20_eval")))
    parser.add_argument("--max-per-loc", type=int, default=2)
    parser.add_argument("--fill-missing", action="store_true", help="Keep existing manifest rows and only fill locations with fewer than --max-per-loc images")
    args = parser.parse_args()

    osm_path = os.path.join(ROOT_DIR, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
    sub_path = os.path.join(ROOT_DIR, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
    poi_records = load_hcmc_combined_pois(osm_path, sub_path)
    resolved = resolve_hard20_pois(poi_records)
    print(f"[Hard-20 POIs Resolved] {len(resolved)}/20 confirmed in local catalog.")

    with open(os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    allowed_lic = {x.strip().lower() for x in cfg["wikimedia"]["license_whitelist"]}

    # Exclude all URLs & sequences used in train/val or existing eval sets
    excluded_titles, excluded_urls = load_excluded_eval_titles_and_urls(ROOT_DIR)
    train_val_seqs: Set[str] = set()
    for m_fname in ("hcmc_train_meta.csv", "hcmc_val_meta.csv"):
        mp = os.path.join(ROOT_DIR, "training", "data_meta", m_fname)
        if os.path.exists(mp):
            with open(mp, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("image_url"):
                        excluded_urls.add(row["image_url"].strip())
                    if row.get("sequence_id"):
                        train_val_seqs.add(row["sequence_id"].strip())

    # Locked test Mapillary rows (0 sequence overlap with train/val) + live KartaView / Mapillary fallback
    locked_test_rows: List[Dict[str, str]] = []
    test_csv = os.path.join(ROOT_DIR, "training", "data_meta", "hcmc_test_meta.csv")
    if os.path.exists(test_csv):
        with open(test_csv, "r", encoding="utf-8", newline="") as f:
            locked_test_rows = list(csv.DictReader(f))
    mly_token = load_env_token("MAPILLARY_TOKEN", ROOT_DIR)

    def _fetch_kartaview_near(lat: float, lon: float, delta: float = 0.0032) -> List[Tuple[float, Dict[str, Any]]]:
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
        uid = f"H20_{img_counter:03d}"
        rel_path = f"images/{uid}.jpg"
        with open(os.path.join(args.out_dir, rel_path), "wb") as fout:
            fout.write(clean_bytes)

        manifest_rows.append(
            {
                "eval_id": uid,
                "hard20_idx": item["idx"],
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
            }
        )
        saved_here += 1

    manifest_csv = os.path.join(ROOT_DIR, "docs", "places365", "eval_manifest_hcmc_hard20.csv")
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    img_dir = os.path.join(args.out_dir, "images")

    manifest_rows: List[Dict[str, Any]] = []
    seen_sha: Set[str] = set()
    seen_dhash: List[str] = []
    img_counter = 0
    existing_counts: Dict[int, int] = {}

    if args.fill_missing and os.path.exists(manifest_csv):
        with open(manifest_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row_copy = dict(row)
                row_copy["hard20_idx"] = int(row_copy["hard20_idx"])
                manifest_rows.append(row_copy)
                seen_sha.add(row_copy["sha256"])
                seen_dhash.append(row_copy["dhash"])
                existing_counts[row_copy["hard20_idx"]] = existing_counts.get(row_copy["hard20_idx"], 0) + 1
                try:
                    num = int(str(row_copy["eval_id"]).split("_")[-1])
                    img_counter = max(img_counter, num)
                except Exception:
                    pass
    else:
        # Clean any stale unindexed images before writing fresh deterministic H20_001.. manifest
        for stale in os.listdir(img_dir):
            if stale.lower().endswith((".jpg", ".jpeg", ".png")):
                os.remove(os.path.join(img_dir, stale))

    reader = easyocr.Reader(["vi", "en"], gpu=False, verbose=False)

    for item in resolved:
        saved_here = existing_counts.get(item["idx"], 0)
        if saved_here >= args.max_per_loc:
            print(f"[{item['idx']:02d}/20] {item['name']} -> already has {saved_here}/{args.max_per_loc} images", flush=True)
            continue
        used_seqs_here: Set[str] = set()

        # 1) Try Geo-Verified + Clean Exact Wikimedia first
        hits = search_clean_wikimedia_for_hard20(
            queries=item["wiki_queries"],
            needles=item["needles"],
            lat=item["lat"],
            lon=item["lon"],
            allowed_lic=allowed_lic,
            excluded_titles=excluded_titles,
            excluded_urls=excluded_urls,
            max_results=6,
        )
        time.sleep(0.5)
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

        # 2) Fallback to locked Mapillary Test split within 350m (0 train/val leakage)
        if saved_here < args.max_per_loc and locked_test_rows:
            near_test = []
            for r in locked_test_rows:
                d_m = haversine_distance((item["lat"], item["lon"]), (float(r["lat"]), float(r["lon"]))) * 1000.0
                if d_m <= 350.0 and r["image_url"] not in excluded_urls:
                    near_test.append((d_m, r))
            near_test.sort(key=lambda x: x[0])
            for d_m, r in near_test:
                if saved_here >= args.max_per_loc:
                    break
                seq = (r.get("sequence_id") or "").strip()
                if seq and seq in used_seqs_here and len(near_test) > 2:
                    continue
                dl = _download_clean_jpeg(r["image_url"])
                if not dl:
                    continue
                clean_bytes, im = dl
                sha = hashlib.sha256(clean_bytes).hexdigest()
                dh = compute_dhash(im)
                if sha in seen_sha or any(hamming_hex(dh, x) <= 4 for x in seen_dhash):
                    continue
                seen_sha.add(sha)
                seen_dhash.append(dh)
                excluded_urls.add(r["image_url"])
                if seq:
                    used_seqs_here.add(seq)
                _save_eval_image(clean_bytes, im, sha, dh, item, float(r["lat"]), float(r["lon"]), f"locked_test:{r['source']}:{int(round(d_m))}m")

        # 3) Fallback to Mapillary unseen sequences within 500m (prefer distinct sequence & closest)
        if saved_here < args.max_per_loc and mly_token:
            d = 0.0046
            mly_items = fetch_mapillary_bbox(
                token=mly_token,
                south=item["lat"] - d,
                west=item["lon"] - d,
                north=item["lat"] + d,
                east=item["lon"] + d,
                fields="id,sequence,computed_geometry,geometry,is_pano,thumb_1024_url",
                limit=2000,
                max_pages=1,
            )
            ranked_mly: List[Tuple[float, str, str, float, float]] = []
            for it in mly_items:
                if it.get("is_pano"):
                    continue
                seq_raw = it.get("sequence")
                seq_id = str(seq_raw.get("id") if isinstance(seq_raw, dict) else (seq_raw or "")).strip()
                if seq_id and seq_id in train_val_seqs:
                    continue
                u = str(it.get("thumb_1024_url") or "").strip()
                if not u or u in excluded_urls:
                    continue
                coords = ((it.get("computed_geometry") or it.get("geometry") or {}).get("coordinates")) or [item["lon"], item["lat"]]
                mlat, mlon = float(coords[1]), float(coords[0])
                d_m = haversine_distance((item["lat"], item["lon"]), (mlat, mlon)) * 1000.0
                if d_m <= 500.0:
                    ranked_mly.append((d_m, seq_id, u, mlat, mlon))
            ranked_mly.sort(key=lambda x: x[0])
            # Pass 1: distinct sequences; Pass 2: allow same sequence if still needed
            for allow_same_seq in (False, True):
                for d_m, seq_id, u, mlat, mlon in ranked_mly:
                    if saved_here >= args.max_per_loc:
                        break
                    if not allow_same_seq and seq_id and seq_id in used_seqs_here:
                        continue
                    if u in excluded_urls:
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

        # 4) Fallback to KartaView (GrabMaps) near location if still < max_per_loc
        if saved_here < args.max_per_loc:
            kv_items = _fetch_kartaview_near(item["lat"], item["lon"], delta=0.0038)[:5]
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
                        or kv.get("imageProcUrl")
                        or kv.get("fileurl")
                        or kv.get("th_name")
                        or ""
                    ).strip()
                    if not furl:
                        continue
                    furl = furl.replace("{{sizeprefix}}", "lth")
                    if not furl.startswith("http"):
                        furl = f"https://kartaview.org/{furl.lstrip('/')}"
                    if furl in excluded_urls or "storage13.openstreetcam.org" in furl:
                        continue
                    dl = _download_clean_jpeg(furl, timeout=4)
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
                    _save_eval_image(clean_bytes, im, sha, dh, item, kv_lat, kv_lon, f"kartaview_seq:{kv_seq}:{int(round(d_m))}m")

        print(f"[{item['idx']:02d}/20] {item['name']} -> saved {saved_here}/{args.max_per_loc} images", flush=True)

    manifest_rows.sort(key=lambda r: (int(r["hard20_idx"]), str(r["eval_id"])))
    fields = [
        "eval_id", "hard20_idx", "tier", "file_reference", "known_poi_id",
        "poi_name_ref", "gt_category", "gt_lat", "gt_lon",
        "has_readable_text", "ocr_probe_sample", "source_note", "sha256", "dhash",
    ]
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest_rows)

    print(
        f"[Hard-20 Manifest Complete] total_images={len(manifest_rows)} | "
        f"covered_locs={len({r['hard20_idx'] for r in manifest_rows})}/20 -> {manifest_csv}"
    )


if __name__ == "__main__":
    main()
