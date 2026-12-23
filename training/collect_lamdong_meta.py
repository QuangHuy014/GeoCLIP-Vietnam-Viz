# ==============================================================================
# MODULE: Multi-Zone Metadata Collector for Lam Dong (Stage LD-2)
# RESPONSIBILITY: Collect Mapillary v4 + KartaView + Wikimedia Commons + Anchor
#                 metadata URLs across 3 Lam Dong zones (Dalat, Bao Loc, QL20)
#                 with 0 .jpg files saved on local disk and strict leakage guards.
# ==============================================================================

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from src.retrieval.region_config import load_region_config, resolve_region_paths
from training.collect_hcmc_kartaview_meta import fetch_kartaview_bbox, parse_kartaview_item
from training.collect_hcmc_mapillary_meta import fetch_mapillary_bbox, parse_mapillary_item
from training.collect_hcmc_poi_centric import (
    POI_META_FIELDS,
    load_excluded_eval_titles_and_urls,
    search_wikimedia_for_anchor,
)
from training.collect_hcmc_wikimedia_meta import _wiki_api_json, generate_coord_grid, is_valid_wiki_imageinfo
from training.hcmc_meta_utils import (
    META_FIELDS,
    compute_balance_cell_id,
    generate_bbox_grid,
    load_env_token,
    read_meta_csv,
    spatial_balance_records,
    write_meta_csv,
)


def build_lamdong_crawl_cells(
    region_cfg: Dict[str, Any],
    anchors: List[Dict[str, Any]],
    corridor_pois: List[Dict[str, Any]],
    urban_step_deg: float = 0.025,
) -> Dict[str, List[Tuple[float, float, float, float]]]:
    """
    Build Multi-Zone adaptive grid:
      - Dense uniform bbox tiles over Zone A (Dalat) and Zone B (Bao Loc)
      - POI-centric 2.6km x 2.6km micro-tiles for Zone C (QL20 corridor, waterfalls, passes) & all Anchors
    """
    dalat_cells: List[Tuple[float, float, float, float]] = []
    baoloc_cells: List[Tuple[float, float, float, float]] = []
    corridor_cells: List[Tuple[float, float, float, float]] = []

    bounds = region_cfg["bounds"]
    lat_min, lat_max = float(bounds["lat_min"]), float(bounds["lat_max"])
    lon_min, lon_max = float(bounds["lon_min"]), float(bounds["lon_max"])

    zone_boxes = []
    for z in region_cfg.get("zones") or ():
        if z.get("mode") == "poi_centric_corridor":
            continue
        zb = {
            "lat_min": float(z["lat_min"]),
            "lat_max": float(z["lat_max"]),
            "lon_min": float(z["lon_min"]),
            "lon_max": float(z["lon_max"]),
        }
        cells = generate_bbox_grid(zb, step_deg=urban_step_deg, max_bbox_area_deg2=0.009)
        if z["zone_id"] == "dalat_core":
            dalat_cells.extend(cells)
        else:
            baoloc_cells.extend(cells)
        zone_boxes.append(zb)

    def _in_urban_zones(la: float, lo: float) -> bool:
        return any(zb["lat_min"] <= la <= zb["lat_max"] and zb["lon_min"] <= lo <= zb["lon_max"] for zb in zone_boxes)

    # Deduplicate 0.015 deg grid tiles around outer corridor POIs and Anchors
    seen_center_keys: Set[Tuple[int, int]] = set()
    half = 0.014
    for p in list(anchors) + list(corridor_pois):
        la, lo = float(p["lat"]), float(p["lon"])
        if not (lat_min <= la <= lat_max and lon_min <= lo <= lon_max):
            continue
        if _in_urban_zones(la, lo):
            continue
        ck = (int(round(la / 0.015)), int(round(lo / 0.015)))
        if ck in seen_center_keys:
            continue
        seen_center_keys.add(ck)
        s = max(lat_min, round(la - half, 6))
        n = min(lat_max, round(la + half, 6))
        w = max(lon_min, round(lo - half, 6))
        e = min(lon_max, round(lo + half, 6))
        if (n - s) * (e - w) <= 0.009:
            corridor_cells.append((s, w, n, e))

    all_cells = dalat_cells + baoloc_cells + corridor_cells
    return {
        "dalat_core": dalat_cells,
        "baoloc_core": baoloc_cells,
        "ql20_corridor": corridor_cells,
        "all": all_cells,
    }


def collect_mapillary_lamdong(
    region_cfg: Dict[str, Any],
    cells: List[Tuple[float, float, float, float]],
    out_dir: str,
    token: str,
    workers: int = 8,
    resume: bool = True,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    raw_csv = os.path.join(out_dir, "lamdong_mapillary_raw.csv")
    bal_csv = os.path.join(out_dir, "lamdong_mapillary_meta.csv")
    done_json = os.path.join(out_dir, "lamdong_mapillary_done_cells.json")

    bounds = region_cfg["bounds"]
    mly_cfg = (region_cfg.get("training") or {}).get("mapillary") or {}
    bal_deg = float(mly_cfg.get("balance_cell_deg", 0.001))
    reject_pano = bool(mly_cfg.get("reject_is_pano", True))
    limit = int(mly_cfg.get("limit_per_cell", 500))
    max_per_cell = int(mly_cfg.get("max_per_balance_cell", 12))
    angle_bins = int(mly_cfg.get("angle_bins", 4))
    target_total = int(mly_cfg.get("target_total_images", 20000))
    fields = "id,sequence,computed_geometry,geometry,compass_angle,captured_at,is_pano,thumb_1024_url,thumb_2048_url"

    raw_rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    done_cells: Set[str] = set()
    if resume:
        for r in read_meta_csv(raw_csv):
            raw_rows.append(r)
            seen_ids.add(str(r["source_image_id"]))
        if os.path.exists(done_json):
            with open(done_json, "r", encoding="utf-8") as f:
                done_cells = set(json.load(f))

    pending = [c for c in cells if f"{c[0]:.6f},{c[1]:.6f},{c[2]:.6f},{c[3]:.6f}" not in done_cells]
    lock = threading.Lock()
    print(f"[LamDong Mapillary] total_cells={len(cells)} | pending={len(pending)} | existing_raw={len(raw_rows)}", flush=True)

    def _worker(cell: Tuple[float, float, float, float]) -> Tuple[str, List[Dict[str, Any]]]:
        s, w, n, e = cell
        ck = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
        items = fetch_mapillary_bbox(token=token, south=s, west=w, north=n, east=e, fields=fields, limit=limit, max_pages=2)
        parsed_list = []
        for it in items:
            p = parse_mapillary_item(it, bounds=bounds, balance_cell_deg=bal_deg, reject_is_pano=reject_pano)
            if p:
                parsed_list.append(p)
        return ck, parsed_list

    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_worker, c): c for c in pending}
        for fut in as_completed(futs):
            ck, parsed_list = fut.result()
            with lock:
                for p in parsed_list:
                    if p["source_image_id"] not in seen_ids:
                        seen_ids.add(p["source_image_id"])
                        raw_rows.append(p)
                done_cells.add(ck)
                completed += 1
                if completed % 30 == 0 or completed == len(pending):
                    write_meta_csv(raw_csv, raw_rows)
                    with open(done_json, "w", encoding="utf-8") as df:
                        json.dump(sorted(done_cells), df)
                    print(f"[LamDong Mapillary] {completed}/{len(pending)} pending done | raw_total={len(raw_rows)}", flush=True)

    write_meta_csv(raw_csv, raw_rows)
    with open(done_json, "w", encoding="utf-8") as df:
        json.dump(sorted(done_cells), df)

    balanced = spatial_balance_records(
        raw_rows,
        max_per_cell=max_per_cell,
        angle_bins=angle_bins,
        target_total=target_total,
        seed=42,
    )
    write_meta_csv(bal_csv, balanced)
    print(f"[LamDong Mapillary Done] raw={len(raw_rows)} -> balanced={len(balanced)} -> {bal_csv}", flush=True)
    return {"raw": len(raw_rows), "balanced": len(balanced), "csv": bal_csv}


def collect_kartaview_lamdong(
    region_cfg: Dict[str, Any],
    cells: List[Tuple[float, float, float, float]],
    out_dir: str,
    workers: int = 6,
    resume: bool = True,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    raw_csv = os.path.join(out_dir, "lamdong_kartaview_raw.csv")
    bal_csv = os.path.join(out_dir, "lamdong_kartaview_meta.csv")
    done_json = os.path.join(out_dir, "lamdong_kartaview_done_cells.json")

    bounds = region_cfg["bounds"]
    bal_deg = 0.001
    raw_rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    done_cells: Set[str] = set()
    if resume:
        for r in read_meta_csv(raw_csv):
            raw_rows.append(r)
            seen_ids.add(str(r["source_image_id"]))
        if os.path.exists(done_json):
            with open(done_json, "r", encoding="utf-8") as f:
                done_cells = set(json.load(f))

    pending = [c for c in cells if f"{c[0]:.6f},{c[1]:.6f},{c[2]:.6f},{c[3]:.6f}" not in done_cells]
    lock = threading.Lock()
    print(f"[LamDong KartaView] total_cells={len(cells)} | pending={len(pending)} | existing_raw={len(raw_rows)}", flush=True)

    def _worker(cell: Tuple[float, float, float, float]) -> Tuple[str, List[Dict[str, Any]]]:
        s, w, n, e = cell
        ck = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
        items = fetch_kartaview_bbox(south=s, west=w, north=n, east=e, items_per_page=100, max_pages=2)
        parsed = []
        for it in items:
            p = parse_kartaview_item(it, bounds=bounds, balance_cell_deg=bal_deg)
            if p:
                parsed.append(p)
        return ck, parsed

    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_worker, c): c for c in pending}
        for fut in as_completed(futs):
            ck, parsed = fut.result()
            with lock:
                for p in parsed:
                    if p["source_image_id"] not in seen_ids:
                        seen_ids.add(p["source_image_id"])
                        raw_rows.append(p)
                done_cells.add(ck)
                completed += 1
                if completed % 40 == 0 or completed == len(pending):
                    write_meta_csv(raw_csv, raw_rows)
                    with open(done_json, "w", encoding="utf-8") as df:
                        json.dump(sorted(done_cells), df)
                    print(f"[LamDong KartaView] {completed}/{len(pending)} pending done | raw_total={len(raw_rows)}", flush=True)

    write_meta_csv(raw_csv, raw_rows)
    with open(done_json, "w", encoding="utf-8") as df:
        json.dump(sorted(done_cells), df)

    balanced = spatial_balance_records(raw_rows, max_per_cell=10, angle_bins=4, target_total=12000, seed=42)
    write_meta_csv(bal_csv, balanced)
    print(f"[LamDong KartaView Done] raw={len(raw_rows)} -> balanced={len(balanced)} -> {bal_csv}", flush=True)
    return {"raw": len(raw_rows), "balanced": len(balanced), "csv": bal_csv}


def collect_wikimedia_and_anchors_lamdong(
    region_cfg: Dict[str, Any],
    anchors: List[Dict[str, Any]],
    corridor_pois: List[Dict[str, Any]],
    out_dir: str,
    token: str,
    allowed_lic: Set[str],
    reuse_wikimedia: bool = True,
) -> Dict[str, Any]:
    bounds = region_cfg["bounds"]
    wm_cfg = (region_cfg.get("training") or {}).get("wikimedia") or {}
    gsradius = int(wm_cfg.get("gsradius_m", 3000))
    gslimit = int(wm_cfg.get("gslimit", 50))
    target_wm = int(wm_cfg.get("target_total_images", 4500))
    bal_deg = 0.001

    excluded_titles, excluded_urls = load_excluded_eval_titles_and_urls(ROOT_DIR)
    wm_csv = os.path.join(out_dir, "lamdong_wikimedia_meta.csv")
    seen_urls: Set[str] = set()

    if reuse_wikimedia and os.path.exists(wm_csv):
        wm_bal = read_meta_csv(wm_csv)
        for r in wm_bal:
            if r.get("image_url"):
                seen_urls.add(str(r["image_url"]).strip())
        print(f"[LamDong Wikimedia] Reusing cached {len(wm_bal)} rows from {wm_csv}", flush=True)
    else:
        # Build geosearch coordinate list: 0.03 deg grid over Dalat & Bao Loc + all 80 anchors + outer corridor waterfalls/passes
        pts: List[Tuple[float, float]] = []
        for z in region_cfg.get("zones") or ():
            if z.get("mode") == "poi_centric_corridor":
                continue
            pts.extend(generate_coord_grid(z, step_deg=0.03))
        for p in list(anchors) + list(corridor_pois):
            pts.append((round(float(p["lat"]), 5), round(float(p["lon"]), 5)))

        dedup_pts: List[Tuple[float, float]] = []
        seen_pt = set()
        for la, lo in pts:
            key = (int(round(la / 0.01)), int(round(lo / 0.01)))
            if key not in seen_pt:
                seen_pt.add(key)
                dedup_pts.append((la, lo))

        geo_by_pageid: Dict[int, Dict[str, Any]] = {}
        print(f"[LamDong Wikimedia] Geosearching {len(dedup_pts)} coordinate points (radius={gsradius}m)...", flush=True)
        for idx, (la, lo) in enumerate(dedup_pts, start=1):
            res = _wiki_api_json({
                "action": "query",
                "list": "geosearch",
                "gscoord": f"{la:.5f}|{lo:.5f}",
                "gsradius": gsradius,
                "gslimit": gslimit,
                "gsnamespace": 6,
                "format": "json",
            })
            for h in (res.get("query") or {}).get("geosearch") or []:
                pid = int(h["pageid"])
                h_la, h_lo = float(h["lat"]), float(h["lon"])
                if not (bounds["lat_min"] <= h_la <= bounds["lat_max"] and bounds["lon_min"] <= h_lo <= bounds["lon_max"]):
                    continue
                if pid not in geo_by_pageid and str(h.get("title") or "").strip().lower() not in excluded_titles:
                    geo_by_pageid[pid] = {"pageid": pid, "title": h["title"], "lat": h_la, "lon": h_lo}
            if idx % 30 == 0 or idx == len(dedup_pts):
                print(f"[LamDong Wikimedia {idx}/{len(dedup_pts)}] unique_pages={len(geo_by_pageid)}", flush=True)
            time.sleep(0.15)

        all_pids = sorted(geo_by_pageid.keys())
        wm_rows: List[Dict[str, Any]] = []
        for start in range(0, len(all_pids), 25):
            batch = all_pids[start : start + 25]
            res = _wiki_api_json({
                "action": "query",
                "pageids": "|".join(str(p) for p in batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 1024,
                "format": "json",
            })
            pages = (res.get("query") or {}).get("pages") or {}
            for pid_str, page in pages.items():
                pid_i = int(pid_str)
                if pid_i <= 0 or pid_i not in geo_by_pageid:
                    continue
                base = geo_by_pageid[pid_i]
                ii = page.get("imageinfo") or []
                if not ii:
                    continue
                info = ii[0]
                ok, lic, author = is_valid_wiki_imageinfo(base["title"], info, allowed_lic)
                if not ok:
                    continue
                dl_url = str(info.get("thumburl") or info.get("url") or "").strip()
                if not dl_url or dl_url in excluded_urls or dl_url in seen_urls:
                    continue
                seen_urls.add(dl_url)
                uid = hashlib.sha256(f"wikimedia|{pid_i}".encode("utf-8")).hexdigest()[:16]
                seq_key = f"wm_{int(round(base['lat']/0.002))}_{int(round(base['lon']/0.002))}"
                wm_rows.append({
                    "record_uid": f"wm_{uid}",
                    "source": "wikimedia_geosearch",
                    "source_image_id": str(pid_i),
                    "sequence_id": seq_key,
                    "lat": round(base["lat"], 6),
                    "lon": round(base["lon"], 6),
                    "compass_angle": "",
                    "captured_at": "",
                    "width": int(info.get("thumbwidth") or info.get("width") or 0),
                    "height": int(info.get("thumbheight") or info.get("height") or 0),
                    "image_url": dl_url,
                    "license": lic,
                    "balance_cell_id": compute_balance_cell_id(base["lat"], base["lon"], bal_deg),
                    "author": author,
                })

        wm_bal = spatial_balance_records(wm_rows, max_per_cell=15, angle_bins=1, target_total=target_wm, seed=42)
        write_meta_csv(wm_csv, wm_bal)

    # Targeted Anchor Visual Centroid URLs + POI-centric micro-crawl
    print(f"[LamDong Anchors] Collecting targeted URLs for {len(anchors)} Visual Anchors...", flush=True)
    poi_rows: List[Dict[str, Any]] = []
    anchor_wiki_urls: Dict[str, Any] = {}
    seen_src: Set[Tuple[str, str]] = set()
    fields = "id,sequence,computed_geometry,geometry,compass_angle,captured_at,is_pano,thumb_1024_url,thumb_2048_url"

    for idx, anc in enumerate(anchors, start=1):
        pid = anc["poi_id"]
        la, lo = float(anc["lat"]), float(anc["lon"])
        # 1) Mapillary 450m micro-bbox
        d = 0.0042
        mly_items = fetch_mapillary_bbox(token=token, south=la-d, west=lo-d, north=la+d, east=lo+d, fields=fields, limit=120, max_pages=1)
        mly_here = []
        for it in mly_items:
            p = parse_mapillary_item(it, bounds=bounds, balance_cell_deg=bal_deg, reject_is_pano=True)
            if p and ("mapillary_v4", p["source_image_id"]) not in seen_src:
                p["anchor_poi_id"] = pid
                mly_here.append(p)
        mly_here = spatial_balance_records(mly_here, max_per_cell=15, angle_bins=4, target_total=25, seed=42 + idx)
        for p in mly_here:
            seen_src.add(("mapillary_v4", p["source_image_id"]))
            poi_rows.append(p)

        # 2) Wikimedia anchor query
        wq = str(anc.get("wiki_query") or anc["name"])
        whits = search_wikimedia_for_anchor(
            query=wq,
            lat=la,
            lon=lo,
            allowed_lic=allowed_lic,
            excluded_titles=excluded_titles,
            excluded_urls=excluded_urls,
            max_results=8,
        )
        time.sleep(0.15)
        urls_for_centroid: List[str] = []
        for wh in whits:
            urls_for_centroid.append(wh["image_url"])
            if ("wikimedia_anchor", wh["pageid"]) in seen_src or wh["image_url"] in seen_urls:
                continue
            seen_src.add(("wikimedia_anchor", wh["pageid"]))
            seen_urls.add(wh["image_url"])
            uid = hashlib.sha256(f"wm_anchor|{wh['pageid']}|{pid}".encode("utf-8")).hexdigest()[:16]
            poi_rows.append({
                "record_uid": f"wma_{uid}",
                "source": "wikimedia_anchor",
                "source_image_id": wh["pageid"],
                "sequence_id": f"wma_{pid}",
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "compass_angle": "",
                "captured_at": "",
                "width": wh["width"],
                "height": wh["height"],
                "image_url": wh["image_url"],
                "license": wh["license"],
                "balance_cell_id": compute_balance_cell_id(la, lo, bal_deg),
                "author": wh["author"],
                "anchor_poi_id": pid,
            })

        # Fallback: if anchor lacks Wikimedia hits, include up to 4 Mapillary images near it for visual centroid
        if not urls_for_centroid and mly_here:
            urls_for_centroid = [r["image_url"] for r in mly_here[:4]]

        if urls_for_centroid:
            anchor_wiki_urls[pid] = {
                "poi_id": pid,
                "name": anc["name"],
                "category": anc["category"],
                "lat": la,
                "lon": lo,
                "urls": urls_for_centroid[:8],
            }
        if idx % 20 == 0 or idx == len(anchors):
            print(f"[LamDong Anchors {idx}/{len(anchors)}] poi_rows={len(poi_rows)} | anchors_with_urls={len(anchor_wiki_urls)}", flush=True)

    poi_csv = os.path.join(out_dir, "lamdong_poi_centric_meta.csv")
    with open(poi_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=POI_META_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in poi_rows:
            writer.writerow({k: r.get(k, "") for k in POI_META_FIELDS})
    anc_json = os.path.join(out_dir, "lamdong_anchor_urls.json")
    with open(anc_json, "w", encoding="utf-8") as f:
        json.dump(anchor_wiki_urls, f, ensure_ascii=False, indent=2)

    return {
        "wikimedia_balanced": len(wm_bal),
        "poi_centric_rows": len(poi_rows),
        "anchors_with_urls": len(anchor_wiki_urls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect 3-Zone Lam Dong Metadata (0 .jpg stored locally)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    region_cfg = load_region_config("lamdong", root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, region_cfg)
    with open(paths["anchor_pois_json"], "r", encoding="utf-8") as f:
        anchors = json.load(f).get("anchors") or []

    all_pois = load_hcmc_combined_pois(paths["osm_pois_jsonl"], paths["catalog_subset_jsonl"], exclude_street_bridge_noise=True)
    corridor_pois = [p for p in all_pois if p.get("category") in ("viewpoint", "landmark", "park", "market", "religious", "museum")]
    cell_groups = build_lamdong_crawl_cells(region_cfg, anchors=anchors, corridor_pois=corridor_pois)

    token = load_env_token("MAPILLARY_TOKEN", ROOT_DIR)
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "region_id": "lamdong",
            "token_configured": bool(token),
            "dalat_cells": len(cell_groups["dalat_core"]),
            "baoloc_cells": len(cell_groups["baoloc_core"]),
            "ql20_corridor_cells": len(cell_groups["ql20_corridor"]),
            "total_cells": len(cell_groups["all"]),
            "anchors": len(anchors),
            "corridor_pois": len(corridor_pois),
        }, ensure_ascii=False, indent=2))
        return

    if not token:
        raise RuntimeError("MAPILLARY_TOKEN missing from env or .env")

    with open(os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"), "r", encoding="utf-8") as f:
        allowed_lic = {re.sub(r"\s+", " ", x.strip()).lower() for x in json.load(f)["wikimedia"]["license_whitelist"]}

    out_dir = os.path.join(ROOT_DIR, "training", "data_meta")
    res_mly = collect_mapillary_lamdong(region_cfg, cell_groups["all"], out_dir=out_dir, token=token, workers=args.workers)
    res_kv = collect_kartaview_lamdong(region_cfg, cell_groups["all"], out_dir=out_dir, workers=min(6, args.workers))
    res_wm = collect_wikimedia_and_anchors_lamdong(
        region_cfg,
        anchors=anchors,
        corridor_pois=corridor_pois,
        out_dir=out_dir,
        token=token,
        allowed_lic=allowed_lic,
    )
    print("\n=== LAMDONG LD-2 CRAWL SUMMARY ===")
    print(json.dumps({"mapillary": res_mly, "kartaview": res_kv, "wikimedia_anchors": res_wm}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
