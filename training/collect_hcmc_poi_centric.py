# ==============================================================================
# MODULE: POI-Centric Targeted Metadata Collector (GeoCLIP-HCMC v2)
# RESPONSIBILITY: Eliminate 0-image blind spots around core HCMC landmarks via
#                 Mapillary micro-bbox (440m) + Wikimedia search (0 .jpg saved)
# ==============================================================================

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from training.collect_hcmc_mapillary_meta import fetch_mapillary_bbox, parse_mapillary_item
from training.collect_hcmc_wikimedia_meta import _wiki_api_json, is_valid_wiki_imageinfo
from training.hcmc_meta_utils import (
    META_FIELDS,
    compute_balance_cell_id,
    load_env_token,
    spatial_balance_records,
)

POI_META_FIELDS = META_FIELDS + ["anchor_poi_id"]


def load_excluded_eval_titles_and_urls(root_dir: str) -> Tuple[Set[str], Set[str]]:
    """Load all eval holdout Wikimedia titles/URLs to guarantee 0% benchmark leakage."""
    parent = os.path.dirname(root_dir)
    titles: Set[str] = set()
    urls: Set[str] = set()
    for folder in ("v1_wikimedia", "p6_holdout_wikimedia", "hcmc_stage4_holdout"):
        attr = os.path.join(parent, "eval_images", folder, "attributions.csv")
        if not os.path.exists(attr):
            continue
        with open(attr, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t = (row.get("wikimedia_title") or "").strip().lower()
                u = (row.get("source_url") or "").strip()
                if t:
                    titles.add(t)
                if u:
                    urls.add(u)
    return titles, urls


def search_wikimedia_for_anchor(
    query: str,
    lat: float,
    lon: float,
    allowed_lic: Set[str],
    excluded_titles: Set[str],
    excluded_urls: Set[str],
    max_results: int = 8,
) -> List[Dict[str, Any]]:
    res = _wiki_api_json(
        {
            "action": "query",
            "list": "search",
            "srsearch": f"filetype:bitmap {query}",
            "srnamespace": 6,
            "srlimit": 20,
            "format": "json",
        }
    )
    hits = (res.get("query") or {}).get("search") or []
    titles = [h["title"] for h in hits if h.get("title") and h["title"].strip().lower() not in excluded_titles]
    if not titles:
        return []

    info_res = _wiki_api_json(
        {
            "action": "query",
            "titles": "|".join(titles[:15]),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1024,
            "format": "json",
        }
    )
    pages = (info_res.get("query") or {}).get("pages") or {}
    out: List[Dict[str, Any]] = []
    for pid_str, page in pages.items():
        if int(pid_str) <= 0:
            continue
        title = str(page.get("title") or "")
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
        dl_url = str(info.get("thumburl") or info.get("url") or "").strip()
        if not dl_url:
            continue
        out.append(
            {
                "pageid": str(pid_str),
                "title": title,
                "image_url": dl_url,
                "license": lic,
                "author": author,
                "width": int(info.get("thumbwidth") or info.get("width") or 0),
                "height": int(info.get("thumbheight") or info.get("height") or 0),
                "lat": lat,
                "lon": lon,
            }
        )
        if len(out) >= max_results:
            break
    return out


def collect_poi_centric_metadata(
    anchors_path: str,
    config_path: str,
    out_dir: str,
    token: Optional[str] = None,
    max_mly_per_anchor: int = 35,
    max_wiki_per_anchor: int = 8,
    only_priority_wiki: bool = False,
) -> Dict[str, Any]:
    with open(anchors_path, "r", encoding="utf-8") as f:
        anchors = json.load(f)["anchors"]
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    bounds = cfg["bounds"]
    mly_cfg = cfg["mapillary"]
    allowed_lic = {x.strip().lower() for x in cfg["wikimedia"]["license_whitelist"]}
    balance_deg = float(mly_cfg["balance_cell_deg"])
    excluded_titles, excluded_urls = load_excluded_eval_titles_and_urls(ROOT_DIR)

    all_rows: List[Dict[str, Any]] = []
    seen_src = set()
    anchor_wiki_urls: Dict[str, Dict[str, Any]] = {}

    mly_total = 0
    wiki_total = 0

    for idx, anc in enumerate(anchors, start=1):
        pid = anc["poi_id"]
        la = float(anc["lat"])
        lo = float(anc["lon"])
        is_prio = bool(anc.get("priority", False))

        # 1) Mapillary micro-bbox (±0.0020° ~ 440m x 440m) centered on POI
        mly_here = 0
        if token:
            s = max(float(bounds["lat_min"]), la - 0.0020)
            n = min(float(bounds["lat_max"]), la + 0.0020)
            w = max(float(bounds["lon_min"]), lo - 0.0020)
            e = min(float(bounds["lon_max"]), lo + 0.0020)
            items = fetch_mapillary_bbox(
                token=token,
                south=s,
                west=w,
                north=n,
                east=e,
                fields=str(mly_cfg["fields"]),
                limit=150,
                max_pages=1,
            )
            parsed_here = []
            for it in items:
                p = parse_mapillary_item(it, bounds=bounds, balance_cell_deg=balance_deg, reject_is_pano=True)
                if p and ("mapillary_v4", p["source_image_id"]) not in seen_src:
                    parsed_here.append(p)
            selected = spatial_balance_records(
                parsed_here,
                max_per_cell=max_mly_per_anchor,
                angle_bins=4,
                target_total=max_mly_per_anchor,
                seed=42 + idx,
            )
            for r in selected:
                seen_src.add(("mapillary_v4", r["source_image_id"]))
                r["anchor_poi_id"] = pid
                all_rows.append(r)
                mly_here += 1
                mly_total += 1
            time.sleep(0.1)

        # 2) Wikimedia Commons targeted search (priority anchors + visual anchor pool)
        wiki_here = 0
        if is_prio or not only_priority_wiki:
            w_hits = search_wikimedia_for_anchor(
                query=str(anc["wiki_query"]),
                lat=la,
                lon=lo,
                allowed_lic=allowed_lic,
                excluded_titles=excluded_titles,
                excluded_urls=excluded_urls,
                max_results=max_wiki_per_anchor if is_prio else 4,
            )
            if w_hits:
                anchor_wiki_urls[pid] = {
                    "poi_id": pid,
                    "name": anc["name"],
                    "category": anc["category"],
                    "lat": la,
                    "lon": lo,
                    "urls": [h["image_url"] for h in w_hits],
                }
            for h in w_hits:
                if ("wikimedia_anchor", h["pageid"]) in seen_src:
                    continue
                seen_src.add(("wikimedia_anchor", h["pageid"]))
                uid = hashlib.sha256(f"wm_anchor|{pid}|{h['pageid']}".encode("utf-8")).hexdigest()[:16]
                all_rows.append(
                    {
                        "record_uid": f"wma_{uid}",
                        "source": "wikimedia_anchor",
                        "source_image_id": h["pageid"],
                        "sequence_id": f"wma_seq_{pid}_{wiki_here // 2}",
                        "lat": round(la, 6),
                        "lon": round(lo, 6),
                        "compass_angle": "",
                        "captured_at": "",
                        "width": h["width"],
                        "height": h["height"],
                        "image_url": h["image_url"],
                        "license": h["license"],
                        "balance_cell_id": compute_balance_cell_id(la, lo, balance_deg),
                        "author": h["author"],
                        "anchor_poi_id": pid,
                    }
                )
                wiki_here += 1
                wiki_total += 1
            time.sleep(0.3)

        if idx % 10 == 0 or idx == len(anchors):
            print(
                f"[POI-Centric {idx}/{len(anchors)}] {anc['name']} (+mly={mly_here}, +wiki={wiki_here}) "
                f"| total_mly={mly_total}, total_wiki={wiki_total}",
                flush=True,
            )

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "hcmc_poi_centric_meta.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=POI_META_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in POI_META_FIELDS})

    anchor_urls_path = os.path.join(out_dir, "hcmc_anchor_urls.json")
    with open(anchor_urls_path, "w", encoding="utf-8") as f:
        json.dump(anchor_wiki_urls, f, ensure_ascii=False, indent=2)

    return {
        "anchors_processed": len(anchors),
        "mapillary_added": mly_total,
        "wikimedia_added": wiki_total,
        "anchors_with_wiki_urls": len(anchor_wiki_urls),
        "csv_path": csv_path,
        "anchor_urls_path": anchor_urls_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect POI-centric HCMC metadata (Mapillary micro-bbox + Wikimedia)")
    parser.add_argument("--anchors", default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_anchor_pois.json"))
    parser.add_argument("--config", default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "training", "data_meta"))
    parser.add_argument("--only-priority-wiki", action="store_true")
    args = parser.parse_args()

    token = load_env_token("MAPILLARY_TOKEN", ROOT_DIR)
    res = collect_poi_centric_metadata(
        anchors_path=args.anchors,
        config_path=args.config,
        out_dir=args.out_dir,
        token=token,
        only_priority_wiki=args.only_priority_wiki,
    )
    print("[POI-Centric Complete]", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
