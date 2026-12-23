# ==============================================================================
# MODULE: Wikimedia Commons Geosearch Metadata Collector for GeoCLIP-HCMC (Stage 1)
# RESPONSIBILITY: Fetch open-licensed geotagged HCMC landmark photo URLs (0 .jpg saved)
# ==============================================================================

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from training.hcmc_meta_utils import (
    compute_balance_cell_id,
    spatial_balance_records,
    write_meta_csv,
)

WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/) Python-urllib/3.13"
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
BAD_TITLE_KEYWORDS = (
    "logo", "icon", "map", "diagram", "flag", "coat of arms",
    "stamp", "plan", "blueprint", "svg", "chart", "locator", "screenshot",
)


def generate_coord_grid(bounds: Dict[str, float], step_deg: float = 0.025) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    lat = float(bounds["lat_min"]) + step_deg * 0.5
    while lat <= float(bounds["lat_max"]):
        lon = float(bounds["lon_min"]) + step_deg * 0.5
        while lon <= float(bounds["lon_max"]):
            pts.append((round(lat, 5), round(lon, 5)))
            lon += step_deg
        lat += step_deg
    return pts


def _wiki_api_json(params: Dict[str, Any], timeout: int = 30) -> Dict[str, Any]:
    url = f"{WIKIMEDIA_API}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return {}


def is_valid_wiki_imageinfo(
    title: str,
    info: Dict[str, Any],
    allowed_licenses_lower: Set[str],
) -> Tuple[bool, str, str]:
    mime = str(info.get("mime") or "").lower()
    if mime not in ALLOWED_MIMES:
        return False, "", ""

    w = int(info.get("width") or 0)
    h = int(info.get("height") or 0)
    if w < 320 or h < 240:
        return False, "", ""
    aspect = w / float(h)
    if aspect < 0.35 or aspect > 3.0:
        return False, "", ""

    lower_title = title.lower()
    if any(kw in lower_title for kw in BAD_TITLE_KEYWORDS):
        return False, "", ""

    meta = info.get("extmetadata") or {}
    non_free = str((meta.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free == "true":
        return False, "", ""

    lic = re.sub(r"\s+", " ", str((meta.get("LicenseShortName") or {}).get("value", "")).strip())
    if not lic or lic.lower() not in allowed_licenses_lower:
        return False, "", ""

    raw_artist = str((meta.get("Artist") or {}).get("value", "Unknown"))
    author = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw_artist)).strip()[:120] or "Unknown"
    return True, lic, author


def collect_wikimedia_metadata(
    config_path: str,
    out_dir: str,
    max_points: Optional[int] = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    bounds = cfg["bounds"]
    wm_cfg = cfg["wikimedia"]
    allowed_lic = {re.sub(r"\s+", " ", x.strip()).lower() for x in wm_cfg["license_whitelist"]}
    balance_deg = float(cfg["mapillary"]["balance_cell_deg"])

    grid_pts = generate_coord_grid(bounds, step_deg=float(wm_cfg["coord_step_deg"]))
    if max_points is not None:
        grid_pts = grid_pts[:max_points]

    geo_by_pageid: Dict[int, Dict[str, Any]] = {}
    for idx, (lat, lon) in enumerate(grid_pts, start=1):
        res = _wiki_api_json(
            {
                "action": "query",
                "list": "geosearch",
                "gscoord": f"{lat:.5f}|{lon:.5f}",
                "gsradius": int(wm_cfg["gsradius_m"]),
                "gslimit": int(wm_cfg["gslimit"]),
                "gsnamespace": 6,
                "format": "json",
            }
        )
        hits = (res.get("query") or {}).get("geosearch") or []
        for h in hits:
            pid = int(h["pageid"])
            h_lat = float(h["lat"])
            h_lon = float(h["lon"])
            if not (
                float(bounds["lat_min"]) <= h_lat <= float(bounds["lat_max"])
                and float(bounds["lon_min"]) <= h_lon <= float(bounds["lon_max"])
            ):
                continue
            if pid not in geo_by_pageid:
                geo_by_pageid[pid] = {
                    "pageid": pid,
                    "title": h["title"],
                    "lat": h_lat,
                    "lon": h_lon,
                }
        if idx % 15 == 0 or idx == len(grid_pts):
            print(f"[Wiki Geosearch {idx}/{len(grid_pts)}] unique_pages={len(geo_by_pageid)}", flush=True)
        time.sleep(0.25)

    # Batch fetch imageinfo (25 pageids per request)
    all_pids = sorted(geo_by_pageid.keys())
    records: List[Dict[str, Any]] = []
    for start in range(0, len(all_pids), 25):
        batch = all_pids[start : start + 25]
        res = _wiki_api_json(
            {
                "action": "query",
                "pageids": "|".join(str(p) for p in batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 1024,
                "format": "json",
            }
        )
        pages = (res.get("query") or {}).get("pages") or {}
        for pid_str, page in pages.items():
            pid = int(pid_str)
            geo = geo_by_pageid.get(pid)
            if not geo:
                continue
            ii_list = page.get("imageinfo") or []
            if not ii_list:
                continue
            info = ii_list[0]
            ok, lic, author = is_valid_wiki_imageinfo(geo["title"], info, allowed_lic)
            if not ok:
                continue
            dl_url = str(info.get("thumburl") or info.get("url") or "").strip()
            if not dl_url:
                continue

            uid = hashlib.sha256(f"wikimedia|{pid}".encode("utf-8")).hexdigest()[:16]
            cluster_cell = compute_balance_cell_id(
                geo["lat"],
                geo["lon"],
                float(cfg["split"]["wikimedia_cluster_deg"]),
            )
            records.append(
                {
                    "record_uid": f"wm_{uid}",
                    "source": "wikimedia_geosearch",
                    "source_image_id": str(pid),
                    "sequence_id": f"wm_cluster_{cluster_cell}",
                    "lat": round(geo["lat"], 6),
                    "lon": round(geo["lon"], 6),
                    "compass_angle": "",
                    "captured_at": "",
                    "width": int(info.get("thumbwidth") or info.get("width") or 0),
                    "height": int(info.get("thumbheight") or info.get("height") or 0),
                    "image_url": dl_url,
                    "license": lic,
                    "balance_cell_id": compute_balance_cell_id(geo["lat"], geo["lon"], balance_deg),
                    "author": author,
                }
            )
        time.sleep(0.25)

    balanced = spatial_balance_records(
        records,
        max_per_cell=int(cfg["mapillary"]["max_per_balance_cell"]),
        angle_bins=1,
        target_total=int(wm_cfg["target_total_images"]),
        seed=int(cfg["split"]["seed"]),
    )

    out_csv = os.path.join(out_dir, "hcmc_wikimedia_meta.csv")
    write_meta_csv(out_csv, balanced)
    return {
        "grid_points": len(grid_pts),
        "unique_geosearch_pages": len(geo_by_pageid),
        "valid_open_license": len(records),
        "balanced_saved": len(balanced),
        "out_csv": out_csv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect HCMC Wikimedia Geosearch metadata (0 .jpg saved)")
    parser.add_argument(
        "--config",
        default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(ROOT_DIR, "training", "data_meta"),
    )
    parser.add_argument("--max-points", type=int, default=None)
    args = parser.parse_args()

    res = collect_wikimedia_metadata(args.config, args.out_dir, max_points=args.max_points)
    print("[Wikimedia HCMC Result]", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
