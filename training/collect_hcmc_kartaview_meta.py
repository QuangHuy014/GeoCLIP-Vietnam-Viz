# ==============================================================================
# MODULE: KartaView (GrabMaps) Metadata Collector for HCMC V3 (V3-2)
# RESPONSIBILITY: Fetch & spatially balance (80m x 80m) KartaView street-level
#                 metadata without downloading .jpg files locally, plus CDN probe
# ==============================================================================

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from training.hcmc_meta_utils import (
    compute_balance_cell_id,
    generate_bbox_grid,
    read_meta_csv,
    spatial_balance_records,
    write_meta_csv,
)

KARTAVIEW_PHOTO_API = "https://api.kartaview.org/2.0/photo/"
USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/)"

# Ưu tiên các vùng nội thành + Thủ Đức + Bình Thạnh + Gò Vấp + Q6 + Tân Bình + Tân Phú + Q7
PRIORITY_DISTRICTS_BOUNDS: Dict[str, float] = {
    "lat_min": 10.715,
    "lat_max": 10.875,
    "lon_min": 106.605,
    "lon_max": 106.790,
}


def parse_kartaview_item(
    item: Dict[str, Any],
    bounds: Dict[str, float],
    balance_cell_deg: float = 0.00072,
) -> Optional[Dict[str, Any]]:
    img_id = str(item.get("id") or "").strip()
    if not img_id:
        return None

    proj = str(item.get("projection") or "").strip().upper()
    wrapped_raw = item.get("isWrapped", False)
    is_wrapped = (
        wrapped_raw is True
        or str(wrapped_raw).strip().lower() in ("1", "true", "yes")
    )
    if proj == "EQUIRECTANGULAR" or is_wrapped:
        return None

    furl = str(
        item.get("fileurlLTh")
        or item.get("imageLthUrl")
        or item.get("fileurlProc")
        or item.get("imageProcUrl")
        or item.get("fileurl")
        or item.get("th_name")
        or ""
    ).strip()
    if not furl:
        return None
    furl = furl.replace("{{sizeprefix}}", "lth")
    if not furl.startswith("http"):
        furl = f"https://kartaview.org/{furl.lstrip('/')}"

    try:
        lat = float(item.get("lat"))
        lon = float(item.get("lng"))
    except (TypeError, ValueError):
        return None

    if not (
        float(bounds["lat_min"]) <= lat <= float(bounds["lat_max"])
        and float(bounds["lon_min"]) <= lon <= float(bounds["lon_max"])
    ):
        return None

    seq_obj = item.get("sequence")
    seq_id = str(
        (seq_obj.get("id") if isinstance(seq_obj, dict) else "")
        or item.get("sequenceId")
        or item.get("sequence_id")
        or ""
    ).strip()
    if not seq_id:
        seq_id = f"kv_solo_{img_id}"

    uid = hashlib.sha256(f"kartaview|{img_id}".encode("utf-8")).hexdigest()[:16]
    return {
        "record_uid": f"kv_{uid}",
        "source": "kartaview_v2",
        "source_image_id": img_id,
        "sequence_id": f"kv_{seq_id}",
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "compass_angle": item.get("heading", ""),
        "captured_at": item.get("shotDate") or item.get("dateAdded") or "",
        "width": item.get("width", ""),
        "height": item.get("height", ""),
        "image_url": furl,
        "license": "KartaView / GrabMaps CC BY-SA 4.0",
        "balance_cell_id": compute_balance_cell_id(lat, lon, balance_cell_deg),
        "author": "KartaView Contributor",
    }


def fetch_kartaview_bbox(
    south: float,
    west: float,
    north: float,
    east: float,
    items_per_page: int = 100,
    max_pages: int = 3,
    timeout: int = 12,
) -> List[Dict[str, Any]]:
    collected: List[Dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode(
            {
                "nwLat": round(north, 6),
                "nwLng": round(west, 6),
                "seLat": round(south, 6),
                "seLng": round(east, 6),
                "join": "sequence",
                "itemsPerPage": str(items_per_page),
                "page": str(page),
            }
        )
        url = f"{KARTAVIEW_PHOTO_API}?{params}"
        payload = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))

        if not payload or (payload.get("status") or {}).get("apiCode") != 600:
            break
        rows = (payload.get("result") or {}).get("data") or []
        collected.extend(rows)
        if len(rows) < items_per_page:
            break
    return collected


def probe_kartaview_cdn(rows: List[Dict[str, Any]], sample_n: int = 12, timeout: int = 5) -> Dict[str, Any]:
    """Kiểm tra thực tế khả năng tải ảnh JPEG từ các CDN storage của KartaView."""
    seen_hosts = set()
    sample_urls: List[str] = []
    for r in rows:
        u = str(r.get("image_url") or "")
        host = urllib.parse.urlparse(u).netloc
        if host and host not in seen_hosts:
            seen_hosts.add(host)
            sample_urls.append(u)
    for r in rows:
        if len(sample_urls) >= sample_n:
            break
        u = str(r.get("image_url") or "")
        if u and u not in sample_urls:
            sample_urls.append(u)

    ok_count = 0
    errors: Dict[str, int] = {}
    for u in sample_urls[:sample_n]:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                chunk = resp.read(512)
            if len(chunk) > 0:
                ok_count += 1
        except Exception as exc:
            key = type(exc).__name__
            errors[key] = errors.get(key, 0) + 1

    return {
        "probed": len(sample_urls[:sample_n]),
        "reachable": ok_count,
        "reachable_pct": round(100.0 * ok_count / max(1, len(sample_urls[:sample_n])), 2),
        "distinct_hosts_seen": sorted(seen_hosts),
        "error_summary": errors,
    }


def collect_kartaview_metadata(
    config_path: str,
    out_dir: str,
    dry_run: bool = False,
    resume: bool = True,
    max_cells: Optional[int] = None,
    probe_n: int = 12,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    v3_cfg = cfg["v3_data"]
    step_deg = float(v3_cfg.get("kartaview_step_deg", 0.015))
    balance_deg = float(v3_cfg.get("balance_cell_deg", 0.00072))
    cells = generate_bbox_grid(
        bounds=PRIORITY_DISTRICTS_BOUNDS,
        step_deg=step_deg,
        max_bbox_area_deg2=0.01,
    )
    if max_cells is not None:
        cells = cells[:max_cells]

    if dry_run:
        return {
            "dry_run": True,
            "total_grid_cells": len(cells),
            "balance_cell_deg": balance_deg,
            "sample_cell": cells[0] if cells else None,
        }

    os.makedirs(out_dir, exist_ok=True)
    raw_csv = os.path.join(out_dir, "hcmc_kartaview_v3_raw.csv")
    meta_csv = os.path.join(out_dir, "hcmc_kartaview_v3_meta.csv")
    done_path = os.path.join(out_dir, "hcmc_kartaview_v3_done_cells.json")
    audit_path = os.path.join(out_dir, "hcmc_kartaview_v3_audit.json")

    raw_rows: List[Dict[str, Any]] = []
    seen_ids = set()
    done_cells = set()
    if resume:
        for r in read_meta_csv(raw_csv):
            raw_rows.append(r)
            seen_ids.add(str(r["source_image_id"]))
        if os.path.exists(done_path):
            with open(done_path, "r", encoding="utf-8") as f:
                done_cells = set(json.load(f))

    ipp = int(v3_cfg.get("kartaview_items_per_page", 100))
    max_pages = int(v3_cfg.get("kartaview_max_pages", 3))

    for idx, (s, w, n, e) in enumerate(cells, start=1):
        ck = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
        if ck in done_cells:
            continue
        items = fetch_kartaview_bbox(s, w, n, e, items_per_page=ipp, max_pages=max_pages)
        added = 0
        for it in items:
            parsed = parse_kartaview_item(it, PRIORITY_DISTRICTS_BOUNDS, balance_cell_deg=balance_deg)
            if parsed and parsed["source_image_id"] not in seen_ids:
                seen_ids.add(parsed["source_image_id"])
                raw_rows.append(parsed)
                added += 1
        done_cells.add(ck)
        if idx % 20 == 0 or idx == len(cells):
            write_meta_csv(raw_csv, raw_rows)
            with open(done_path, "w", encoding="utf-8") as f:
                json.dump(sorted(done_cells), f)
            print(f"[KartaView {idx}/{len(cells)}] total_raw={len(raw_rows)} (+{added})", flush=True)
        time.sleep(0.08)

    write_meta_csv(raw_csv, raw_rows)
    with open(done_path, "w", encoding="utf-8") as f:
        json.dump(sorted(done_cells), f)

    balanced = spatial_balance_records(
        raw_rows,
        max_per_cell=int(v3_cfg.get("max_per_balance_cell", 10)),
        angle_bins=int(v3_cfg.get("angle_bins", 4)),
        target_total=int(v3_cfg.get("kartaview_target_total", 25000)),
        seed=int(v3_cfg["v3_split"]["seed"]),
    )
    write_meta_csv(meta_csv, balanced)

    cdn_probe = probe_kartaview_cdn(balanced, sample_n=probe_n) if probe_n > 0 and balanced else {"probed": 0, "reachable": 0}
    audit = {
        "dry_run": False,
        "total_grid_cells": len(cells),
        "raw_collected": len(raw_rows),
        "balanced_saved": len(balanced),
        "unique_sequences": len({r["sequence_id"] for r in balanced}),
        "cdn_probe": cdn_probe,
        "meta_csv": meta_csv,
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect KartaView (GrabMaps) HCMC V3 metadata (0 .jpg saved)")
    parser.add_argument(
        "--config",
        default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(ROOT_DIR, "training", "data_meta"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument("--probe-n", type=int, default=12)
    args = parser.parse_args()

    res = collect_kartaview_metadata(
        config_path=args.config,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
        resume=not args.no_resume,
        max_cells=args.max_cells,
        probe_n=args.probe_n,
    )
    print("[KartaView V3 Result]", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
