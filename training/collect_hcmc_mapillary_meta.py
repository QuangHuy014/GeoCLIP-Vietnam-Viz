# ==============================================================================
# MODULE: Mapillary v4 Metadata Collector for GeoCLIP-HCMC (Stage 1)
# RESPONSIBILITY: Fetch & spatially balance HCMC street-level GPS metadata (0 .jpg saved)
# ==============================================================================

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
import sys
import threading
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
    load_env_token,
    read_meta_csv,
    spatial_balance_records,
    write_meta_csv,
)

MAPILLARY_GRAPH_IMAGES = "https://graph.mapillary.com/images"
USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/)"


def parse_mapillary_item(
    item: Dict[str, Any],
    bounds: Dict[str, float],
    balance_cell_deg: float = 0.00135,
    reject_is_pano: bool = True,
) -> Optional[Dict[str, Any]]:
    img_id = str(item.get("id") or "").strip()
    if not img_id:
        return None
    if reject_is_pano and bool(item.get("is_pano", False)):
        return None

    img_url = str(item.get("thumb_1024_url") or item.get("thumb_2048_url") or "").strip()
    if not img_url:
        return None

    geom = item.get("computed_geometry") or item.get("geometry") or {}
    coords = geom.get("coordinates") or []
    if len(coords) < 2:
        return None
    try:
        lon = float(coords[0])
        lat = float(coords[1])
    except (TypeError, ValueError):
        return None

    if not (
        float(bounds["lat_min"]) <= lat <= float(bounds["lat_max"])
        and float(bounds["lon_min"]) <= lon <= float(bounds["lon_max"])
    ):
        return None

    seq_raw = item.get("sequence")
    if isinstance(seq_raw, dict):
        seq_id = str(seq_raw.get("id") or "").strip()
    else:
        seq_id = str(seq_raw or "").strip()
    if not seq_id:
        seq_id = f"mly_solo_{img_id}"

    uid = hashlib.sha256(f"mapillary|{img_id}".encode("utf-8")).hexdigest()[:16]
    return {
        "record_uid": f"mly_{uid}",
        "source": "mapillary_v4",
        "source_image_id": img_id,
        "sequence_id": seq_id,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "compass_angle": item.get("compass_angle", ""),
        "captured_at": item.get("captured_at", ""),
        "width": 1024 if item.get("thumb_1024_url") else 2048,
        "height": "",
        "image_url": img_url,
        "license": "CC BY-SA 4.0 (Mapillary)",
        "balance_cell_id": compute_balance_cell_id(lat, lon, balance_cell_deg),
        "author": "Mapillary Contributor",
    }


def fetch_mapillary_bbox(
    token: str,
    south: float,
    west: float,
    north: float,
    east: float,
    fields: str,
    limit: int = 500,
    max_pages: int = 2,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    # Mapillary API v4 bbox format: left(west),bottom(south),right(east),top(north)
    params = {
        "access_token": token,
        "bbox": f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}",
        "fields": fields,
        "limit": str(limit),
    }
    url: Optional[str] = f"{MAPILLARY_GRAPH_IMAGES}?{urllib.parse.urlencode(params)}"
    collected: List[Dict[str, Any]] = []
    pages = 0

    while url and pages < max_pages:
        pages += 1
        payload = None
        for attempt in range(4):
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if exc.code in (401, 403):
                    raise PermissionError("Mapillary token rejected (HTTP 401/403). Check MAPILLARY_TOKEN.") from exc
                raise
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        if payload is None:
            break
        data = payload.get("data") or []
        collected.extend(data)
        url = ((payload.get("paging") or {}).get("next")) or None
    return collected


def collect_mapillary_metadata(
    config_path: str,
    out_dir: str,
    token: Optional[str] = None,
    dry_run: bool = False,
    resume: bool = True,
    max_cells: Optional[int] = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    bounds = cfg["bounds"]
    mly_cfg = cfg["mapillary"]
    cells = generate_bbox_grid(
        bounds=bounds,
        step_deg=float(mly_cfg["bbox_step_deg"]),
        max_bbox_area_deg2=float(mly_cfg["max_bbox_area_deg2"]),
    )
    if max_cells is not None:
        cells = cells[:max_cells]

    if dry_run:
        return {
            "dry_run": True,
            "total_grid_cells": len(cells),
            "sample_cell": cells[0] if cells else None,
            "token_present": bool(token),
        }

    if not token:
        raise RuntimeError(
            "MAPILLARY_TOKEN not configured. Set MAPILLARY_TOKEN in env or .env before live Mapillary collection."
        )

    os.makedirs(out_dir, exist_ok=True)
    raw_csv_path = os.path.join(out_dir, "hcmc_mapillary_raw.csv")
    balanced_csv_path = os.path.join(out_dir, "hcmc_mapillary_meta.csv")
    done_cells_path = os.path.join(out_dir, "hcmc_mapillary_done_cells.json")

    raw_rows: List[Dict[str, Any]] = []
    seen_ids = set()
    done_cells = set()
    if resume:
        existing = read_meta_csv(raw_csv_path)
        for r in existing:
            raw_rows.append(r)
            seen_ids.add(str(r["source_image_id"]))
        if os.path.exists(done_cells_path):
            with open(done_cells_path, "r", encoding="utf-8") as f:
                done_cells = set(json.load(f))

    balance_deg = float(mly_cfg["balance_cell_deg"])
    reject_pano = bool(mly_cfg.get("reject_is_pano", True))
    limit = int(mly_cfg["limit_per_cell"])
    fields = str(mly_cfg["fields"])

    for idx, (s, w, n, e) in enumerate(cells, start=1):
        cell_key = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
        if cell_key in done_cells:
            continue

        items = fetch_mapillary_bbox(token=token, south=s, west=w, north=n, east=e, fields=fields, limit=limit)
        added_here = 0
        for it in items:
            parsed = parse_mapillary_item(
                it,
                bounds=bounds,
                balance_cell_deg=balance_deg,
                reject_is_pano=reject_pano,
            )
            if parsed and parsed["source_image_id"] not in seen_ids:
                seen_ids.add(parsed["source_image_id"])
                raw_rows.append(parsed)
                added_here += 1

        done_cells.add(cell_key)
        if idx % 10 == 0 or idx == len(cells):
            write_meta_csv(raw_csv_path, raw_rows)
            with open(done_cells_path, "w", encoding="utf-8") as f:
                json.dump(sorted(done_cells), f)
        print(f"[Mapillary {idx}/{len(cells)}] cell={cell_key} +{added_here} | total_raw={len(raw_rows)}", flush=True)
        time.sleep(0.15)

    write_meta_csv(raw_csv_path, raw_rows)
    with open(done_cells_path, "w", encoding="utf-8") as f:
        json.dump(sorted(done_cells), f)

    balanced = spatial_balance_records(
        raw_rows,
        max_per_cell=int(mly_cfg["max_per_balance_cell"]),
        angle_bins=int(mly_cfg.get("angle_bins", 4)),
        target_total=int(mly_cfg["target_total_images"]),
        seed=int(cfg["split"]["seed"]),
    )
    write_meta_csv(balanced_csv_path, balanced)

    return {
        "dry_run": False,
        "total_grid_cells": len(cells),
        "raw_collected": len(raw_rows),
        "balanced_saved": len(balanced),
        "balanced_csv": balanced_csv_path,
    }


def build_v3_fine_grid_cells(
    config_path: str,
    hard20_plan_path: Optional[str] = None,
) -> List[Tuple[float, float, float, float]]:
    """Build 0.01 deg grid across HCMC + 0.003 deg sub-tiles around the 20 Hard-20 POIs."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    bounds = cfg["bounds"]
    v3_cfg = cfg["v3_data"]
    step = float(v3_cfg.get("mapillary_fine_step_deg", 0.01))
    cells = generate_bbox_grid(
        bounds=bounds,
        step_deg=step,
        max_bbox_area_deg2=float(cfg["mapillary"]["max_bbox_area_deg2"]),
    )
    seen = set(cells)

    if hard20_plan_path and os.path.exists(hard20_plan_path):
        with open(hard20_plan_path, "r", encoding="utf-8") as f:
            plan = json.load(f)
        half_deg = float(v3_cfg.get("hard20_focus_half_deg", 0.006))
        sub_step = float(v3_cfg.get("hard20_focus_step_deg", 0.003))
        for loc in plan.get("locations") or []:
            la, lo = float(loc["lat"]), float(loc["lon"])
            sub_bounds = {
                "lat_min": max(float(bounds["lat_min"]), round(la - half_deg, 6)),
                "lat_max": min(float(bounds["lat_max"]), round(la + half_deg, 6)),
                "lon_min": max(float(bounds["lon_min"]), round(lo - half_deg, 6)),
                "lon_max": min(float(bounds["lon_max"]), round(lo + half_deg, 6)),
            }
            for sc in generate_bbox_grid(sub_bounds, step_deg=sub_step, max_bbox_area_deg2=0.009):
                if sc not in seen:
                    seen.add(sc)
                    cells.append(sc)
    return cells


def _probe_sample_urls(rows: List[Dict[str, Any]], n: int = 15, timeout: int = 6) -> Dict[str, Any]:
    sample = rows[:n] if len(rows) <= n else [rows[int(i * len(rows) / n)] for i in range(n)]
    ok = 0
    for r in sample:
        u = str(r.get("image_url") or "")
        if not u:
            continue
        try:
            req = urllib.request.Request(u, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if len(resp.read(256)) > 0:
                    ok += 1
        except Exception:
            pass
    return {"probed": len(sample), "reachable": ok, "reachable_pct": round(100.0 * ok / max(1, len(sample)), 2)}


def collect_mapillary_v3_fine_grid(
    config_path: str,
    out_dir: str,
    token: Optional[str] = None,
    dry_run: bool = False,
    resume: bool = True,
    max_cells: Optional[int] = None,
    workers: int = 4,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    bounds = cfg["bounds"]
    mly_cfg = cfg["mapillary"]
    v3_cfg = cfg["v3_data"]
    hard20_plan = os.path.join(os.path.dirname(config_path), "eval_query_plan_hcmc_hard20.json")
    cells = build_v3_fine_grid_cells(config_path, hard20_plan_path=hard20_plan)
    if max_cells is not None:
        cells = cells[:max_cells]

    balance_deg = float(v3_cfg.get("balance_cell_deg", 0.00072))
    if dry_run:
        return {
            "dry_run": True,
            "fine_grid": True,
            "total_grid_cells": len(cells),
            "balance_cell_deg": balance_deg,
            "sample_cell": cells[0] if cells else None,
            "token_present": bool(token),
        }

    if not token:
        raise RuntimeError(
            "MAPILLARY_TOKEN not configured. Set MAPILLARY_TOKEN in env or .env before live Mapillary collection."
        )

    os.makedirs(out_dir, exist_ok=True)
    seed_raw_csv = os.path.join(out_dir, "hcmc_mapillary_raw.csv")
    raw_csv_path = os.path.join(out_dir, "hcmc_mapillary_v3_raw.csv")
    balanced_csv_path = os.path.join(out_dir, "hcmc_mapillary_v3_meta.csv")
    done_cells_path = os.path.join(out_dir, "hcmc_mapillary_v3_done_cells.json")

    raw_rows: List[Dict[str, Any]] = []
    seen_ids = set()
    done_cells = set()

    # Seed from V3 raw if resuming, else seed cleanly from existing Stage 1 raw cache first
    if resume and os.path.exists(raw_csv_path):
        seed_sources = [raw_csv_path]
    else:
        seed_sources = [seed_raw_csv] if os.path.exists(seed_raw_csv) else []

    for sp in seed_sources:
        for r in read_meta_csv(sp):
            sid = str(r.get("source_image_id") or "")
            if sid and sid not in seen_ids:
                r_copy = dict(r)
                r_copy["balance_cell_id"] = compute_balance_cell_id(float(r["lat"]), float(r["lon"]), balance_deg)
                seen_ids.add(sid)
                raw_rows.append(r_copy)

    if resume and os.path.exists(done_cells_path):
        with open(done_cells_path, "r", encoding="utf-8") as f:
            done_cells = set(json.load(f))

    reject_pano = bool(mly_cfg.get("reject_is_pano", True))
    limit = int(v3_cfg.get("mapillary_limit_per_cell", 1000))
    max_pages = int(v3_cfg.get("mapillary_max_pages", 2))
    fields = str(mly_cfg["fields"])

    todo_cells = []
    for s, w, n, e in cells:
        ck = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
        if ck not in done_cells:
            todo_cells.append((ck, s, w, n, e))

    lock = threading.Lock()
    completed = 0

    def _worker(task: Tuple[str, float, float, float, float]) -> Tuple[str, List[Dict[str, Any]]]:
        ck, s, w, n, e = task
        items = fetch_mapillary_bbox(
            token=token,
            south=s,
            west=w,
            north=n,
            east=e,
            fields=fields,
            limit=limit,
            max_pages=max_pages,
            timeout=25,
        )
        time.sleep(0.05)
        return ck, items

    if todo_cells:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_worker, t) for t in todo_cells]
            for fut in as_completed(futs):
                ck, items = fut.result()
                added_here = 0
                with lock:
                    for it in items:
                        parsed = parse_mapillary_item(
                            it,
                            bounds=bounds,
                            balance_cell_deg=balance_deg,
                            reject_is_pano=reject_pano,
                        )
                        if parsed and parsed["source_image_id"] not in seen_ids:
                            seen_ids.add(parsed["source_image_id"])
                            raw_rows.append(parsed)
                            added_here += 1
                    done_cells.add(ck)
                    completed += 1
                    if completed % 40 == 0 or completed == len(todo_cells):
                        write_meta_csv(raw_csv_path, raw_rows)
                        with open(done_cells_path, "w", encoding="utf-8") as f:
                            json.dump(sorted(done_cells), f)
                        print(
                            f"[Mapillary V3 {completed}/{len(todo_cells)}] +{added_here} | total_raw={len(raw_rows)}",
                            flush=True,
                        )

    write_meta_csv(raw_csv_path, raw_rows)
    with open(done_cells_path, "w", encoding="utf-8") as f:
        json.dump(sorted(done_cells), f)

    balanced = spatial_balance_records(
        raw_rows,
        max_per_cell=int(v3_cfg.get("max_per_balance_cell", 10)),
        angle_bins=int(v3_cfg.get("angle_bins", 4)),
        target_total=int(v3_cfg.get("mapillary_target_total", 40000)),
        seed=int(v3_cfg["v3_split"]["seed"]),
    )
    write_meta_csv(balanced_csv_path, balanced)
    cdn_probe = _probe_sample_urls(balanced, n=15)

    return {
        "dry_run": False,
        "fine_grid": True,
        "total_grid_cells": len(cells),
        "raw_collected": len(raw_rows),
        "balanced_saved": len(balanced),
        "unique_sequences": len({r["sequence_id"] for r in balanced}),
        "cdn_probe": cdn_probe,
        "balanced_csv": balanced_csv_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect HCMC Mapillary v4 metadata (0 .jpg saved)")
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
    parser.add_argument("--fine-grid", action="store_true", help="Run V3-2 dense 0.01 deg + Hard-20 sub-grid collection")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    token = load_env_token("MAPILLARY_TOKEN", ROOT_DIR)
    if args.fine_grid:
        res = collect_mapillary_v3_fine_grid(
            config_path=args.config,
            out_dir=args.out_dir,
            token=token,
            dry_run=args.dry_run,
            resume=not args.no_resume,
            max_cells=args.max_cells,
            workers=args.workers,
        )
    else:
        res = collect_mapillary_metadata(
            config_path=args.config,
            out_dir=args.out_dir,
            token=token,
            dry_run=args.dry_run,
            resume=not args.no_resume,
            max_cells=args.max_cells,
        )
    print("[Mapillary Result]", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
