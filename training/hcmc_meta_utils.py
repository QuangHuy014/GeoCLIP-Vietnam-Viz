# ==============================================================================
# MODULE: Shared Metadata Utilities for GeoCLIP-HCMC Stage 1
# RESPONSIBILITY: Env loading, <0.01 deg^2 bbox grids, 150m spatial balancing, CSV I/O
# ==============================================================================

import csv
import math
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

META_FIELDS = [
    "record_uid",
    "source",
    "source_image_id",
    "sequence_id",
    "lat",
    "lon",
    "compass_angle",
    "captured_at",
    "width",
    "height",
    "image_url",
    "license",
    "balance_cell_id",
    "author",
]


def load_env_token(
    env_var: str = "MAPILLARY_TOKEN",
    root_dir: Optional[str] = None,
) -> Optional[str]:
    """Read token from environment or local git-ignored .env file cleanly."""
    val = os.environ.get(env_var, "").strip()
    if val and not val.endswith("your_client_access_token_here"):
        return val

    base = root_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(base, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == env_var:
                    cleaned = v.strip().strip('"').strip("'")
                    if cleaned and not cleaned.endswith("your_client_access_token_here"):
                        return cleaned
    return None


def generate_bbox_grid(
    bounds: Dict[str, float],
    step_deg: float = 0.02,
    max_bbox_area_deg2: float = 0.009,
) -> List[Tuple[float, float, float, float]]:
    """
    Divide bounds into (south, west, north, east) grid tiles strictly below Mapillary's
    0.01 square-degree spatial limit.
    """
    lat_min = float(bounds["lat_min"])
    lat_max = float(bounds["lat_max"])
    lon_min = float(bounds["lon_min"])
    lon_max = float(bounds["lon_max"])
    step = float(step_deg)
    if step <= 0:
        raise ValueError("step_deg must be positive")
    if step * step > max_bbox_area_deg2:
        raise ValueError(
            f"Grid tile area {step * step:.6f} exceeds max_bbox_area_deg2={max_bbox_area_deg2}"
        )

    cells: List[Tuple[float, float, float, float]] = []
    lat = lat_min
    while lat < lat_max - 1e-9:
        lat_next = min(lat + step, lat_max)
        lon = lon_min
        while lon < lon_max - 1e-9:
            lon_next = min(lon + step, lon_max)
            area = (lat_next - lat) * (lon_next - lon)
            if area > max_bbox_area_deg2 + 1e-12:
                raise AssertionError(f"Tile area overflow: {area}")
            cells.append((round(lat, 6), round(lon, 6), round(lat_next, 6), round(lon_next, 6)))
            lon = lon_next
        lat = lat_next
    return cells


def compute_balance_cell_id(lat: float, lon: float, cell_deg: float = 0.00135) -> str:
    """Compute ~150m x 150m grid cell key for spatial density balancing."""
    iy = int(math.floor(float(lat) / float(cell_deg)))
    ix = int(math.floor(float(lon) / float(cell_deg)))
    return f"c_{iy}_{ix}"


def _angle_bin(angle_val: Any, num_bins: int = 4) -> int:
    try:
        a = float(angle_val) % 360.0
        return int(a // (360.0 / max(1, num_bins))) % max(1, num_bins)
    except (TypeError, ValueError):
        return 0


def spatial_balance_records(
    records: List[Dict[str, Any]],
    max_per_cell: int = 20,
    angle_bins: int = 4,
    target_total: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Spatially balance records across balance_cell_id, maximizing sequence_id and
    compass_angle diversity inside every ~150m cell before capping at target_total.
    """
    rng = random.Random(seed)
    by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cell[str(rec["balance_cell_id"])].append(rec)

    per_cell_selected: Dict[str, List[Dict[str, Any]]] = {}
    for cell_id in sorted(by_cell.keys()):
        items = list(by_cell[cell_id])
        rng.shuffle(items)

        # Round-robin across (angle_bin, distinct sequence_id) so one drive doesn't dominate a cell
        picked: List[Dict[str, Any]] = []
        seen_uids = set()
        seen_seq = set()

        # Pass 1: unique (sequence_id, angle_bin) priority, preferring distinct sequences first
        by_angle: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_angle[_angle_bin(it.get("compass_angle"), angle_bins)].append(it)

        progressed = True
        while len(picked) < max_per_cell and progressed:
            progressed = False
            for ab in range(angle_bins):
                bucket = by_angle.get(ab, [])
                # Prefer an item whose sequence_id hasn't been picked in this cell yet
                cand_idx = None
                for i, it in enumerate(bucket):
                    if it["record_uid"] in seen_uids:
                        continue
                    if it.get("sequence_id") not in seen_seq:
                        cand_idx = i
                        break
                if cand_idx is None:
                    for i, it in enumerate(bucket):
                        if it["record_uid"] not in seen_uids:
                            cand_idx = i
                            break
                if cand_idx is not None:
                    chosen = bucket[cand_idx]
                    seen_uids.add(chosen["record_uid"])
                    if chosen.get("sequence_id"):
                        seen_seq.add(chosen["sequence_id"])
                    picked.append(chosen)
                    progressed = True
                    if len(picked) >= max_per_cell:
                        break
        per_cell_selected[cell_id] = picked

    if target_total is None or sum(len(v) for v in per_cell_selected.values()) <= target_total:
        out: List[Dict[str, Any]] = []
        for cid in sorted(per_cell_selected.keys()):
            out.extend(per_cell_selected[cid])
        return out

    # Round-robin draw 1 per cell uniformly until target_total is reached
    out = []
    cell_keys = sorted(per_cell_selected.keys())
    idx_map = {cid: 0 for cid in cell_keys}
    while len(out) < target_total:
        added_round = False
        for cid in cell_keys:
            pos = idx_map[cid]
            if pos < len(per_cell_selected[cid]):
                out.append(per_cell_selected[cid][pos])
                idx_map[cid] = pos + 1
                added_round = True
                if len(out) >= target_total:
                    break
        if not added_round:
            break
    return out


def write_meta_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in META_FIELDS})


def read_meta_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
