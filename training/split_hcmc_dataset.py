# ==============================================================================
# MODULE: Leakage-Free Sequence + Spatial Block Split for GeoCLIP-HCMC (Stage 1)
# RESPONSIBILITY: Split combined Mapillary + Wikimedia metadata into 80/10/10
#                 with 0 sequence_id & 0 record_uid overlap across splits
# ==============================================================================

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.gis.distance_metrics import haversine_distance
from training.collect_hcmc_poi_centric import load_excluded_eval_titles_and_urls
from training.hcmc_meta_utils import compute_balance_cell_id, read_meta_csv, write_meta_csv


def _stable_group_hash(group_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{group_id}".encode("utf-8")).hexdigest()


def split_by_sequence_groups(
    rows: List[Dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    # Deduplicate rows cleanly by (source, source_image_id) and record_uid
    seen_uids = set()
    seen_src_keys = set()
    clean_rows: List[Dict[str, Any]] = []
    for r in rows:
        uid = str(r.get("record_uid") or "").strip()
        src_key = (str(r.get("source") or ""), str(r.get("source_image_id") or ""))
        if not uid or not r.get("image_url"):
            continue
        if uid in seen_uids or src_key in seen_src_keys:
            continue
        seen_uids.add(uid)
        seen_src_keys.add(src_key)
        clean_rows.append(r)

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in clean_rows:
        seq = str(r.get("sequence_id") or "").strip() or f"solo_{r['record_uid']}"
        groups[seq].append(r)

    total = len(clean_rows)
    targets = {
        "train": total * train_ratio,
        "val": total * val_ratio,
        "test": total * test_ratio,
    }
    counts = {"train": 0, "val": 0, "test": 0}
    buckets: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Deterministic largest-variance/hash order; assign each sequence group to the split furthest below target share
    ordered_groups = sorted(
        groups.keys(),
        key=lambda gid: (-len(groups[gid]), _stable_group_hash(gid, seed)),
    )

    for gid in ordered_groups:
        g_rows = groups[gid]
        if total == 0:
            break
        # Pick split maximizing (target - current) normalized by ratio so small val/test don't get starved
        def deficit(split_name: str) -> Tuple[float, int]:
            ratio = {"train": train_ratio, "val": val_ratio, "test": test_ratio}[split_name]
            rel_deficit = (targets[split_name] - counts[split_name]) / max(ratio, 1e-6)
            return (rel_deficit, -counts[split_name])

        chosen = max(("train", "val", "test"), key=deficit)
        buckets[chosen].extend(g_rows)
        counts[chosen] += len(g_rows)

    train_seqs = {str(r["sequence_id"]) for r in buckets["train"]}
    val_seqs = {str(r["sequence_id"]) for r in buckets["val"]}
    test_seqs = {str(r["sequence_id"]) for r in buckets["test"]}

    train_uids = {str(r["record_uid"]) for r in buckets["train"]}
    val_uids = {str(r["record_uid"]) for r in buckets["val"]}
    test_uids = {str(r["record_uid"]) for r in buckets["test"]}

    seq_overlap = (
        len(train_seqs & val_seqs)
        + len(train_seqs & test_seqs)
        + len(val_seqs & test_seqs)
    )
    uid_overlap = (
        len(train_uids & val_uids)
        + len(train_uids & test_uids)
        + len(val_uids & test_uids)
    )

    source_breakdown = {
        sp: dict(Counter(r.get("source") for r in buckets[sp]))
        for sp in ("train", "val", "test")
    }

    audit = {
        "total_clean_rows": total,
        "split_counts": {sp: len(buckets[sp]) for sp in ("train", "val", "test")},
        "unique_sequences": {
            "train": len(train_seqs),
            "val": len(val_seqs),
            "test": len(test_seqs),
        },
        "sequence_overlap_count": seq_overlap,
        "record_uid_overlap_count": uid_overlap,
        "leakage_clean": (seq_overlap == 0 and uid_overlap == 0),
        "source_breakdown": source_breakdown,
    }
    return buckets["train"], buckets["val"], buckets["test"], audit


def run_split_pipeline(config_path: str, meta_dir: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    sp_cfg = cfg["split"]

    mly_rows = read_meta_csv(os.path.join(meta_dir, "hcmc_mapillary_meta.csv"))
    wm_rows = read_meta_csv(os.path.join(meta_dir, "hcmc_wikimedia_meta.csv"))
    poi_rows = read_meta_csv(os.path.join(meta_dir, "hcmc_poi_centric_meta.csv"))
    combined = mly_rows + wm_rows + poi_rows

    train_rows, val_rows, test_rows, audit = split_by_sequence_groups(
        combined,
        train_ratio=float(sp_cfg["train_ratio"]),
        val_ratio=float(sp_cfg["val_ratio"]),
        test_ratio=float(sp_cfg["test_ratio"]),
        seed=int(sp_cfg["seed"]),
    )

    write_meta_csv(os.path.join(meta_dir, "hcmc_train_meta.csv"), train_rows)
    write_meta_csv(os.path.join(meta_dir, "hcmc_val_meta.csv"), val_rows)
    write_meta_csv(os.path.join(meta_dir, "hcmc_test_meta.csv"), test_rows)

    audit["inputs"] = {
        "mapillary_rows": len(mly_rows),
        "wikimedia_rows": len(wm_rows),
        "poi_centric_rows": len(poi_rows),
    }
    audit_path = os.path.join(meta_dir, "hcmc_split_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    return audit


def _extract_hard20_exclusions(
    root_dir: str,
    meta_dir: str,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Thu thập toàn bộ URL, Wikimedia title và sequence_id đã dùng trong Benchmark B (Hard-20)
    để đảm bảo 0% rò rỉ sang tập Reference/Train & Val V3.
    """
    excl_titles, excl_urls = load_excluded_eval_titles_and_urls(root_dir)
    excl_seqs: Set[str] = set()

    h20_csv = os.path.join(root_dir, "docs", "places365", "eval_manifest_hcmc_hard20.csv")
    if not os.path.exists(h20_csv):
        return excl_titles, excl_urls, excl_seqs

    # Map tọa độ từ Stage 1 hcmc_test_meta.csv để truy ngược sequence_id của các ảnh locked_test trong Hard-20
    test_v2_coords: List[Tuple[float, float, str, str]] = []
    t_v2_csv = os.path.join(meta_dir, "hcmc_test_meta.csv")
    if os.path.exists(t_v2_csv):
        for r in read_meta_csv(t_v2_csv):
            test_v2_coords.append(
                (float(r["lat"]), float(r["lon"]), str(r.get("sequence_id") or ""), str(r.get("image_url") or ""))
            )

    with open(h20_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            src = str(row.get("source_note") or "")
            if src.startswith("mapillary_seq:") or src.startswith("kartaview_seq:"):
                parts = src.split(":")
                if len(parts) >= 2 and parts[1]:
                    excl_seqs.add(parts[1].strip())
                    if src.startswith("kartaview_seq:"):
                        excl_seqs.add(f"kv_{parts[1].strip()}")
            elif src.startswith("locked_test:"):
                gt_lat = float(row["gt_lat"])
                gt_lon = float(row["gt_lon"])
                for tla, tlo, tseq, turl in test_v2_coords:
                    if abs(tla - gt_lat) < 0.0002 and abs(tlo - gt_lon) < 0.0002:
                        if tseq:
                            excl_seqs.add(tseq)
                        if turl:
                            excl_urls.add(turl)

    return excl_titles, excl_urls, excl_seqs


def _compute_density_metrics(
    rows: List[Dict[str, Any]],
    root_dir: str,
    inner_bounds: Tuple[float, float, float, float] = (10.73, 10.85, 106.62, 106.76),
) -> Dict[str, Any]:
    lat_min, lat_max, lon_min, lon_max = inner_bounds
    h_km = haversine_distance((lat_min, lon_min), (lat_max, lon_min))
    w_km = haversine_distance((lat_min, lon_min), (lat_min, lon_max))
    inner_area_km2 = max(1.0, h_km * w_km)
    inner_cnt = sum(
        1 for r in rows if lat_min <= float(r["lat"]) <= lat_max and lon_min <= float(r["lon"]) <= lon_max
    )

    h20_plan = os.path.join(root_dir, "configs", "places365", "eval_query_plan_hcmc_hard20.json")
    hard20_500m: Dict[str, int] = {}
    if os.path.exists(h20_plan) and rows:
        with open(h20_plan, "r", encoding="utf-8") as f:
            locs = json.load(f).get("locations") or []
        for loc in locs:
            la, lo = float(loc["lat"]), float(loc["lon"])
            cnt = 0
            for r in rows:
                rlat, rlon = float(r["lat"]), float(r["lon"])
                if abs(rlat - la) <= 0.006 and abs(rlon - lo) <= 0.006:
                    if haversine_distance((la, lo), (rlat, rlon)) <= 0.5:
                        cnt += 1
            hard20_500m[loc["name"]] = cnt

    return {
        "inner_urban_area_km2": round(inner_area_km2, 2),
        "inner_urban_count": inner_cnt,
        "inner_urban_density_per_km2": round(inner_cnt / inner_area_km2, 2),
        "hard20_within_500m_counts": hard20_500m,
        "hard20_min_within_500m": min(hard20_500m.values()) if hard20_500m else 0,
        "hard20_median_within_500m": (
            sorted(hard20_500m.values())[len(hard20_500m) // 2] if hard20_500m else 0
        ),
    }


def _probe_sample_urls(rows: List[Dict[str, Any]], sample_n: int = 20, timeout: int = 6) -> Dict[str, Any]:
    if not rows:
        return {"probed": 0, "reachable": 0, "reachable_pct": 0.0}
    picks = [rows[int(i * len(rows) / sample_n)] for i in range(min(sample_n, len(rows)))]
    ok = 0
    for r in picks:
        try:
            req = urllib.request.Request(str(r["image_url"]), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if len(resp.read(256)) > 0:
                    ok += 1
        except Exception:
            pass
    return {"probed": len(picks), "reachable": ok, "reachable_pct": round(100.0 * ok / max(1, len(picks)), 2)}


def run_v3_split_pipeline(
    config_path: str,
    meta_dir: str,
    include_kartaview: bool = False,
    probe_urls: bool = True,
) -> Dict[str, Any]:
    """V3-2 Leakage-Free Split (85% Train / 7.5% Val / 7.5% Locked Test) + Hard-20 Exclusion."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    v3_cfg = cfg["v3_data"]
    sp_cfg = v3_cfg["v3_split"]
    bal_deg = float(v3_cfg.get("balance_cell_deg", 0.00072))

    mly_v3_path = os.path.join(meta_dir, "hcmc_mapillary_v3_meta.csv")
    mly_rows = read_meta_csv(mly_v3_path if os.path.exists(mly_v3_path) else os.path.join(meta_dir, "hcmc_mapillary_meta.csv"))
    wm_rows = read_meta_csv(os.path.join(meta_dir, "hcmc_wikimedia_meta.csv"))
    poi_rows = read_meta_csv(os.path.join(meta_dir, "hcmc_poi_centric_meta.csv"))
    kv_rows = read_meta_csv(os.path.join(meta_dir, "hcmc_kartaview_v3_meta.csv")) if include_kartaview else []

    raw_combined = mly_rows + wm_rows + poi_rows + kv_rows
    excl_titles, excl_urls, excl_seqs = _extract_hard20_exclusions(ROOT_DIR, meta_dir)

    filtered: List[Dict[str, Any]] = []
    removed_leakage = 0
    for r in raw_combined:
        u = str(r.get("image_url") or "").strip()
        seq = str(r.get("sequence_id") or "").strip()
        if u in excl_urls or (seq and seq in excl_seqs):
            removed_leakage += 1
            continue
        r_copy = dict(r)
        r_copy["balance_cell_id"] = compute_balance_cell_id(float(r["lat"]), float(r["lon"]), bal_deg)
        filtered.append(r_copy)

    train_rows, val_rows, test_rows, audit = split_by_sequence_groups(
        filtered,
        train_ratio=float(sp_cfg["train_ratio"]),
        val_ratio=float(sp_cfg["val_ratio"]),
        test_ratio=float(sp_cfg["test_ratio"]),
        seed=int(sp_cfg["seed"]),
    )

    write_meta_csv(os.path.join(meta_dir, "hcmc_v3_train_meta.csv"), train_rows)
    write_meta_csv(os.path.join(meta_dir, "hcmc_v3_val_meta.csv"), val_rows)
    write_meta_csv(os.path.join(meta_dir, "hcmc_v3_test_meta.csv"), test_rows)

    audit["inputs"] = {
        "mapillary_v3_rows": len(mly_rows),
        "wikimedia_rows": len(wm_rows),
        "poi_centric_rows": len(poi_rows),
        "kartaview_rows_included": len(kv_rows),
        "removed_hard20_holdout_leakage": removed_leakage,
        "excluded_hard20_sequences_count": len(excl_seqs),
    }
    audit["density_v3"] = _compute_density_metrics(filtered, ROOT_DIR)
    v2_train = read_meta_csv(os.path.join(meta_dir, "hcmc_train_meta.csv"))
    if v2_train:
        audit["density_v2_baseline"] = _compute_density_metrics(v2_train, ROOT_DIR)
    if probe_urls:
        audit["cdn_probe_train"] = _probe_sample_urls(train_rows, sample_n=20)

    audit_path = os.path.join(meta_dir, "hcmc_v3_split_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free train/val/test HCMC metadata splits")
    parser.add_argument(
        "--config",
        default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"),
    )
    parser.add_argument(
        "--meta-dir",
        default=os.path.join(ROOT_DIR, "training", "data_meta"),
    )
    parser.add_argument("--v3", action="store_true", help="Build V3-2 85/7.5/7.5 splits with Hard-20 exclusion")
    parser.add_argument("--include-kartaview", action="store_true", help="Include KartaView V3 metadata into V3 split")
    parser.add_argument("--no-probe", action="store_true", help="Skip live CDN URL reachability sampling")
    args = parser.parse_args()
    if args.v3:
        audit = run_v3_split_pipeline(
            args.config,
            args.meta_dir,
            include_kartaview=args.include_kartaview,
            probe_urls=not args.no_probe,
        )
        print("[HCMC V3 Split Audit]", json.dumps(audit, ensure_ascii=False))
    else:
        audit = run_split_pipeline(args.config, args.meta_dir)
        print("[HCMC Split Audit]", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
