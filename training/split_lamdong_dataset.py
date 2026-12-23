# ==============================================================================
# MODULE: Leakage-Free Split & Colab Bundle Packager for Lam Dong (Stage LD-2)
# RESPONSIBILITY: Combine Mapillary + KartaView + Wikimedia + POI-Centric URLs,
#                 exclude all Lam Dong Hard-20 sequences/URLs (0% leakage), create
#                 V3 (85/7.5/7.5) and GeoCLIP (80/10/10) splits, audit coverage/CDN,
#                 and build lightweight training/lamdong_v3_colab_bundle.zip
# ==============================================================================

import argparse
import csv
import json
import os
import sys
import zipfile
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.gis.distance_metrics import haversine_distance
from src.retrieval.region_config import load_region_config
from training.collect_hcmc_poi_centric import load_excluded_eval_titles_and_urls
from training.hcmc_meta_utils import compute_balance_cell_id, read_meta_csv, write_meta_csv
from training.split_hcmc_dataset import _probe_sample_urls, split_by_sequence_groups


def extract_lamdong_hard20_exclusions(root_dir: str) -> Tuple[Set[str], Set[str], Set[str]]:
    excl_titles, excl_urls = load_excluded_eval_titles_and_urls(root_dir)
    excl_seqs: Set[str] = set()

    h20_csv = os.path.join(root_dir, "docs", "places365", "eval_manifest_lamdong_hard20.csv")
    if os.path.exists(h20_csv):
        with open(h20_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src = str(row.get("source_note") or "")
                if src.startswith("mapillary_seq:"):
                    parts = src.split(":")
                    if len(parts) >= 2 and parts[1]:
                        excl_seqs.add(parts[1].strip())
                elif src.startswith("kartaview:"):
                    parts = src.split(":")
                    if len(parts) >= 2 and parts[1]:
                        excl_seqs.add(f"kv_{parts[1].strip()}")
                        excl_seqs.add(parts[1].strip())
    return excl_titles, excl_urls, excl_seqs


def compute_lamdong_zone_and_eval_coverage(
    rows: List[Dict[str, Any]],
    region_cfg: Dict[str, Any],
    root_dir: str,
) -> Dict[str, Any]:
    zone_boxes = {
        z["zone_id"]: z
        for z in (region_cfg.get("zones") or ())
        if z.get("mode") != "poi_centric_corridor"
    }
    zone_counts = {"dalat_core": 0, "baoloc_core": 0, "ql20_corridor_and_outer": 0}
    for r in rows:
        la, lo = float(r["lat"]), float(r["lon"])
        matched = False
        for zid, zb in zone_boxes.items():
            if float(zb["lat_min"]) <= la <= float(zb["lat_max"]) and float(zb["lon_min"]) <= lo <= float(zb["lon_max"]):
                zone_counts[zid] = zone_counts.get(zid, 0) + 1
                matched = True
                break
        if not matched:
            zone_counts["ql20_corridor_and_outer"] += 1

    # Measure ref proximity to the 20 Lam Dong Hard-20 POIs
    h20_csv = os.path.join(root_dir, "docs", "places365", "eval_manifest_lamdong_hard20.csv")
    poi_coords: Dict[str, Tuple[float, float]] = {}
    if os.path.exists(h20_csv):
        with open(h20_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                nm = str(row["poi_name_ref"])
                if nm not in poi_coords:
                    poi_coords[nm] = (float(row["gt_lat"]), float(row["gt_lon"]))

    within_500m: Dict[str, int] = {}
    for nm, (la, lo) in poi_coords.items():
        cnt = 0
        for r in rows:
            rla, rlo = float(r["lat"]), float(r["lon"])
            if abs(rla - la) <= 0.006 and abs(rlo - lo) <= 0.006:
                if haversine_distance((la, lo), (rla, rlo)) <= 0.5:
                    cnt += 1
        within_500m[nm] = cnt

    return {
        "zone_counts": zone_counts,
        "hard20_within_500m": within_500m,
        "hard20_covered_count_ge_1": sum(1 for v in within_500m.values() if v >= 1),
    }


def package_lamdong_colab_bundle(out_zip: str = None) -> str:
    zip_path = out_zip or os.path.join(ROOT_DIR, "training", "lamdong_v3_colab_bundle.zip")
    candidates = [
        "src/core/megaloc_arch.py",
        "src/core/megaloc_encoder.py",
        "src/core/hcmc_location_encoder.py",
        "src/core/image_encoder.py",
        "src/gis/__init__.py",
        "src/gis/projections.py",
        "src/gis/rff_layers.py",
        "src/gis/distance_metrics.py",
        "configs/regions/lamdong.json",
        "configs/places365/lamdong_anchor_pois.json",
        "configs/places365/hcmc_training_config.json",
        "data/lamdong_v1/lamdong_osm_pois.jsonl",
        "data/lamdong_v1/lamdong_catalog_v2_subset.jsonl",
        "docs/places365/eval_manifest_lamdong_hard20.csv",
        "training/__init__.py",
        "training/hcmc_meta_utils.py",
        "training/extract_hcmc_megaloc.py",
        "training/extract_hcmc_clip_features.py",
        "training/train_geoclip_hcmc.py",
        "training/train_lamdong_all_in_one.py",
        "training/data_meta/lamdong_v3_train_meta.csv",
        "training/data_meta/lamdong_v3_val_meta.csv",
        "training/data_meta/lamdong_v3_test_meta.csv",
        "training/data_meta/lamdong_train_meta.csv",
        "training/data_meta/lamdong_val_meta.csv",
        "training/data_meta/lamdong_test_meta.csv",
        "training/data_meta/lamdong_anchor_urls.json",
        "training/data_meta/lamdong_v3_split_audit.json",
    ]
    base_weights_optional = [
        "weights/image_encoder_mlp_weights.pth",
        "weights/location_encoder_weights.pth",
    ]

    included: List[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in candidates:
            full = os.path.join(ROOT_DIR, rel)
            if not os.path.exists(full):
                raise FileNotFoundError(f"Missing required Lam Dong bundle file: {full}")
            zf.write(full, arcname=rel)
            included.append(rel)
        for rel in base_weights_optional:
            full = os.path.join(ROOT_DIR, rel)
            if os.path.exists(full):
                zf.write(full, arcname=rel)
                included.append(rel)
        zf.writestr("src/__init__.py", "# Minimal Lam Dong Colab package init\n")
        zf.writestr("src/core/__init__.py", "# Minimal Lam Dong Colab package init\n")

    size_mb = os.path.getsize(zip_path) / (1024.0 * 1024.0)
    print(f"[LamDong Bundle] Created {zip_path} ({size_mb:.2f} MB, {len(included)} files)")
    return zip_path


def run_lamdong_split_pipeline(
    meta_dir: str,
    probe_urls: bool = True,
    build_bundle: bool = True,
) -> Dict[str, Any]:
    region_cfg = load_region_config("lamdong", root_dir=ROOT_DIR)
    tr_cfg = region_cfg.get("training") or {}
    v3_sp = ((tr_cfg.get("v3_data") or {}).get("v3_split")) or {"seed": 42, "train_ratio": 0.85, "val_ratio": 0.075, "test_ratio": 0.075}
    bal_deg = float(((tr_cfg.get("mapillary") or {}).get("balance_cell_deg")) or 0.001)

    mly_rows = read_meta_csv(os.path.join(meta_dir, "lamdong_mapillary_meta.csv"))
    kv_rows = read_meta_csv(os.path.join(meta_dir, "lamdong_kartaview_meta.csv"))
    wm_rows = read_meta_csv(os.path.join(meta_dir, "lamdong_wikimedia_meta.csv"))
    poi_rows = read_meta_csv(os.path.join(meta_dir, "lamdong_poi_centric_meta.csv"))

    raw_combined = mly_rows + kv_rows + wm_rows + poi_rows
    _, excl_urls, excl_seqs = extract_lamdong_hard20_exclusions(ROOT_DIR)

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

    # 1) V3 MegaLoc split (85 / 7.5 / 7.5)
    v3_tr, v3_va, v3_te, audit_v3 = split_by_sequence_groups(
        filtered,
        train_ratio=float(v3_sp["train_ratio"]),
        val_ratio=float(v3_sp["val_ratio"]),
        test_ratio=float(v3_sp["test_ratio"]),
        seed=int(v3_sp["seed"]),
    )
    write_meta_csv(os.path.join(meta_dir, "lamdong_v3_train_meta.csv"), v3_tr)
    write_meta_csv(os.path.join(meta_dir, "lamdong_v3_val_meta.csv"), v3_va)
    write_meta_csv(os.path.join(meta_dir, "lamdong_v3_test_meta.csv"), v3_te)

    # 2) GeoCLIP-LamDong split (80 / 10 / 10)
    gc_tr, gc_va, gc_te, audit_gc = split_by_sequence_groups(
        filtered,
        train_ratio=0.80,
        val_ratio=0.10,
        test_ratio=0.10,
        seed=int(v3_sp["seed"]),
    )
    write_meta_csv(os.path.join(meta_dir, "lamdong_train_meta.csv"), gc_tr)
    write_meta_csv(os.path.join(meta_dir, "lamdong_val_meta.csv"), gc_va)
    write_meta_csv(os.path.join(meta_dir, "lamdong_test_meta.csv"), gc_te)

    audit: Dict[str, Any] = {
        "schema_version": "lamdong_split_audit_v1.0",
        "region_id": "lamdong",
        "inputs": {
            "mapillary_rows": len(mly_rows),
            "kartaview_rows": len(kv_rows),
            "wikimedia_rows": len(wm_rows),
            "poi_centric_rows": len(poi_rows),
            "removed_hard20_holdout_leakage": removed_leakage,
            "excluded_hard20_sequences_count": len(excl_seqs),
        },
        "v3_split": audit_v3,
        "geoclip_split": audit_gc,
        "leakage_clean": bool(audit_v3["leakage_clean"] and audit_gc["leakage_clean"]),
        "coverage": compute_lamdong_zone_and_eval_coverage(filtered, region_cfg, ROOT_DIR),
    }
    if probe_urls:
        audit["cdn_probe_train"] = _probe_sample_urls(v3_tr, sample_n=25, timeout=8)

    audit_path = os.path.join(meta_dir, "lamdong_v3_split_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    if build_bundle:
        package_lamdong_colab_bundle()

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free Lam Dong V3 & GeoCLIP splits + Colab bundle")
    parser.add_argument("--meta-dir", default=os.path.join(ROOT_DIR, "training", "data_meta"))
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--no-bundle", action="store_true")
    args = parser.parse_args()
    audit = run_lamdong_split_pipeline(
        args.meta_dir,
        probe_urls=not args.no_probe,
        build_bundle=not args.no_bundle,
    )
    print("[LamDong Split Audit]", json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
