# ==============================================================================
# TOOL: Package Lightweight Google Colab Training Bundle (~14 MB, 0 .jpg files)
# RESPONSIBILITY: Zip required source files, HCMC metadata CSVs & base .pth weights
#                 (excluding raw vietnam_landmarks.csv, 26k full catalog, .env, .jpg)
# ==============================================================================

import json
import os
import sys
import zipfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def build_hcmc_catalog_subset(root_dir: str) -> str:
    cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        bounds = json.load(f)["bounds"]

    src_jsonl = os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007", "catalog.jsonl")
    out_jsonl = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)

    kept = 0
    with open(src_jsonl, "r", encoding="utf-8") as fin, open(out_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            la, lo = float(rec["lat"]), float(rec["lon"])
            if float(bounds["lat_min"]) <= la <= float(bounds["lat_max"]) and float(bounds["lon_min"]) <= lo <= float(bounds["lon_max"]):
                fout.write(s + "\n")
                kept += 1
    print(f"[Bundle] Extracted HCMC Catalog V2 subset: {kept} POIs -> {out_jsonl}")
    return out_jsonl


def package_colab_bundle(out_zip: str = None) -> str:
    build_hcmc_catalog_subset(ROOT_DIR)
    zip_path = out_zip or os.path.join(ROOT_DIR, "training", "geoclip_hcmc_colab_bundle.zip")

    include_files = [
        "src/core/hcmc_location_encoder.py",
        "src/core/location_encoder.py",
        "src/gis/__init__.py",
        "src/gis/projections.py",
        "src/gis/rff_layers.py",
        "src/gis/distance_metrics.py",
        "configs/places365/hcmc_training_config.json",
        "data/hcmc_v1/hcmc_osm_pois.jsonl",
        "data/hcmc_v1/hcmc_catalog_v2_subset.jsonl",
        "training/__init__.py",
        "training/hcmc_meta_utils.py",
        "training/extract_hcmc_clip_features.py",
        "training/train_geoclip_hcmc.py",
        "training/data_meta/hcmc_train_meta.csv",
        "training/data_meta/hcmc_val_meta.csv",
        "training/data_meta/hcmc_test_meta.csv",
        "training/data_meta/hcmc_split_audit.json",
        "weights/image_encoder_mlp_weights.pth",
        "weights/location_encoder_weights.pth",
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_files:
            full = os.path.join(ROOT_DIR, rel)
            if not os.path.exists(full):
                raise FileNotFoundError(f"Missing required bundle file: {full}")
            zf.write(full, arcname=rel)
        # Minimal package inits inside Colab bundle to avoid importing V1 pipeline/ocr/matcher
        zf.writestr("src/__init__.py", "# Minimal Colab package init\n")
        zf.writestr("src/core/__init__.py", "# Minimal Colab package init\n")

    size_mb = os.path.getsize(zip_path) / (1024.0 * 1024.0)
    print(f"[Bundle] Created {zip_path} ({size_mb:.2f} MB, {len(include_files)} files)")
    return zip_path


if __name__ == "__main__":
    package_colab_bundle()
