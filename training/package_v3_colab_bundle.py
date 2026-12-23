# ==============================================================================
# TOOL: Package Lightweight Google Colab V3-3 MegaLoc Bundle (<10 MB, 0 .jpg)
# RESPONSIBILITY: Zip V3 MegaLoc source code, HCMC V3 train/val/test metadata CSVs,
#                 and Hard-20 config for Colab T4 GPU extraction (V3-3 / V3-4)
# ==============================================================================

import os
import sys
import zipfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def package_v3_colab_bundle(out_zip: str = None) -> str:
    zip_path = out_zip or os.path.join(ROOT_DIR, "training", "hcmc_v3_megaloc_colab_bundle.zip")

    include_files = [
        "src/core/megaloc_arch.py",
        "src/core/megaloc_encoder.py",
        "src/core/megaloc_lora.py",
        "src/gis/__init__.py",
        "src/gis/projections.py",
        "src/gis/rff_layers.py",
        "src/gis/distance_metrics.py",
        "configs/places365/hcmc_training_config.json",
        "configs/places365/eval_query_plan_hcmc_hard20.json",
        "training/__init__.py",
        "training/hcmc_meta_utils.py",
        "training/extract_hcmc_megaloc.py",
        "training/train_v3_lora_vpr.py",
        "training/data_meta/hcmc_v3_train_meta.csv",
        "training/data_meta/hcmc_v3_val_meta.csv",
        "training/data_meta/hcmc_v3_test_meta.csv",
        "training/data_meta/hcmc_v3_split_audit.json",
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_files:
            full = os.path.join(ROOT_DIR, rel)
            if not os.path.exists(full):
                raise FileNotFoundError(f"Missing required V3 Colab bundle file: {full}")
            zf.write(full, arcname=rel)
        # Minimal package inits inside Colab workspace to avoid importing heavy V1/CLIP/EasyOCR deps
        zf.writestr("src/__init__.py", "# Minimal V3 Colab package init\n")
        zf.writestr("src/core/__init__.py", "# Minimal V3 Colab package init\n")

    size_mb = os.path.getsize(zip_path) / (1024.0 * 1024.0)
    print(f"[V3 Bundle] Created {zip_path} ({size_mb:.2f} MB, {len(include_files)} files)")
    return zip_path


if __name__ == "__main__":
    package_v3_colab_bundle()
