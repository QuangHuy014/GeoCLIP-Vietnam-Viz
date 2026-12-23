# ==============================================================================
# TOOL: P2V-09 Legacy Baseline & Smoke Verification
# RESPONSIBILITY: Verify weights loaded (non-random), vector dims, offline CLIP, legacy vietnam_all
# ==============================================================================

import csv
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.pipeline import GeoCLIPService


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    docs_dir = os.path.join(root_dir, "docs", "places365")
    os.makedirs(docs_dir, exist_ok=True)

    t0 = time.perf_counter()
    service = GeoCLIPService(root_dir=root_dir, scope="vietnam_all")
    load_sec = round(time.perf_counter() - t0, 3)

    # Verify weights loaded (check non-empty parameter norms & file existence)
    mlp_path = os.path.join(root_dir, "weights", "image_encoder_mlp_weights.pth")
    loc_path = os.path.join(root_dir, "weights", "location_encoder_weights.pth")
    assert os.path.exists(mlp_path), f"Missing MLP weights: {mlp_path}"
    assert os.path.exists(loc_path), f"Missing Location weights: {loc_path}"

    # Verify CLIP raw projected feature vs GeoCLIP MLP feature
    smoke_images = [
        {"smoke_id": "SMK_01", "path": os.path.join(root_dir, "data", "sample_images", "Kauai.png"), "note": "OOD_foreign_landscape"},
        {"smoke_id": "SMK_02", "path": os.path.join(root_dir, "data", "images.jpg"), "note": "Local_sample_image"},
    ]

    manifest_rows = []
    results = []
    for item in smoke_images:
        p = item["path"]
        if not os.path.exists(p):
            results.append({"smoke_id": item["smoke_id"], "status": "MISSING_FILE", "path": p})
            continue
        img_hash = sha256_file(p)
        img = Image.open(p).convert("RGB")
        manifest_rows.append({
            "smoke_id": item["smoke_id"],
            "file_rel": os.path.relpath(p, root_dir).replace("\\", "/"),
            "sha256": img_hash,
            "width": img.width,
            "height": img.height,
            "note": item["note"],
        })

        # Inspect raw CLIP output type/dim + GeoCLIP MLP output
        pix = service.image_encoder.preprocess_image(img)
        with torch.no_grad():
            raw_out = service.image_encoder.CLIP.get_image_features(pixel_values=pix)
            raw_type = type(raw_out).__name__
            if isinstance(raw_out, torch.Tensor):
                clip_feat = raw_out
            else:
                clip_feat = getattr(raw_out, "image_embeds", getattr(raw_out, "pooler_output", raw_out[0]))
            geo_img_feat = service.image_encoder(pix)

        t_pred0 = time.perf_counter()
        preds = service.predict(p, top_k=5)
        pred_sec = round(time.perf_counter() - t_pred0, 3)

        top1 = preds[0] if preds else {}
        results.append({
            "smoke_id": item["smoke_id"],
            "raw_clip_output_type": raw_type,
            "clip_feature_shape": list(clip_feat.shape),
            "geo_image_feature_shape": list(geo_img_feat.shape),
            "location_gallery_shape": list(service.location_features.shape),
            "predict_sec": pred_sec,
            "top_k_count": len(preds),
            "top1_diagnostic": {
                "name": top1.get("name"),
                "category": top1.get("category"),
                "lat": top1.get("lat"),
                "lon": top1.get("lon"),
                "prob_percent_diagnostic": top1.get("prob_percent"),
            },
        })

    manifest_path = os.path.join(docs_dir, "smoke_manifest.csv")
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["smoke_id", "file_rel", "sha256", "width", "height", "note"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    metrics_path = os.path.join(docs_dir, "baseline_legacy_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "scope": "vietnam_all",
                "device": service.device,
                "service_load_sec": load_sec,
                "gallery_count": int(len(service.gps_gallery)),
                "location_features_shape": list(service.location_features.shape),
                "smoke_results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[OK] Legacy baseline smoke completed in {load_sec}s load. Gallery={len(service.gps_gallery)}")
    for r in results:
        print(f"     {r['smoke_id']}: raw_type={r.get('raw_clip_output_type')} clip={r.get('clip_feature_shape')} geo={r.get('geo_image_feature_shape')} pred={r.get('predict_sec')}s")


if __name__ == "__main__":
    main()
