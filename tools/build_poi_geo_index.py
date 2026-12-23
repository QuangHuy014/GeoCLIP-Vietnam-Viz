# ==============================================================================
# TOOL: Build Full-Catalog GeoCLIP Location Embeddings Index (P4-04)
# RESPONSIBILITY: Batch-encode Catalog V2 LAT/LON into L2-normalized float32 .npy
# ==============================================================================

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.location_encoder import LocationEncoder


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_npy(path: str, arr: np.ndarray) -> None:
    tmp_path = path + ".tmp.npy"
    np.save(tmp_path, arr, allow_pickle=False)
    os.replace(tmp_path, path)


def atomic_write_json(path: str, obj: Any) -> None:
    tmp_path = path + ".tmp.json"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def load_catalog_records(catalog_dir: str) -> List[Dict[str, Any]]:
    jsonl_path = os.path.join(catalog_dir, "catalog.jsonl")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Missing catalog.jsonl: {jsonl_path}")
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(description="Build GeoCLIP location embeddings for Catalog V2")
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    parser.add_argument("--data-dir", default=os.path.join(root_dir, "data", "poi_v2"))
    parser.add_argument("--weights", default=os.path.join(root_dir, "weights", "location_encoder_weights.pth"))
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Required LocationEncoder weights missing: {args.weights}")

    # Verify weights load safely with weights_only=True
    _ = torch.load(args.weights, map_location="cpu", weights_only=True)
    weights_sha256 = sha256_file(args.weights)

    catalog_dir = os.path.join(args.data_dir, args.catalog_version)
    with open(os.path.join(catalog_dir, "catalog_manifest.json"), "r", encoding="utf-8") as f:
        cat_manifest = json.load(f)

    records = load_catalog_records(catalog_dir)
    n_pois = len(records)
    poi_ids = [r["poi_id"] for r in records]

    coords = []
    for r in records:
        lat, lon = float(r["lat"]), float(r["lon"])
        if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError(f"Invalid coordinate in {r['poi_id']}: ({lat}, {lon})")
        if lat == 0.0 and lon == 0.0:
            raise ValueError(f"Forbidden (0,0) coordinate in {r['poi_id']}")
        coords.append([lat, lon])

    coords_tensor = torch.tensor(coords, dtype=torch.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loc_enc = LocationEncoder(weights_path=args.weights).to(device)
    loc_enc.eval()

    t0 = time.perf_counter()
    vecs = []
    with torch.inference_mode():
        for start in range(0, n_pois, args.batch_size):
            batch = coords_tensor[start:start + args.batch_size].to(device)
            feat = loc_enc(batch)
            feat = F.normalize(feat.float(), p=2, dim=-1)
            vecs.append(feat.cpu().numpy().astype(np.float32))

    geo_matrix = np.concatenate(vecs, axis=0).astype(np.float32)
    if geo_matrix.shape != (n_pois, 512):
        raise RuntimeError(f"Unexpected geo matrix shape: {geo_matrix.shape}")
    if not np.isfinite(geo_matrix).all():
        raise RuntimeError("Non-finite values in geo_embeddings")
    norms = np.linalg.norm(geo_matrix, axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-3):
        raise RuntimeError("Geo embeddings failed unit-norm check")

    geo_npy_path = os.path.join(catalog_dir, "geo_embeddings.npy")
    poi_ids_path = os.path.join(catalog_dir, "poi_ids.json")
    atomic_write_npy(geo_npy_path, geo_matrix)
    if not os.path.exists(poi_ids_path):
        atomic_write_json(poi_ids_path, poi_ids)
    else:
        with open(poi_ids_path, "r", encoding="utf-8") as f:
            existing_ids = json.load(f)
        if existing_ids != poi_ids:
            raise RuntimeError("poi_ids.json order mismatch against catalog.jsonl")

    geo_manifest = {
        "catalog_version": args.catalog_version,
        "catalog_content_sha256": cat_manifest["catalog_content_sha256"],
        "location_weights_sha256": weights_sha256,
        "coord_order": "LAT_LON",
        "num_rows": n_pois,
        "dim": 512,
        "dtype": "float32",
        "l2_normalized": True,
        "build_sec": round(time.perf_counter() - t0, 2),
        "artifacts": {
            "geo_embeddings.npy": sha256_file(geo_npy_path),
            "poi_ids.json": sha256_file(poi_ids_path),
        },
    }
    atomic_write_json(os.path.join(catalog_dir, "geo_index_manifest.json"), geo_manifest)

    # Combine unified index_manifest.json if text_index_manifest.json is also present
    text_m_path = os.path.join(catalog_dir, "text_index_manifest.json")
    if os.path.exists(text_m_path):
        with open(text_m_path, "r", encoding="utf-8") as f:
            text_m = json.load(f)
        combined = {
            "catalog_version": args.catalog_version,
            "catalog_content_sha256": cat_manifest["catalog_content_sha256"],
            "taxonomy_version": cat_manifest["taxonomy_version"],
            "prompt_version": text_m["prompt_version"],
            "template_mode": text_m["template_mode"],
            "clip_model_name": text_m["clip_model_name"],
            "location_weights_sha256": weights_sha256,
            "num_rows": n_pois,
            "text_dim": text_m["dim"],
            "geo_dim": 512,
            "artifacts": {
                "catalog.jsonl": cat_manifest["artifacts"]["catalog.jsonl"],
                "poi_ids.json": sha256_file(poi_ids_path),
                "text_embeddings.npy": text_m["artifacts"]["text_embeddings.npy"],
                "geo_embeddings.npy": geo_manifest["artifacts"]["geo_embeddings.npy"],
            },
        }
        atomic_write_json(os.path.join(catalog_dir, "index_manifest.json"), combined)

    print(f"[OK] Geo index ready: shape={geo_matrix.shape} in {geo_manifest['build_sec']}s")


if __name__ == "__main__":
    main()
