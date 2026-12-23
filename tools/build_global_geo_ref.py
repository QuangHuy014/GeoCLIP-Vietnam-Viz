# ==============================================================================
# TOOL: Build Global GeoCLIP Reference Matrix for OOD Guard 2A (P6)
# RESPONSIBILITY: Pre-encode data/coordinates_100K.csv into global_geo_ref.npy
# ==============================================================================

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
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


def main():
    parser = argparse.ArgumentParser(description="Build global GeoCLIP OOD reference index")
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    parser.add_argument("--data-dir", default=os.path.join(root_dir, "data", "poi_v2"))
    parser.add_argument("--global-csv", default=os.path.join(root_dir, "data", "coordinates_100K.csv"))
    parser.add_argument("--weights", default=os.path.join(root_dir, "weights", "location_encoder_weights.pth"))
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()

    out_dir = os.path.join(args.data_dir, args.catalog_version)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.global_csv)[["LAT", "LON"]].drop_duplicates().reset_index(drop=True)
    coords_np = df[["LAT", "LON"]].to_numpy(dtype=np.float32)
    coords_t = torch.from_numpy(coords_np)

    _ = torch.load(args.weights, map_location="cpu", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loc_enc = LocationEncoder(weights_path=args.weights).to(device)
    loc_enc.eval()

    t0 = time.perf_counter()
    vecs = []
    with torch.inference_mode():
        for start in range(0, len(coords_t), args.batch_size):
            batch = coords_t[start:start + args.batch_size].to(device)
            feat = F.normalize(loc_enc(batch).float(), p=2, dim=-1)
            vecs.append(feat.cpu().numpy().astype(np.float32))
    mat = np.concatenate(vecs, axis=0).astype(np.float32)

    ref_path = os.path.join(out_dir, "global_geo_ref.npy")
    coords_path = os.path.join(out_dir, "global_geo_coords.npy")
    tmp_ref = ref_path + ".tmp.npy"
    tmp_coords = coords_path + ".tmp.npy"
    np.save(tmp_ref, mat, allow_pickle=False)
    np.save(tmp_coords, coords_np, allow_pickle=False)
    os.replace(tmp_ref, ref_path)
    os.replace(tmp_coords, coords_path)

    manifest = {
        "global_ref_version": "geoclip_global_100k_v1.0",
        "num_rows": int(mat.shape[0]),
        "dim": int(mat.shape[1]),
        "dtype": "float32",
        "source_csv_sha256": sha256_file(args.global_csv),
        "location_weights_sha256": sha256_file(args.weights),
        "build_sec": round(time.perf_counter() - t0, 2),
        "artifacts": {
            "global_geo_ref.npy": sha256_file(ref_path),
            "global_geo_coords.npy": sha256_file(coords_path),
        },
    }
    m_path = os.path.join(out_dir, "global_geo_manifest.json")
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[OK] Global geo ref built: shape={mat.shape} in {manifest['build_sec']}s")


if __name__ == "__main__":
    main()
