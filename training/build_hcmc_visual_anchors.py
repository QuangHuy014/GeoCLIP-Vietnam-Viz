# ==============================================================================
# MODULE: Build Compact HCMC Visual Centroid Anchors (~0.5-1.5 MB, 0 .jpg stored)
# RESPONSIBILITY: Stream Wikimedia landmark URLs into RAM -> dedup against eval
#                 dHash (<=4) -> extract L2-normalized CLIP 768D fp16 vectors
# ==============================================================================

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, CLIPModel

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.evaluation.poi_v2_benchmark import compute_dhash, hamming_hex

USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/)"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_eval_dhashes(root_dir: str) -> List[str]:
    """Load dHashes of all local eval images so zero near-duplicates enter visual anchors."""
    parent = os.path.dirname(root_dir)
    hashes: List[str] = []
    for folder in ("v1_wikimedia", "p6_holdout_wikimedia", "hcmc_stage4_holdout"):
        attr = os.path.join(parent, "eval_images", folder, "attributions.csv")
        if not os.path.exists(attr):
            continue
        import csv
        with open(attr, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                dh = (row.get("dhash") or "").strip()
                if dh:
                    hashes.append(dh)
    return hashes


def _fetch_pil(url: str, timeout: int = 20) -> Optional[Image.Image]:
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            im = Image.open(io.BytesIO(raw))
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            if im.width < 64 or im.height < 64:
                return None
            return im
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def build_visual_anchors(
    anchor_urls_path: str,
    out_dir: str,
    clip_model_name: str = "openai/clip-vit-large-patch14",
    max_vecs_per_anchor: int = 6,
    offline_model: bool = True,
) -> Dict[str, Any]:
    with open(anchor_urls_path, "r", encoding="utf-8") as f:
        anchor_map: Dict[str, Dict[str, Any]] = json.load(f)

    eval_dhashes = load_eval_dhashes(ROOT_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Visual Anchors] Loading CLIP {clip_model_name} on {device} (eval dHashes={len(eval_dhashes)})", flush=True)

    clip_model = CLIPModel.from_pretrained(clip_model_name, local_files_only=offline_model).to(device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    processor = AutoProcessor.from_pretrained(clip_model_name, local_files_only=offline_model)

    all_vecs: List[np.ndarray] = []
    anchor_rows: List[Dict[str, Any]] = []
    vec_cursor = 0
    blocked_near_dups = 0

    for idx, (pid, info) in enumerate(anchor_map.items(), start=1):
        urls = list(info.get("urls") or [])[:10]
        if not urls:
            continue

        with ThreadPoolExecutor(max_workers=4) as pool:
            imgs_raw = list(pool.map(_fetch_pil, urls))

        clean_imgs: List[Image.Image] = []
        seen_local_dh: List[str] = []
        for im in imgs_raw:
            if im is None:
                continue
            dh = compute_dhash(im)
            if any(hamming_hex(dh, edh) <= 4 for edh in eval_dhashes):
                blocked_near_dups += 1
                continue
            if any(hamming_hex(dh, ldh) <= 4 for ldh in seen_local_dh):
                continue
            seen_local_dh.append(dh)
            clean_imgs.append(im)
            if len(clean_imgs) >= max_vecs_per_anchor:
                break

        if not clean_imgs:
            continue

        inputs = processor(images=clean_imgs, return_tensors="pt")
        pix = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            out = clip_model.get_image_features(pixel_values=pix)
            if not isinstance(out, torch.Tensor):
                out = getattr(out, "image_embeds", getattr(out, "pooler_output", out[0]))
            vecs = F.normalize(out.float(), p=2, dim=-1).detach().cpu().numpy().astype(np.float16)

        all_vecs.append(vecs)
        n_v = int(vecs.shape[0])
        anchor_rows.append(
            {
                "poi_id": pid,
                "name": info["name"],
                "category": info["category"],
                "lat": float(info["lat"]),
                "lon": float(info["lon"]),
                "vec_start": vec_cursor,
                "vec_end": vec_cursor + n_v,
                "num_views": n_v,
            }
        )
        vec_cursor += n_v
        if idx % 10 == 0 or idx == len(anchor_map):
            print(f"[Visual Anchors {idx}/{len(anchor_map)}] anchors_built={len(anchor_rows)} | total_vecs={vec_cursor}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    npy_path = os.path.join(out_dir, "hcmc_visual_anchors.npy")
    meta_path = os.path.join(out_dir, "hcmc_visual_anchors_meta.json")

    final_arr = np.concatenate(all_vecs, axis=0).astype(np.float16) if all_vecs else np.zeros((0, 768), dtype=np.float16)
    np.save(npy_path, final_arr)

    meta = {
        "schema_version": "hcmc_visual_anchors_v1.0",
        "clip_model_name": clip_model_name,
        "num_anchors": len(anchor_rows),
        "total_vectors": int(final_arr.shape[0]),
        "dim": int(final_arr.shape[1]) if final_arr.ndim == 2 else 768,
        "dtype": "float16",
        "blocked_eval_near_dups": blocked_near_dups,
        "anchors": anchor_rows,
        "artifacts": {
            "hcmc_visual_anchors.npy": _sha256_file(npy_path),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    size_kb = os.path.getsize(npy_path) / 1024.0
    print(f"[Visual Anchors Done] {len(anchor_rows)} anchors, {final_arr.shape[0]} vectors ({size_kb:.1f} KB) | blocked_dups={blocked_near_dups}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact HCMC Visual Centroid Anchors (~1 MB, 0 .jpg)")
    parser.add_argument("--anchor-urls", default=os.path.join(ROOT_DIR, "training", "data_meta", "hcmc_anchor_urls.json"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "weights", "geoclip_hcmc"))
    args = parser.parse_args()
    build_visual_anchors(args.anchor_urls, args.out_dir)


if __name__ == "__main__":
    main()
