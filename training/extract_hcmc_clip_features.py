# ==============================================================================
# MODULE: Streaming CLIP Feature Extractor for GeoCLIP-HCMC (Stage 2 / Colab)
# RESPONSIBILITY: Fetch HCMC train/val/test URLs into RAM -> extract raw 768D CLIP
#                 features (float16) with shard checkpoints -> 0 .jpg files on disk
# ==============================================================================

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, CLIPModel

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/)"


def _refresh_mapillary_url(source_image_id: str, token: Optional[str], timeout: int = 15) -> Optional[str]:
    if not token or not source_image_id:
        return None
    req = urllib.request.Request(
        f"https://graph.mapillary.com/{source_image_id}?fields=thumb_1024_url,thumb_2048_url&access_token={token}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("thumb_1024_url") or data.get("thumb_2048_url") or "").strip() or None
    except Exception:
        return None


def _download_rgb_image(row: Dict[str, str], timeout: int = 20) -> Optional[Tuple[str, float, float, Image.Image]]:
    url = str(row.get("image_url") or "").strip()
    if not url:
        return None
    uid = row["record_uid"]
    try:
        lat = float(row["lat"])
        lon = float(row["lon"])
    except (TypeError, ValueError):
        return None

    mly_token = os.environ.get("MAPILLARY_TOKEN", "").strip() or None
    refreshed = False

    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            im = Image.open(io.BytesIO(raw))
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            if im.width < 32 or im.height < 32:
                return None
            return (uid, lat, lon, im)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 410) and not refreshed and row.get("source") == "mapillary_v4" and mly_token:
                new_url = _refresh_mapillary_url(str(row.get("source_image_id") or ""), mly_token)
                refreshed = True
                if new_url:
                    url = new_url
                    continue
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def _extract_raw_clip_projected(clip_model: CLIPModel, pixel_values: torch.Tensor) -> torch.Tensor:
    """Match StandaloneImageEncoder._extract_clip_projected (raw 768D before MLP)."""
    out = clip_model.get_image_features(pixel_values=pixel_values)
    if not isinstance(out, torch.Tensor):
        out = getattr(out, "image_embeds", getattr(out, "pooler_output", out[0]))
    return out


def extract_split_features(
    csv_path: str,
    out_dir: str,
    split_name: str,
    clip_model_name: str = "openai/clip-vit-large-patch14",
    batch_size: int = 32,
    workers: int = 8,
    checkpoint_every: int = 2000,
    resume: bool = True,
    max_rows: Optional[int] = None,
    offline: bool = False,
) -> Dict[str, Any]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_rows is not None:
        rows = rows[:max_rows]

    os.makedirs(out_dir, exist_ok=True)
    ckpt_npz = os.path.join(out_dir, f"_ckpt_{split_name}.npz")
    ckpt_uids_json = os.path.join(out_dir, f"_ckpt_{split_name}_uids.json")

    done_uids: List[str] = []
    done_feats: List[np.ndarray] = []
    done_coords: List[np.ndarray] = []
    seen_attempted: set = set()

    if resume and os.path.exists(ckpt_npz) and os.path.exists(ckpt_uids_json):
        with open(ckpt_uids_json, "r", encoding="utf-8") as f:
            meta_ckpt = json.load(f)
        done_uids = list(meta_ckpt["uids"])
        seen_attempted = set(meta_ckpt.get("attempted_uids", done_uids))
        npz = np.load(ckpt_npz, allow_pickle=False)
        done_feats = [npz["features"]]
        done_coords = [npz["coords"]]
        print(f"[{split_name}] Resumed checkpoint: {len(done_uids)} extracted, {len(seen_attempted)} attempted", flush=True)

    pending = [r for r in rows if r["record_uid"] not in seen_attempted]
    if not pending and os.path.exists(os.path.join(out_dir, f"hcmc_{split_name}_clip_fp16.npy")):
        return {
            "split": split_name,
            "extracted": len(done_uids),
            "skipped_failed": len(seen_attempted) - len(done_uids),
        }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{split_name}] Loading CLIP {clip_model_name} on {device} | pending={len(pending)}", flush=True)

    clip_model = CLIPModel.from_pretrained(clip_model_name, local_files_only=offline).to(device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    processor = AutoProcessor.from_pretrained(clip_model_name, local_files_only=offline)

    def save_checkpoint() -> None:
        if not done_feats:
            return
        cat_f = np.concatenate(done_feats, axis=0).astype(np.float16)
        cat_c = np.concatenate(done_coords, axis=0).astype(np.float32)
        np.savez(ckpt_npz, features=cat_f, coords=cat_c)
        with open(ckpt_uids_json, "w", encoding="utf-8") as f:
            json.dump({"uids": done_uids, "attempted_uids": sorted(seen_attempted)}, f)
        done_feats.clear()
        done_coords.clear()
        done_feats.append(cat_f)
        done_coords.append(cat_c)

    processed_since_ckpt = 0
    failed_count = 0
    chunk_step = max(batch_size * 4, 128)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pending), chunk_step):
            chunk = pending[start : start + chunk_step]
            decoded_items = list(pool.map(_download_rgb_image, chunk))

            valid_batch: List[Tuple[str, float, float, Image.Image]] = []
            for row_orig, dec in zip(chunk, decoded_items):
                seen_attempted.add(row_orig["record_uid"])
                if dec is None:
                    failed_count += 1
                else:
                    valid_batch.append(dec)

            # Encode in micro-batches
            for b_start in range(0, len(valid_batch), batch_size):
                sub = valid_batch[b_start : b_start + batch_size]
                imgs = [x[3] for x in sub]
                inputs = processor(images=imgs, return_tensors="pt")
                pix = inputs["pixel_values"].to(device=device)
                with torch.inference_mode():
                    if device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            feat = _extract_raw_clip_projected(clip_model, pix)
                    else:
                        feat = _extract_raw_clip_projected(clip_model, pix)
                feat_np = feat.detach().cpu().numpy().astype(np.float16)
                coords_np = np.asarray([[x[1], x[2]] for x in sub], dtype=np.float32)
                done_feats.append(feat_np)
                done_coords.append(coords_np)
                done_uids.extend(x[0] for x in sub)

            processed_since_ckpt += len(chunk)
            if processed_since_ckpt >= checkpoint_every:
                save_checkpoint()
                processed_since_ckpt = 0
                print(
                    f"[{split_name}] {min(start + len(chunk), len(pending))}/{len(pending)} "
                    f"| saved={len(done_uids)} | failed={failed_count}",
                    flush=True,
                )

    final_feats = np.concatenate(done_feats, axis=0).astype(np.float16) if done_feats else np.zeros((0, 768), dtype=np.float16)
    final_coords = np.concatenate(done_coords, axis=0).astype(np.float32) if done_coords else np.zeros((0, 2), dtype=np.float32)

    feat_path = os.path.join(out_dir, f"hcmc_{split_name}_clip_fp16.npy")
    coord_path = os.path.join(out_dir, f"hcmc_{split_name}_coords.npy")
    uid_path = os.path.join(out_dir, f"hcmc_{split_name}_uids.json")

    np.save(feat_path, final_feats)
    np.save(coord_path, final_coords)
    with open(uid_path, "w", encoding="utf-8") as f:
        json.dump(done_uids, f)

    # Clean temporary checkpoints once consolidated cleanly
    for p in (ckpt_npz, ckpt_uids_json):
        if os.path.exists(p):
            os.remove(p)

    return {
        "split": split_name,
        "extracted": int(final_feats.shape[0]),
        "dim": int(final_feats.shape[1]) if final_feats.ndim == 2 else 768,
        "skipped_failed": failed_count,
        "feature_file": feat_path,
        "coord_file": coord_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Stream URLs & extract raw CLIP fp16 features (0 .jpg stored)")
    parser.add_argument("--meta-dir", default=os.path.join(ROOT_DIR, "training", "data_meta"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "data", "hcmc_v1", "clip_cache"))
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    summary = {}
    for sp in ("train", "val", "test"):
        csv_path = os.path.join(args.meta_dir, f"hcmc_{sp}_meta.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing split CSV: {csv_path}")
        summary[sp] = extract_split_features(
            csv_path=csv_path,
            out_dir=args.out_dir,
            split_name=sp,
            clip_model_name=args.clip_model,
            batch_size=args.batch_size,
            workers=args.workers,
            checkpoint_every=args.checkpoint_every,
            resume=not args.no_resume,
            max_rows=args.max_rows,
            offline=args.offline,
        )
    print("[Stage 2 Extraction Summary]", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
