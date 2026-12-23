# ==============================================================================
# MODULE: Lam Dong Multi-Engine Colab All-in-One Pipeline (Stage LD-3)
# RESPONSIBILITY:
#   1) Stream 20,349 Lam Dong street URLs -> MegaLoc Zero-Shot PCA-1024 (whiten=False)
#   2) Stream 20,349 Lam Dong URLs -> CLIP ViT-L/14 fp16 -> Train GeoCLIP-LamDong
#      with Adaptive 3-Zone GPS Gallery (Dalat + Bao Loc + POIs/QL20 corridor)
#   3) Stream 54 Lam Dong Visual Centroid Anchors -> dedup against Hard-20 dHash
# ==============================================================================

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.hcmc_location_encoder import HCMCGeoLocationEncoder, TrainableImageEncoderMLP
from src.core.megaloc_encoder import MegaLocEncoder, fit_pca_whitening, project_pca_whitening, save_pca_artifacts
from training.extract_hcmc_clip_features import _download_rgb_image, _extract_raw_clip_projected
from training.extract_hcmc_megaloc import evaluate_vpr_retrieval, extract_split_megaloc_8448
from training.train_geoclip_hcmc import (
    add_gps_jitter_meters,
    approx_distance_matrix_meters,
    encode_gallery_coords,
    evaluate_localization,
)

USER_AGENT = "VivuPlan-GeoCLIP-LamDong/1.0 (https://infinite-instinct-web.onrender.com/)"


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


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash_pil(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = np.asarray(gray, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:0{(hash_size * hash_size) // 4}x}"


def _hamming_hex(h1: str, h2: str) -> int:
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except (TypeError, ValueError):
        return 64


def load_lamdong_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    path = config_path or os.path.join(ROOT_DIR, "configs", "regions", "lamdong.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_lamdong_eval_dhashes(eval_manifest_csv: Optional[str] = None) -> List[str]:
    path = eval_manifest_csv or os.path.join(ROOT_DIR, "docs", "places365", "eval_manifest_lamdong_hard20.csv")
    if not os.path.exists(path):
        return []
    hashes: List[str] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            dh = str(row.get("dhash") or "").strip().lower()
            if dh:
                hashes.append(dh)
    return hashes


# ------------------------------------------------------------------------------
# STEP 1: MegaLoc Zero-Shot PCA-1024 (whiten=False) for Lam Dong V3
# ------------------------------------------------------------------------------
def run_lamdong_megaloc_v3(
    meta_dir: str,
    cache_dir: str,
    out_dir: str,
    region_cfg_path: Optional[str] = None,
    pca_dim: Optional[int] = None,
    whiten: bool = False,
    batch_size: int = 64,
    workers: int = 16,
    checkpoint_every: int = 2000,
    resume: bool = True,
    max_rows: Optional[int] = None,
    cleanup_raw_8448: bool = True,
    offline: bool = False,
    custom_megaloc_encoder: Optional[Any] = None,
) -> Dict[str, Any]:
    cfg = load_lamdong_config(region_cfg_path)
    af = cfg.get("artifacts_filenames") or {}
    target_pca_dim = int(pca_dim or (cfg.get("training") or {}).get("megaloc_pca_dim") or 1024)

    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    enc = custom_megaloc_encoder or MegaLocEncoder(
        root_dir=ROOT_DIR,
        offline=offline,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    split_info: Dict[str, Dict[str, Any]] = {}
    for split_in, split_out in (("train", "ref"), ("val", "val"), ("test", "test")):
        csv_path = os.path.join(meta_dir, f"lamdong_v3_{split_in}_meta.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing Lam Dong V3 split CSV: {csv_path}")
        split_info[split_out] = extract_split_megaloc_8448(
            csv_path=csv_path,
            cache_dir=cache_dir,
            split_name=split_out,
            encoder=enc,
            batch_size=batch_size,
            workers=workers,
            checkpoint_every=checkpoint_every,
            resume=resume,
            max_rows=max_rows,
        )

    ref_8448 = np.load(split_info["ref"]["feat_path"], allow_pickle=False)
    ref_coords = np.load(split_info["ref"]["coord_path"], allow_pickle=False).astype(np.float32)
    with open(split_info["ref"]["meta_path"], "r", encoding="utf-8") as f:
        ref_meta = json.load(f)

    actual_pca_dim = min(target_pca_dim, int(ref_8448.shape[1]), int(ref_8448.shape[0]))
    pca_dict = fit_pca_whitening(ref_8448, out_dim=actual_pca_dim, whiten=bool(whiten), chunk_size=4096)
    save_pca_artifacts(out_dir, pca_dict)

    all_seqs: List[str] = list(ref_meta["seqs"])
    for sk in ("val", "test"):
        with open(split_info[sk]["meta_path"], "r", encoding="utf-8") as f:
            all_seqs.extend(json.load(f)["seqs"])
    seq_vocab = {s: i for i, s in enumerate(sorted(set(all_seqs)))}
    with open(os.path.join(out_dir, "megaloc_seq_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(seq_vocab, f)

    ref_feats_name = af.get("v3_ref_feats", "megaloc_ref_pca512_fp16.npy")
    ref_coords_name = af.get("v3_ref_coords", "megaloc_ref_coords.npy")
    ref_seqs_name = af.get("v3_ref_seqs", "megaloc_ref_seq_ids.npy")

    def _export(split_key: str, feats_8448: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr8448 = feats_8448 if feats_8448 is not None else np.load(split_info[split_key]["feat_path"], allow_pickle=False)
        coords = np.load(split_info[split_key]["coord_path"], allow_pickle=False).astype(np.float32)
        with open(split_info[split_key]["meta_path"], "r", encoding="utf-8") as f:
            sm = json.load(f)
        seq_ids = np.asarray([seq_vocab[s] for s in sm["seqs"]], dtype=np.int32)
        pca_fp16 = project_pca_whitening(
            arr8448,
            pca_mean=pca_dict["mean"],
            pca_components=pca_dict["components"],
            pca_scales=pca_dict["scales"],
            as_fp16=True,
        )
        fn_feat = ref_feats_name if split_key == "ref" else f"megaloc_{split_key}_pca512_fp16.npy"
        fn_coord = ref_coords_name if split_key == "ref" else f"megaloc_{split_key}_coords.npy"
        fn_seq = ref_seqs_name if split_key == "ref" else f"megaloc_{split_key}_seq_ids.npy"
        np.save(os.path.join(out_dir, fn_feat), pca_fp16)
        np.save(os.path.join(out_dir, fn_coord), coords)
        np.save(os.path.join(out_dir, fn_seq), seq_ids)
        return pca_fp16, coords, seq_ids

    ref_pca, ref_coords, ref_seq_ids = _export("ref", feats_8448=ref_8448)
    val_pca, val_coords, _ = _export("val")
    test_8448 = np.load(split_info["test"]["feat_path"], allow_pickle=False)
    test_pca, test_coords, _ = _export("test", feats_8448=test_8448)

    e3_test_8448 = evaluate_vpr_retrieval(test_8448, test_coords, ref_8448, ref_coords, ref_seq_ids=ref_seq_ids)
    e3_test_pca = evaluate_vpr_retrieval(test_pca, test_coords, ref_pca, ref_coords, ref_seq_ids=ref_seq_ids)
    e3_val_pca = evaluate_vpr_retrieval(val_pca, val_coords, ref_pca, ref_coords, ref_seq_ids=ref_seq_ids)

    if cleanup_raw_8448:
        for sk in ("ref", "val", "test"):
            fp = split_info[sk]["feat_path"]
            if os.path.exists(fp):
                os.remove(fp)

    drop_acc200 = round(float(e3_test_8448["top1"]["acc_200m"] - e3_test_pca["top1"]["acc_200m"]), 2)
    artifacts_sha = {
        fn: _sha256_file(os.path.join(out_dir, fn))
        for fn in sorted(os.listdir(out_dir))
        if fn.endswith((".npy", ".json"))
    }

    manifest = {
        "schema_version": "lamdong_v3_megaloc_v1.0",
        "region_id": cfg.get("region_id", "lamdong"),
        "model": "gmberton/MegaLoc (DINOv2-ViT-B/14 + SALAD)",
        "use_lora": False,
        "whiten": bool(whiten),
        "raw_feat_dim": int(getattr(enc, "feat_dim", 8448)),
        "pca_dim": int(actual_pca_dim),
        "pca_explained_variance_ratio": pca_dict["explained_variance_ratio"],
        "counts": {
            "ref": int(len(ref_pca)),
            "val": int(len(val_pca)),
            "test": int(len(test_pca)),
        },
        "e3_test_8448": e3_test_8448,
        "e3_test_pca1024": e3_test_pca,
        "e3_val_pca1024": e3_val_pca,
        "pca_vs_8448_acc200m_drop_pct": drop_acc200,
        "artifacts_sha256": artifacts_sha,
    }
    manifest_name = af.get("v3_manifest", "megaloc_v3_manifest.json")
    with open(os.path.join(out_dir, manifest_name), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


# ------------------------------------------------------------------------------
# STEP 2: Streaming CLIP ViT-L/14 Feature Extraction for Lam Dong GeoCLIP
# ------------------------------------------------------------------------------
def extract_lamdong_clip_split(
    csv_path: str,
    out_dir: str,
    split_name: str,
    clip_model_name: str = "openai/clip-vit-large-patch14",
    batch_size: int = 32,
    workers: int = 16,
    checkpoint_every: int = 2000,
    resume: bool = True,
    max_rows: Optional[int] = None,
    offline: bool = False,
    custom_clip_encode_fn: Optional[Callable[[Sequence[Dict[str, str]]], Tuple[List[str], np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_rows is not None and max_rows > 0:
        rows = rows[:max_rows]

    feat_path = os.path.join(out_dir, f"lamdong_{split_name}_clip_fp16.npy")
    coord_path = os.path.join(out_dir, f"lamdong_{split_name}_coords.npy")
    uid_path = os.path.join(out_dir, f"lamdong_{split_name}_uids.json")

    if custom_clip_encode_fn is not None:
        uids, feats_np, coords_np = custom_clip_encode_fn(rows)
        feats_fp16 = np.asarray(feats_np, dtype=np.float16)
        coords_f32 = np.asarray(coords_np, dtype=np.float32)
        np.save(feat_path, feats_fp16)
        np.save(coord_path, coords_f32)
        with open(uid_path, "w", encoding="utf-8") as f:
            json.dump(list(uids), f)
        return {
            "split": split_name,
            "extracted": int(feats_fp16.shape[0]),
            "skipped_failed": max(0, len(rows) - len(uids)),
            "feature_file": feat_path,
            "coord_file": coord_path,
        }

    from transformers import AutoProcessor, CLIPModel

    ckpt_npz = os.path.join(out_dir, f"_ckpt_lamdong_{split_name}.npz")
    ckpt_uids = os.path.join(out_dir, f"_ckpt_lamdong_{split_name}_uids.json")

    done_uids: List[str] = []
    done_feats: List[np.ndarray] = []
    done_coords: List[np.ndarray] = []
    if resume and os.path.exists(ckpt_npz) and os.path.exists(ckpt_uids):
        with open(ckpt_uids, "r", encoding="utf-8") as f:
            done_uids = json.load(f)
        z = np.load(ckpt_npz, allow_pickle=False)
        if len(z["feats"]) > 0:
            done_feats.append(z["feats"])
            done_coords.append(z["coords"])

    seen = set(done_uids)
    pending = [r for r in rows if r["record_uid"] not in seen]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    failed_count = 0
    if pending:
        clip_model = CLIPModel.from_pretrained(clip_model_name, local_files_only=offline).to(device)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        processor = AutoProcessor.from_pretrained(clip_model_name, local_files_only=offline)

        dl_chunk = max(batch_size * 4, 128)
        since_ckpt = 0
        for start in range(0, len(pending), dl_chunk):
            chunk = pending[start : start + dl_chunk]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                decoded = list(pool.map(_download_rgb_image, chunk))
            valid = [x for x in decoded if x is not None]
            failed_count += len(chunk) - len(valid)
            for bs in range(0, len(valid), batch_size):
                sub = valid[bs : bs + batch_size]
                imgs = [x[3] for x in sub]
                pix = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device=device)
                with torch.inference_mode():
                    if device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            feat = _extract_raw_clip_projected(clip_model, pix)
                    else:
                        feat = _extract_raw_clip_projected(clip_model, pix)
                done_feats.append(feat.detach().cpu().numpy().astype(np.float16))
                done_coords.append(np.asarray([[x[1], x[2]] for x in sub], dtype=np.float32))
                done_uids.extend(x[0] for x in sub)

            since_ckpt += len(chunk)
            if since_ckpt >= checkpoint_every:
                if done_feats:
                    np.savez(
                        ckpt_npz,
                        feats=np.concatenate(done_feats, axis=0).astype(np.float16),
                        coords=np.concatenate(done_coords, axis=0).astype(np.float32),
                    )
                    with open(ckpt_uids, "w", encoding="utf-8") as f:
                        json.dump(done_uids, f)
                since_ckpt = 0
                print(
                    f"[CLIP {split_name}] {min(start + len(chunk), len(pending))}/{len(pending)} "
                    f"| saved={len(done_uids)} | failed={failed_count}",
                    flush=True,
                )

    final_feats = np.concatenate(done_feats, axis=0).astype(np.float16) if done_feats else np.zeros((0, 768), dtype=np.float16)
    final_coords = np.concatenate(done_coords, axis=0).astype(np.float32) if done_coords else np.zeros((0, 2), dtype=np.float32)
    np.save(feat_path, final_feats)
    np.save(coord_path, final_coords)
    with open(uid_path, "w", encoding="utf-8") as f:
        json.dump(done_uids, f)

    for p in (ckpt_npz, ckpt_uids):
        if os.path.exists(p):
            os.remove(p)

    return {
        "split": split_name,
        "extracted": int(final_feats.shape[0]),
        "skipped_failed": failed_count,
        "feature_file": feat_path,
        "coord_file": coord_path,
    }


def extract_lamdong_clip_cache(
    meta_dir: str,
    clip_cache_dir: str,
    clip_model_name: str = "openai/clip-vit-large-patch14",
    batch_size: int = 32,
    workers: int = 16,
    checkpoint_every: int = 2000,
    resume: bool = True,
    max_rows: Optional[int] = None,
    offline: bool = False,
    custom_clip_encode_fn: Optional[Callable[[Sequence[Dict[str, str]]], Tuple[List[str], np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        csv_path = os.path.join(meta_dir, f"lamdong_{sp}_meta.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing Lam Dong GeoCLIP split CSV: {csv_path}")
        summary[sp] = extract_lamdong_clip_split(
            csv_path=csv_path,
            out_dir=clip_cache_dir,
            split_name=sp,
            clip_model_name=clip_model_name,
            batch_size=batch_size,
            workers=workers,
            checkpoint_every=checkpoint_every,
            resume=resume,
            max_rows=max_rows,
            offline=offline,
            custom_clip_encode_fn=custom_clip_encode_fn,
        )
    return summary


# ------------------------------------------------------------------------------
# STEP 3: Adaptive 3-Zone GPS Gallery & GeoCLIP-LamDong Training
# ------------------------------------------------------------------------------
def build_lamdong_adaptive_gallery(
    region_cfg: Dict[str, Any],
    osm_pois_jsonl: str,
    catalog_jsonl: str,
    anchor_pois_json: Optional[str] = None,
    dalat_step_deg: float = 0.0025,
    baoloc_step_deg: float = 0.0030,
) -> np.ndarray:
    """
    Build Adaptive 3-Zone GPS Gallery for Lam Dong without wasting memory on rainforest:
      1) dalat_core tight urban grid (~275m spacing)
      2) baoloc_core urban grid (~330m spacing)
      3) All OSM + Catalog + Anchor POIs + compact ~250m micro-rings around outside-core POIs (QL20 corridor, Di Linh, Duc Trong...)
    """
    bounds = region_cfg["bounds"]
    zones_raw = region_cfg.get("zones") or []
    zones = {z["zone_id"]: z for z in zones_raw if isinstance(z, dict) and "zone_id" in z} if isinstance(zones_raw, list) else zones_raw
    pts: List[Tuple[float, float]] = []

    def _in_box(lat: float, lon: float, zbox: Dict[str, float]) -> bool:
        return (
            float(zbox["lat_min"]) <= lat <= float(zbox["lat_max"])
            and float(zbox["lon_min"]) <= lon <= float(zbox["lon_max"])
        )

    dalat_box = zones.get("dalat_core") or {"lat_min": 11.80, "lat_max": 12.10, "lon_min": 108.30, "lon_max": 108.62}
    baoloc_box = zones.get("baoloc_core") or {"lat_min": 11.42, "lat_max": 11.68, "lon_min": 107.68, "lon_max": 107.96}

    for box, step in ((dalat_box, dalat_step_deg), (baoloc_box, baoloc_step_deg)):
        lats = np.arange(float(box["lat_min"]), float(box["lat_max"]) + 1e-9, float(step))
        lons = np.arange(float(box["lon_min"]), float(box["lon_max"]) + 1e-9, float(step))
        g_lat, g_lon = np.meshgrid(lats, lons, indexing="ij")
        for la, lo in zip(g_lat.ravel(), g_lon.ravel()):
            pts.append((round(float(la), 5), round(float(lo), 5)))

    # Micro-ring ~250m around POIs that fall outside Dalat/Bao Loc grids (QL20 corridor, suburban spots)
    ring_offsets = ((0.0022, 0.0), (-0.0022, 0.0), (0.0, 0.0022), (0.0, -0.0022))

    def _ingest_poi(la: float, lo: float) -> None:
        if not (
            float(bounds["lat_min"]) <= la <= float(bounds["lat_max"])
            and float(bounds["lon_min"]) <= lo <= float(bounds["lon_max"])
        ):
            return
        pts.append((round(la, 5), round(lo, 5)))
        if not _in_box(la, lo, dalat_box) and not _in_box(la, lo, baoloc_box):
            for dla, dlo in ring_offsets:
                mla = max(float(bounds["lat_min"]), min(float(bounds["lat_max"]), la + dla))
                mlo = max(float(bounds["lon_min"]), min(float(bounds["lon_max"]), lo + dlo))
                pts.append((round(mla, 5), round(mlo, 5)))

    for p in (osm_pois_jsonl, catalog_jsonl):
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    _ingest_poi(float(rec["lat"]), float(rec["lon"]))

    if anchor_pois_json and os.path.exists(anchor_pois_json):
        with open(anchor_pois_json, "r", encoding="utf-8") as f:
            anchors_raw = json.load(f)
        anchor_list = anchors_raw.get("anchors") if isinstance(anchors_raw, dict) else anchors_raw
        for a in anchor_list or []:
            if "lat" in a and "lon" in a:
                _ingest_poi(float(a["lat"]), float(a["lon"]))

    uniq = sorted(set(pts))
    return np.asarray(uniq, dtype=np.float32)


def train_geoclip_lamdong(
    clip_cache_dir: str,
    out_dir: str,
    region_cfg_path: Optional[str] = None,
    osm_pois_jsonl: Optional[str] = None,
    catalog_jsonl: Optional[str] = None,
    anchor_pois_json: Optional[str] = None,
    base_mlp_path: Optional[str] = None,
    base_loc_path: Optional[str] = None,
    epochs: int = 35,
    batch_size: int = 512,
    lr_mlp: float = 3e-4,
    lr_loc: float = 5e-4,
    weight_decay: float = 1e-4,
    gps_jitter_m: float = 50.0,
    min_neg_distance_m: float = 200.0,
    seed: int = 42,
    save_fp16_embeddings: bool = True,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = load_lamdong_config(region_cfg_path)
    af = cfg.get("artifacts_filenames") or {}
    t_cfg = cfg.get("training") or {}
    m_cfg = t_cfg.get("model") or {}
    paths_cfg = cfg.get("paths") or {}
    sigmas = tuple(float(s) for s in (m_cfg.get("sigmas") or [1.0, 16.0, 256.0, 2048.0, 8192.0]))

    osm_path = osm_pois_jsonl or os.path.join(ROOT_DIR, paths_cfg["osm_pois_jsonl"])
    cat_path = catalog_jsonl or os.path.join(ROOT_DIR, paths_cfg["catalog_subset_jsonl"])
    anc_path = anchor_pois_json or os.path.join(ROOT_DIR, paths_cfg["anchor_pois_json"])

    if base_mlp_path is None:
        cand_mlp = os.path.join(ROOT_DIR, "weights", "image_encoder_mlp_weights.pth")
        base_mlp = cand_mlp if os.path.exists(cand_mlp) else None
    else:
        base_mlp = base_mlp_path if os.path.exists(base_mlp_path) else None

    if base_loc_path is None:
        cand_loc = os.path.join(ROOT_DIR, "weights", "location_encoder_weights.pth")
        base_loc = cand_loc if os.path.exists(cand_loc) else None
    else:
        base_loc = base_loc_path if os.path.exists(base_loc_path) else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)

    train_clip = np.load(os.path.join(clip_cache_dir, "lamdong_train_clip_fp16.npy"), allow_pickle=False).astype(np.float32)
    train_coords = np.load(os.path.join(clip_cache_dir, "lamdong_train_coords.npy"), allow_pickle=False).astype(np.float32)
    val_clip = np.load(os.path.join(clip_cache_dir, "lamdong_val_clip_fp16.npy"), allow_pickle=False).astype(np.float32)
    val_coords = np.load(os.path.join(clip_cache_dir, "lamdong_val_coords.npy"), allow_pickle=False).astype(np.float32)
    test_clip = np.load(os.path.join(clip_cache_dir, "lamdong_test_clip_fp16.npy"), allow_pickle=False).astype(np.float32)
    test_coords = np.load(os.path.join(clip_cache_dir, "lamdong_test_coords.npy"), allow_pickle=False).astype(np.float32)

    gallery_coords = build_lamdong_adaptive_gallery(
        region_cfg=cfg,
        osm_pois_jsonl=osm_path,
        catalog_jsonl=cat_path,
        anchor_pois_json=anc_path,
    )

    base_test_metrics: Dict[str, Any] = {"status": "base_weights_not_found"}
    if base_mlp is not None and base_loc is not None:
        base_img_enc = TrainableImageEncoderMLP(base_mlp_weights_path=base_mlp, dropout_p=0.0).to(device)
        base_loc_enc = HCMCGeoLocationEncoder(sigmas=(1.0, 16.0, 256.0), base_weights_path=base_loc, device=device)
        base_test_metrics = evaluate_localization(
            clip_feats_np=test_clip,
            gt_coords_np=test_coords,
            img_mlp=base_img_enc,
            loc_encoder=base_loc_enc,
            gallery_coords_np=gallery_coords,
            device=device,
        )

    img_mlp = TrainableImageEncoderMLP(base_mlp_weights_path=base_mlp, dropout_p=0.1).to(device)
    loc_enc = HCMCGeoLocationEncoder(sigmas=sigmas, base_weights_path=base_loc, seed=seed, device=device)
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(
        [
            {"params": img_mlp.parameters(), "lr": lr_mlp, "weight_decay": weight_decay},
            {"params": loc_enc.parameters(), "lr": lr_loc, "weight_decay": weight_decay},
            {"params": [logit_scale], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    total_steps = max(1, epochs * max(1, math.ceil(len(train_clip) / batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    train_clip_t = torch.from_numpy(train_clip)
    train_coords_t = torch.from_numpy(train_coords)

    best_score = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        img_mlp.train()
        loc_enc.train()
        perm = torch.randperm(len(train_clip_t), generator=gen)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, len(train_clip_t), batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            bx_clip = train_clip_t[idx].to(device)
            bx_gps = train_coords_t[idx].to(device)
            bx_gps_j = add_gps_jitter_meters(bx_gps, jitter_std_m=gps_jitter_m, bounds=cfg["bounds"])

            z_img = F.normalize(img_mlp(bx_clip).float(), p=2, dim=-1)
            z_loc = F.normalize(loc_enc(bx_gps_j).float(), p=2, dim=-1)

            scale = logit_scale.exp().clamp(max=100.0)
            logits = scale * (z_img @ z_loc.T)

            dist_m = approx_distance_matrix_meters(bx_gps, bx_gps)
            bsz = logits.shape[0]
            eye = torch.eye(bsz, dtype=torch.bool, device=device)
            false_neg_mask = (dist_m < min_neg_distance_m) & (~eye)
            logits = logits.masked_fill(false_neg_mask, -1e4)

            targets = torch.arange(bsz, device=device)
            loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(img_mlp.parameters()) + list(loc_enc.parameters()), 2.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            val_metrics = evaluate_localization(
                clip_feats_np=val_clip,
                gt_coords_np=val_coords,
                img_mlp=img_mlp,
                loc_encoder=loc_enc,
                gallery_coords_np=gallery_coords,
                device=device,
            )
            score = val_metrics["acc_500m"] + 0.5 * val_metrics["acc_1km"] - 0.5 * val_metrics["median_error_km"]
            history.append({"epoch": epoch, "loss": round(epoch_loss / max(1, n_batches), 4), **val_metrics})
            print(
                f"[Epoch {epoch:02d}/{epochs}] loss={epoch_loss / max(1, n_batches):.4f} "
                f"| val_med={val_metrics['median_error_km']:.3f}km | acc@500m={val_metrics['acc_500m']}%",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    "img_mlp": {k: v.detach().cpu().clone() for k, v in img_mlp.mlp.state_dict().items()},
                    "loc_enc": {k: v.detach().cpu().clone() for k, v in loc_enc.state_dict().items()},
                    "logit_scale": float(logit_scale.detach().cpu().item()),
                }

    if best_state is not None:
        img_mlp.mlp.load_state_dict({k: v.to(device) for k, v in best_state["img_mlp"].items()})
        loc_enc.load_state_dict({k: v.to(device) for k, v in best_state["loc_enc"].items()})

    img_mlp.eval()
    loc_enc.eval()
    final_gal_emb = encode_gallery_coords(loc_enc, gallery_coords, device=device)
    lamdong_test_metrics = evaluate_localization(
        clip_feats_np=test_clip,
        gt_coords_np=test_coords,
        img_mlp=img_mlp,
        loc_encoder=loc_enc,
        gallery_coords_np=gallery_coords,
        device=device,
    )

    mlp_name = af.get("geoclip_mlp", "image_encoder_mlp_lamdong.pth")
    loc_name = af.get("geoclip_loc", "location_encoder_lamdong.pth")
    coords_name = af.get("geoclip_coords", "lamdong_gps_coords.npy")
    emb_name = af.get("geoclip_emb", "lamdong_geo_embeddings.npy")
    manifest_name = af.get("geoclip_manifest", "model_manifest.json")

    mlp_out = os.path.join(out_dir, mlp_name)
    loc_out = os.path.join(out_dir, loc_name)
    coords_out = os.path.join(out_dir, coords_name)
    emb_out = os.path.join(out_dir, emb_name)

    torch.save({k: v.detach().cpu() for k, v in img_mlp.mlp.state_dict().items()}, mlp_out)
    torch.save({k: v.detach().cpu() for k, v in loc_enc.state_dict().items()}, loc_out)
    np.save(coords_out, gallery_coords.astype(np.float32))
    emb_np = final_gal_emb.detach().cpu().numpy()
    np.save(emb_out, emb_np.astype(np.float16 if save_fp16_embeddings else np.float32))

    manifest = {
        "schema_version": "geoclip_lamdong_v1.0",
        "region_id": cfg.get("region_id", "lamdong"),
        "clip_model_name": m_cfg.get("clip_model_name", "openai/clip-vit-large-patch14"),
        "sigmas": list(sigmas),
        "gallery_points": int(len(gallery_coords)),
        "train_samples": int(len(train_clip)),
        "val_samples": int(len(val_clip)),
        "test_samples": int(len(test_clip)),
        "best_epoch": best_epoch,
        "base_test_metrics": base_test_metrics,
        "lamdong_test_metrics": lamdong_test_metrics,
        "history": history,
        "artifacts": {
            mlp_name: _sha256_file(mlp_out),
            loc_name: _sha256_file(loc_out),
            coords_name: _sha256_file(coords_out),
            emb_name: _sha256_file(emb_out),
        },
    }
    with open(os.path.join(out_dir, manifest_name), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


# ------------------------------------------------------------------------------
# STEP 4: Compact Visual Centroid Anchors for Lam Dong
# ------------------------------------------------------------------------------
def build_lamdong_visual_anchors(
    anchor_urls_path: str,
    out_dir: str,
    region_cfg_path: Optional[str] = None,
    eval_manifest_csv: Optional[str] = None,
    clip_model_name: str = "openai/clip-vit-large-patch14",
    max_vecs_per_anchor: int = 6,
    offline: bool = False,
    custom_clip_encode_pils_fn: Optional[Callable[[Sequence[Image.Image]], np.ndarray]] = None,
    custom_fetch_pil_fn: Optional[Callable[[str], Optional[Image.Image]]] = None,
) -> Dict[str, Any]:
    cfg = load_lamdong_config(region_cfg_path)
    af = cfg.get("artifacts_filenames") or {}
    va_npy_name = af.get("visual_anchors_npy", "lamdong_visual_anchors.npy")
    va_meta_name = af.get("visual_anchors_meta", "lamdong_visual_anchors_meta.json")

    with open(anchor_urls_path, "r", encoding="utf-8") as f:
        anchor_map: Dict[str, Dict[str, Any]] = json.load(f)

    eval_dhashes = load_lamdong_eval_dhashes(eval_manifest_csv)
    fetch_fn = custom_fetch_pil_fn or _fetch_pil
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model = None
    processor = None
    if custom_clip_encode_pils_fn is None:
        from transformers import AutoProcessor, CLIPModel

        clip_model = CLIPModel.from_pretrained(clip_model_name, local_files_only=offline).to(device)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        processor = AutoProcessor.from_pretrained(clip_model_name, local_files_only=offline)

    all_vecs: List[np.ndarray] = []
    anchor_rows: List[Dict[str, Any]] = []
    vec_cursor = 0
    blocked_near_dups = 0

    for pid, info in anchor_map.items():
        urls = list(info.get("urls") or [])[:10]
        if not urls:
            continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            imgs_raw = list(pool.map(fetch_fn, urls))

        clean_imgs: List[Image.Image] = []
        seen_local_dh: List[str] = []
        for im in imgs_raw:
            if im is None:
                continue
            dh = _compute_dhash_pil(im)
            if any(_hamming_hex(dh, edh) <= 4 for edh in eval_dhashes):
                blocked_near_dups += 1
                continue
            if any(_hamming_hex(dh, ldh) <= 4 for ldh in seen_local_dh):
                continue
            seen_local_dh.append(dh)
            clean_imgs.append(im)
            if len(clean_imgs) >= max_vecs_per_anchor:
                break

        if not clean_imgs:
            continue

        if custom_clip_encode_pils_fn is not None:
            vecs = np.asarray(custom_clip_encode_pils_fn(clean_imgs), dtype=np.float16)
        else:
            inputs = processor(images=clean_imgs, return_tensors="pt")
            pix = inputs["pixel_values"].to(device)
            with torch.inference_mode():
                feat = _extract_raw_clip_projected(clip_model, pix)
                vecs = F.normalize(feat.float(), p=2, dim=-1).detach().cpu().numpy().astype(np.float16)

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

    os.makedirs(out_dir, exist_ok=True)
    npy_path = os.path.join(out_dir, va_npy_name)
    meta_path = os.path.join(out_dir, va_meta_name)

    final_arr = np.concatenate(all_vecs, axis=0).astype(np.float16) if all_vecs else np.zeros((0, 768), dtype=np.float16)
    np.save(npy_path, final_arr)

    meta = {
        "schema_version": "lamdong_visual_anchors_v1.0",
        "region_id": cfg.get("region_id", "lamdong"),
        "clip_model_name": clip_model_name,
        "num_anchors": len(anchor_rows),
        "total_vectors": int(final_arr.shape[0]),
        "dim": int(final_arr.shape[1]) if final_arr.ndim == 2 else 768,
        "dtype": "float16",
        "blocked_eval_near_dups": blocked_near_dups,
        "anchors": anchor_rows,
        "artifacts": {
            va_npy_name: _sha256_file(npy_path),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage LD-3: Lam Dong MegaLoc V3 + GeoCLIP-LamDong + Visual Anchors")
    parser.add_argument("--meta-dir", default=os.path.join(ROOT_DIR, "training", "data_meta"))
    parser.add_argument("--megaloc-cache-dir", default=os.path.join(ROOT_DIR, "data", "lamdong_v1", "megaloc_cache"))
    parser.add_argument("--clip-cache-dir", default=os.path.join(ROOT_DIR, "data", "lamdong_v1", "clip_cache"))
    parser.add_argument("--v3-out-dir", default=os.path.join(ROOT_DIR, "weights", "lamdong_v3"))
    parser.add_argument("--geoclip-out-dir", default=os.path.join(ROOT_DIR, "weights", "geoclip_lamdong"))
    parser.add_argument("--region-cfg", default=os.path.join(ROOT_DIR, "configs", "regions", "lamdong.json"))
    parser.add_argument("--eval-manifest", default=os.path.join(ROOT_DIR, "docs", "places365", "eval_manifest_lamdong_hard20.csv"))
    parser.add_argument("--pca-dim", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--run-megaloc", action="store_true")
    parser.add_argument("--run-clip-extract", action="store_true")
    parser.add_argument("--run-geoclip-train", action="store_true")
    parser.add_argument("--run-visual-anchors", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    do_all = args.all or not any((args.run_megaloc, args.run_clip_extract, args.run_geoclip_train, args.run_visual_anchors))

    if do_all or args.run_megaloc:
        m_v3 = run_lamdong_megaloc_v3(
            meta_dir=args.meta_dir,
            cache_dir=args.megaloc_cache_dir,
            out_dir=args.v3_out_dir,
            region_cfg_path=args.region_cfg,
            pca_dim=args.pca_dim,
            whiten=False,
            workers=args.workers,
            max_rows=args.max_rows,
            offline=args.offline,
        )
        print("[LD-3 MegaLoc Summary]", json.dumps(m_v3.get("e3_test_pca1024"), ensure_ascii=False, indent=2))

    if do_all or args.run_clip_extract:
        clip_sum = extract_lamdong_clip_cache(
            meta_dir=args.meta_dir,
            clip_cache_dir=args.clip_cache_dir,
            workers=args.workers,
            max_rows=args.max_rows,
            offline=args.offline,
        )
        print("[LD-3 CLIP Extract Summary]", json.dumps(clip_sum, ensure_ascii=False, indent=2))

    if do_all or args.run_geoclip_train:
        m_geo = train_geoclip_lamdong(
            clip_cache_dir=args.clip_cache_dir,
            out_dir=args.geoclip_out_dir,
            region_cfg_path=args.region_cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print("[LD-3 GeoCLIP-LamDong Summary]", json.dumps(m_geo.get("lamdong_test_metrics"), ensure_ascii=False, indent=2))

    if do_all or args.run_visual_anchors:
        m_va = build_lamdong_visual_anchors(
            anchor_urls_path=os.path.join(args.meta_dir, "lamdong_anchor_urls.json"),
            out_dir=args.geoclip_out_dir,
            region_cfg_path=args.region_cfg,
            eval_manifest_csv=args.eval_manifest,
            offline=args.offline,
        )
        print("[LD-3 Visual Anchors Summary]", json.dumps({"num_anchors": m_va["num_anchors"], "total_vectors": m_va["total_vectors"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
