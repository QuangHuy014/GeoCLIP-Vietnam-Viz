# ==============================================================================
# TOOL: Dual-Embedding Tourism & Hospitality Reference Bank Builder (V4-2)
# RESPONSIBILITY:
#   1) Clean noisy street-view (Mapillary/KartaView) & rural-market anchors
#   2) Ingest iconic Lam Dong landmarks + Cafes + Hotels/Homestays from:
#        - Curated Wikimedia Commons photo URLs (0 dashcam URLs)
#        - Local team inbox folders: `..\eval_images\lamdong_reference_inbox\<venue_slug>\`
#        - Curated venue registry: `data/lamdong_v1/lamdong_curated_venues.csv`
#   3) Enforce anti-leakage dHash (> 4) against Hard-20, blind & V5 test eval sets
#   4) Export Dual-Embedding vectors (`CLIP 768-D fp16` + `MegaLoc PCA-1024 fp16`)
#      into `weights/geoclip_lamdong/` with SHA-256 manifest verification.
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
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.megaloc_encoder import MegaLocEncoder, load_pca_artifacts, project_with_artifacts
from src.retrieval.hcmc_localizer import load_curated_venues_csv
from src.retrieval.ocr_poi_matcher import GENERIC_STOP_WORDS
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
from src.retrieval.region_config import load_region_config, resolve_region_paths
from tools.build_hcmc_osm_pois import normalize_vn_text

# Override with VIVUPLAN_HTTP_USER_AGENT to avoid sending project identifiers to third parties.
USER_AGENT = os.environ.get(
    "VIVUPLAN_HTTP_USER_AGENT",
    "VivuPlan-GeoCLIP-LamDong/1.0 (https://infinite-instinct-web.onrender.com/)",
)

_STREET_DASHCAM_DOMAINS = (
    "fbcdn.net",
    "mapillary.com",
    "kartaview.org",
    "openstreetcam.org",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_pil(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = np.asarray(gray, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:0{(hash_size * hash_size) // 4}x}"


def hamming_hex(h1: str, h2: str) -> int:
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except (TypeError, ValueError):
        return 64


def is_clean_curated_url(url: str) -> bool:
    ul = str(url or "").strip().lower()
    if not ul.startswith(("http://", "https://")):
        return False
    return not any(dom in ul for dom in _STREET_DASHCAM_DOMAINS)


def load_eval_dhashes(eval_manifest_paths: Sequence[str]) -> List[str]:
    hashes: List[str] = []
    for p in eval_manifest_paths:
        if not p or not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                dh = str(row.get("dhash") or "").strip().lower()
                if dh:
                    hashes.append(dh)
    return hashes


# ------------------------------------------------------------------------------
# V4-4 Zero-Leakage: fingerprint the ACTUAL eval image files (not only manifest
# dhash columns) so the blind test set `source/imagelamdong/` and the V5 test
# inbox are protected even when their manifests are missing or incomplete.
# ------------------------------------------------------------------------------
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def default_eval_image_dirs(region_id: str = "lamdong") -> List[str]:
    parent = os.path.dirname(ROOT_DIR)
    return [
        os.path.join(parent, "eval_images", f"{region_id}_hard20_eval"),
        os.path.join(parent, "eval_images", f"{region_id}_v5_test_inbox"),
        os.path.join(ROOT_DIR, "imagelamdong") if region_id == "lamdong" else "",
    ]


def iter_image_files(root: str) -> List[str]:
    out: List[str] = []
    if not root or not os.path.isdir(root):
        return out
    for dp, _dn, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.lower().endswith(IMAGE_EXTS):
                out.append(os.path.join(dp, fn))
    return sorted(out)


def _load_rgb(path: str) -> Optional[Image.Image]:
    try:
        im = ImageOps.exif_transpose(Image.open(path))
        return im.convert("RGB") if im.mode != "RGB" else im
    except Exception:
        return None


def collect_eval_image_fingerprints(eval_dirs: Sequence[str]) -> Dict[str, Any]:
    """Return dHashes, SHA-256 set and real-path roots for every eval image file."""
    dhashes: List[str] = []
    shas: set = set()
    roots: List[str] = []
    n_files = 0
    for d in eval_dirs:
        if not d or not os.path.isdir(d):
            continue
        roots.append(os.path.realpath(d))
        for fp in iter_image_files(d):
            n_files += 1
            try:
                shas.add(_sha256_file(fp))
            except OSError:
                pass
            im = _load_rgb(fp)
            if im is not None:
                dhashes.append(compute_dhash_pil(im))
    return {"dhashes": dhashes, "sha256": shas, "roots": roots, "num_files": n_files}


def is_path_inside(path: str, roots: Sequence[str]) -> bool:
    rp = os.path.realpath(path)
    for r in roots:
        try:
            if os.path.commonpath([rp, r]) == r:
                return True
        except ValueError:  # different drives on Windows
            continue
    return False


# ------------------------------------------------------------------------------
# V4-4 Anchor Quality Gate: CLIP image-text semantic check rejecting off-topic
# reference photos (e.g. a lake shot fetched for a hotel query would otherwise
# pollute "Hồ Xuân Hương"). Negatives are category-aware so a lake photo IS
# accepted for a lake/viewpoint venue.
# ------------------------------------------------------------------------------
CATEGORY_QUALITY_PROMPTS: Dict[str, str] = {
    "cafe": "a photo of {name}, a coffee shop or cafe in Da Lat, Vietnam",
    "hotel_or_resort": "a photo of {name}, a hotel or resort building in Da Lat, Vietnam",
    "homestay": "a photo of {name}, a homestay or guesthouse in Da Lat, Vietnam",
    "landmark": "a photo of {name}, a famous tourist landmark in Lam Dong, Vietnam",
    "viewpoint": "a photo of {name}, a scenic natural landscape in Lam Dong, Vietnam",
    "park": "a photo of {name}, a park, garden or theme attraction in Da Lat, Vietnam",
    "religious": "a photo of {name}, a pagoda, temple or church in Lam Dong, Vietnam",
    "market": "a photo of {name}, a market in Da Lat, Vietnam",
    "museum": "a photo of {name}, a museum or historic building in Da Lat, Vietnam",
    "public_space": "a photo of {name}, a public square in Da Lat, Vietnam",
}

# (prompt, categories for which this negative must NOT be applied)
OFFTOPIC_NEGATIVE_PROMPTS: List[Tuple[str, Tuple[str, ...]]] = [
    ("a photo of a lake or reservoir with open water", ("viewpoint", "park", "landmark", "public_space")),
    ("a dashcam photo of an empty road taken from a car", ()),
    ("a close-up photo of food or a drink on a table", ("cafe",)),
    ("a screenshot of a mobile phone app or a text document", ()),
    ("a blurry photo of a random street with motorbikes", ("market",)),
]


def build_quality_prompts(venue: Dict[str, Any]) -> Tuple[str, List[str]]:
    cat = str(venue.get("category") or "landmark").lower()
    name = str(venue.get("name") or "a place").strip()
    own = CATEGORY_QUALITY_PROMPTS.get(cat, "a photo of {name}, a tourist place in Lam Dong, Vietnam").format(name=name)
    negs = [p for p, skip_cats in OFFTOPIC_NEGATIVE_PROMPTS if cat not in skip_cats]
    return own, negs


def make_clip_quality_fn(svc: Any) -> Callable[[Sequence[Image.Image], Dict[str, Any]], List[Tuple[float, float]]]:
    """Build a real CLIP ViT-L/14 image-text scorer from the shared service backbone."""
    from src.retrieval.poi_text_index import extract_projected_text_features

    enc = svc.image_encoder
    tokenizer = getattr(enc.image_processor, "tokenizer", None)

    def _score(images: Sequence[Image.Image], venue: Dict[str, Any]) -> List[Tuple[float, float]]:
        own, negs = build_quality_prompts(venue)
        prompts = [own] + negs
        tok = tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.inference_mode():
            t = extract_projected_text_features(
                enc.CLIP, tok["input_ids"].to(enc.device), tok["attention_mask"].to(enc.device)
            )
            out: List[Tuple[float, float]] = []
            for im in images:
                px = enc.preprocess_image(im)
                zi = F.normalize(enc._extract_clip_projected(px).float(), p=2, dim=-1)
                sims = (zi @ t.T).squeeze(0).detach().cpu().numpy()
                own_s = float(sims[0])
                neg_s = float(sims[1:].max()) if len(sims) > 1 else -1.0
                out.append((own_s, neg_s))
        return out

    return _score


def passes_quality_gate(own_sim: float, neg_sim: float, min_text_sim: float = 0.20, neg_margin: float = 0.01) -> bool:
    """Accept only on-topic images: absolute CLIP agreement AND not better explained by an off-topic negative."""
    return own_sim >= min_text_sim and own_sim + neg_margin >= neg_sim


# ------------------------------------------------------------------------------
# V4-4 Embedding-level Leak Guard. dHash alone misses the SAME photo when Wikimedia
# serves it at another resolution / crop (found in the V4-4 audit: 11/39 Hard-20
# images had a reference vector with CLIP cosine 0.979-0.996). Any reference vector
# whose cosine to ANY eval image is >= EMBED_LEAK_COS is treated as a leaked copy.
# Two genuinely different photos of the same landmark sit around 0.80-0.93.
# ------------------------------------------------------------------------------
EMBED_LEAK_COS = 0.97


def _l2_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def leak_keep_mask(ref_vecs: np.ndarray, eval_embs: Optional[np.ndarray], threshold: float = EMBED_LEAK_COS) -> np.ndarray:
    """Boolean mask over ref_vecs rows: True = keep (no eval image is a near-duplicate)."""
    n = 0 if ref_vecs is None else int(np.asarray(ref_vecs).shape[0])
    if n == 0 or eval_embs is None or int(np.asarray(eval_embs).shape[0]) == 0:
        return np.ones(n, dtype=bool)
    sims = _l2_rows(ref_vecs) @ _l2_rows(eval_embs).T
    return sims.max(axis=1) < float(threshold)


def prune_bank_arrays(
    clip_vecs: np.ndarray,
    vpr_vecs: Optional[np.ndarray],
    anchor_rows: List[Dict[str, Any]],
    eval_embs: Optional[np.ndarray],
    threshold: float = EMBED_LEAK_COS,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Drop leaked reference vectors from an existing bank and re-index the anchor rows.
    Anchors left with 0 views are removed. Pure function (no I/O) for unit testing.
    """
    keep = leak_keep_mask(clip_vecs, eval_embs, threshold)
    new_rows: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    cursor = 0
    keep_idx: List[int] = []
    for row in anchor_rows:
        s, e = int(row["vec_start"]), int(row["vec_end"])
        idx = [i for i in range(s, e) if keep[i]]
        dropped = (e - s) - len(idx)
        if dropped:
            removed.append({"name": row["name"], "dropped_views": dropped, "kept_views": len(idx)})
        if not idx:
            continue
        keep_idx.extend(idx)
        new_rows.append(dict(row, vec_start=cursor, vec_end=cursor + len(idx), num_views=len(idx)))
        cursor += len(idx)
    sel = np.asarray(keep_idx, dtype=np.int64)
    clip_out = np.asarray(clip_vecs)[sel].astype(np.float16) if len(sel) else np.zeros((0, np.asarray(clip_vecs).shape[1]), dtype=np.float16)
    vpr_out = None
    if vpr_vecs is not None and np.asarray(vpr_vecs).ndim == 2 and np.asarray(vpr_vecs).shape[0] == np.asarray(clip_vecs).shape[0]:
        vpr_out = np.asarray(vpr_vecs)[sel].astype(np.float16)
    stats = {
        "threshold_cos": float(threshold),
        "vectors_before": int(np.asarray(clip_vecs).shape[0]),
        "vectors_after": int(clip_out.shape[0]),
        "vectors_pruned": int(np.asarray(clip_vecs).shape[0] - clip_out.shape[0]),
        "anchors_before": len(anchor_rows),
        "anchors_after": len(new_rows),
        "affected_anchors": removed,
    }
    return clip_out, vpr_out, new_rows, stats


def merge_bank_arrays(
    banks: Sequence[Tuple[np.ndarray, Optional[np.ndarray], List[Dict[str, Any]]]],
    max_views: int = 10,
    dedup_cos: float = EMBED_LEAK_COS,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Union several (clip, vpr, anchor_rows) banks by poi_id. Views are taken in bank
    order (first bank = highest priority); a view whose CLIP cosine to an already
    kept view of the SAME anchor is >= dedup_cos is skipped. Pure function.
    """
    order: List[str] = []
    meta_by_pid: Dict[str, Dict[str, Any]] = {}
    views_by_pid: Dict[str, List[Tuple[np.ndarray, Optional[np.ndarray]]]] = {}
    all_have_vpr = all(v is not None and np.asarray(v).ndim == 2 and np.asarray(v).shape[0] == np.asarray(c).shape[0]
                       for c, v, _ in banks)
    dup_skipped = 0
    cap_skipped = 0
    for clip, vpr, rows in banks:
        clip = np.asarray(clip)
        for row in rows:
            pid = str(row["poi_id"])
            if pid not in meta_by_pid:
                order.append(pid)
                meta_by_pid[pid] = {k: v for k, v in row.items() if k not in ("vec_start", "vec_end", "num_views")}
                views_by_pid[pid] = []
            kept = views_by_pid[pid]
            for i in range(int(row["vec_start"]), int(row["vec_end"])):
                if len(kept) >= max_views:
                    cap_skipped += 1
                    continue
                c = clip[i]
                if kept:
                    sims = _l2_rows(np.vstack([k[0] for k in kept])) @ _l2_rows(c).T
                    if float(sims.max()) >= dedup_cos:
                        dup_skipped += 1
                        continue
                kept.append((c, np.asarray(vpr)[i] if all_have_vpr else None))

    rows_out: List[Dict[str, Any]] = []
    clip_rows: List[np.ndarray] = []
    vpr_rows: List[np.ndarray] = []
    cursor = 0
    for pid in order:
        kept = views_by_pid[pid]
        if not kept:
            continue
        rows_out.append(dict(meta_by_pid[pid], vec_start=cursor, vec_end=cursor + len(kept), num_views=len(kept)))
        cursor += len(kept)
        clip_rows.extend(k[0] for k in kept)
        if all_have_vpr:
            vpr_rows.extend(k[1] for k in kept)
    clip_out = np.vstack(clip_rows).astype(np.float16) if clip_rows else np.zeros((0, 768), dtype=np.float16)
    vpr_out = np.vstack(vpr_rows).astype(np.float16) if (all_have_vpr and vpr_rows) else None
    stats = {
        "banks_merged": len(banks),
        "anchors_after": len(rows_out),
        "vectors_after": int(clip_out.shape[0]),
        "near_duplicate_views_skipped": dup_skipped,
        "views_over_cap_skipped": cap_skipped,
        "max_views": max_views,
    }
    return clip_out, vpr_out, rows_out, stats


def merge_bank_dir_into_current(
    other_dir: str,
    region_id: str = "lamdong",
    max_views: int = 10,
    backup_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Offline: merge a backed-up bank (other_dir) into the CURRENT runtime bank, rewrite checksums."""
    cfg = load_region_config(region_id, root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, cfg)
    af = cfg.get("artifacts_filenames") or {}
    out_d = paths["geoclip_weights_dir"]
    va_name = af.get("visual_anchors_npy", f"{region_id}_visual_anchors.npy")
    vpr_name = af.get("visual_anchors_vpr_npy", f"{region_id}_visual_anchors_vpr.npy")
    meta_name = af.get("visual_anchors_meta", f"{region_id}_visual_anchors_meta.json")

    def _load(d: str) -> Tuple[np.ndarray, Optional[np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
        with open(os.path.join(d, meta_name), "r", encoding="utf-8") as f:
            m = json.load(f)
        vp = os.path.join(d, vpr_name)
        return (np.load(os.path.join(d, va_name), allow_pickle=False),
                np.load(vp, allow_pickle=False) if os.path.exists(vp) else None,
                list(m.get("anchors") or []), m)

    cur_clip, cur_vpr, cur_rows, cur_meta = _load(out_d)
    oth_clip, oth_vpr, oth_rows, _ = _load(other_dir)
    new_clip, new_vpr, new_rows, stats = merge_bank_arrays(
        [(oth_clip, oth_vpr, oth_rows), (cur_clip, cur_vpr, cur_rows)], max_views=max_views)

    bk = backup_dir or os.path.join(os.path.dirname(ROOT_DIR), "backups", f"{region_id}_bank_pre_merge_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(bk, exist_ok=True)
    for n in (va_name, vpr_name, meta_name):
        p = os.path.join(out_d, n)
        if os.path.exists(p):
            with open(p, "rb") as src, open(os.path.join(bk, n), "wb") as dst:
                dst.write(src.read())

    np.save(os.path.join(out_d, va_name), new_clip)
    artifacts = {va_name: _sha256_file(os.path.join(out_d, va_name))}
    if new_vpr is not None:
        np.save(os.path.join(out_d, vpr_name), new_vpr)
        artifacts[vpr_name] = _sha256_file(os.path.join(out_d, vpr_name))
    cur_meta.update({
        "anchors": new_rows,
        "num_anchors": len(new_rows),
        "total_vectors": int(new_clip.shape[0]),
        "artifacts": artifacts,
        "merged_from": {"other_bank_dir": other_dir, **stats, "merged_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    })
    with open(os.path.join(out_d, meta_name), "w", encoding="utf-8") as f:
        json.dump(cur_meta, f, ensure_ascii=False, indent=2)
    stats["backup_dir"] = bk
    return stats


def encode_eval_images_clip(
    eval_dirs: Sequence[str],
    clip_fn: Callable[[Sequence[Image.Image]], np.ndarray],
    batch: int = 8,
) -> np.ndarray:
    """CLIP-encode every eval image (same space as the anchors). Returns (N, D) float32."""
    files = [fp for d in eval_dirs for fp in iter_image_files(d)]
    out: List[np.ndarray] = []
    for i in range(0, len(files), batch):
        ims = [im for im in (_load_rgb(fp) for fp in files[i:i + batch]) if im is not None]
        if ims:
            out.append(np.asarray(clip_fn(ims), dtype=np.float32))
    return np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)


def _service_clip_fn(svc: Any) -> Callable[[Sequence[Image.Image]], np.ndarray]:
    def _fn(images: Sequence[Image.Image]) -> np.ndarray:
        vecs = []
        with torch.inference_mode():
            for im in images:
                px = svc.image_encoder.preprocess_image(im)
                cp = svc.image_encoder._extract_clip_projected(px)
                vecs.append(F.normalize(cp.float(), p=2, dim=-1).squeeze(0).detach().cpu().numpy())
        return np.vstack(vecs) if vecs else np.zeros((0, 768), dtype=np.float32)

    return _fn


def prune_existing_bank_offline(
    region_id: str = "lamdong",
    eval_image_dirs: Optional[Sequence[str]] = None,
    threshold: float = EMBED_LEAK_COS,
    backup_dir: Optional[str] = None,
    clip_fn: Optional[Callable[[Sequence[Image.Image]], np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Offline (no network) leak removal on the CURRENT runtime bank: drop every
    reference vector that is a near-duplicate of an eval image, back up the old
    files outside weights/, rewrite .npy + meta with fresh SHA-256 checksums.
    """
    cfg = load_region_config(region_id, root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, cfg)
    af = cfg.get("artifacts_filenames") or {}
    out_d = paths["geoclip_weights_dir"]
    va_name = af.get("visual_anchors_npy", f"{region_id}_visual_anchors.npy")
    vpr_name = af.get("visual_anchors_vpr_npy", f"{region_id}_visual_anchors_vpr.npy")
    meta_name = af.get("visual_anchors_meta", f"{region_id}_visual_anchors_meta.json")
    va_p, vpr_p, meta_p = (os.path.join(out_d, n) for n in (va_name, vpr_name, meta_name))

    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    clip_vecs = np.load(va_p, allow_pickle=False)
    vpr_vecs = np.load(vpr_p, allow_pickle=False) if os.path.exists(vpr_p) else None

    if clip_fn is None:
        svc = VietnamPOIRetrievalService(root_dir=ROOT_DIR, offline=True, verify_checksums=False, enable_ood_guard_2a=False)
        clip_fn = _service_clip_fn(svc)
    dirs = list(eval_image_dirs) if eval_image_dirs is not None else default_eval_image_dirs(region_id)
    eval_embs = encode_eval_images_clip(dirs, clip_fn)

    new_clip, new_vpr, new_rows, stats = prune_bank_arrays(clip_vecs, vpr_vecs, list(meta.get("anchors") or []), eval_embs, threshold)
    stats["eval_images_encoded"] = int(eval_embs.shape[0])
    if stats["vectors_pruned"] == 0:
        stats["changed"] = False
        return stats

    bk = backup_dir or os.path.join(os.path.dirname(ROOT_DIR), "backups", f"{region_id}_bank_pre_leak_prune_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(bk, exist_ok=True)
    for p in (va_p, vpr_p, meta_p):
        if os.path.exists(p):
            with open(p, "rb") as src, open(os.path.join(bk, os.path.basename(p)), "wb") as dst:
                dst.write(src.read())

    np.save(va_p, new_clip)
    artifacts = {va_name: _sha256_file(va_p)}
    if new_vpr is not None:
        np.save(vpr_p, new_vpr)
        artifacts[vpr_name] = _sha256_file(vpr_p)
    meta["anchors"] = new_rows
    meta["num_anchors"] = len(new_rows)
    meta["total_vectors"] = int(new_clip.shape[0])
    meta["artifacts"] = artifacts
    meta["embedding_leak_guard"] = {k: v for k, v in stats.items() if k != "affected_anchors"} | {
        "affected_anchors": stats["affected_anchors"],
        "pruned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    stats["changed"] = True
    stats["backup_dir"] = bk
    return stats


def _collect_local_inbox_items(
    inbox_dir: str,
    venue_slug: str,
    max_files: int = 12,
) -> List[Tuple[Image.Image, str]]:
    """Like _collect_local_inbox_images but keeps the source path for SHA-256/path leak checks."""
    if not inbox_dir or not os.path.isdir(inbox_dir) or not venue_slug:
        return []
    sub = os.path.join(inbox_dir, venue_slug)
    if not os.path.isdir(sub):
        return []
    items: List[Tuple[Image.Image, str]] = []
    for fp in iter_image_files(sub):
        im = _load_rgb(fp)
        if im is not None and im.width >= 64 and im.height >= 64:
            items.append((im, fp))
        if len(items) >= max_files:
            break
    return items


def search_wikimedia_commons_urls(
    query: str,
    limit: int = 8,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    radius_m: int = 500,
) -> List[str]:
    """Fetch clean non-streetview landmark photos from Wikimedia Commons search & geosearch API."""
    queries = [q.strip() for q in str(query or "").split("|") if q.strip()]
    urls: List[str] = []

    def _run_api(params_dict: Dict[str, str]) -> None:
        params = urllib.parse.urlencode(params_dict)
        url = f"https://commons.wikimedia.org/w/api.php?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pages = (data.get("query") or {}).get("pages") or {}
            for page in sorted(pages.values(), key=lambda x: int(x.get("index", 9999))):
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                ii = infos[0]
                mime = str(ii.get("mime") or "").lower()
                w = int(ii.get("width") or 0)
                h = int(ii.get("height") or 0)
                if mime not in ("image/jpeg", "image/png", "image/webp") or w < 300 or h < 200:
                    continue
                u = str(ii.get("thumburl") or ii.get("url") or "").strip()
                if u and is_clean_curated_url(u) and u not in urls:
                    urls.append(u)
                if len(urls) >= limit:
                    return
        except Exception:
            return

    for q in queries:
        if len(urls) >= limit:
            break
        _run_api({
            "action": "query",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": q,
            "gsrlimit": str(limit * 2),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "800",
            "format": "json",
        })
        time.sleep(0.2)

    if len(urls) < max(3, limit // 2) and lat is not None and lon is not None:
        _run_api({
            "action": "query",
            "generator": "geosearch",
            "ggsnamespace": "6",
            "ggscoord": f"{float(lat):.6f}|{float(lon):.6f}",
            "ggsradius": str(radius_m),
            "ggslimit": str(limit * 2),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "800",
            "format": "json",
        })
        time.sleep(0.2)

    return urls[:limit]


def fetch_pil_url(url: str, timeout: int = 18) -> Optional[Image.Image]:
    if not is_clean_curated_url(url):
        return None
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
            time.sleep(0.6 * (attempt + 1))
    return None


def _collect_local_inbox_images(inbox_dir: str, venue_slug: str, max_files: int = 12) -> List[Image.Image]:
    if not inbox_dir or not os.path.isdir(inbox_dir) or not venue_slug:
        return []
    sub = os.path.join(inbox_dir, venue_slug)
    if not os.path.isdir(sub):
        return []
    imgs: List[Image.Image] = []
    for fn in sorted(os.listdir(sub)):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        fp = os.path.join(sub, fn)
        try:
            im = ImageOps.exif_transpose(Image.open(fp))
            if im.mode != "RGB":
                im = im.convert("RGB")
            if im.width >= 64 and im.height >= 64:
                imgs.append(im)
        except Exception:
            continue
        if len(imgs) >= max_files:
            break
    return imgs


def build_dual_reference_bank(
    region_id: str = "lamdong",
    curated_csv_path: Optional[str] = None,
    anchor_pois_path: Optional[str] = None,
    anchor_urls_path: Optional[str] = None,
    inbox_dir: Optional[str] = None,
    out_dir: Optional[str] = None,
    v3_dir: Optional[str] = None,
    eval_manifests: Optional[Sequence[str]] = None,
    fetch_wikimedia: bool = True,
    max_views_per_venue: int = 8,
    offline: bool = True,
    custom_clip_fn: Optional[Callable[[Sequence[Image.Image]], np.ndarray]] = None,
    custom_megaloc_fn: Optional[Callable[[Sequence[Image.Image]], np.ndarray]] = None,
    custom_fetch_url_fn: Optional[Callable[[str], Optional[Image.Image]]] = None,
    custom_wiki_search_fn: Optional[Callable[[str, int], List[str]]] = None,
    eval_image_dirs: Optional[Sequence[str]] = None,
    custom_quality_fn: Optional[Callable[[Sequence[Image.Image], Dict[str, Any]], List[Tuple[float, float]]]] = None,
    enable_quality_gate: bool = True,
    min_text_sim: float = 0.20,
    embed_leak_cos: float = EMBED_LEAK_COS,
) -> Dict[str, Any]:
    cfg = load_region_config(region_id, root_dir=ROOT_DIR)
    paths = resolve_region_paths(ROOT_DIR, cfg)
    af = cfg.get("artifacts_filenames") or {}

    curated_p = curated_csv_path or paths.get("curated_venues_csv")
    anc_pois_p = anchor_pois_path or paths.get("anchor_pois_json")
    out_d = out_dir or paths["geoclip_weights_dir"]
    v3_d = v3_dir or paths["v3_weights_dir"]
    anc_urls_p = anchor_urls_path or os.path.join(ROOT_DIR, "training", "data_meta", f"{region_id}_anchor_urls.json")
    inbox_d = inbox_dir or os.path.join(os.path.dirname(ROOT_DIR), "eval_images", f"{region_id}_reference_inbox")

    production_mode = eval_manifests is None
    manifests = list(eval_manifests or [
        os.path.join(ROOT_DIR, "docs", "places365", f"eval_manifest_{region_id}_hard20.csv"),
        os.path.join(ROOT_DIR, "docs", "places365", f"eval_manifest_{region_id}_blind_imagelamdong.csv"),
        os.path.join(ROOT_DIR, "docs", "places365", f"eval_manifest_{region_id}_v5_t1.csv"),
        os.path.join(ROOT_DIR, "docs", "places365", f"eval_manifest_{region_id}_v5_t2.csv"),
    ])
    eval_dhashes = load_eval_dhashes(manifests)

    # Fingerprint actual eval image files (Hard-20 + V5 test inbox + imagelamdong blind set).
    # In production (no explicit manifests) default dirs are always scanned; tests
    # stay hermetic unless they pass eval_image_dirs explicitly.
    if eval_image_dirs is None:
        eval_image_dirs = default_eval_image_dirs(region_id) if production_mode else []
    eval_fp = collect_eval_image_fingerprints(eval_image_dirs)
    eval_dhashes = eval_dhashes + list(eval_fp["dhashes"])
    eval_shas = set(eval_fp["sha256"])
    eval_roots = list(eval_fp["roots"])

    # 1) Build unified clean venue list: Curated venues first -> Priority Landmarks (NO noisy rural markets)
    venues: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_norms = set()

    curated_raw: List[Dict[str, Any]] = []
    if curated_p and os.path.exists(curated_p):
        with open(curated_p, "r", encoding="utf-8", newline="") as f:
            curated_raw = list(csv.DictReader(f))
        parsed_curated = load_curated_venues_csv(curated_p, default_province=cfg["province_name"])
        for rec, raw in zip(parsed_curated, curated_raw):
            pid = str(rec["poi_id"])
            nn = normalize_vn_text(rec["name"])
            seen_ids.add(pid)
            seen_norms.add(nn)
            venues.append({
                "poi_id": pid,
                "name": rec["name"],
                "category": rec["category"],
                "lat": float(rec["lat"]),
                "lon": float(rec["lon"]),
                "venue_slug": str(raw.get("venue_slug") or pid).strip(),
                "wiki_query": str(raw.get("wiki_query") or rec["name"]).strip(),
                "is_curated": True,
            })

    if anc_pois_p and os.path.exists(anc_pois_p):
        with open(anc_pois_p, "r", encoding="utf-8") as f:
            anc_data = json.load(f)
        for a in anc_data.get("anchors") or []:
            if not a.get("priority", False):
                # Skip auto-topped rural market / dashcam extras
                continue
            pid = str(a["poi_id"])
            nn = normalize_vn_text(a["name"])
            if pid in seen_ids or nn in seen_norms or nn in GENERIC_STOP_WORDS:
                continue
            seen_ids.add(pid)
            seen_norms.add(nn)
            venues.append({
                "poi_id": pid,
                "name": a["name"],
                "category": a["category"],
                "lat": float(a["lat"]),
                "lon": float(a["lon"]),
                "venue_slug": pid,
                "wiki_query": str(a.get("wiki_query") or a["name"]),
                "is_curated": False,
            })

    # Clean existing Wikimedia URLs map (strictly ignoring street-view domains!)
    clean_url_cache: Dict[str, List[str]] = {}
    if anc_urls_p and os.path.exists(anc_urls_p):
        with open(anc_urls_p, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
        for pid, info in raw_map.items():
            clean_urls = [u for u in (info.get("urls") or []) if is_clean_curated_url(u)]
            if clean_urls:
                clean_url_cache[pid] = clean_urls

    # 2) Prepare encoders lazily only if real encoding requested
    svc = None
    megaloc_enc = None
    pca_art = None
    if custom_clip_fn is None or custom_megaloc_fn is None:
        if custom_clip_fn is None:
            svc = VietnamPOIRetrievalService(root_dir=ROOT_DIR, offline=offline, verify_checksums=False, enable_ood_guard_2a=False)
        if custom_megaloc_fn is None and os.path.exists(os.path.join(v3_d, "pca_mean.npy")):
            megaloc_enc = MegaLocEncoder(root_dir=ROOT_DIR, offline=offline, device=svc.device if svc else None)
            pca_art = load_pca_artifacts(v3_d)

    fetch_fn = custom_fetch_url_fn or fetch_pil_url
    wiki_fn = custom_wiki_search_fn or search_wikimedia_commons_urls

    quality_fn = custom_quality_fn
    if quality_fn is None and enable_quality_gate and svc is not None:
        try:
            quality_fn = make_clip_quality_fn(svc)
        except Exception as exc:  # pragma: no cover - degrade to no gate, but say so
            print(f"[Quality Gate] disabled: {exc}", flush=True)
            quality_fn = None
    quality_active = bool(enable_quality_gate and quality_fn is not None)

    # V4-4 Embedding Leak Guard: encode eval images once in the anchor CLIP space
    eval_clip_embs: Optional[np.ndarray] = None
    if eval_image_dirs:
        enc_fn = custom_clip_fn if custom_clip_fn is not None else (_service_clip_fn(svc) if svc is not None else None)
        if enc_fn is not None:
            eval_clip_embs = encode_eval_images_clip(eval_image_dirs, enc_fn)
    blocked_embed_leaks = 0

    all_clip_vecs: List[np.ndarray] = []
    all_vpr_vecs: List[np.ndarray] = []
    anchor_rows: List[Dict[str, Any]] = []
    vec_cursor = 0
    blocked_near_dups = 0
    blocked_sha_dups = 0
    blocked_path_inside = 0
    quality_rejected = 0
    street_urls_rejected = 0

    for idx, v in enumerate(venues, start=1):
        pid = v["poi_id"]
        imgs_candidates: List[Image.Image] = []
        for im_in, fp_in in _collect_local_inbox_items(inbox_d, v["venue_slug"], max_files=max_views_per_venue + 4):
            # Hard guard: an inbox file must never live inside (or be a copy of) an eval set
            if eval_roots and is_path_inside(fp_in, eval_roots):
                blocked_path_inside += 1
                continue
            if eval_shas:
                try:
                    if _sha256_file(fp_in) in eval_shas:
                        blocked_sha_dups += 1
                        continue
                except OSError:
                    continue
            imgs_candidates.append(im_in)

        urls = list(clean_url_cache.get(pid, []))
        # Also match by venue_slug or name if anchor URLs exist under an OSM POI id
        if not urls and anc_urls_p and os.path.exists(anc_urls_p):
            v_norm = normalize_vn_text(v["name"])
            with open(anc_urls_p, "r", encoding="utf-8") as f:
                raw_map = json.load(f)
            for _, info in raw_map.items():
                if normalize_vn_text(info.get("name") or "") == v_norm:
                    for u in info.get("urls") or []:
                        if is_clean_curated_url(u):
                            urls.append(u)
                        else:
                            street_urls_rejected += 1
                    break

        if fetch_wikimedia and len(imgs_candidates) + len(urls) < max_views_per_venue and v.get("wiki_query"):
            # Only search Wikimedia Commons for landmarks/parks/religious/museums/viewpoints
            if v["category"] in ("landmark", "viewpoint", "religious", "park", "museum", "public_space", "market", "attraction", "hotel_or_resort"):
                w_urls = (
                    wiki_fn(v["wiki_query"], max_views_per_venue)
                    if custom_wiki_search_fn is not None
                    else search_wikimedia_commons_urls(v["wiki_query"], max_views_per_venue, lat=v["lat"], lon=v["lon"])
                )
                for wu in w_urls:
                    if wu not in urls:
                        urls.append(wu)

        if urls and len(imgs_candidates) < max_views_per_venue:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fetched = list(pool.map(fetch_fn, urls[:8]))
            imgs_candidates.extend(im for im in fetched if im is not None)

        clean_imgs: List[Image.Image] = []
        seen_dh: List[str] = []
        for im in imgs_candidates:
            dh = compute_dhash_pil(im)
            if any(hamming_hex(dh, edh) <= 4 for edh in eval_dhashes):
                blocked_near_dups += 1
                continue
            if any(hamming_hex(dh, ldh) <= 4 for ldh in seen_dh):
                continue
            seen_dh.append(dh)
            clean_imgs.append(im)
            if len(clean_imgs) >= max_views_per_venue + 4:
                break

        # V4-4 Anchor Quality Gate (CLIP image-text): drop off-topic reference photos
        if quality_active and clean_imgs:
            try:
                scores = quality_fn(clean_imgs, v)
            except Exception as exc:  # pragma: no cover
                print(f"[Quality Gate] skip {v['name']}: {exc}", flush=True)
                scores = [(1.0, -1.0)] * len(clean_imgs)
            kept = [im for im, (own_s, neg_s) in zip(clean_imgs, scores) if passes_quality_gate(own_s, neg_s, min_text_sim)]
            quality_rejected += len(clean_imgs) - len(kept)
            clean_imgs = kept
        clean_imgs = clean_imgs[:max_views_per_venue]

        if not clean_imgs:
            continue

        if custom_clip_fn is not None:
            clip_vecs = np.asarray(custom_clip_fn(clean_imgs), dtype=np.float16)
        else:
            clip_list = []
            with torch.inference_mode():
                for im in clean_imgs:
                    px = svc.image_encoder.preprocess_image(im)
                    cp = svc.image_encoder._extract_clip_projected(px)
                    zv = F.normalize(cp.float(), p=2, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.float16)
                    clip_list.append(zv)
            clip_vecs = np.vstack(clip_list)

        if custom_megaloc_fn is not None:
            vpr_vecs = np.asarray(custom_megaloc_fn(clean_imgs), dtype=np.float16)
        elif megaloc_enc is not None and pca_art is not None:
            vpr_list = []
            for im in clean_imgs:
                r8448 = megaloc_enc.encode_pil(im)
                vpca = project_with_artifacts(r8448, pca_art, as_fp16=True)[0]
                vpr_list.append(vpca)
            vpr_vecs = np.vstack(vpr_list)
        else:
            vpr_vecs = np.zeros((len(clean_imgs), 0), dtype=np.float16)

        keep = leak_keep_mask(clip_vecs, eval_clip_embs, embed_leak_cos)
        if not keep.all():
            blocked_embed_leaks += int((~keep).sum())
            clip_vecs = clip_vecs[keep]
            vpr_vecs = vpr_vecs[keep] if vpr_vecs.shape[0] == keep.shape[0] else vpr_vecs
        if clip_vecs.shape[0] == 0:
            continue

        all_clip_vecs.append(clip_vecs)
        if vpr_vecs.shape[1] > 0:
            all_vpr_vecs.append(vpr_vecs)

        n_v = int(clip_vecs.shape[0])
        anchor_rows.append({
            "poi_id": pid,
            "name": v["name"],
            "category": v["category"],
            "lat": float(v["lat"]),
            "lon": float(v["lon"]),
            "vec_start": vec_cursor,
            "vec_end": vec_cursor + n_v,
            "num_views": n_v,
        })
        vec_cursor += n_v
        if idx % 10 == 0 or idx == len(venues):
            print(f"[Dual-VA {idx}/{len(venues)}] built={len(anchor_rows)} | total_vecs={vec_cursor}", flush=True)

    os.makedirs(out_d, exist_ok=True)
    va_npy_name = af.get("visual_anchors_npy", f"{region_id}_visual_anchors.npy")
    va_vpr_name = af.get("visual_anchors_vpr_npy", f"{region_id}_visual_anchors_vpr.npy")
    va_meta_name = af.get("visual_anchors_meta", f"{region_id}_visual_anchors_meta.json")

    va_npy_path = os.path.join(out_d, va_npy_name)
    va_vpr_path = os.path.join(out_d, va_vpr_name)
    va_meta_path = os.path.join(out_d, va_meta_name)

    final_clip = np.concatenate(all_clip_vecs, axis=0).astype(np.float16) if all_clip_vecs else np.zeros((0, 768), dtype=np.float16)
    np.save(va_npy_path, final_clip)
    artifacts = {va_npy_name: _sha256_file(va_npy_path)}

    has_vpr = len(all_vpr_vecs) == len(all_clip_vecs) and len(all_vpr_vecs) > 0
    if has_vpr:
        final_vpr = np.concatenate(all_vpr_vecs, axis=0).astype(np.float16)
        np.save(va_vpr_path, final_vpr)
        artifacts[va_vpr_name] = _sha256_file(va_vpr_path)
    else:
        final_vpr = np.zeros((0, 0), dtype=np.float16)

    meta = {
        "schema_version": f"{region_id}_dual_visual_anchors_v2.0",
        "region_id": region_id,
        "clip_model_name": "openai/clip-vit-large-patch14",
        "vpr_model_name": "gmberton/MegaLoc-PCA1024" if has_vpr else None,
        "num_anchors": len(anchor_rows),
        "total_vectors": int(final_clip.shape[0]),
        "clip_dim": int(final_clip.shape[1]) if final_clip.ndim == 2 else 768,
        "vpr_dim": int(final_vpr.shape[1]) if final_vpr.ndim == 2 else 0,
        "dtype": "float16",
        "street_dashcam_urls_rejected": street_urls_rejected,
        "blocked_eval_near_dups": blocked_near_dups,
        "blocked_eval_sha256_dups": blocked_sha_dups,
        "blocked_eval_path_inside": blocked_path_inside,
        "eval_image_files_fingerprinted": int(eval_fp["num_files"]),
        "embedding_leak_guard_cos": float(embed_leak_cos) if eval_clip_embs is not None else None,
        "blocked_eval_embedding_leaks": blocked_embed_leaks,
        "quality_gate_enabled": quality_active,
        "quality_gate_min_text_sim": float(min_text_sim) if quality_active else None,
        "quality_rejected_offtopic": quality_rejected,
        "anchors": anchor_rows,
        "artifacts": artifacts,
    }
    with open(va_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(
        f"[Dual-VA Done] anchors={len(anchor_rows)} | vecs={final_clip.shape[0]} "
        f"| has_vpr={has_vpr} | blocked_eval_dups={blocked_near_dups} "
        f"| blocked_sha={blocked_sha_dups} | blocked_path={blocked_path_inside} "
        f"| quality_rejected={quality_rejected} (gate={'on' if quality_active else 'off'})"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Clean Dual-Embedding Reference Bank (V4-2 / V4-4)")
    parser.add_argument("--region", default="lamdong")
    parser.add_argument("--curated-csv", default=None)
    parser.add_argument("--inbox-dir", default=None)
    parser.add_argument("--no-wiki", action="store_true")
    parser.add_argument("--max-views", type=int, default=8)
    parser.add_argument("--no-quality-gate", action="store_true", help="Disable CLIP image-text off-topic filter")
    parser.add_argument("--min-text-sim", type=float, default=0.20)
    parser.add_argument("--embed-leak-cos", type=float, default=EMBED_LEAK_COS,
                        help="Drop reference vectors whose CLIP cosine to any eval image is >= this")
    parser.add_argument("--prune-leaks-only", action="store_true",
                        help="Offline: prune leaked vectors from the CURRENT bank (no download, no rebuild)")
    parser.add_argument("--merge-from", default=None,
                        help="Offline: merge a backed-up bank directory into the current bank (no download)")
    parser.add_argument("--merge-max-views", type=int, default=10)
    args = parser.parse_args()
    if args.merge_from:
        stats = merge_bank_dir_into_current(args.merge_from, region_id=args.region, max_views=args.merge_max_views)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return
    if args.prune_leaks_only:
        stats = prune_existing_bank_offline(region_id=args.region, threshold=args.embed_leak_cos)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return
    build_dual_reference_bank(
        region_id=args.region,
        curated_csv_path=args.curated_csv,
        inbox_dir=args.inbox_dir,
        fetch_wikimedia=not args.no_wiki,
        max_views_per_venue=args.max_views,
        enable_quality_gate=not args.no_quality_gate,
        min_text_sim=args.min_text_sim,
        embed_leak_cos=args.embed_leak_cos,
    )


if __name__ == "__main__":
    main()
