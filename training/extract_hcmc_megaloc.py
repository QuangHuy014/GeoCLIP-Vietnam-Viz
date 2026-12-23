# ==============================================================================
# MODULE: Streaming MegaLoc (DINOv2-SALAD) Extractor, PCA-512 & E3 Evaluator
# RESPONSIBILITY: Stream HCMC V3 train/val/test URLs in RAM (0 .jpg stored),
#                 extract 8448-D features, fit PCA-512 whitening, build compact
#                 fp16 index, and evaluate E3 (8448-D vs PCA-512) on Locked Test
# ==============================================================================

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import glob
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None  # type: ignore
    HTTPAdapter = None  # type: ignore

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.megaloc_encoder import (
    DEFAULT_PCA_DIM,
    MEGALOC_FEAT_DIM,
    MegaLocEncoder,
    fit_pca_whitening,
    project_pca_whitening,
    save_pca_artifacts,
)
from src.gis.distance_metrics import haversine_distance

USER_AGENT = "VivuPlan-GeoCLIP-HCMC/1.0 (https://infinite-instinct-web.onrender.com/)"
_THREAD_LOCAL = threading.local()


def _get_http_session():
    if requests is None:
        return None
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": USER_AGENT})
        _THREAD_LOCAL.session = sess
    return sess


def _http_get_bytes(url: str, timeout: int = 8) -> Tuple[int, bytes]:
    sess = _get_http_session()
    if sess is not None:
        resp = sess.get(url, timeout=timeout)
        return int(resp.status_code), resp.content
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(getattr(resp, "status", 200)), resp.read()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _refresh_mapillary_url(source_image_id: str, token: Optional[str], timeout: int = 12) -> Optional[str]:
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


def _download_rgb_image(row: Dict[str, str], timeout: int = 8) -> Optional[Tuple[str, str, float, float, Image.Image]]:
    url = str(row.get("image_url") or "").strip()
    if not url:
        return None
    uid = str(row["record_uid"])
    seq_id = str(row.get("sequence_id") or f"solo_{uid}")
    try:
        lat = float(row["lat"])
        lon = float(row["lon"])
    except (TypeError, ValueError):
        return None

    mly_token = os.environ.get("MAPILLARY_TOKEN", "").strip() or None
    refreshed = False

    for attempt in range(2):
        try:
            status_code, raw = _http_get_bytes(url, timeout=timeout)
            if status_code in (403, 410) and not refreshed and row.get("source") == "mapillary_v4" and mly_token:
                new_url = _refresh_mapillary_url(str(row.get("source_image_id") or ""), mly_token)
                refreshed = True
                if new_url:
                    url = new_url
                    continue
            if status_code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (attempt + 1))
                continue
            if status_code >= 400:
                return None

            im = Image.open(io.BytesIO(raw))
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            if im.width < 32 or im.height < 32:
                return None
            return (uid, seq_id, lat, lon, im)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 410) and not refreshed and row.get("source") == "mapillary_v4" and mly_token:
                new_url = _refresh_mapillary_url(str(row.get("source_image_id") or ""), mly_token)
                refreshed = True
                if new_url:
                    url = new_url
                    continue
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.25 * (attempt + 1))
    return None


def extract_split_megaloc_8448(
    csv_path: str,
    cache_dir: str,
    split_name: str,
    encoder: MegaLocEncoder,
    batch_size: int = 64,
    workers: int = 32,
    checkpoint_every: int = 2000,
    resume: bool = True,
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_rows is not None:
        rows = rows[:max_rows]

    os.makedirs(cache_dir, exist_ok=True)
    final_feat_path = os.path.join(cache_dir, f"megaloc_{split_name}_8448_fp16.npy")
    final_coord_path = os.path.join(cache_dir, f"megaloc_{split_name}_coords.npy")
    final_meta_path = os.path.join(cache_dir, f"megaloc_{split_name}_meta.json")

    if resume and os.path.exists(final_feat_path) and os.path.exists(final_coord_path) and os.path.exists(final_meta_path):
        with open(final_meta_path, "r", encoding="utf-8") as f:
            existing_meta = json.load(f)
        print(f"[{split_name}] Reusing completed 8448-D extraction ({len(existing_meta['uids'])} samples).", flush=True)
        return {
            "split": split_name,
            "extracted": len(existing_meta["uids"]),
            "skipped_failed": int(existing_meta.get("skipped_failed", 0)),
            "feat_path": final_feat_path,
            "coord_path": final_coord_path,
            "meta_path": final_meta_path,
        }

    # Hỗ trợ đọc tiếp BOTH file checkpoint đơn cũ (_ckpt_megaloc_<split>.npz) AND các shard nhỏ mới (_shard_<split>_*.npz)
    legacy_ckpt_npz = os.path.join(cache_dir, f"_ckpt_megaloc_{split_name}.npz")
    legacy_ckpt_json = os.path.join(cache_dir, f"_ckpt_megaloc_{split_name}_meta.json")
    shard_pattern = os.path.join(cache_dir, f"_shard_megaloc_{split_name}_*.npz")

    shard_feats_list: List[np.ndarray] = []
    shard_coords_list: List[np.ndarray] = []
    done_uids: List[str] = []
    done_seqs: List[str] = []
    seen_attempted: set = set()
    next_shard_idx = 0

    if resume:
        if os.path.exists(legacy_ckpt_npz) and os.path.exists(legacy_ckpt_json):
            with open(legacy_ckpt_json, "r", encoding="utf-8") as f:
                ck = json.load(f)
            done_uids.extend(list(ck["uids"]))
            done_seqs.extend(list(ck["seqs"]))
            seen_attempted.update(ck.get("attempted_uids", ck["uids"]))
            with np.load(legacy_ckpt_npz, allow_pickle=False) as npz:
                shard_feats_list.append(npz["features"])
                shard_coords_list.append(npz["coords"])
            print(f"[{split_name}] Loaded legacy checkpoint: {len(done_uids)} extracted", flush=True)

        for sp_npz in sorted(glob.glob(shard_pattern)):
            sp_json = sp_npz[:-4] + "_meta.json"
            if not os.path.exists(sp_json):
                continue
            with open(sp_json, "r", encoding="utf-8") as f:
                sm = json.load(f)
            with np.load(sp_npz, allow_pickle=False) as npz:
                shard_feats_list.append(npz["features"])
                shard_coords_list.append(npz["coords"])
            done_uids.extend(list(sm["uids"]))
            done_seqs.extend(list(sm["seqs"]))
            seen_attempted.update(sm.get("attempted_uids", sm["uids"]))
            next_shard_idx += 1
        if next_shard_idx > 0:
            print(f"[{split_name}] Resumed {next_shard_idx} shards (total={len(done_uids)} extracted)", flush=True)

    pending = [r for r in rows if str(r["record_uid"]) not in seen_attempted]
    failed_count = max(0, len(seen_attempted) - len(done_uids))
    total_target = len(rows)

    buf_feats: List[np.ndarray] = []
    buf_coords: List[np.ndarray] = []
    buf_uids: List[str] = []
    buf_seqs: List[str] = []
    buf_attempted: List[str] = []

    def flush_shard() -> None:
        nonlocal next_shard_idx
        if not buf_feats and not buf_attempted:
            return
        if buf_feats:
            cat_f = np.concatenate(buf_feats, axis=0).astype(np.float16)
            cat_c = np.concatenate(buf_coords, axis=0).astype(np.float32)
        else:
            cat_f = np.zeros((0, encoder.feat_dim), dtype=np.float16)
            cat_c = np.zeros((0, 2), dtype=np.float32)

        sp_npz = os.path.join(cache_dir, f"_shard_megaloc_{split_name}_{next_shard_idx:04d}.npz")
        sp_json = sp_npz[:-4] + "_meta.json"
        # Dùng uncompressed np.savez để ghi tức thì (~33 MB/shard -> <1s trên Drive)
        np.savez(sp_npz, features=cat_f, coords=cat_c)
        with open(sp_json, "w", encoding="utf-8") as f:
            json.dump(
                {"uids": buf_uids, "seqs": buf_seqs, "attempted_uids": buf_attempted},
                f,
            )
        shard_feats_list.append(cat_f)
        shard_coords_list.append(cat_c)
        done_uids.extend(buf_uids)
        done_seqs.extend(buf_seqs)
        next_shard_idx += 1
        buf_feats.clear()
        buf_coords.clear()
        buf_uids.clear()
        buf_seqs.clear()
        buf_attempted.clear()

    def encode_gpu_batch(valid_items: List[Tuple[str, str, float, float, Image.Image]]) -> None:
        if not valid_items:
            return
        imgs = [x[4] for x in valid_items]
        pix = encoder.preprocess_batch(imgs)
        feats = encoder.encode_tensor(pix).detach().cpu().numpy().astype(np.float16)
        coords_np = np.asarray([[x[2], x[3]] for x in valid_items], dtype=np.float32)
        buf_feats.append(feats)
        buf_coords.append(coords_np)
        buf_uids.extend(x[0] for x in valid_items)
        buf_seqs.extend(x[1] for x in valid_items)

    t_start = time.perf_counter()
    processed_new = 0
    last_log_count = 0
    max_in_flight = max(batch_size * 4, workers * 4)

    if pending:
        print(
            f"[MegaLoc {split_name}] Starting {len(pending)} pending URLs (already_done={len(done_uids)}, workers={workers})...",
            flush=True,
        )
        valid_queue: List[Tuple[str, str, float, float, Image.Image]] = []
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            pending_iter = iter(pending)
            in_flight: Dict[Any, Dict[str, str]] = {}

            for _ in range(min(max_in_flight, len(pending))):
                try:
                    row_r = next(pending_iter)
                    in_flight[pool.submit(_download_rgb_image, row_r)] = row_r
                except StopIteration:
                    break

            while in_flight:
                done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    row_orig = in_flight.pop(fut)
                    uid_str = str(row_orig["record_uid"])
                    seen_attempted.add(uid_str)
                    buf_attempted.append(uid_str)
                    processed_new += 1

                    try:
                        dec = fut.result()
                    except Exception:
                        dec = None

                    if dec is None:
                        failed_count += 1
                    else:
                        valid_queue.append(dec)
                        if len(valid_queue) >= batch_size:
                            encode_gpu_batch(valid_queue[:batch_size])
                            del valid_queue[:batch_size]

                    try:
                        next_r = next(pending_iter)
                        in_flight[pool.submit(_download_rgb_image, next_r)] = next_r
                    except StopIteration:
                        pass

                if processed_new - last_log_count >= 1000 or not in_flight:
                    last_log_count = processed_new
                    elapsed = max(0.1, time.perf_counter() - t_start)
                    rate = processed_new / elapsed
                    rem = max(0, len(pending) - processed_new)
                    eta_min = (rem / max(rate, 1e-6)) / 60.0
                    cur_saved = len(done_uids) + len(buf_uids)
                    pct = 100.0 * (len(seen_attempted)) / max(1, total_target)
                    print(
                        f"[MegaLoc {split_name}] {len(seen_attempted)}/{total_target} ({pct:.1f}%) "
                        f"| saved={cur_saved} | failed={failed_count} | {rate:.1f} img/s | ETA {eta_min:.1f}m",
                        flush=True,
                    )

                if len(buf_attempted) >= checkpoint_every:
                    if valid_queue:
                        encode_gpu_batch(valid_queue)
                        valid_queue.clear()
                    flush_shard()

            if valid_queue:
                encode_gpu_batch(valid_queue)
                valid_queue.clear()
            flush_shard()

    final_feats = (
        np.concatenate([arr for arr in shard_feats_list if len(arr) > 0], axis=0).astype(np.float16)
        if any(len(arr) > 0 for arr in shard_feats_list)
        else np.zeros((0, encoder.feat_dim), dtype=np.float16)
    )
    final_coords = (
        np.concatenate([arr for arr in shard_coords_list if len(arr) > 0], axis=0).astype(np.float32)
        if any(len(arr) > 0 for arr in shard_coords_list)
        else np.zeros((0, 2), dtype=np.float32)
    )

    np.save(final_feat_path, final_feats)
    np.save(final_coord_path, final_coords)
    with open(final_meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "uids": done_uids,
                "seqs": done_seqs,
                "skipped_failed": failed_count,
                "shape": list(final_feats.shape),
            },
            f,
        )

    for p in ([legacy_ckpt_npz, legacy_ckpt_json] + glob.glob(shard_pattern) + glob.glob(os.path.join(cache_dir, f"_shard_megaloc_{split_name}_*_meta.json"))):
        if os.path.exists(p):
            os.remove(p)

    return {
        "split": split_name,
        "extracted": int(final_feats.shape[0]),
        "skipped_failed": failed_count,
        "feat_path": final_feat_path,
        "coord_path": final_coord_path,
        "meta_path": final_meta_path,
    }


def evaluate_vpr_retrieval(
    query_feats: np.ndarray,
    query_coords: np.ndarray,
    ref_feats: np.ndarray,
    ref_coords: np.ndarray,
    ref_seq_ids: Optional[np.ndarray] = None,
    device: Optional[str] = None,
    top_k_consensus: int = 20,
    consensus_radius_km: float = 0.25,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """
    Đánh giá đối chứng E3 (Top-1 NN và Radius-250m Consensus) trên toàn bộ tập query vs reference.
    """
    if len(query_feats) == 0 or len(ref_feats) == 0:
        return {"count": 0}

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    np_dtype = np.float16 if dev.startswith("cuda") else np.float32
    ref_t = torch.from_numpy(np.asarray(ref_feats, dtype=np_dtype)).to(dev)
    k = min(int(top_k_consensus), len(ref_feats))

    top1_errs_km: List[float] = []
    cluster_errs_km: List[float] = []

    ref_lat_np = ref_coords[:, 0].astype(np.float64)
    ref_lon_np = ref_coords[:, 1].astype(np.float64)

    for start in range(0, len(query_feats), chunk_size):
        q_chunk = np.asarray(query_feats[start : start + chunk_size], dtype=np_dtype)
        q_t = torch.from_numpy(q_chunk).to(dev)
        with torch.inference_mode():
            sims = (q_t.float() @ ref_t.float().T) if not dev.startswith("cuda") else (q_t @ ref_t.T).float()
            vals, idxs = torch.topk(sims, k=k, dim=1)
        vals_np = vals.detach().cpu().numpy()
        idxs_np = idxs.detach().cpu().numpy()

        for b_idx in range(len(idxs_np)):
            qlat = float(query_coords[start + b_idx, 0])
            qlon = float(query_coords[start + b_idx, 1])
            hit_i = idxs_np[b_idx]
            hit_s = vals_np[b_idx]

            # 1) Top-1 Nearest Neighbor error
            t1 = int(hit_i[0])
            top1_errs_km.append(haversine_distance((qlat, qlon), (float(ref_lat_np[t1]), float(ref_lon_np[t1]))))

            # 2) Spatial Consensus Radius-250m centroid among strong near-top candidates only
            # (chống lỗi nhiều ảnh hạng thấp yếu sim=0.45 gom lại đè chết ảnh Top-1 sắc nét sim=0.80)
            best_score = -1.0
            best_center = (float(ref_lat_np[t1]), float(ref_lon_np[t1]))
            top1_s = float(hit_s[0])
            sim_floor = top1_s - 0.08
            cand_coords = [(float(ref_lat_np[ii]), float(ref_lon_np[ii])) for ii in hit_i]
            for anchor_idx, (ala, alo) in enumerate(cand_coords[:8]):
                if float(hit_s[anchor_idx]) < sim_floor:
                    break
                score_sum = 0.0
                weight_sum = 0.0
                w_lat = 0.0
                w_lon = 0.0
                distinct_seqs = set()
                for m_pos, (mla, mlo) in enumerate(cand_coords):
                    sim_m = float(hit_s[m_pos])
                    if sim_m < sim_floor:
                        continue
                    if haversine_distance((ala, alo), (mla, mlo)) <= consensus_radius_km:
                        w = math.exp((sim_m - top1_s) * 20.0)
                        score_sum += w
                        weight_sum += w
                        w_lat += w * mla
                        w_lon += w * mlo
                        if ref_seq_ids is not None:
                            distinct_seqs.add(int(ref_seq_ids[hit_i[m_pos]]))
                bonus = score_sum + (0.15 if len(distinct_seqs) >= 2 else 0.0)
                if bonus > best_score and weight_sum > 0:
                    best_score = bonus
                    best_center = (w_lat / weight_sum, w_lon / weight_sum)
            cluster_errs_km.append(haversine_distance((qlat, qlon), best_center))

    def _summarize(errs: List[float]) -> Dict[str, Any]:
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "median_error_m": round(float(np.median(arr) * 1000.0), 1),
            "median_error_km": round(float(np.median(arr)), 4),
            "mean_error_km": round(float(arr.mean()), 4),
            "acc_50m": round(float(np.mean(arr <= 0.05) * 100.0), 2),
            "acc_200m": round(float(np.mean(arr <= 0.20) * 100.0), 2),
            "acc_500m": round(float(np.mean(arr <= 0.50) * 100.0), 2),
            "acc_1km": round(float(np.mean(arr <= 1.00) * 100.0), 2),
            "acc_5km": round(float(np.mean(arr <= 5.00) * 100.0), 2),
        }

    return {
        "top1": _summarize(top1_errs_km),
        "consensus_250m": _summarize(cluster_errs_km),
    }


def run_megaloc_v3_pipeline(
    meta_dir: str,
    cache_dir: str,
    out_dir: str,
    encoder: Optional[MegaLocEncoder] = None,
    pca_dim: int = DEFAULT_PCA_DIM,
    whiten: bool = False,
    batch_size: int = 64,
    workers: int = 32,
    checkpoint_every: int = 2000,
    resume: bool = True,
    max_rows: Optional[int] = None,
    cleanup_raw_8448: bool = False,
) -> Dict[str, Any]:
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    enc = encoder or MegaLocEncoder(offline=False)

    split_info: Dict[str, Any] = {}
    for split_in, split_out in (("train", "ref"), ("val", "val"), ("test", "test")):
        csv_path = os.path.join(meta_dir, f"hcmc_v3_{split_in}_meta.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing V3 split CSV: {csv_path}")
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

    # Load 8448-D ref (memmap-style to keep peak RAM low) & fit PCA Whitening
    ref_8448 = np.load(split_info["ref"]["feat_path"], allow_pickle=False)
    ref_coords = np.load(split_info["ref"]["coord_path"], allow_pickle=False).astype(np.float32)
    with open(split_info["ref"]["meta_path"], "r", encoding="utf-8") as f:
        ref_meta = json.load(f)

    actual_pca_dim = min(int(pca_dim), int(ref_8448.shape[1]), int(ref_8448.shape[0]))
    pca_dict = fit_pca_whitening(ref_8448, out_dim=actual_pca_dim, whiten=whiten, chunk_size=4096)
    save_pca_artifacts(out_dir, pca_dict)

    # Build unified sequence_id int vocabulary
    all_seq_strings: List[str] = list(ref_meta["seqs"])
    with open(split_info["val"]["meta_path"], "r", encoding="utf-8") as f:
        val_meta = json.load(f)
    with open(split_info["test"]["meta_path"], "r", encoding="utf-8") as f:
        test_meta = json.load(f)
    all_seq_strings.extend(val_meta["seqs"])
    all_seq_strings.extend(test_meta["seqs"])

    seq_vocab = {s: i for i, s in enumerate(sorted(set(all_seq_strings)))}
    with open(os.path.join(out_dir, "megaloc_seq_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(seq_vocab, f)

    def _export_projected(split_key: str, feats_8448: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        np.save(os.path.join(out_dir, f"megaloc_{split_key}_pca512_fp16.npy"), pca_fp16)
        np.save(os.path.join(out_dir, f"megaloc_{split_key}_coords.npy"), coords)
        np.save(os.path.join(out_dir, f"megaloc_{split_key}_seq_ids.npy"), seq_ids)
        return pca_fp16, coords, seq_ids

    ref_pca, ref_coords, ref_seq_ids = _export_projected("ref", feats_8448=ref_8448)
    val_pca, val_coords, _ = _export_projected("val")
    test_8448 = np.load(split_info["test"]["feat_path"], allow_pickle=False)
    test_pca, test_coords, _ = _export_projected("test", feats_8448=test_8448)

    # Evaluate E3 Parity (8448-D vs PCA-512 on Locked Street Test + Val)
    print("[E3 Eval] Measuring MegaLoc 8448-D vs PCA-512 on Locked Street Test...", flush=True)
    e3_test_8448 = evaluate_vpr_retrieval(test_8448, test_coords, ref_8448, ref_coords, ref_seq_ids=ref_seq_ids)
    e3_test_pca = evaluate_vpr_retrieval(test_pca, test_coords, ref_pca, ref_coords, ref_seq_ids=ref_seq_ids)
    e3_val_pca = evaluate_vpr_retrieval(val_pca, val_coords, ref_pca, ref_coords, ref_seq_ids=ref_seq_ids)

    drop_acc200 = round(float(e3_test_8448["top1"]["acc_200m"] - e3_test_pca["top1"]["acc_200m"]), 2)
    pca_top1 = e3_test_pca["top1"]
    gate = {
        "pca_acc200m_drop_le_2_5pct": drop_acc200 <= 2.5,
        "median_le_500m": pca_top1["median_error_m"] <= 500.0,
        "acc200m_ge_45": pca_top1["acc_200m"] >= 45.0,
        "acc500m_ge_55": pca_top1["acc_500m"] >= 55.0,
        "acc1km_ge_65": pca_top1["acc_1km"] >= 65.0,
    }
    gate["all_passed"] = all(gate.values())

    if cleanup_raw_8448:
        for split_key in ("ref", "val", "test"):
            p = split_info[split_key]["feat_path"]
            if os.path.exists(p):
                os.remove(p)

    artifacts_sha = {}
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith((".npy", ".json")):
            fp = os.path.join(out_dir, fn)
            artifacts_sha[fn] = _sha256_file(fp)

    manifest = {
        "schema_version": "hcmc_v3_megaloc_v1.0",
        "model": "gmberton/MegaLoc (DINOv2-ViT-B/14 + SALAD)",
        "raw_feat_dim": int(enc.feat_dim),
        "pca_dim": int(actual_pca_dim),
        "pca_explained_variance_ratio": pca_dict["explained_variance_ratio"],
        "counts": {
            "ref": int(len(ref_pca)),
            "val": int(len(val_pca)),
            "test": int(len(test_pca)),
        },
        "e3_test_8448": e3_test_8448,
        "e3_test_pca512": e3_test_pca,
        "e3_val_pca512": e3_val_pca,
        "pca512_vs_8448_acc200m_drop_pct": drop_acc200,
        "gate_v3_3": gate,
        "artifacts_sha256": artifacts_sha,
    }
    with open(os.path.join(out_dir, "megaloc_v3_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V3-3: Stream MegaLoc extraction + PCA-512 + E3 eval")
    parser.add_argument("--meta-dir", default=os.path.join(ROOT_DIR, "training", "data_meta"))
    parser.add_argument("--cache-dir", default=os.path.join(ROOT_DIR, ".gradle", "megaloc_cache"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "weights", "hcmc_v3"))
    parser.add_argument("--pca-dim", type=int, default=DEFAULT_PCA_DIM)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--cleanup-raw-8448", action="store_true")
    args = parser.parse_args()

    manifest = run_megaloc_v3_pipeline(
        meta_dir=args.meta_dir,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        pca_dim=args.pca_dim,
        batch_size=args.batch_size,
        workers=args.workers,
        checkpoint_every=args.checkpoint_every,
        resume=not args.no_resume,
        max_rows=args.max_rows,
        cleanup_raw_8448=args.cleanup_raw_8448,
    )
    print("[V3-3 MegaLoc E3 Complete]", json.dumps({
        "counts": manifest["counts"],
        "e3_test_8448_top1": manifest["e3_test_8448"]["top1"],
        "e3_test_pca512_top1": manifest["e3_test_pca512"]["top1"],
        "e3_test_pca512_consensus": manifest["e3_test_pca512"]["consensus_250m"],
        "gate_v3_3": manifest["gate_v3_3"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
