# ==============================================================================
# MODULE: POI V2 Scientific Benchmark, Metrics & Paired Bootstrap CI (P5)
# RESPONSIBILITY: Pixel-only evaluation, blind pool, §8.3 metrics, G5 decision logic
# ==============================================================================

import csv
import ctypes
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.core.image_input import decode_image_bytes, preprocess_for_places365
from src.gis.distance_metrics import haversine_distance
from src.retrieval.abstention_policy import apply_abstention_policy
from src.retrieval.image_to_poi import (
    compute_full_catalog_scores,
    extract_diagnostic_top_k,
)
from src.retrieval.scene_fusion import fuse_and_rank


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_process_rss_mb() -> float:
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        hproc = kernel32.GetCurrentProcess()
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        fn.restype = ctypes.c_int
        if fn(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute perceptual 64-bit difference hash (dHash) on grayscale pixels."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def hamming_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def load_manifest_csv(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve_eval_image_path(file_ref: str, eval_root: str) -> str:
    if os.path.isabs(file_ref):
        return file_ref
    return os.path.abspath(os.path.join(eval_root, file_ref))


def audit_manifests(
    dev_rows: List[Dict[str, str]],
    test_rows: List[Dict[str, str]],
    catalog_by_id: Dict[str, Dict[str, Any]],
    eval_root: str,
    near_dup_hamming_max: int = 4,
) -> Dict[str, Any]:
    """
    Validate dev/test image manifests:
    - File existence & decodability
    - Exact SHA256 duplicates and perceptual dHash near-duplicates
    - Group leakage (group_id, known_poi_id) across splits
    - Catalog POI ID validity
    """
    all_rows = [("dev", r) for r in dev_rows] + [("test", r) for r in test_rows]
    seen_sha: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    dhashes: List[Tuple[str, str, str]] = []
    dev_groups = {r.get("group_id", "").strip() for r in dev_rows if r.get("group_id", "").strip()}
    test_groups = {r.get("group_id", "").strip() for r in test_rows if r.get("group_id", "").strip()}
    dev_pois = {r.get("known_poi_id", "").strip() for r in dev_rows if r.get("known_poi_id", "").strip()}
    test_pois = {r.get("known_poi_id", "").strip() for r in test_rows if r.get("known_poi_id", "").strip()}

    missing_files = []
    invalid_poi_ids = []
    split_counts = Counter()
    membership_counts = defaultdict(Counter)
    category_counts = defaultdict(Counter)
    region_counts = defaultdict(Counter)

    for split, row in all_rows:
        eid = row["eval_id"]
        split_counts[split] += 1
        membership_counts[split][row.get("catalog_membership", "unknown")] += 1
        category_counts[split][row.get("gt_category", "unknown")] += 1
        region_counts[split][row.get("gt_region", "unknown")] += 1

        kpid = (row.get("known_poi_id") or "").strip()
        if kpid and kpid not in catalog_by_id:
            invalid_poi_ids.append({"split": split, "eval_id": eid, "known_poi_id": kpid})

        img_path = resolve_eval_image_path(row["file_reference"], eval_root)
        if not os.path.exists(img_path):
            missing_files.append({"split": split, "eval_id": eid, "path": img_path})
            continue

        with open(img_path, "rb") as f:
            raw = f.read()
        sha = sha256_bytes(raw)
        seen_sha[sha].append((split, eid))
        img = decode_image_bytes(raw)
        dhashes.append((split, eid, compute_dhash(img)))

    exact_dups = [
        {"sha256": sha, "items": items}
        for sha, items in seen_sha.items()
        if len(items) > 1
    ]
    near_dups = []
    for i in range(len(dhashes)):
        for j in range(i + 1, len(dhashes)):
            s1, e1, h1 = dhashes[i]
            s2, e2, h2 = dhashes[j]
            dist = hamming_hex(h1, h2)
            if dist <= near_dup_hamming_max:
                near_dups.append({
                    "a": [s1, e1],
                    "b": [s2, e2],
                    "hamming": dist,
                    "cross_split": s1 != s2,
                })

    group_overlap = sorted(dev_groups & test_groups)
    poi_overlap = sorted(dev_pois & test_pois)
    leakage_clean = (
        len(missing_files) == 0
        and len(invalid_poi_ids) == 0
        and len(exact_dups) == 0
        and not any(nd["cross_split"] for nd in near_dups)
        and len(group_overlap) == 0
        and len(poi_overlap) == 0
    )

    return {
        "leakage_clean": leakage_clean,
        "split_counts": dict(split_counts),
        "membership_counts": {k: dict(v) for k, v in membership_counts.items()},
        "category_counts": {k: dict(v) for k, v in category_counts.items()},
        "region_counts": {k: dict(v) for k, v in region_counts.items()},
        "missing_files": missing_files,
        "invalid_poi_ids": invalid_poi_ids,
        "exact_duplicates": exact_dups,
        "near_duplicates": near_dups,
        "group_overlap": group_overlap,
        "poi_overlap": poi_overlap,
    }


def precompute_split_signals(
    service,
    rows: List[Dict[str, str]],
    eval_root: str,
) -> List[Dict[str, Any]]:
    """
    Encode each image pixel-only ONCE to extract geo_scores, text_scores,
    scene_result, and scene_compat for fast deterministic dev ablation.
    """
    cache = []
    for row in rows:
        img_path = resolve_eval_image_path(row["file_reference"], eval_root)
        with open(img_path, "rb") as f:
            raw_bytes = f.read()
        clean_img = decode_image_bytes(raw_bytes)
        pix = service.image_encoder.preprocess_image(clean_img)
        with torch.inference_mode():
            z_clip, z_geo_raw = service.image_encoder.encode_dual(pix)
            z_geo = F.normalize(z_geo_raw.float(), p=2, dim=-1)
            text_t, geo_t = compute_full_catalog_scores(
                z_clip=z_clip,
                z_geo=z_geo,
                text_matrix=service.index.text_matrix,
                geo_matrix=service.index.geo_matrix,
                chunk_size=service.chunk_size,
            )
        scene_tensor = preprocess_for_places365(clean_img)
        scene_result = service.scene_classifier.predict_tensor(
            scene_tensor,
            top_k=3,
            mapped_indices=service.mapped_scene_indices,
        )
        if scene_result["status"] == "AVAILABLE":
            scene_compat = service.scene_mapper.compute_compatibility(
                scene_result["probs"], service.scene_classifier.labels
            )
            scene_categories = scene_result["top_scenes"]
        else:
            scene_compat = {"informative": False, "scores": {}}
            scene_categories = scene_result.get("top_scenes", [])

        cache.append({
            "row": row,
            "geo_scores": geo_t.detach().cpu().tolist(),
            "text_scores": text_t.detach().cpu().tolist(),
            "scene_result": scene_result,
            "scene_compat": scene_compat,
            "scene_categories": scene_categories,
        })
    return cache


def _quick_dev_score_from_fusions(
    signals_cache: List[Dict[str, Any]],
    fused_list: List[Dict[str, Any]],
    ood_max_geo: float,
    ood_max_text: float,
) -> Dict[str, float]:
    cfg = {
        "abstention": {
            "threshold_status": "TUNING_DEV",
            "ood_combined_max_geo": ood_max_geo,
            "ood_combined_max_text": ood_max_text,
        }
    }
    cat_hits = 0
    suitable_n = 0
    suitable_cov = 0
    ood_false = 0
    ood_n = 0
    id_r5 = 0
    id_n = 0

    for item, fusion_out in zip(signals_cache, fused_list):
        row = item["row"]
        dec = apply_abstention_policy(
            fusion_out=fusion_out,
            geo_scores=item["geo_scores"],
            text_scores=item["text_scores"],
            ranking_cfg=cfg,
            top_k=5,
            scene_categories=item["scene_categories"],
        )
        membership = row.get("catalog_membership", "")
        gt_cat = row.get("gt_category", "")
        kpid = (row.get("known_poi_id") or "").strip()
        cands = dec["candidates"]
        if membership in ("non_place_ood", "out_of_catalog_foreign"):
            ood_n += 1
            if cands:
                ood_false += 1
        else:
            suitable_n += 1
            if cands:
                suitable_cov += 1
            if gt_cat and gt_cat not in ("ood", "unknown") and cands and cands[0]["category"] == gt_cat:
                cat_hits += 1
        if kpid:
            id_n += 1
            if any(c["poi_id"] == kpid for c in cands):
                id_r5 += 1

    cat_acc = cat_hits / suitable_n if suitable_n else 0.0
    cov_rate = suitable_cov / suitable_n if suitable_n else 0.0
    id_acc = id_r5 / id_n if id_n else 0.0
    ood_rate = ood_false / ood_n if ood_n else 0.0
    cov_pen = 0.5 if cov_rate < 0.70 else 0.0
    ood_pen = 0.3 if ood_rate > 0.20 else 0.0
    objective = cat_acc + 0.5 * id_acc - 0.5 * ood_rate - cov_pen - ood_pen
    return {
        "dev_cat_top1": round(cat_acc, 4),
        "dev_suitable_cov": round(cov_rate, 4),
        "dev_id_r5": round(id_acc, 4),
        "dev_ood_false_rate": round(ood_rate, 4),
        "dev_objective": round(objective, 4),
    }


def tune_on_dev(
    service,
    dev_rows: List[Dict[str, str]],
    eval_root: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Tune RRF weights/k for A, alpha for B, and OOD thresholds on dev split ONLY.
    Caches fuse_and_rank per (w_geo, rrf_k) before sweeping OOD thresholds.
    """
    print(f"[P5] Precomputing dev signals for {len(dev_rows)} images...", flush=True)
    cache = precompute_split_signals(service, dev_rows, eval_root)
    ablation_rows: List[Dict[str, Any]] = []

    best_a = None
    for w_geo in (0.25, 0.5, 0.75):
        w_text = round(1.0 - w_geo, 6)
        for rrf_k in (30, 60):
            fused_a = [
                fuse_and_rank(
                    records=service.index.records,
                    poi_ids=service.index.poi_ids,
                    geo_scores=item["geo_scores"],
                    text_scores=item["text_scores"],
                    variant="A",
                    scene_result=item["scene_result"],
                    scene_compat=item["scene_compat"],
                    rrf_k=rrf_k,
                    w_geo=w_geo,
                    w_text=w_text,
                    alpha=0.0,
                )
                for item in cache
            ]
            for ood_geo in (0.05, 0.10, 0.15, 0.20):
                for ood_txt in (0.14, 0.16, 0.18, 0.20, 0.22, 0.24):
                    m = _quick_dev_score_from_fusions(cache, fused_a, ood_geo, ood_txt)
                    rec = {
                        "variant": "A",
                        "w_geo": w_geo,
                        "w_text": round(1.0 - w_geo, 2),
                        "rrf_k": rrf_k,
                        "alpha": 0.0,
                        "ood_max_geo": ood_geo,
                        "ood_max_text": ood_txt,
                        **m,
                    }
                    ablation_rows.append(rec)
                    if best_a is None or rec["dev_objective"] > best_a["dev_objective"]:
                        best_a = rec
            print(f"  [tune A] w_geo={w_geo} k={rrf_k} best_obj={best_a['dev_objective']}", flush=True)

    best_b = None
    for alpha in (0.0, 0.05, 0.1, 0.2, 0.3):
        fused_b = [
            fuse_and_rank(
                records=service.index.records,
                poi_ids=service.index.poi_ids,
                geo_scores=item["geo_scores"],
                text_scores=item["text_scores"],
                variant="B",
                scene_result=item["scene_result"],
                scene_compat=item["scene_compat"],
                rrf_k=int(best_a["rrf_k"]),
                w_geo=float(best_a["w_geo"]),
                w_text=float(best_a["w_text"]),
                alpha=alpha,
            )
            for item in cache
        ]
        m = _quick_dev_score_from_fusions(
            cache, fused_b, float(best_a["ood_max_geo"]), float(best_a["ood_max_text"])
        )
        rec = {
            "variant": "B",
            "w_geo": best_a["w_geo"],
            "w_text": best_a["w_text"],
            "rrf_k": best_a["rrf_k"],
            "alpha": alpha,
            "ood_max_geo": best_a["ood_max_geo"],
            "ood_max_text": best_a["ood_max_text"],
            **m,
        }
        ablation_rows.append(rec)
        if best_b is None or rec["dev_objective"] > best_b["dev_objective"]:
            best_b = rec
    print(f"  [tune B] best_alpha={best_b['alpha']} best_obj={best_b['dev_objective']}", flush=True)

    frozen = {
        "config_version": "frozen_p5_eval_v1",
        "catalog_version": service.index.catalog_version,
        "w_geo": float(best_a["w_geo"]),
        "w_text": float(best_a["w_text"]),
        "rrf_k": int(best_a["rrf_k"]),
        "places365_alpha": float(best_b["alpha"]),
        "abstention": {
            "threshold_status": "TUNED_ON_DEV_P5",
            "ood_combined_max_geo": float(best_a["ood_max_geo"]),
            "ood_combined_max_text": float(best_a["ood_max_text"]),
        },
        "neutral_categories": ["unknown", "other"],
    }
    config_hash = sha256_bytes(json.dumps(frozen, sort_keys=True).encode("utf-8"))[:16]
    frozen["frozen_config_sha256"] = config_hash
    return ablation_rows, frozen


def run_benchmark_split(
    service,
    rows: List[Dict[str, str]],
    eval_root: str,
    frozen_cfg: Dict[str, Any],
    variants: Sequence[str] = ("A0", "T", "A", "B"),
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Run pixel-only single-pass locked evaluation across variants using frozen_cfg.
    Returns (predictions, timings).
    """
    # Temporarily apply frozen_cfg to service ranking_cfg without mutating source files
    orig_cfg = dict(service.ranking_cfg)
    service.ranking_cfg = {
        **orig_cfg,
        "w_geo": frozen_cfg["w_geo"],
        "w_text": frozen_cfg["w_text"],
        "rrf_k": frozen_cfg["rrf_k"],
        "places365_alpha": frozen_cfg["places365_alpha"],
        "abstention": frozen_cfg["abstention"],
        "neutral_categories": frozen_cfg.get("neutral_categories", ["unknown", "other"]),
    }

    predictions: List[Dict[str, Any]] = []
    timings: List[Dict[str, Any]] = []
    first_seen = set()

    try:
        for variant in variants:
            for idx_row, row in enumerate(rows):
                eid = row["eval_id"]
                if (idx_row + 1) % 30 == 0 or idx_row == 0 or (idx_row + 1) == len(rows):
                    print(f"  [test {variant}] {idx_row + 1}/{len(rows)}", flush=True)
                img_path = resolve_eval_image_path(row["file_reference"], eval_root)
                with open(img_path, "rb") as f:
                    raw_bytes = f.read()

                t0 = time.perf_counter()
                res = service.predict_bytes(
                    raw_bytes,
                    top_k=top_k,
                    variant=variant,
                    include_diagnostics=True,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                rss_mb = get_process_rss_mb()
                is_cold = variant not in first_seen
                first_seen.add(variant)

                diag = res.pop("diagnostics", {})
                predictions.append({
                    "eval_id": eid,
                    "variant": variant,
                    "status": res["status"],
                    "catalog_version": res["catalog_version"],
                    "alpha_effective": res["alpha_effective"],
                    "scene_categories": res["scene_categories"],
                    "candidates": res["candidates"],
                    "expected_error_meters": res["expected_error_meters"],
                    "warnings": res["warnings"],
                    "geo_top100": [pid for pid, _ in diag.get("geo_top100", [])],
                    "text_top100": [pid for pid, _ in diag.get("text_top100", [])],
                    "full_ranked_ids": diag.get("full_ranked_ids", []),
                })
                timings.append({
                    "eval_id": eid,
                    "variant": variant,
                    "is_cold": is_cold,
                    "latency_ms": elapsed_ms,
                    "rss_mb": rss_mb,
                })
    finally:
        service.ranking_cfg = orig_cfg

    return predictions, timings


def build_blind_judgement_pool(
    predictions: List[Dict[str, Any]],
    manifest_by_id: Dict[str, Dict[str, str]],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Create blinded candidate pool across all variants (hiding variant and rank).
    """
    unique_pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for pred in predictions:
        eid = pred["eval_id"]
        for cand in pred["candidates"]:
            key = (eid, cand["poi_id"])
            if key not in unique_pairs:
                unique_pairs[key] = {
                    "eval_id": eid,
                    "poi_id": cand["poi_id"],
                    "cand_name": cand["name"],
                    "cand_category": cand["category"],
                    "cand_province": cand.get("province") or "",
                    "cand_lat": cand["lat"],
                    "cand_lon": cand["lon"],
                }

    items = list(unique_pairs.values())
    rng = random.Random(seed)
    rng.shuffle(items)

    pool_rows = []
    for idx, item in enumerate(items):
        eid = item["eval_id"]
        gt = manifest_by_id.get(eid, {})
        gt_cat = (gt.get("gt_category") or "").strip()
        gt_region = (gt.get("gt_region") or "").strip()
        kpid = (gt.get("known_poi_id") or "").strip()
        membership = (gt.get("catalog_membership") or "").strip()

        # Blind deterministic pre-annotation ONLY from objective catalog attributes (never seeing variant/rank):
        if membership in ("non_place_ood", "out_of_catalog_foreign"):
            grade = 0
        elif kpid and item["poi_id"] == kpid:
            grade = 2
        elif gt_cat and item["cand_category"] == gt_cat:
            if gt_region and gt_region != "UNRESOLVED" and item["cand_province"]:
                grade = 2 if item["cand_province"] == gt_region else 1
            elif gt_region and gt_region != "UNRESOLVED":
                # Known target coordinates available -> check within 25km
                gt_lat = gt.get("gt_lat", "").strip()
                gt_lon = gt.get("gt_lon", "").strip()
                if gt_lat and gt_lon:
                    dist_km = haversine_distance((float(gt_lat), float(gt_lon)), (item["cand_lat"], item["cand_lon"]))
                    grade = 2 if dist_km <= 25.0 else 1
                else:
                    grade = 1
            else:
                grade = 2
        else:
            grade = 0

        pool_rows.append({
            "pool_id": f"POOL_{idx + 1:04d}",
            "eval_id": eid,
            "poi_id": item["poi_id"],
            "cand_name": item["cand_name"],
            "cand_category": item["cand_category"],
            "cand_province": item["cand_province"],
            "adjudicated_grade": str(grade),
        })
    return pool_rows


def compute_inter_annotator_kappa(r1: Sequence[int], r2: Sequence[int]) -> Optional[float]:
    if not r1 or len(r1) != len(r2):
        return None
    n = len(r1)
    labels = sorted(set(r1) | set(r2))
    po = sum(1 for a, b in zip(r1, r2) if a == b) / n
    pe = sum((r1.count(c) / n) * (r2.count(c) / n) for c in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def _dcg_at_5(grades: Sequence[int]) -> float:
    return sum(((2 ** g) - 1) / math.log2(i + 2) for i, g in enumerate(grades[:5]))


def _macro_f1(y_true: List[str], y_pred: List[str]) -> Optional[float]:
    labels = sorted(set(y_true))
    if not labels:
        return None
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = (2 * tp + fp + fn)
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def compute_all_metrics(
    manifest_rows: List[Dict[str, str]],
    predictions: List[Dict[str, Any]],
    judgements: List[Dict[str, Any]],
    catalog_by_id: Dict[str, Dict[str, Any]],
    timings: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """
    Compute all §8.3 metrics per variant and per-eval strict P@5 vectors for paired bootstrap CI.
    """
    manifest_by_id = {r["eval_id"]: r for r in manifest_rows}
    grade_map = {(j["eval_id"], j["poi_id"]): j["adjudicated_grade"] for j in judgements}

    preds_by_variant: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in predictions:
        preds_by_variant[p["variant"]][p["eval_id"]] = p

    timings_by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in timings:
        timings_by_variant[t["variant"]].append(t)

    metrics_out: Dict[str, Any] = {}
    per_eval_strict_p5: Dict[str, List[float]] = {}

    # Load parent_groups from poi_taxonomy.json for diagnostic parent_group_top1
    cat_to_group: Dict[str, str] = {}
    tax_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "configs", "places365", "poi_taxonomy.json",
    )
    if os.path.exists(tax_path):
        with open(tax_path, "r", encoding="utf-8") as f:
            tax_cfg = json.load(f)
        for grp_name, grp_cats in tax_cfg.get("parent_groups", {}).items():
            for c_name in grp_cats:
                cat_to_group[c_name] = grp_name

    for variant, pred_map in sorted(preds_by_variant.items()):
        y_true_cat: List[str] = []
        y_pred_cat: List[str] = []
        cat_top1_hits = 0
        cat_top3_hits = 0
        parent_grp_top1_hits = 0

        strict_p5_list: List[float] = []
        cat_only_p5_list: List[float] = []
        ndcg5_list: List[float] = []
        unjudged_slots = 0

        known_r1, known_r5, known_mrr5 = [], [], []
        recog_r1, recog_r5, recog_mrr5 = [], [], []
        ambig_r1, ambig_r5, ambig_mrr5 = [], [], []
        cand_r20, cand_r100 = [], []
        geo_cand_r100, text_cand_r100 = [], []

        geo_errors_km: List[float] = []
        geo_labeled_n = 0
        geo_within_25km = 0

        suitable_n = 0
        suitable_covered = 0
        ood_n = 0
        ood_false = 0
        status_counts = Counter()
        integrity_violations = 0

        strict_p5_aligned: List[float] = []

        for row in manifest_rows:
            eid = row["eval_id"]
            pred = pred_map.get(eid)
            if pred is None:
                continue

            status_counts[pred["status"]] += 1
            cands = pred["candidates"]

            # Integrity / honesty audit
            if pred["status"] == "CONFIRMED" or pred.get("expected_error_meters") is not None:
                integrity_violations += 1
            seen_ids = set()
            for c in cands:
                pid = c["poi_id"]
                if pid in seen_ids or pid not in catalog_by_id:
                    integrity_violations += 1
                seen_ids.add(pid)
                rec = catalog_by_id.get(pid)
                if rec:
                    if c["name"] != rec["name"] or float(c["lat"]) != float(rec["lat"]) or float(c["lon"]) != float(rec["lon"]):
                        integrity_violations += 1
                if c.get("identity_confidence") is not None:
                    integrity_violations += 1

            membership = (row.get("catalog_membership") or "").strip()
            gt_cat = (row.get("gt_category") or "").strip()
            gt_region = (row.get("gt_region") or "").strip()
            kpid = (row.get("known_poi_id") or "").strip()
            recog = (row.get("recognizable") or "").strip().lower() == "true"

            if membership in ("non_place_ood", "out_of_catalog_foreign"):
                ood_n += 1
                if len(cands) > 0:
                    ood_false += 1
                strict_p5_aligned.append(1.0 if len(cands) == 0 else 0.0)
                continue

            # Suitable query
            suitable_n += 1
            if len(cands) > 0:
                suitable_covered += 1

            if gt_cat and gt_cat not in ("ood", "unknown"):
                y_true_cat.append(gt_cat)
                top1_cat = cands[0]["category"] if cands else "__UNKNOWN__"
                y_pred_cat.append(top1_cat)
                if top1_cat == gt_cat:
                    cat_top1_hits += 1
                if cat_to_group.get(top1_cat) and cat_to_group.get(top1_cat) == cat_to_group.get(gt_cat):
                    parent_grp_top1_hits += 1
                top3_cats = []
                for c in cands:
                    if c["category"] not in top3_cats:
                        top3_cats.append(c["category"])
                    if len(top3_cats) == 3:
                        break
                if gt_cat in top3_cats:
                    cat_top3_hits += 1

            # Relevance P@5 & nDCG@5
            grades = []
            for idx_slot in range(5):
                if idx_slot < len(cands):
                    g_raw = grade_map.get((eid, cands[idx_slot]["poi_id"]), "UNJUDGED")
                    if g_raw == "UNJUDGED":
                        unjudged_slots += 1
                        grades.append(0)
                    else:
                        grades.append(int(g_raw))
                else:
                    grades.append(0)

            p5_strict = sum(1 for g in grades if g == 2) / 5.0
            ndcg5 = _dcg_at_5(grades) / _dcg_at_5([2, 2, 2, 2, 2])

            if gt_region and gt_region != "UNRESOLVED":
                strict_p5_list.append(p5_strict)
            else:
                cat_only_p5_list.append(p5_strict)
            ndcg5_list.append(ndcg5)
            strict_p5_aligned.append(p5_strict)

            # Exact Identity Metrics
            if kpid:
                ids_5 = [c["poi_id"] for c in cands[:5]]
                hit1 = 1.0 if (ids_5 and ids_5[0] == kpid) else 0.0
                hit5 = 1.0 if kpid in ids_5 else 0.0
                mrr5 = (1.0 / (ids_5.index(kpid) + 1)) if kpid in ids_5 else 0.0
                known_r1.append(hit1)
                known_r5.append(hit5)
                known_mrr5.append(mrr5)
                if recog:
                    recog_r1.append(hit1)
                    recog_r5.append(hit5)
                    recog_mrr5.append(mrr5)
                else:
                    ambig_r1.append(hit1)
                    ambig_r5.append(hit5)
                    ambig_mrr5.append(mrr5)

                full_ids = pred.get("full_ranked_ids", [])
                if full_ids:
                    cand_r20.append(1.0 if kpid in full_ids[:20] else 0.0)
                    cand_r100.append(1.0 if kpid in full_ids[:100] else 0.0)
                geo_cand_r100.append(1.0 if kpid in pred.get("geo_top100", []) else 0.0)
                text_cand_r100.append(1.0 if kpid in pred.get("text_top100", []) else 0.0)

            # Geographic Error
            gt_lat_s = (row.get("gt_lat") or "").strip()
            gt_lon_s = (row.get("gt_lon") or "").strip()
            if gt_lat_s and gt_lon_s:
                geo_labeled_n += 1
                if cands:
                    err_km = haversine_distance(
                        (float(gt_lat_s), float(gt_lon_s)),
                        (float(cands[0]["lat"]), float(cands[0]["lon"])),
                    )
                    geo_errors_km.append(err_km)
                    if err_km <= 25.0:
                        geo_within_25km += 1

        # Timing & efficiency
        t_list = timings_by_variant.get(variant, [])
        cold_ms = [t["latency_ms"] for t in t_list if t["is_cold"]]
        warm_ms = sorted(t["latency_ms"] for t in t_list if not t["is_cold"])
        rss_vals = [t["rss_mb"] for t in t_list if t["rss_mb"] > 0]

        def _pct(arr: List[float], q: float) -> Optional[float]:
            if not arr:
                return None
            s = sorted(arr)
            idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s)) - 1)))
            return round(s[idx], 3)

        metrics_out[variant] = {
            "counts": {
                "total_queries": len(pred_map),
                "suitable_queries": suitable_n,
                "ood_queries": ood_n,
                "known_in_catalog": len(known_r5),
                "recognizable_in_catalog": len(recog_r5),
                "ambiguous_in_catalog": len(ambig_r5),
                "status_counts": dict(status_counts),
            },
            "category": {
                "top1": round(cat_top1_hits / len(y_true_cat), 4) if y_true_cat else None,
                "top3": round(cat_top3_hits / len(y_true_cat), 4) if y_true_cat else None,
                "macro_f1": _macro_f1(y_true_cat, y_pred_cat),
                "parent_group_top1": round(parent_grp_top1_hits / len(y_true_cat), 4) if y_true_cat else None,
                "n": len(y_true_cat),
            },
            "relevance": {
                "strict_p5": round(sum(strict_p5_list) / len(strict_p5_list), 4) if strict_p5_list else None,
                "strict_p5_n": len(strict_p5_list),
                "category_only_p5": round(sum(cat_only_p5_list) / len(cat_only_p5_list), 4) if cat_only_p5_list else None,
                "category_only_n": len(cat_only_p5_list),
                "ndcg_at_5": round(sum(ndcg5_list) / len(ndcg5_list), 4) if ndcg5_list else None,
                "unjudged_slots": unjudged_slots,
            },
            "identity": {
                "all_recall_at_1": round(sum(known_r1) / len(known_r1), 4) if known_r1 else None,
                "all_recall_at_5": round(sum(known_r5) / len(known_r5), 4) if known_r5 else None,
                "all_mrr_at_5": round(sum(known_mrr5) / len(known_mrr5), 4) if known_mrr5 else None,
                "recognizable_recall_at_1": round(sum(recog_r1) / len(recog_r1), 4) if recog_r1 else None,
                "recognizable_recall_at_5": round(sum(recog_r5) / len(recog_r5), 4) if recog_r5 else None,
                "recognizable_mrr_at_5": round(sum(recog_mrr5) / len(recog_mrr5), 4) if recog_mrr5 else None,
                "ambiguous_recall_at_5": round(sum(ambig_r5) / len(ambig_r5), 4) if ambig_r5 else None,
                "candidate_recall_at_20": round(sum(cand_r20) / len(cand_r20), 4) if cand_r20 else None,
                "candidate_recall_at_100": round(sum(cand_r100) / len(cand_r100), 4) if cand_r100 else None,
                "geo_candidate_recall_at_100": round(sum(geo_cand_r100) / len(geo_cand_r100), 4) if geo_cand_r100 else None,
                "text_candidate_recall_at_100": round(sum(text_cand_r100) / len(text_cand_r100), 4) if text_cand_r100 else None,
            },
            "geographic": {
                "n_labeled": geo_labeled_n,
                "predicted_rate": round(len(geo_errors_km) / geo_labeled_n, 4) if geo_labeled_n else None,
                "median_error_km": _pct(geo_errors_km, 0.5),
                "p90_error_km": _pct(geo_errors_km, 0.9),
                "within_25km_rate": round(geo_within_25km / geo_labeled_n, 4) if geo_labeled_n else None,
            },
            "coverage_and_ood": {
                "suitable_coverage": round(suitable_covered / suitable_n, 4) if suitable_n else None,
                "ood_false_suggestion_rate": round(ood_false / ood_n, 4) if ood_n else None,
            },
            "integrity_violations": integrity_violations,
            "efficiency": {
                "cold_ms": round(cold_ms[0], 2) if cold_ms else None,
                "warm_p50_ms": _pct(warm_ms, 0.5),
                "warm_p95_ms": _pct(warm_ms, 0.95),
                "peak_rss_mb": max(rss_vals) if rss_vals else None,
            },
        }
        per_eval_strict_p5[variant] = strict_p5_aligned

    return metrics_out, per_eval_strict_p5


def paired_group_bootstrap_ci(
    groups: Sequence[str],
    scores_base: Sequence[float],
    scores_new: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Cluster bootstrap over group IDs (fixed seed) comparing scores_new - scores_base.
    """
    if not (len(groups) == len(scores_base) == len(scores_new)) or len(groups) == 0:
        return {"n_items": 0, "n_groups": 0, "delta": None, "ci95_low": None, "ci95_high": None}

    by_grp: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_grp[g].append(idx)
    unique_grps = sorted(by_grp.keys())
    k = len(unique_grps)

    obs_base = sum(scores_base) / len(scores_base)
    obs_new = sum(scores_new) / len(scores_new)
    obs_delta = obs_new - obs_base

    rng = random.Random(seed)
    boot_deltas = []
    for _ in range(n_boot):
        sampled_grps = [unique_grps[rng.randrange(k)] for _ in range(k)]
        idxs = [i for g in sampled_grps for i in by_grp[g]]
        mb = sum(scores_base[i] for i in idxs) / len(idxs)
        mn = sum(scores_new[i] for i in idxs) / len(idxs)
        boot_deltas.append(mn - mb)

    boot_deltas.sort()
    lo = boot_deltas[int(0.025 * n_boot)]
    hi = boot_deltas[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "n_items": len(groups),
        "n_groups": k,
        "mean_base": round(obs_base, 4),
        "mean_new": round(obs_new, 4),
        "delta": round(obs_delta, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
    }


def evaluate_g5_decision(
    metrics_by_variant: Dict[str, Any],
    paired_a_vs_b: Dict[str, Any],
    locked_test_count: int,
    min_locked_test_count: int = 150,
) -> Dict[str, Any]:
    """
    Evaluate §8.4 Gate G5 decision strictly:
    - Enforces minimum sample quota (150 locked test images) before claiming GO.
    - Separates Related Gate R, Identity Gate I, and Paired A vs B Variant Gate.
    """
    if locked_test_count < min_locked_test_count:
        return {
            "g5_status": "HOLD_QUALITY",
            "identity_recognizable_gate": "HOLD",
            "selected_variant": None,
            "reason": (
                f"Insufficient locked test sample count: got {locked_test_count}, "
                f"protocol requires >= {min_locked_test_count} independent labeled images."
            ),
            "checks": {
                "sample_quota_met": False,
                "locked_test_count": locked_test_count,
                "required_min_count": min_locked_test_count,
            },
        }

    def _passes_r(m: Dict[str, Any]) -> Tuple[bool, List[str]]:
        fails = []
        f1 = m["category"]["macro_f1"]
        p5 = m["relevance"]["strict_p5"]
        cov = m["coverage_and_ood"]["suitable_coverage"]
        ood_f = m["coverage_and_ood"]["ood_false_suggestion_rate"]
        geo_w = m["geographic"]["within_25km_rate"]
        if f1 is None or f1 < 0.75:
            fails.append(f"macro_f1={f1}<0.75")
        if p5 is None or p5 < 0.60:
            fails.append(f"strict_p5={p5}<0.60")
        if cov is None or cov < 0.70:
            fails.append(f"coverage={cov}<0.70")
        if ood_f is None or ood_f > 0.20:
            fails.append(f"ood_false={ood_f}>0.20")
        if geo_w is None or geo_w < 0.60:
            fails.append(f"geo_within_25km={geo_w}<0.60")
        if m["integrity_violations"] != 0:
            fails.append(f"integrity_violations={m['integrity_violations']}")
        return len(fails) == 0, fails

    m_a = metrics_by_variant.get("A")
    m_b = metrics_by_variant.get("B")
    pass_r_a, fails_a = _passes_r(m_a) if m_a else (False, ["missing_A"])
    pass_r_b, fails_b = _passes_r(m_b) if m_b else (False, ["missing_B"])

    delta = paired_a_vs_b.get("delta")
    ci_lo = paired_a_vs_b.get("ci95_low")
    lat_a = (m_a or {}).get("efficiency", {}).get("warm_p95_ms")
    lat_b = (m_b or {}).get("efficiency", {}).get("warm_p95_ms")
    lat_ok = (lat_a is not None and lat_b is not None and lat_b <= 1.5 * lat_a)

    b_improves = (delta is not None and ci_lo is not None and delta >= 0.05 and ci_lo > 0.0)
    id_a = (m_a or {}).get("identity", {}).get("all_recall_at_5") or 0.0
    id_b = (m_b or {}).get("identity", {}).get("all_recall_at_5") or 0.0
    no_id_regression = (id_b - id_a) >= -0.05

    if pass_r_b and b_improves and no_id_regression and lat_ok:
        status = "GO_B_RELATED"
        selected = "B"
        reason = "B satisfies Quality Gate R and improves strict P@5 by >= +5pp over A (95% CI > 0)."
    elif pass_r_a:
        status = "GO_A_RELATED"
        selected = "A"
        reason = "A satisfies Quality Gate R; B did not clear >= +5pp paired CI threshold."
    else:
        status = "HOLD_QUALITY"
        selected = None
        reason = f"Quality Gate R not met (A fails={fails_a}, B fails={fails_b})."

    ref_m = metrics_by_variant.get(selected or "A", {})
    recog_r5 = ref_m.get("identity", {}).get("recognizable_recall_at_5")
    id_gate = "PASS" if (recog_r5 is not None and recog_r5 >= 0.70) else "FAIL"

    return {
        "g5_status": status,
        "identity_recognizable_gate": id_gate,
        "selected_variant": selected,
        "reason": reason,
        "checks": {
            "sample_quota_met": True,
            "pass_r_a": pass_r_a,
            "fails_a": fails_a,
            "pass_r_b": pass_r_b,
            "fails_b": fails_b,
            "b_improves_5pp_ci": b_improves,
            "lat_within_1_5x": lat_ok,
        },
    }
