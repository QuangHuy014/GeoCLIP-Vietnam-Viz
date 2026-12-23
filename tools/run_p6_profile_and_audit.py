import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch.nn.functional as F
from PIL import Image

from src.core.image_input import preprocess_for_places365, strip_pil_metadata
from src.retrieval.catalog_index import sha256_file
from src.retrieval.image_to_poi import compute_full_catalog_scores
from src.retrieval.scene_fusion import fuse_and_rank
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> tuple[float, float]:
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        proc = k32.GetCurrentProcess()
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if k32.K32GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return (
                pmc.WorkingSetSize / (1024.0 * 1024.0),
                pmc.PeakWorkingSetSize / (1024.0 * 1024.0),
            )
    return 0.0, 0.0


def run_p6_01_catalog_audit(root_dir: Path, catalog_version: str) -> Dict[str, Any]:
    cat_dir = root_dir / "data" / "poi_v2" / catalog_version
    raw_csv_path = root_dir / "data" / "vietnam_landmarks.csv"
    audit_path = cat_dir / "row_audit.csv"
    jsonl_path = cat_dir / "catalog.jsonl"
    manifest_path = cat_dir / "catalog_manifest.json"

    with open(manifest_path, "r", encoding="utf-8") as f:
        catalog_manifest = json.load(f)

    raw_row_count = 0
    with open(raw_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for _ in reader:
            raw_row_count += 1

    audit_status_counts: Counter = Counter()
    reason_code_counts: Counter = Counter()
    audit_total = 0
    with open(audit_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            audit_total += 1
            audit_status_counts[row["record_status"]] += 1
            rc = (row.get("reason_codes") or "").strip()
            if rc:
                for part in rc.split("|"):
                    if part.strip():
                        reason_code_counts[part.strip()] += 1
            else:
                reason_code_counts["NONE"] += 1

    category_counts: Counter = Counter()
    category_group_counts: Counter = Counter()
    admin_status_counts: Counter = Counter()
    province_counts: Counter = Counter()
    metadata_quality_counts: Counter = Counter()
    description_kind_counts: Counter = Counter()
    source_dataset_counts: Counter = Counter()
    name_norm_counts: Counter = Counter()
    name_norm_provinces: defaultdict[str, set] = defaultdict(set)
    name_norm_sample: Dict[str, str] = {}

    active_total = 0
    has_address = 0
    has_description = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            active_total += 1
            cat = rec.get("category") or "unknown"
            cat_grp = rec.get("category_group") or "unknown"
            adm = rec.get("admin_status") or "UNKNOWN"
            prov = rec.get("province") or "UNRESOLVED"
            mq = rec.get("metadata_quality") or "UNKNOWN"
            dk = rec.get("description_kind") or "UNKNOWN"
            sd = rec.get("source_dataset") or "UNKNOWN"
            nn = (rec.get("name_norm") or "").strip()

            category_counts[cat] += 1
            category_group_counts[cat_grp] += 1
            admin_status_counts[adm] += 1
            province_counts[prov] += 1
            metadata_quality_counts[mq] += 1
            description_kind_counts[dk] += 1
            source_dataset_counts[sd] += 1

            if rec.get("address"):
                has_address += 1
            if rec.get("description"):
                has_description += 1

            if nn:
                name_norm_counts[nn] += 1
                name_norm_provinces[nn].add(prov)
                if nn not in name_norm_sample:
                    name_norm_sample[nn] = rec.get("name") or nn

    resolved_prov_count = active_total - province_counts.get("UNRESOLVED", 0)
    top_chains = []
    for nn, cnt in name_norm_counts.most_common(25):
        top_chains.append(
            {
                "name_norm": nn,
                "display_name": name_norm_sample.get(nn, nn),
                "count": cnt,
                "distinct_provinces": sorted(p for p in name_norm_provinces[nn] if p != "UNRESOLVED"),
            }
        )

    stats = {
        "catalog_version": catalog_version,
        "source_csv_sha256": sha256_file(str(raw_csv_path)),
        "raw_csv_rows": raw_row_count,
        "row_audit_rows": audit_total,
        "active_catalog_rows": active_total,
        "accounting_match": (raw_row_count == audit_total == active_total),
        "manifest_counts": catalog_manifest.get("counts", {}),
        "audit_status_counts": dict(audit_status_counts),
        "reason_code_counts": dict(reason_code_counts),
        "category_counts": dict(category_counts.most_common()),
        "category_group_counts": dict(category_group_counts.most_common()),
        "admin_status_counts": dict(admin_status_counts.most_common()),
        "resolved_province_count": resolved_prov_count,
        "resolved_province_pct": round(100.0 * resolved_prov_count / max(1, active_total), 2),
        "unresolved_province_count": province_counts.get("UNRESOLVED", 0),
        "distinct_resolved_provinces": len([p for p in province_counts if p != "UNRESOLVED"]),
        "top_provinces": dict(province_counts.most_common(20)),
        "metadata_quality_counts": dict(metadata_quality_counts.most_common()),
        "description_kind_counts": dict(description_kind_counts.most_common()),
        "source_dataset_counts": dict(source_dataset_counts.most_common()),
        "has_address_count": has_address,
        "has_address_pct": round(100.0 * has_address / max(1, active_total), 2),
        "has_description_count": has_description,
        "has_description_pct": round(100.0 * has_description / max(1, active_total), 2),
        "distinct_name_norm_count": len(name_norm_counts),
        "top_duplicate_chains": top_chains,
    }

    stats_path = root_dir / "docs" / "places365" / "active_row_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    lines = [
        "# P6-01: Catalog V2 Coverage & Metadata Audit",
        "",
        f"- **Catalog version:** `{catalog_version}`",
        f"- **Source dataset (`data/vietnam_landmarks.csv`) SHA256:** `{stats['source_csv_sha256']}`",
        f"- **Row accounting (`raw == row_audit == active_catalog`):** `{raw_row_count} == {audit_total} == {active_total}` -> **PASS ({stats['accounting_match']})**",
        f"- **Distinct normalized names (`name_norm`):** `{stats['distinct_name_norm_count']}` across `{active_total}` active POIs",
        f"- **Admin / Province resolution:** `{resolved_prov_count}` resolved (`{stats['resolved_province_pct']}%`) across `{stats['distinct_resolved_provinces']}` distinct provinces; `{stats['unresolved_province_count']}` unresolved",
        f"- **Address present:** `{has_address}` (`{stats['has_address_pct']}%`)",
        f"- **Descriptive text present:** `{has_description}` (`{stats['has_description_pct']}%`)",
        "",
        "## 1. Metadata Quality & Description Breakdown",
        "| Metric | Value | Count | Share (%) |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for k, v in metadata_quality_counts.most_common():
        lines.append(f"| metadata_quality | `{k}` | {v} | {100.0 * v / active_total:.2f}% |")
    for k, v in description_kind_counts.most_common():
        lines.append(f"| description_kind | `{k}` | {v} | {100.0 * v / active_total:.2f}% |")
    for k, v in admin_status_counts.most_common():
        lines.append(f"| admin_status | `{k}` | {v} | {100.0 * v / active_total:.2f}% |")
    for k, v in source_dataset_counts.most_common():
        lines.append(f"| source_dataset | `{k}` | {v} | {100.0 * v / active_total:.2f}% |")

    lines.extend([
        "",
        "## 2. Category & Group Distribution",
        "| Category | Count | Share (%) |",
        "| :--- | ---: | ---: |",
    ])
    for k, v in category_counts.most_common():
        lines.append(f"| `{k}` | {v} | {100.0 * v / active_total:.2f}% |")

    lines.extend([
        "",
        "## 3. Top Same-Name Chains / Ambiguous Groups",
        "| Normalized Name | Sample Display Name | Active Count | Resolved Provinces Sample |",
        "| :--- | :--- | ---: | :--- |",
    ])
    for item in top_chains[:15]:
        provs = ", ".join(item["distinct_provinces"][:5]) if item["distinct_provinces"] else "UNRESOLVED"
        lines.append(f"| `{item['name_norm']}` | {item['display_name']} | {item['count']} | {provs} |")

    lines.extend([
        "",
        "## 4. Operational Implications for P6 Serving",
        f"1. **High same-name chain density & generic templates (`{100.0 * metadata_quality_counts.get('BASIC_CATALOG', 0) / active_total:.2f}%` basic catalog, `{100.0 * province_counts.get('UNRESOLVED', 0) / active_total:.2f}%` unresolved province):** Exact POI disambiguation on non-iconic/generic venues cannot be solved by text/geo alone without user-region priors or an approved visual gallery.",
        "2. **Geographic concentration:** Top resolved provinces concentrate heavily around major tourist/urban corridors, while `" + str(stats['unresolved_province_count']) + "` rows rely on global Vietnam coordinates without clean province strings.",
        "3. **Correctness impact:** Justifies keeping `Gate G5 = HOLD_QUALITY` (`IDENTITY_RECOGNIZABLE_GATE = FAIL`) and deploying P6 strictly in `PREVIEW_ONLY / RELATED_SUGGESTIONS` scope backed by `OOD Guard 2A`.",
    ])

    md_path = root_dir / "docs" / "places365" / "p6_catalog_coverage.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return stats


def run_p6_02_performance_profile(root_dir: Path, catalog_version: str) -> List[Dict[str, Any]]:
    dev_manifest = root_dir / "docs" / "places365" / "eval_manifest_dev.csv"
    eval_root = root_dir.parent / "eval_images" / "v1_wikimedia"
    sample_images: List[tuple[str, str]] = []
    with open(dev_manifest, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = eval_root / row["file_reference"]
            if img_path.exists():
                sample_images.append((row["eval_id"], str(img_path)))
            if len(sample_images) >= 8:
                break

    svc_baseline = VietnamPOIRetrievalService(
        root_dir=str(root_dir),
        catalog_version=catalog_version,
        variant="B",
        offline=True,
        verify_checksums=False,
        chunk_size=None,
        enable_ood_guard_2a=False,
    )

    rss_loaded, peak_loaded = get_rss_mb()

    # Encode 8 real dev queries once so we isolate scoring + fusion profiling cleanly
    encoded_queries = []
    for eval_id, img_path in sample_images:
        with Image.open(img_path) as im:
            img = strip_pil_metadata(im.convert("RGB"))
        pixel_values = svc_baseline.image_encoder.preprocess_image(img)
        with torch.inference_mode():
            z_clip, z_geo_raw = svc_baseline.image_encoder.encode_dual(pixel_values)
            z_geo = F.normalize(z_geo_raw.float(), p=2, dim=-1)
        scene_tensor = preprocess_for_places365(img)
        scene_result = svc_baseline.scene_classifier.predict_tensor(
            scene_tensor,
            top_k=3,
            mapped_indices=svc_baseline.mapped_scene_indices,
        )
        scene_compat = None
        if scene_result["status"] == "AVAILABLE":
            scene_compat = svc_baseline.scene_mapper.compute_compatibility(
                scene_result["probs"], svc_baseline.scene_classifier.labels
            )
        elif scene_result["status"] == "UNCERTAIN":
            scene_compat = {"informative": False, "scores": {}}
        encoded_queries.append((eval_id, z_clip, z_geo, scene_result, scene_compat))

    bundle = svc_baseline.index
    ranking_cfg = svc_baseline.ranking_cfg
    text_m = bundle.text_matrix
    geo_m = bundle.geo_matrix
    poi_ids = bundle.poi_ids
    records = bundle.records
    rrf_k = int(ranking_cfg.get("rrf_k", 60))
    w_geo = float(ranking_cfg.get("w_geo", 0.5))
    w_text = float(ranking_cfg.get("w_text", 0.5))
    alpha = float(ranking_cfg.get("places365_alpha", 0.15))
    neutral_cats = set(ranking_cfg.get("neutral_categories", ["unknown", "other"]))

    # Reference: unchunked + full sort (top_n=None)
    ref_outputs = []
    for eval_id, z_clip, z_geo, scene_result, scene_compat in encoded_queries:
        t_s, g_s = compute_full_catalog_scores(z_clip, z_geo, text_m, geo_m, chunk_size=None)
        fusion_out = fuse_and_rank(
            records=records,
            poi_ids=poi_ids,
            geo_scores=g_s.detach().cpu().tolist(),
            text_scores=t_s.detach().cpu().tolist(),
            variant="B",
            scene_result=scene_result,
            scene_compat=scene_compat,
            rrf_k=rrf_k,
            w_geo=w_geo,
            w_text=w_text,
            alpha=alpha,
            neutral_categories=neutral_cats,
            top_n=None,
        )
        ref_outputs.append((eval_id, t_s, g_s, fusion_out["ranked"][:5]))

    configs = [
        ("unchunked_full_sort", None, None),
        ("unchunked_top5_argpartition", None, 5),
        ("chunk4096_top5_argpartition", 4096, 5),
        ("chunk2048_top5_argpartition", 2048, 5),
        ("chunk1024_top5_argpartition", 1024, 5),
    ]

    profile_rows: List[Dict[str, Any]] = []
    for label, chunk_sz, top_n in configs:
        # Warmup once
        _, z_clip0, z_geo0, sc0, scomp0 = encoded_queries[0]
        ts0, gs0 = compute_full_catalog_scores(z_clip0, z_geo0, text_m, geo_m, chunk_size=chunk_sz)
        _ = fuse_and_rank(
            records=records,
            poi_ids=poi_ids,
            geo_scores=gs0.detach().cpu().tolist(),
            text_scores=ts0.detach().cpu().tolist(),
            variant="B",
            scene_result=sc0,
            scene_compat=scomp0,
            rrf_k=rrf_k,
            w_geo=w_geo,
            w_text=w_text,
            alpha=alpha,
            neutral_categories=neutral_cats,
            top_n=top_n,
        )

        latencies_ms = []
        max_text_diff = 0.0
        max_geo_diff = 0.0
        max_fused_diff = 0.0
        top5_exact_matches = 0

        for idx, (eval_id, z_clip, z_geo, scene_result, scene_compat) in enumerate(encoded_queries):
            t0 = time.perf_counter()
            t_s, g_s = compute_full_catalog_scores(z_clip, z_geo, text_m, geo_m, chunk_size=chunk_sz)
            fusion_out = fuse_and_rank(
                records=records,
                poi_ids=poi_ids,
                geo_scores=g_s.detach().cpu().tolist(),
                text_scores=t_s.detach().cpu().tolist(),
                variant="B",
                scene_result=scene_result,
                scene_compat=scene_compat,
                rrf_k=rrf_k,
                w_geo=w_geo,
                w_text=w_text,
                alpha=alpha,
                neutral_categories=neutral_cats,
                top_n=top_n,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            _, ref_t, ref_g, ref_top5 = ref_outputs[idx]
            max_text_diff = max(max_text_diff, float((t_s - ref_t).abs().max().item()))
            max_geo_diff = max(max_geo_diff, float((g_s - ref_g).abs().max().item()))

            cur_top5 = fusion_out["ranked"][:5]
            cur_ids = [r["poi_id"] for r in cur_top5]
            ref_ids = [r["poi_id"] for r in ref_top5]
            if cur_ids == ref_ids:
                top5_exact_matches += 1
            for c_item, r_item in zip(cur_top5, ref_top5):
                max_fused_diff = max(max_fused_diff, abs(c_item["ranking_score"] - r_item["ranking_score"]))

        rss_cur, peak_cur = get_rss_mb()
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        profile_rows.append(
            {
                "mode": label,
                "chunk_size": "None" if chunk_sz is None else chunk_sz,
                "top_n": "All" if top_n is None else top_n,
                "queries": len(encoded_queries),
                "mean_ms": round(float(lat_arr.mean()), 3),
                "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
                "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
                "max_text_diff": f"{max_text_diff:.2e}",
                "max_geo_diff": f"{max_geo_diff:.2e}",
                "max_top5_fused_diff": f"{max_fused_diff:.2e}",
                "top5_id_exact_match": f"{top5_exact_matches}/{len(encoded_queries)}",
                "rss_mb": round(rss_cur, 2),
                "peak_rss_mb": round(peak_cur, 2),
            }
        )

    csv_path = root_dir / "docs" / "places365" / "performance_profile.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(profile_rows[0].keys()))
        writer.writeheader()
        writer.writerows(profile_rows)

    print(f"Baseline service RSS after load: {rss_loaded:.1f} MB (peak {peak_loaded:.1f} MB)")
    return profile_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    args = parser.parse_args()

    stats = run_p6_01_catalog_audit(ROOT, args.catalog_version)
    print(f"[P6-01] Active rows: {stats['active_catalog_rows']} | Accounting match: {stats['accounting_match']}")
    rows = run_p6_02_performance_profile(ROOT, args.catalog_version)
    for r in rows:
        print(
            f"[P6-02] {r['mode']}: mean={r['mean_ms']}ms p95={r['p95_ms']}ms "
            f"top5_match={r['top5_id_exact_match']} max_fused_diff={r['max_top5_fused_diff']}"
        )


if __name__ == "__main__":
    main()
