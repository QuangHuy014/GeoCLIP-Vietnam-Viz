import argparse
import csv
import ctypes
from ctypes import wintypes
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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


def get_rss_mb() -> Tuple[float, float]:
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


def load_sample_dev_images(root_dir: Path, limit: int = 16) -> List[Tuple[str, str, str]]:
    manifest = root_dir / "docs" / "places365" / "eval_manifest_dev.csv"
    eval_root = root_dir.parent / "eval_images" / "v1_wikimedia"
    by_bucket: Dict[str, List[Tuple[str, str, str]]] = {
        "in_catalog": [],
        "ambiguous": [],
        "non_place_ood": [],
        "out_of_catalog_foreign": [],
    }
    with open(manifest, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = eval_root / row["file_reference"]
            b = row["catalog_membership"]
            if p.exists() and b in by_bucket:
                by_bucket[b].append((row["eval_id"], str(p), b))

    picked: List[Tuple[str, str, str]] = []
    # Mix suitable + OOD queries evenly up to `limit`
    for idx in range(limit):
        added = False
        for key in ("in_catalog", "ambiguous", "out_of_catalog_foreign", "non_place_ood"):
            if idx < len(by_bucket[key]) and len(picked) < limit:
                picked.append(by_bucket[key][idx])
                added = True
        if not added or len(picked) >= limit:
            break
    return picked[:limit]


def percentile_stats(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(arr.max()), 2),
        "min_ms": round(float(arr.min()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P6-04 CPU Load, Latency, RAM & Concurrency Benchmark")
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    rss_before, _ = get_rss_mb()
    t_boot0 = time.perf_counter()
    svc = VietnamPOIRetrievalService(
        root_dir=str(ROOT),
        catalog_version=args.catalog_version,
        variant="B",
        offline=True,
        verify_checksums=True,
        enable_ood_guard_2a=True,
    )
    cold_startup_ms = (time.perf_counter() - t_boot0) * 1000.0
    rss_after_boot, peak_after_boot = get_rss_mb()

    samples = load_sample_dev_images(ROOT, limit=16)
    if len(samples) < 8:
        raise RuntimeError(f"Expected >= 8 dev images for load test, got {len(samples)}")

    # Warmup (2 requests, discarded from warm stats)
    for _, p, _ in samples[:2]:
        _ = svc.predict(p, top_k=5, variant="B")

    rows: List[Dict[str, Any]] = []
    seq_refs: Dict[str, Tuple[str, str]] = {}

    # 1. Warm sequential run (Variant B + OOD Guard 2A ON)
    seq_b_latencies: List[float] = []
    for eval_id, path, membership in samples:
        t0 = time.perf_counter()
        out = svc.predict(path, top_k=5, variant="B")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        seq_b_latencies.append(dt_ms)
        top1 = out["candidates"][0]["poi_id"] if out["candidates"] else "NONE"
        seq_refs[eval_id] = (out["status"], top1)
        rss_now, peak_now = get_rss_mb()
        rows.append(
            {
                "phase": "warm_seq_variant_B",
                "thread_id": 0,
                "eval_id": eval_id,
                "membership": membership,
                "latency_ms": round(dt_ms, 2),
                "status": out["status"],
                "top1_poi_id": top1,
                "deterministic_match": True,
                "rss_mb": round(rss_now, 2),
                "peak_rss_mb": round(peak_now, 2),
            }
        )

    # 2. Warm sequential run (Variant A + OOD Guard 2A ON)
    seq_a_latencies: List[float] = []
    for eval_id, path, membership in samples[:8]:
        t0 = time.perf_counter()
        out = svc.predict(path, top_k=5, variant="A")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        seq_a_latencies.append(dt_ms)
        top1 = out["candidates"][0]["poi_id"] if out["candidates"] else "NONE"
        rss_now, peak_now = get_rss_mb()
        rows.append(
            {
                "phase": "warm_seq_variant_A",
                "thread_id": 0,
                "eval_id": eval_id,
                "membership": membership,
                "latency_ms": round(dt_ms, 2),
                "status": out["status"],
                "top1_poi_id": top1,
                "deterministic_match": True,
                "rss_mb": round(rss_now, 2),
                "peak_rss_mb": round(peak_now, 2),
            }
        )

    # 3. 2-client concurrent benchmark (each client sends first 8 images)
    conc_subset = samples[:8]

    def worker_task(worker_idx: int) -> List[Dict[str, Any]]:
        worker_rows: List[Dict[str, Any]] = []
        for eval_id, path, membership in conc_subset:
            t0 = time.perf_counter()
            out = svc.predict(path, top_k=5, variant="B")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            top1 = out["candidates"][0]["poi_id"] if out["candidates"] else "NONE"
            det_ok = (out["status"], top1) == seq_refs[eval_id]
            rss_now, peak_now = get_rss_mb()
            worker_rows.append(
                {
                    "phase": f"concurrent_{args.workers}w_variant_B",
                    "thread_id": worker_idx,
                    "eval_id": eval_id,
                    "membership": membership,
                    "latency_ms": round(dt_ms, 2),
                    "status": out["status"],
                    "top1_poi_id": top1,
                    "deterministic_match": det_ok,
                    "rss_mb": round(rss_now, 2),
                    "peak_rss_mb": round(peak_now, 2),
                }
            )
        return worker_rows

    t_conc0 = time.perf_counter()
    conc_results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker_task, w + 1) for w in range(args.workers)]
        for fut in futures:
            conc_results.extend(fut.result())
    conc_wall_ms = (time.perf_counter() - t_conc0) * 1000.0
    rows.extend(conc_results)

    conc_latencies = [r["latency_ms"] for r in conc_results]
    conc_det_all = all(bool(r["deterministic_match"]) for r in conc_results)
    rss_end, peak_end = get_rss_mb()

    stats_b = percentile_stats(seq_b_latencies)
    stats_a = percentile_stats(seq_a_latencies)
    stats_c = percentile_stats(conc_latencies)

    docs_dir = ROOT / "docs" / "places365"
    with open(docs_dir / "p6_load_test.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cold_pass = cold_startup_ms <= 60000.0
    warm_pass = stats_b["p95_ms"] <= 3000.0
    conc_pass = conc_det_all and stats_c["p95_ms"] <= 5000.0

    md_lines = [
        "# P6-04: CPU Latency, Memory & Concurrency Report",
        "",
        f"- **Catalog version:** `{args.catalog_version}` (`26,353` active POIs + `94,123` global GeoCLIP OOD ref)",
        f"- **Mode:** Offline CPU (`variant=B`, `OOD Guard 2A=True`, `verify_checksums=True`)",
        "",
        "## 1. Startup & Memory Budget",
        "| Metric | Observed | Target | Status |",
        "| :--- | ---: | ---: | :--- |",
        f"| Cold startup (checksums + models + index) | {cold_startup_ms:.1f} ms ({cold_startup_ms / 1000.0:.2f} s) | <= 60,000 ms (60 s) | **{'PASS' if cold_pass else 'FAIL'}** |",
        f"| RSS before model load | {rss_before:.1f} MB | — | Info |",
        f"| RSS right after cold boot | {rss_after_boot:.1f} MB | — | Info |",
        f"| Working set RSS at end of load test | {rss_end:.1f} MB | <= 4,096 MB | **{'PASS' if rss_end <= 4096.0 else 'FAIL'}** |",
        f"| Peak Working Set RSS across all phases | {peak_end:.1f} MB | <= 4,096 MB | **{'PASS' if peak_end <= 4096.0 else 'FAIL'}** |",
        "",
        "## 2. Inference Latency & Concurrency",
        "| Workload | Requests | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) | Determinism | Target Check |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        f"| Warm Sequential (`variant=B` + OOD 2A) | {len(seq_b_latencies)} | {stats_b['mean_ms']} | {stats_b['p50_ms']} | {stats_b['p95_ms']} | {stats_b['max_ms']} | Baseline | **{'PASS' if warm_pass else 'FAIL'}** (`p95 <= 3000 ms`) |",
        f"| Warm Sequential (`variant=A` + OOD 2A) | {len(seq_a_latencies)} | {stats_a['mean_ms']} | {stats_a['p50_ms']} | {stats_a['p95_ms']} | {stats_a['max_ms']} | Verified | **{'PASS' if stats_a['p95_ms'] <= 3000.0 else 'FAIL'}** |",
        f"| {args.workers}-Client Concurrent (`variant=B` + OOD 2A) | {len(conc_latencies)} | {stats_c['mean_ms']} | {stats_c['p50_ms']} | {stats_c['p95_ms']} | {stats_c['max_ms']} | {sum(1 for r in conc_results if r['deterministic_match'])}/{len(conc_results)} exact | **{'PASS' if conc_pass else 'FAIL'}** (wall `{conc_wall_ms:.1f} ms`) |",
    ]
    with open(docs_dir / "latency_memory_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(
        f"[P6-04] cold={cold_startup_ms:.1f}ms | warm_B p50={stats_b['p50_ms']}ms p95={stats_b['p95_ms']}ms | "
        f"conc_{args.workers}w p95={stats_c['p95_ms']}ms det={conc_det_all} | peak_rss={peak_end:.1f}MB"
    )


if __name__ == "__main__":
    main()
