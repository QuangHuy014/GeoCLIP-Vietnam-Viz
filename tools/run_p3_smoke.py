# ==============================================================================
# TOOL: P3-06 Real-Image Places365 Smoke & Latency/RAM Benchmark
# RESPONSIBILITY: Run real local images through SceneClassifier + SceneCategoryMapper
# ==============================================================================

import csv
import ctypes
import hashlib
import json
import os
import sys
import time

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.image_input import InvalidImageError, load_image_file_safe
from src.core.scene_classifier import SceneClassifier
from src.retrieval.scene_mapping import SceneCategoryMapper


def get_process_rss_mb() -> float:
    """Get current process working set RSS in MiB on Windows."""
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
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        fn.restype = ctypes.c_int
        if fn(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ui_img_dir = os.path.abspath(os.path.join(root_dir, "..", "UI", "web", "public", "images"))
    candidates = [
        ("SMK_01", os.path.join(ui_img_dir, "landmarks", "ba-na-hills.jpg"), "landmark/architecture"),
        ("SMK_02", os.path.join(ui_img_dir, "landmarks", "cau-trang-tien.jpg"), "landmark/bridge"),
        ("SMK_03", os.path.join(ui_img_dir, "landmarks", "cho-ben-thanh.jpg"), "market"),
        ("SMK_04", os.path.join(ui_img_dir, "landmarks", "da-lat.jpg"), "nature/city"),
        ("SMK_05", os.path.join(ui_img_dir, "landmarks", "dai-noi-hue.jpg"), "landmark/architecture"),
        ("SMK_06", os.path.join(ui_img_dir, "landmarks", "ha-long.jpg"), "nature/viewpoint"),
        ("SMK_07", os.path.join(ui_img_dir, "landmarks", "ho-guom.jpg"), "nature/landmark"),
        ("SMK_08", os.path.join(ui_img_dir, "landmarks", "hoi-an-ve-dem.jpg"), "public_space/attraction"),
        ("SMK_09", os.path.join(ui_img_dir, "landmarks", "hoi-an.jpg"), "architecture/landmark"),
        ("SMK_10", os.path.join(ui_img_dir, "landmarks", "nha-trang.jpg"), "nature/beach"),
        ("SMK_11", os.path.join(ui_img_dir, "landmarks", "ruong-bac-thang-sapa.jpg"), "nature/rice_paddy"),
        ("SMK_12", os.path.join(ui_img_dir, "landmarks", "thien-mu.jpg"), "religious/pagoda"),
        ("SMK_13", os.path.join(ui_img_dir, "blog", "about-hero-vietnam.jpg"), "nature/landscape"),
        ("SMK_14", os.path.join(ui_img_dir, "blog", "ai-geolocation.jpg"), "travel/scene"),
        ("SMK_15", os.path.join(ui_img_dir, "blog", "vision-transformer.jpg"), "architecture/scene"),
        ("SMK_16", os.path.join(root_dir, "data", "sample_images", "Kauai.png"), "OOD_foreign_landscape"),
        ("SMK_17", os.path.join(root_dir, "data", "images.jpg"), "local_sample"),
    ]

    rss_before = get_process_rss_mb()
    t_load0 = time.perf_counter()
    clf = SceneClassifier(device="cpu")
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    rss_after_load = get_process_rss_mb()

    if clf.status != "AVAILABLE":
        raise RuntimeError(f"SceneClassifier unavailable: {clf.unavailable_reason}")

    mapper = SceneCategoryMapper(labels=clf.labels)
    mapped_indices = mapper.mapped_scene_indices(clf.labels)

    run_dir = os.path.join(root_dir, "runs", "places365", "p3_smoke_20261221")
    os.makedirs(run_dir, exist_ok=True)

    rows = []
    warm_latencies_ms = []
    cold_latency_ms = None

    for idx, (smoke_id, path, expected_group) in enumerate(candidates):
        if not os.path.exists(path):
            rows.append({
                "smoke_id": smoke_id,
                "file_rel": path,
                "sha256": "",
                "expected_group": expected_group,
                "status": "MISSING_FILE",
                "latency_ms": "",
                "top1_label": "",
                "top1_score": "",
                "top2_label": "",
                "top2_score": "",
                "top3_label": "",
                "top3_score": "",
                "mapped_mass": "",
                "margin": "",
                "norm_entropy": "",
                "top_compatible_categories": "",
            })
            continue

        t0 = time.perf_counter()
        img = load_image_file_safe(path)
        res = clf.predict_image(img, top_k=3, mapped_indices=mapped_indices)
        compat = mapper.compute_compatibility(res["probs"], clf.labels)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if idx == 0:
            cold_latency_ms = dt_ms
        else:
            warm_latencies_ms.append(dt_ms)

        top3 = res["top_scenes"]
        top_cats = [f"{k}:{v:.3f}" for k, v in sorted(compat["scores"].items(), key=lambda x: -x[1])[:3] if v > 0]
        rows.append({
            "smoke_id": smoke_id,
            "file_rel": os.path.relpath(path, root_dir).replace("\\", "/"),
            "sha256": sha256_file(path)[:16],
            "expected_group": expected_group,
            "status": res["status"],
            "latency_ms": dt_ms,
            "top1_label": top3[0]["label"],
            "top1_score": top3[0]["scene_score"],
            "top2_label": top3[1]["label"],
            "top2_score": top3[1]["scene_score"],
            "top3_label": top3[2]["label"],
            "top3_score": top3[2]["scene_score"],
            "mapped_mass": res["mapped_mass"],
            "margin": res["margin"],
            "norm_entropy": res["normalized_entropy"],
            "top_compatible_categories": "; ".join(top_cats),
        })

    # Verify corrupt byte error case
    error_case_ok = False
    try:
        from src.core.image_input import decode_image_bytes
        decode_image_bytes(b"corrupt-bytes")
    except InvalidImageError as exc:
        error_case_ok = (exc.code == "CORRUPT_IMAGE")

    rss_after_infer = get_process_rss_mb()

    csv_path = os.path.join(run_dir, "scene_smoke.csv")
    fieldnames = [
        "smoke_id", "file_rel", "sha256", "expected_group", "status", "latency_ms",
        "top1_label", "top1_score", "top2_label", "top2_score", "top3_label", "top3_score",
        "mapped_mass", "margin", "norm_entropy", "top_compatible_categories",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    summary = {
        "checkpoint_sha256": clf.checkpoint_sha256,
        "device": clf.device,
        "images_evaluated": sum(1 for r in rows if r["status"] != "MISSING_FILE"),
        "error_case_corrupt_rejected": error_case_ok,
        "model_load_ms": load_ms,
        "cold_first_image_ms": cold_latency_ms,
        "warm_mean_ms": round(sum(warm_latencies_ms) / len(warm_latencies_ms), 2) if warm_latencies_ms else None,
        "warm_max_ms": max(warm_latencies_ms) if warm_latencies_ms else None,
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after_load,
        "rss_after_infer_mb": rss_after_infer,
    }
    summary_path = os.path.join(run_dir, "smoke_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[OK] P3-06 smoke completed:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
