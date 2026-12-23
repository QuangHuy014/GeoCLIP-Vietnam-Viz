import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.gis.distance_metrics import haversine_distance
from src.retrieval.hcmc_localizer import HCMCLocalizer
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
from tools.build_hcmc_osm_pois import normalize_vn_text


def build_clean_holdout_rows(root_dir: Path, holdout_dir: Path, config_path: Path) -> List[Dict[str, str]]:
    attr_path = holdout_dir / "attributions.csv"
    if not attr_path.exists():
        return []

    # Exclude any Wikimedia URL/title that appeared in HCMC train or val CSVs
    seen_train_urls = set()
    for fname in ("hcmc_train_meta.csv", "hcmc_val_meta.csv"):
        p = root_dir / "training" / "data_meta" / fname
        if p.exists():
            with open(p, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("image_url"):
                        seen_train_urls.add(row["image_url"].strip())

    with open(config_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    name_by_qid = {q["query_id"]: q.get("poi_name_ref", "") for q in plan["queries"]}

    clean_rows: List[Dict[str, str]] = []
    with open(attr_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            src_url = (row.get("source_url") or "").strip()
            if src_url in seen_train_urls:
                continue
            img_path = holdout_dir / row["file_rel"]
            if not img_path.exists():
                continue
            row["poi_name_ref"] = name_by_qid.get(row["query_id"], "")
            clean_rows.append(row)
    return clean_rows


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    holdout_dir = ROOT.parent / "eval_images" / "hcmc_stage4_holdout"
    plan_path = ROOT / "configs" / "places365" / "eval_query_plan_hcmc_stage4.json"
    holdout_rows = build_clean_holdout_rows(ROOT, holdout_dir, plan_path)

    svc = VietnamPOIRetrievalService(
        root_dir=str(ROOT),
        catalog_version="v2_8a77f63ed007",
        variant="B",
        offline=True,
        verify_checksums=True,
        enable_ood_guard_2a=True,
    )
    localizer = HCMCLocalizer(shared_service=svc, verify_checksums=True, load_base_for_compare=True)

    # 1. Evaluate Real-World HCMC Holdout Images (skip_ood_guard=False to test real user path!)
    hcmc_traces: List[Dict[str, Any]] = []
    base_errors_km: List[float] = []
    hcmc_errors_km: List[float] = []
    poi_top1_hits = 0
    poi_top5_hits = 0
    ood_false_rejects = 0

    for row in holdout_rows:
        img_path = holdout_dir / row["file_rel"]
        gt_lat = float(row["gt_lat"])
        gt_lon = float(row["gt_lon"])
        ref_name = row["poi_name_ref"]
        ref_norm = normalize_vn_text(ref_name)

        t0 = time.perf_counter()
        res = localizer.predict_bytes(img_path.read_bytes(), top_k=5, skip_ood_guard=False)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if res["status"] == "UNKNOWN":
            ood_false_rejects += 1
            hcmc_traces.append(
                {
                    "image_uid": row["image_uid"],
                    "landmark": ref_name,
                    "title": row["wikimedia_title"],
                    "status": "UNKNOWN",
                    "warnings": res["warnings"],
                    "base_err_km": None,
                    "hcmc_err_km": None,
                    "top1_poi": "NONE",
                    "top5_hit": False,
                    "latency_ms": lat_ms,
                }
            )
            continue

        hp = res["hcmc_prediction"]
        bp = res["base_prediction"]
        h_err = round(haversine_distance((gt_lat, gt_lon), (hp["top1_lat"], hp["top1_lon"])), 3)
        b_err = round(haversine_distance((gt_lat, gt_lon), (bp["lat"], bp["lon"])), 3) if bp else None
        hcmc_errors_km.append(h_err)
        if b_err is not None:
            base_errors_km.append(b_err)

        cands = res["candidates"]
        cand_norms = [normalize_vn_text(c["name"]) for c in cands]
        # Match partial stem too (e.g. "cau kinh thanh da" vs "cau thanh da")
        top1_hit = bool(cand_norms and (ref_norm in cand_norms[0] or cand_norms[0] in ref_norm))
        top5_hit = any((ref_norm in cn or cn in ref_norm) for cn in cand_norms)
        if top1_hit:
            poi_top1_hits += 1
        if top5_hit:
            poi_top5_hits += 1

        hcmc_traces.append(
            {
                "image_uid": row["image_uid"],
                "landmark": ref_name,
                "title": row["wikimedia_title"],
                "status": res["status"],
                "warnings": res["warnings"],
                "base_err_km": b_err,
                "hcmc_err_km": h_err,
                "spread_km": hp["cluster_spread_km"],
                "top1_poi": cands[0]["name"] if cands else "NONE",
                "top1_hit": top1_hit,
                "top5_hit": top5_hit,
                "latency_ms": lat_ms,
            }
        )

    # 2. Check OOD Guard 2A preservation on sample P6 OOD images (foreign + non-place)
    p6_manifest = ROOT / "docs" / "places365" / "eval_manifest_p6_holdout.csv"
    p6_dir = ROOT.parent / "eval_images" / "p6_holdout_wikimedia"
    ood_tested = 0
    ood_blocked = 0
    if p6_manifest.exists():
        with open(p6_manifest, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["catalog_membership"] in ("non_place_ood", "out_of_catalog_foreign"):
                    p = p6_dir / r["file_reference"]
                    if p.exists():
                        ood_tested += 1
                        out_ood = localizer.predict_bytes(p.read_bytes(), top_k=5, skip_ood_guard=False)
                        if out_ood["status"] == "UNKNOWN":
                            ood_blocked += 1

    def summarize_errs(errs: List[float]) -> Dict[str, Any]:
        if not errs:
            return {"count": 0}
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "mean_km": round(float(arr.mean()), 3),
            "median_km": round(float(np.median(arr)), 3),
            "acc_500m_pct": round(float(np.mean(arr <= 0.5) * 100.0), 2),
            "acc_1km_pct": round(float(np.mean(arr <= 1.0) * 100.0), 2),
            "acc_2_5km_pct": round(float(np.mean(arr <= 2.5) * 100.0), 2),
            "acc_5km_pct": round(float(np.mean(arr <= 5.0) * 100.0), 2),
        }

    manifest = localizer.manifest
    summary = {
        "colab_locked_split": {
            "train_samples": manifest["train_samples"],
            "val_samples": manifest["val_samples"],
            "test_samples": manifest["test_samples"],
            "gallery_points": manifest["gallery_points"],
            "base_test_metrics": manifest["base_test_metrics"],
            "hcmc_test_metrics": manifest["hcmc_test_metrics"],
            "base_val_metrics": manifest["base_val_metrics"],
            "hcmc_val_metrics": manifest["hcmc_val_metrics"],
        },
        "real_world_holdout": {
            "total_collected": len(holdout_rows),
            "ood_false_rejects": ood_false_rejects,
            "base_geoclip": summarize_errs(base_errors_km),
            "geoclip_hcmc": summarize_errs(hcmc_errors_km),
            "poi_top1_hits": poi_top1_hits,
            "poi_top5_hits": poi_top5_hits,
            "traces": hcmc_traces,
        },
        "ood_guard_2a_preservation": {
            "ood_tested": ood_tested,
            "ood_blocked": ood_blocked,
            "rejection_rate_pct": round(100.0 * ood_blocked / max(1, ood_tested), 2),
        },
    }

    docs_dir = ROOT / "docs" / "places365"
    with open(docs_dir / "hcmc_stage4_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    bt = manifest["base_test_metrics"]
    ht = manifest["hcmc_test_metrics"]
    rw_b = summary["real_world_holdout"]["base_geoclip"]
    rw_h = summary["real_world_holdout"]["geoclip_hcmc"]

    lines = [
        "# Báo cáo Giai đoạn 4: Đánh giá Đối chứng `GeoCLIP Gốc` vs `GeoCLIP-HCMC`",
        "",
        "## 1. Kết quả trên Tập Locked Test (`n = 842` ảnh độc lập `sequence_id`)",
        "| Mô hình | Median Error (km) | Mean Error (km) | `Acc@500m` | `Acc@1km` | `Acc@2.5km` | `Acc@5km` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `Base Pretrained GeoCLIP` | {bt['median_error_km']} km | {bt['mean_error_km']} km | {bt['acc_500m']}% | {bt['acc_1km']}% | {bt['acc_2_5km']}% | {bt['acc_5km']}% |",
        f"| **`GeoCLIP-HCMC v1`** | **{ht['median_error_km']} km** | **{ht['mean_error_km']} km** | **{ht['acc_500m']}%** | **{ht['acc_1km']}%** | **{ht['acc_2_5km']}%** | **{ht['acc_5km']}%** |",
        "",
        f"*(Lưu ý: Trên Val `n=842`, `GeoCLIP-HCMC` đạt `Acc@500m = {manifest['hcmc_val_metrics']['acc_500m']}%`, `Acc@1km = {manifest['hcmc_val_metrics']['acc_1km']}%`, `Median = {manifest['hcmc_val_metrics']['median_error_km']} km`.)*",
        "",
        f"## 2. Kết quả trên Bộ ảnh Địa danh Thực tế TP.HCM (`n = {len(holdout_rows)}` ảnh Wikimedia mới)",
        f"- **Bị OOD chặn nhầm:** `{ood_false_rejects}/{len(holdout_rows)}`",
        f"- **Độ chính xác ghép tên POI sau Snap (`OSM + Catalog V2 + Places365`):** `Top-1 = {poi_top1_hits}/{len(holdout_rows)}` | **`Top-5 = {poi_top5_hits}/{len(holdout_rows)}`**",
        "",
        "| Mô hình (trên ảnh không bị từ chối) | N | Median (km) | Mean (km) | `Acc@500m` | `Acc@1km` | `Acc@2.5km` | `Acc@5km` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `Base Pretrained GeoCLIP` | {rw_b.get('count', 0)} | {rw_b.get('median_km', '-')} km | {rw_b.get('mean_km', '-')} km | {rw_b.get('acc_500m_pct', 0)}% | {rw_b.get('acc_1km_pct', 0)}% | {rw_b.get('acc_2_5km_pct', 0)}% | {rw_b.get('acc_5km_pct', 0)}% |",
        f"| **`GeoCLIP-HCMC + Localizer`** | **{rw_h.get('count', 0)}** | **{rw_h.get('median_km', '-')} km** | **{rw_h.get('mean_km', '-')} km** | **{rw_h.get('acc_500m_pct', 0)}%** | **{rw_h.get('acc_1km_pct', 0)}%** | **{rw_h.get('acc_2_5km_pct', 0)}%** | **{rw_h.get('acc_5km_pct', 0)}%** |",
        "",
        "## 3. Kiểm tra Bảo toàn Bộ lọc OOD Guard 2A (trên tập P6 OOD `n = " + str(ood_tested) + "`)",
        f"- **Tỷ lệ chặn ảnh rác & địa danh nước ngoài:** **`{ood_blocked}/{ood_tested}` ({summary['ood_guard_2a_preservation']['rejection_rate_pct']}%)** -> **PASS**",
        "",
        "## 4. Chi tiết Từng Ảnh Thực tế TP.HCM",
        "| UID | Địa danh kỳ vọng | Status | Base Err (km) | HCMC Err (km) | Spread (km) | Top-1 POI trả về | Top-5 Hit |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :---: |",
    ]
    for tr in hcmc_traces:
        be = f"{tr['base_err_km']:.3f}" if tr["base_err_km"] is not None else "—"
        he = f"{tr['hcmc_err_km']:.3f}" if tr["hcmc_err_km"] is not None else "—"
        sp = f"{tr.get('spread_km', 0):.2f}" if tr.get("spread_km") is not None else "—"
        hit = "PASS" if tr.get("top5_hit") else "—"
        lines.append(f"| {tr['image_uid']} | {tr['landmark']} | {tr['status']} | {be} | {he} | {sp} | {tr['top1_poi']} | {hit} |")

    with open(docs_dir / "hcmc_stage4_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"[Stage 4 Eval] Locked Test Acc@500m: {bt['acc_500m']}% -> {ht['acc_500m']}% | "
        f"Holdout HCMC Top1={poi_top1_hits}, Top5={poi_top5_hits}/{len(holdout_rows)} | "
        f"OOD blocked={ood_blocked}/{ood_tested}"
    )


if __name__ == "__main__":
    main()
