# ==============================================================================
# TOOL: Unified V3-5c Evaluation (GeoCLIP-HCMC vs V3-5b vs Unified V3-5c)
# RESPONSIBILITY: Evaluate Unified Smart Arbiter across ALL 4 benchmarks:
#                 Stage 4 Holdout (n=16), Hard-20 (n=40), P6 OOD (n=20),
#                 and Vietnamese Signboard Suite (n=20)
# ==============================================================================

import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.ocr_extractor import SignboardOCRExtractor
from src.gis.distance_metrics import haversine_distance
from src.retrieval.hcmc_localizer import HCMCLocalizer, _normalize_name, is_valid_landmark_poi
from src.retrieval.hcmc_v3_engine import HCMCV3Engine
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
from tools.build_hcmc_hard20_eval import resolve_hard20_pois
from tools.run_hcmc_stage4_eval import build_clean_holdout_rows
from tools.run_hcmc_v3_ablation import _make_signboard_image, _poi_name_hit, _summarize_errs, _summarize_lats


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    with open(ROOT / "docs" / "places365" / "v3_5b_improvement.json", "r", encoding="utf-8") as f:
        v35b_data = json.load(f)
    with open(ROOT / "docs" / "places365" / "hcmc_v3_ablation.json", "r", encoding="utf-8") as f:
        abl_data = json.load(f)

    svc = VietnamPOIRetrievalService(
        root_dir=str(ROOT),
        catalog_version="v2_8a77f63ed007",
        variant="B",
        offline=True,
        verify_checksums=True,
        enable_ood_guard_2a=True,
    )
    ocr_ext = SignboardOCRExtractor(backend="easyocr", lazy_init=False)
    localizer = HCMCLocalizer(
        shared_service=svc,
        verify_checksums=True,
        load_base_for_compare=False,
        enable_ocr=True,
        ocr_extractor=ocr_ext,
    )
    engine = HCMCV3Engine(
        localizer=localizer,
        verify_checksums=True,
        enable_ocr=True,
        ocr_extractor=ocr_ext,
    )

    # Warm-up
    engine.predict_pil(_make_signboard_image("Chợ Thị Nghè", "Test", 1), top_k=3, skip_ood_guard=True, use_ocr=True)

    # 1. Stage 4 Holdout (n=16): Compare E1 vs Unified V3-5c directly
    s4_rows = build_clean_holdout_rows(
        ROOT,
        ROOT.parent / "eval_images" / "hcmc_stage4_holdout",
        ROOT / "configs" / "places365" / "eval_query_plan_hcmc_stage4.json",
    )
    s4_e1_errs, s4_u_errs, s4_u_b5_errs = [], [], []
    s4_e1_top1, s4_e1_top5, s4_u_top1, s4_u_top5 = 0, 0, 0, 0
    s4_traces = []
    for row in s4_rows:
        raw_b = (ROOT.parent / "eval_images" / "hcmc_stage4_holdout" / row["file_rel"]).read_bytes()
        glat, glon = float(row["gt_lat"]), float(row["gt_lon"])
        r1 = localizer.predict_bytes(raw_b, top_k=5, skip_ood_guard=False, use_ocr=False)
        ru = engine.predict_bytes(raw_b, top_k=5, skip_ood_guard=False, use_ocr=True)
        if r1["status"] != "UNKNOWN" and r1.get("hcmc_prediction"):
            e1_err = haversine_distance((glat, glon), (r1["hcmc_prediction"]["top1_lat"], r1["hcmc_prediction"]["top1_lon"]))
            s4_e1_errs.append(e1_err)
            h1 = _poi_name_hit(row["poi_name_ref"], [c["name"] for c in r1.get("candidates", [])])
            s4_e1_top1 += int(h1["top1"])
            s4_e1_top5 += int(h1["top5"])
        if ru["status"] != "UNKNOWN" and ru.get("prediction"):
            u_err = haversine_distance((glat, glon), (ru["prediction"]["lat"], ru["prediction"]["lon"]))
            s4_u_errs.append(u_err)
            cands = ru.get("candidates", [])
            if cands:
                b5 = min(haversine_distance((glat, glon), (float(c["lat"]), float(c["lon"]))) for c in cands)
                s4_u_b5_errs.append(b5)
            hu = _poi_name_hit(row["poi_name_ref"], [c["name"] for c in cands])
            s4_u_top1 += int(hu["top1"])
            s4_u_top5 += int(hu["top5"])
            s4_traces.append({
                "landmark": row["poi_name_ref"],
                "branch": (ru.get("arbiter_decision") or {}).get("selected_branch"),
                "err_km": round(u_err, 3),
                "top1_poi": cands[0]["name"] if cands else "NONE",
                "top1_hit": hu["top1"],
                "top5_hit": hu["top5"],
            })

    # 2. Hard-20 (n=40)
    h20_csv = ROOT / "docs" / "places365" / "eval_manifest_hcmc_hard20.csv"
    h20_dir = ROOT.parent / "eval_images" / "hcmc_hard20_eval"
    with open(h20_csv, "r", encoding="utf-8", newline="") as f:
        h20_rows = list(csv.DictReader(f))

    errs_c, errs_b5, lats = [], [], []
    top1_h, top5_h, ood_rej, noise_cnt, dup_name_cnt = 0, 0, 0, 0, 0
    arb_counts: Dict[str, int] = {}
    h20_traces = []
    for r in h20_rows:
        raw_b = (h20_dir / r["file_reference"]).read_bytes()
        glat, glon = float(r["gt_lat"]), float(r["gt_lon"])
        t0 = time.perf_counter()
        res = engine.predict_bytes(raw_b, top_k=5, skip_ood_guard=False, use_ocr=True)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if res["status"] == "UNKNOWN" or not res.get("prediction"):
            ood_rej += 1
            h20_traces.append({"eval_id": r["eval_id"], "poi": r["poi_name_ref"], "branch": "UNKNOWN", "err_km": None, "top1_hit": False, "top5_hit": False})
            continue
        br = (res.get("arbiter_decision") or {}).get("selected_branch") or "UNKNOWN"
        arb_counts[br] = arb_counts.get(br, 0) + 1
        err_c = haversine_distance((glat, glon), (res["prediction"]["lat"], res["prediction"]["lon"]))
        errs_c.append(err_c)
        cands = res.get("candidates", [])
        if cands:
            errs_b5.append(min(haversine_distance((glat, glon), (float(c["lat"]), float(c["lon"]))) for c in cands))
            seen_n = set()
            for c in cands:
                if not is_valid_landmark_poi({"name": c["name"], "category": c.get("category"), "category_raw": c.get("category_label"), "source_dataset": c.get("source_dataset")}):
                    noise_cnt += 1
                nk = _normalize_name(c["name"])
                if nk in seen_n:
                    dup_name_cnt += 1
                seen_n.add(nk)
        hh = _poi_name_hit(r["poi_name_ref"], [c["name"] for c in cands])
        top1_h += int(hh["top1"])
        top5_h += int(hh["top5"])
        h20_traces.append({
            "eval_id": r["eval_id"],
            "poi": r["poi_name_ref"],
            "branch": br,
            "err_km": round(err_c, 3),
            "top1_hit": hh["top1"],
            "top5_hit": hh["top5"],
            "top1_poi": cands[0]["name"] if cands else "NONE",
        })

    # 3. P6 OOD Guard (n=20)
    p6_csv = ROOT / "docs" / "places365" / "eval_manifest_p6_holdout.csv"
    p6_dir = ROOT.parent / "eval_images" / "p6_holdout_wikimedia"
    ood_tot, ood_blk, ood_fp = 0, 0, 0
    with open(p6_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["catalog_membership"] not in ("non_place_ood", "out_of_catalog_foreign"):
                continue
            p = p6_dir / r["file_reference"]
            if not p.exists():
                continue
            ood_tot += 1
            ro = engine.predict_bytes(p.read_bytes(), top_k=5, skip_ood_guard=False, use_ocr=True)
            if ro["status"] == "UNKNOWN":
                ood_blk += 1
            ev = ro.get("ocr_evidence") or {}
            if ev.get("matched_poi") is not None or (ev.get("street_matches") or []):
                ood_fp += 1

    # 4. Signboard Suite (n=20)
    hard20_pois = resolve_hard20_pois(localizer.poi_records)
    sign_hits = 0
    noises = [
        "ĐC: 128 NƠ TRANG LONG - ĐT 0908 123 456 - 59-X1 99887",
        "HÂN HẠNH ĐÓN TIẾP - GIÁ VÉ 45K - 21/12/2026",
        "GIỮ XE 24/24 - LH 0912 345 678 - 51F-123.45",
    ]
    for idx, item in enumerate(hard20_pois):
        lbl = item["name"] if item["idx"] != 17 else "Chùa Già Lam"
        im = _make_signboard_image(lbl, noises[idx % 3], seed=100 + idx)
        rs = engine.predict_pil(im, top_k=5, skip_ood_guard=False, use_ocr=True)
        cands = rs.get("candidates") or []
        if cands and _poi_name_hit(item["poi_name"], [cands[0]["name"]])["top1"]:
            sign_hits += 1

    report = {
        "schema_version": "hcmc_v3_5c_unified_v1.0",
        "stage4_holdout": {
            "count": len(s4_rows),
            "e1": {"geo": _summarize_errs(s4_e1_errs), "top1": s4_e1_top1, "top5": s4_e1_top5},
            "v3_5a_prev": abl_data["benchmark_c_ood_and_regression"]["stage4_holdout"]["e4_geo"],
            "unified_v3_5c": {"geo": _summarize_errs(s4_u_errs), "best_top5_geo": _summarize_errs(s4_u_b5_errs), "top1": s4_u_top1, "top5": s4_u_top5},
            "traces": s4_traces,
        },
        "hard20": {
            "count": len(h20_rows),
            "e1_prev": abl_data["benchmark_b_hard20"]["E1"],
            "v3_5b_prev": v35b_data["after_v3_5b"],
            "unified_v3_5c": {
                "ood_rejects": ood_rej,
                "poi_top1_hits": top1_h,
                "poi_top1_pct": round(100.0 * top1_h / len(h20_rows), 2),
                "poi_top5_hits": top5_h,
                "poi_top5_pct": round(100.0 * top5_h / len(h20_rows), 2),
                "street_noise_in_top5": noise_cnt,
                "duplicate_names_in_top5": dup_name_cnt,
                "arbiter_branch_counts": arb_counts,
                "center_geo": _summarize_errs(errs_c),
                "best_top5_geo": _summarize_errs(errs_b5),
                "latency": _summarize_lats(lats),
            },
            "traces": h20_traces,
        },
        "safety_and_signboard": {
            "p6_ood_total": ood_tot,
            "p6_ood_blocked": ood_blk,
            "p6_ood_pct": round(100.0 * ood_blk / max(1, ood_tot), 2),
            "p6_ocr_fp": ood_fp,
            "signboard_hits": sign_hits,
            "signboard_pct": round(100.0 * sign_hits / max(1, len(hard20_pois)), 2),
        },
    }

    out_json = ROOT / "docs" / "places365" / "v3_5c_unified_report.json"
    out_md = ROOT / "docs" / "places365" / "v3_5c_unified_report.md"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    s4_e1_g = report["stage4_holdout"]["e1"]["geo"]
    s4_u_g = report["stage4_holdout"]["unified_v3_5c"]["geo"]
    s4_5a_g = report["stage4_holdout"]["v3_5a_prev"]
    h20_5b = v35b_data["after_v3_5b"]
    h20_u = report["hard20"]["unified_v3_5c"]

    md = [
        "# Báo cáo Hợp nhất `HCMC Unified V3 (V3-5c)` — Đối chứng 3 Cột trên Cả 2 Tập Thực tế",
        "",
        "## 1. Tập 1 — Địa danh Biểu tượng Nổi tiếng (`Stage 4 Holdout`, n = 16)",
        "",
        "| Chỉ số | `GeoCLIP-HCMC (E1)` | `HCMC V3-5a (Cũ)` | **`HCMC Unified V3-5c (Mới)`** |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tâm `Median Error`** | `{s4_e1_g.get('median_m')} m` | `227.5 m` | **`{s4_u_g.get('median_m')} m`** |",
        f"| **Tâm `Mean Error`** | `{s4_e1_g.get('mean_km')} km` | `{s4_5a_g.get('mean_km')} km` | **`{s4_u_g.get('mean_km')} km`** |",
        f"| **`Acc@500m / Acc@1km`** | `{s4_e1_g.get('acc_500m_pct')}% / {s4_e1_g.get('acc_1km_pct')}%` | `{s4_5a_g.get('acc_500m_pct')}% / {s4_5a_g.get('acc_1km_pct')}%` | **`{s4_u_g.get('acc_500m_pct')}% / {s4_u_g.get('acc_1km_pct')}%`** |",
        f"| **POI Top-1 / Top-5** | `{s4_e1_top1}/16` / `{s4_e1_top5}/16` | `-` / `9/16` | **`{s4_u_top1}/16` / `{s4_u_top5}/16`** |",
        "",
        "## 2. Tập 2 — 20 Địa điểm Địa phương Khó (`Hard-20`, n = 40)",
        "",
        "| Chỉ số | `GeoCLIP-HCMC (E1)` | `HCMC V3-5b` | **`HCMC Unified V3-5c (Mới)`** |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tâm `Median Error`** | `4,234.3 m` | `344.1 m` | **`{h20_u['center_geo'].get('median_m')} m`** |",
        f"| **Tâm `Mean Error`** | `4.3787 km` | `2.8608 km` | **`{h20_u['center_geo'].get('mean_km')} km`** |",
        f"| **`Best-of-Top-5` `Median / Acc@1km`** | `-` | `221.4 m / 75.68%` | **`{h20_u['best_top5_geo'].get('median_m')} m / {h20_u['best_top5_geo'].get('acc_1km_pct')}%`** |",
        f"| **POI Top-1 Accuracy** | `2/40 (5.0%)` | `9/40 (22.5%)` | **`{top1_h}/40 ({h20_u['poi_top1_pct']}%)`** |",
        f"| **POI Top-5 Accuracy** | `2/40 (5.0%)` | `18/40 (45.0%)` | **`{top5_h}/40 ({h20_u['poi_top5_pct']}%)`** |",
        f"| **POI rác đường / Tên trùng lặp Top-5** | `-` | `0` / có lặp tên cầu | **`{noise_cnt}` / `{dup_name_cnt}`** |",
        "",
        f"- **Phân bổ nhánh Trọng tài (`Smart Arbiter`) trên Hard-20:** `{json.dumps(arb_counts, ensure_ascii=False)}`",
        "",
        "## 3. An toàn & Biển hiệu (`Benchmark C`)",
        f"- **`P6 OOD Guard (n={ood_tot})`:** Chặn **`{ood_blk}/{ood_tot}` ({report['safety_and_signboard']['p6_ood_pct']}%)** · OCR false positive: **`{ood_fp}/{ood_tot}`**.",
        f"- **`Biển hiệu Tiếng Việt Hard-20 (n={len(hard20_pois)})`:** Top-1 = **`{sign_hits}/{len(hard20_pois)}` ({report['safety_and_signboard']['signboard_pct']}%)**.",
    ]
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("[Stage 4 Holdout]", json.dumps(report["stage4_holdout"]["unified_v3_5c"], ensure_ascii=False))
    print("[Hard-20]", json.dumps(report["hard20"]["unified_v3_5c"], ensure_ascii=False))
    print("[Safety]", json.dumps(report["safety_and_signboard"], ensure_ascii=False))


if __name__ == "__main__":
    main()
