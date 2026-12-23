# ==============================================================================
# TOOL: Lam Dong V4-4 Three-Set Benchmark (Before vs After) & Gate Report
# RESPONSIBILITY:
#   Set A: Hard-20 Lam Dong (n=39) - Base GeoCLIP vs GeoCLIP-LamDong vs Unified V3
#          Gate V4: median <= 150 m, POI Top-1 >= 65 %, POI Top-5 >= 85 %
#   Set B: Blind / FB-Real Lam Dong (landmark + cafe + lodging) - Top-1, Top-5,
#          Best-of-Top-5 error, OOD false-block rate on cafe/lodging (<= 5 %),
#          honest per-case failure analysis. Sources:
#            - docs/places365/eval_manifest_lamdong_fb_real.csv  (if images exist)
#            - docs/places365/eval_manifest_lamdong_blind_imagelamdong.csv
#   Set C: Cross-Region Auto-Routing HCMC + Lam Dong (n=79) - >= 92 % and 0 %
#          HCMC per-case regression vs the frozen "before" snapshot.
#   + Kauai OOD sanity check, latency delta of the V4-4 multi-crop path.
#
# Usage:  python tools/eval_lamdong_v3.py [--sets A,B,C] [--no-base-compare]
# ==============================================================================

import argparse
import csv
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.gis.distance_metrics import haversine_distance  # noqa: E402
from tools.build_hcmc_osm_pois import normalize_vn_text  # noqa: E402

DOCS_DIR = os.path.join(ROOT_DIR, "docs", "places365")
RESULTS_JSON = os.path.join(DOCS_DIR, "lamdong_v3_eval_results.json")
BEFORE_JSON = os.path.join(DOCS_DIR, "lamdong_v3_eval_results_before_v4_4.json")
PARENT_DIR = os.path.dirname(ROOT_DIR)

GATE_A = {"median_error_km_max": 0.150, "poi_top1_pct_min": 65.0, "poi_top5_pct_min": 85.0}
GATE_B = {"ood_false_block_pct_max": 5.0}
GATE_C = {"overall_acc_pct_min": 92.0, "hcmc_regressions_max": 0}
LATENCY_BUDGET_PCT = 15.0


def _load_hard20_rows(csv_path: str, eval_dir: str) -> List[Dict[str, Any]]:
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = os.path.join(eval_dir, row["file_reference"])
            if os.path.exists(p):
                rows.append({
                    "eval_id": row["eval_id"],
                    "hard20_idx": row["hard20_idx"],
                    "zone": row.get("zone", ""),
                    "poi_name_ref": row["poi_name_ref"],
                    "gt_lat": float(row["gt_lat"]),
                    "gt_lon": float(row["gt_lon"]),
                    "img_path": p,
                })
    return rows


def _load_labeled_rows(csv_path: str, images_root: str, set_name: str) -> List[Dict[str, Any]]:
    """Rows from an FB-Real / blind manifest. Unlabeled rows are kept for reporting only."""
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(csv_path):
        return rows
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = os.path.join(images_root, row["file_reference"])
            if not os.path.exists(p):
                continue
            conf = str(row.get("label_confidence") or "unlabeled")
            has_gt = bool(row.get("gt_lat")) and bool(row.get("gt_lon"))
            rows.append({
                "set": set_name,
                "eval_id": row["eval_id"],
                "group": row.get("group") or "",
                "poi_name_ref": row.get("poi_name_ref") or "",
                "gt_lat": float(row["gt_lat"]) if has_gt else None,
                "gt_lon": float(row["gt_lon"]) if has_gt else None,
                "label_confidence": conf,
                "file_reference": row["file_reference"],
                "img_path": p,
            })
    return rows


def _name_hit(ref_name: str, cand_names: List[str]) -> bool:
    rn = normalize_vn_text(ref_name)
    tokens = [t for t in rn.split() if len(t) >= 2]
    for cn in cand_names:
        cnn = normalize_vn_text(cn)
        if not cnn:
            continue
        if rn in cnn or cnn in rn:
            return True
        if len(tokens) >= 2 and sum(1 for t in tokens if t in cnn) >= max(2, len(tokens) - 1):
            return True
    return False


def _summarize_errors(errs_km: List[float], best5_km: List[float], top1_hits: int, top5_hits: int, latencies_ms: List[float]) -> Dict[str, Any]:
    n = len(errs_km)
    if n == 0:
        return {"count": 0}
    arr = np.asarray(errs_km, dtype=np.float64)
    b_arr = np.asarray(best5_km, dtype=np.float64)
    return {
        "count": n,
        "median_error_km": round(float(np.median(arr)), 3),
        "mean_error_km": round(float(np.mean(arr)), 3),
        "best_of_top5_median_km": round(float(np.median(b_arr)), 3),
        "acc_500m_pct": round(float(np.mean(arr <= 0.5) * 100.0), 2),
        "acc_1km_pct": round(float(np.mean(arr <= 1.0) * 100.0), 2),
        "acc_2_5km_pct": round(float(np.mean(arr <= 2.5) * 100.0), 2),
        "acc_5km_pct": round(float(np.mean(arr <= 5.0) * 100.0), 2),
        "poi_name_top1_pct": round(float(top1_hits / max(1, n) * 100.0), 2),
        "poi_name_top5_pct": round(float(top5_hits / max(1, n) * 100.0), 2),
        "median_latency_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else None,
    }


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def freeze_before_snapshot() -> Optional[Dict[str, Any]]:
    """Keep a one-time copy of the pre-V4-4 results so 'Before' never drifts."""
    if not os.path.exists(BEFORE_JSON) and os.path.exists(RESULTS_JSON):
        shutil.copyfile(RESULTS_JSON, BEFORE_JSON)
    if os.path.exists(BEFORE_JSON):
        with open(BEFORE_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ------------------------------------------------------------------------------
# Set A
# ------------------------------------------------------------------------------
def eval_set_a(router: Any, ld_cmp_loc: Any, ld_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    base_errs, gc_errs, v3_errs, v3_best5 = [], [], [], []
    base_b5, gc_b5 = [], []
    gc_t1, gc_t5, v3_t1, v3_t5 = 0, 0, 0, 0
    gc_lat, v3_lat = [], []
    cases = []
    for row in ld_rows:
        gt = (row["gt_lat"], row["gt_lon"])
        raw = _read(row["img_path"])

        if ld_cmp_loc is not None:
            t0 = time.perf_counter()
            res_gc = ld_cmp_loc.predict_bytes(raw, top_k=5, skip_ood_guard=True, use_ocr=False)
            gc_lat.append((time.perf_counter() - t0) * 1000.0)
            bp = res_gc.get("base_prediction")
            if bp:
                base_errs.append(haversine_distance(gt, (float(bp["lat"]), float(bp["lon"]))))
                base_b5.append(base_errs[-1])
            gc_p = res_gc.get("hcmc_prediction") or res_gc.get("prediction")
            gc_err = haversine_distance(gt, (float(gc_p["top1_lat"]), float(gc_p["top1_lon"])))
            gc_cands = res_gc.get("candidates") or []
            gc_errs.append(gc_err)
            gc_b5.append(min([haversine_distance(gt, (float(c["lat"]), float(c["lon"]))) for c in gc_cands], default=gc_err))
            gc_names = [c["name"] for c in gc_cands]
            gc_t1 += int(bool(gc_names) and _name_hit(row["poi_name_ref"], [gc_names[0]]))
            gc_t5 += int(_name_hit(row["poi_name_ref"], gc_names))

        t1 = time.perf_counter()
        res_v3 = router.predict_bytes(raw, region_id="lamdong", top_k=5, skip_ood_guard=True, use_ocr=True)
        v3_lat.append((time.perf_counter() - t1) * 1000.0)
        vp = res_v3.get("prediction") or {}
        v3_err = haversine_distance(gt, (float(vp["lat"]), float(vp["lon"])))
        v3_cands = res_v3.get("candidates") or []
        v3_b5_err = min([haversine_distance(gt, (float(c["lat"]), float(c["lon"]))) for c in v3_cands], default=v3_err)
        v3_errs.append(v3_err)
        v3_best5.append(v3_b5_err)
        v3_names = [c["name"] for c in v3_cands]
        hit1 = bool(v3_names) and _name_hit(row["poi_name_ref"], [v3_names[0]])
        hit5 = _name_hit(row["poi_name_ref"], v3_names)
        v3_t1 += int(hit1)
        v3_t5 += int(hit5)
        cases.append({
            "eval_id": row["eval_id"],
            "zone": row["zone"],
            "poi_name_ref": row["poi_name_ref"],
            "geoclip_lamdong_err_km": round(gc_errs[-1], 3) if ld_cmp_loc is not None else None,
            "v3_err_km": round(v3_err, 3),
            "v3_best5_err_km": round(v3_b5_err, 3),
            "v3_top1_hit": hit1,
            "v3_top5_hit": hit5,
            "v3_status": res_v3.get("status"),
            "v3_source": vp.get("decision_source"),
            "v3_top1_name": v3_names[0] if v3_names else None,
        })
    return {
        "base_geoclip": _summarize_errors(base_errs, base_b5, 0, 0, gc_lat) if base_errs else {},
        "geoclip_lamdong_v1": _summarize_errors(gc_errs, gc_b5, gc_t1, gc_t5, gc_lat) if gc_errs else {},
        "lamdong_unified_v3": _summarize_errors(v3_errs, v3_best5, v3_t1, v3_t5, v3_lat),
        "cases": cases,
    }


# ------------------------------------------------------------------------------
# Set B
# ------------------------------------------------------------------------------
def _failure_reason(case: Dict[str, Any]) -> str:
    if case["status"] == "UNKNOWN":
        return "OOD_GUARD_BLOCKED"
    if case["top5_hit"] and not case["top1_hit"]:
        return "CORRECT_IN_TOP5_NOT_TOP1"
    if case["best5_err_km"] is not None and case["best5_err_km"] <= 1.0:
        return "RIGHT_AREA_WRONG_POI_NAME"
    if case["venue_in_reference_bank"] is False:
        return "VENUE_HAS_NO_REFERENCE_PHOTOS_IN_BANK"
    return "WRONG_AREA"


def eval_set_b(router: Any, rows: List[Dict[str, Any]], anchor_names_norm: set) -> Dict[str, Any]:
    scored = [r for r in rows if r["label_confidence"] in ("confirmed", "needs_confirmation") and r["gt_lat"] is not None]
    cases = []
    lat_ms = []
    for row in scored:
        raw = _read(row["img_path"])
        t0 = time.perf_counter()
        # OOD guard ON: we want to measure false blocks exactly as production sees them
        res = router.predict_bytes(raw, region_id="lamdong", top_k=5, skip_ood_guard=False, use_ocr=True)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        gt = (row["gt_lat"], row["gt_lon"])
        cands = res.get("candidates") or []
        names = [c["name"] for c in cands]
        vp = res.get("prediction") or {}
        top1_err = haversine_distance(gt, (float(vp["lat"]), float(vp["lon"]))) if vp.get("lat") is not None else None
        best5 = min([haversine_distance(gt, (float(c["lat"]), float(c["lon"]))) for c in cands], default=top1_err)
        case = {
            "set": row["set"],
            "eval_id": row["eval_id"],
            "file_reference": row["file_reference"],
            "group": row["group"],
            "label_confidence": row["label_confidence"],
            "poi_name_ref": row["poi_name_ref"],
            "status": res.get("status"),
            "top1_name": names[0] if names else None,
            "top5_names": names,
            "top1_hit": bool(names) and _name_hit(row["poi_name_ref"], [names[0]]),
            "top5_hit": _name_hit(row["poi_name_ref"], names),
            "top1_err_km": round(top1_err, 3) if top1_err is not None else None,
            "best5_err_km": round(best5, 3) if best5 is not None else None,
            "decision_source": vp.get("decision_source"),
            "venue_in_reference_bank": normalize_vn_text(row["poi_name_ref"]) in anchor_names_norm,
        }
        if not case["top1_hit"]:
            case["failure_reason"] = _failure_reason(case)
        cases.append(case)

    def _metrics(cs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(cs)
        if n == 0:
            return {"count": 0}
        b5 = [c["best5_err_km"] for c in cs if c["best5_err_km"] is not None]
        return {
            "count": n,
            "top1_pct": round(100.0 * sum(c["top1_hit"] for c in cs) / n, 2),
            "top5_pct": round(100.0 * sum(c["top5_hit"] for c in cs) / n, 2),
            "best_of_top5_median_km": round(float(np.median(b5)), 3) if b5 else None,
            "ood_blocked": sum(1 for c in cs if c["status"] == "UNKNOWN"),
        }

    confirmed = [c for c in cases if c["label_confidence"] == "confirmed"]
    hosp = [c for c in confirmed if c["group"] in ("cafe", "lodging")]
    ood_fb = sum(1 for c in hosp if c["status"] == "UNKNOWN")
    by_set = {}
    for s in sorted({c["set"] for c in cases}):
        cs = [c for c in confirmed if c["set"] == s]
        by_set[s] = {
            "all": _metrics(cs),
            "by_group": {g: _metrics([c for c in cs if c["group"] == g]) for g in ("landmark", "cafe", "lodging")},
        }
    return {
        "num_images_total": len(rows),
        "num_scored_confirmed": len(confirmed),
        "num_needs_confirmation": sum(1 for c in cases if c["label_confidence"] == "needs_confirmation"),
        "num_unlabeled_skipped": sum(1 for r in rows if r["label_confidence"] == "unlabeled"),
        "confirmed_all": _metrics(confirmed),
        "needs_confirmation_only": _metrics([c for c in cases if c["label_confidence"] == "needs_confirmation"]),
        "by_set": by_set,
        "ood_false_block_cafe_lodging": {
            "count": len(hosp),
            "blocked": ood_fb,
            "pct": round(100.0 * ood_fb / len(hosp), 2) if hosp else None,
        },
        "median_latency_ms": round(float(np.median(lat_ms)), 1) if lat_ms else None,
        "cases": cases,
    }


# ------------------------------------------------------------------------------
# Set C
# ------------------------------------------------------------------------------
def eval_set_c(router: Any, ld_rows: List[Dict[str, Any]], hcmc_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ld_ok, hcmc_ok = 0, 0
    lat_ms, misrouted, hcmc_errs = [], [], []
    hcmc_correct_ids: List[str] = []
    for gt_region, rows in (("lamdong", ld_rows), ("hcmc", hcmc_rows)):
        for row in rows:
            t0 = time.perf_counter()
            res = router.predict_bytes(_read(row["img_path"]), region_id="auto", top_k=5, skip_ood_guard=False, use_ocr=True)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            routing = res.get("routing") or {}
            sel = routing.get("selected_region")
            if sel == gt_region:
                if gt_region == "lamdong":
                    ld_ok += 1
                else:
                    hcmc_ok += 1
                    hcmc_correct_ids.append(row["eval_id"])
            else:
                misrouted.append({"eval_id": row["eval_id"], "gt_region": gt_region, "routed": sel, "reason": routing.get("routing_reason")})
            if gt_region == "hcmc" and res.get("prediction"):
                hcmc_errs.append(haversine_distance((row["gt_lat"], row["gt_lon"]), (float(res["prediction"]["lat"]), float(res["prediction"]["lon"]))))
    total = len(ld_rows) + len(hcmc_rows)
    return {
        "lamdong_total": len(ld_rows),
        "lamdong_correct": ld_ok,
        "lamdong_acc_pct": round(ld_ok / max(1, len(ld_rows)) * 100.0, 2),
        "hcmc_total": len(hcmc_rows),
        "hcmc_correct": hcmc_ok,
        "hcmc_acc_pct": round(hcmc_ok / max(1, len(hcmc_rows)) * 100.0, 2),
        "overall_acc_pct": round((ld_ok + hcmc_ok) / max(1, total) * 100.0, 2),
        "median_auto_latency_ms": round(float(np.median(lat_ms)), 1) if lat_ms else 0.0,
        "hcmc_auto_median_error_km": round(float(np.median(hcmc_errs)), 3) if hcmc_errs else None,
        "misrouted_cases": misrouted,
        "_hcmc_correct_ids": hcmc_correct_ids,
    }


# ------------------------------------------------------------------------------
# Before vs After + Gates
# ------------------------------------------------------------------------------
def build_comparison(before: Optional[Dict[str, Any]], after: Dict[str, Any]) -> Dict[str, Any]:
    cmp: Dict[str, Any] = {"before_source": os.path.basename(BEFORE_JSON) if before else None}
    if before and after.get("hard20_lamdong"):
        b = (before.get("hard20_lamdong") or {}).get("lamdong_unified_v3") or {}
        a = after["hard20_lamdong"]["lamdong_unified_v3"]
        keys = ("median_error_km", "mean_error_km", "best_of_top5_median_km", "acc_500m_pct", "acc_1km_pct",
                "acc_2_5km_pct", "acc_5km_pct", "poi_name_top1_pct", "poi_name_top5_pct", "median_latency_ms")
        cmp["set_a_unified_v3"] = {k: {"before": b.get(k), "after": a.get(k)} for k in keys}
        if b.get("median_latency_ms") and a.get("median_latency_ms"):
            cmp["set_a_latency_delta_pct"] = round(100.0 * (a["median_latency_ms"] - b["median_latency_ms"]) / b["median_latency_ms"], 2)
    if before and after.get("cross_region_auto_routing"):
        bc = before.get("cross_region_auto_routing") or {}
        ac = after["cross_region_auto_routing"]
        cmp["set_c"] = {k: {"before": bc.get(k), "after": ac.get(k)} for k in ("lamdong_acc_pct", "hcmc_acc_pct", "overall_acc_pct")}
        before_mis = {m["eval_id"] for m in bc.get("misrouted_cases") or [] if m.get("gt_region") == "hcmc"}
        after_mis = {m["eval_id"] for m in ac.get("misrouted_cases") or [] if m.get("gt_region") == "hcmc"}
        cmp["set_c"]["hcmc_new_regressions"] = sorted(after_mis - before_mis)
        cmp["set_c"]["hcmc_fixed"] = sorted(before_mis - after_mis)
    return cmp


def evaluate_gates(report: Dict[str, Any]) -> Dict[str, Any]:
    gates: Dict[str, Any] = {}
    a = (report.get("hard20_lamdong") or {}).get("lamdong_unified_v3")
    if a:
        gates["A_median_le_150m"] = a["median_error_km"] <= GATE_A["median_error_km_max"]
        gates["A_top1_ge_65"] = a["poi_name_top1_pct"] >= GATE_A["poi_top1_pct_min"]
        gates["A_top5_ge_85"] = a["poi_name_top5_pct"] >= GATE_A["poi_top5_pct_min"]
    b = report.get("blind_fb_real_lamdong") or {}
    ofb = (b.get("ood_false_block_cafe_lodging") or {}).get("pct")
    if ofb is not None:
        gates["B_ood_false_block_le_5"] = ofb <= GATE_B["ood_false_block_pct_max"]
    c = report.get("cross_region_auto_routing")
    if c:
        gates["C_overall_ge_92"] = c["overall_acc_pct"] >= GATE_C["overall_acc_pct_min"]
        regs = ((report.get("comparison") or {}).get("set_c") or {}).get("hcmc_new_regressions")
        if regs is not None:
            gates["C_hcmc_zero_regression"] = len(regs) <= GATE_C["hcmc_regressions_max"]
    lat = (report.get("comparison") or {}).get("set_a_latency_delta_pct")
    if lat is not None:
        gates["latency_delta_le_15pct"] = lat <= LATENCY_BUDGET_PCT
    return gates


def run_eval(sets: str = "A,B,C", base_compare: bool = True) -> Dict[str, Any]:
    from src.core.ocr_extractor import SignboardOCRExtractor
    from src.retrieval.hcmc_localizer import RegionalLocalizer
    from src.retrieval.hcmc_v3_engine import get_process_memory_mb
    from src.retrieval.multi_region_router import MultiRegionRouter
    from src.retrieval.poi_v2_service import VietnamPOIRetrievalService

    want = {s.strip().upper() for s in sets.split(",") if s.strip()}
    before = freeze_before_snapshot()

    ld_rows = _load_hard20_rows(
        os.path.join(DOCS_DIR, "eval_manifest_lamdong_hard20.csv"),
        os.path.join(PARENT_DIR, "eval_images", "lamdong_hard20_eval"),
    )
    hcmc_rows = _load_hard20_rows(
        os.path.join(DOCS_DIR, "eval_manifest_hcmc_hard20.csv"),
        os.path.join(PARENT_DIR, "eval_images", "hcmc_hard20_eval"),
    )
    b_rows = _load_labeled_rows(
        os.path.join(DOCS_DIR, "eval_manifest_lamdong_fb_real.csv"),
        os.path.join(PARENT_DIR, "eval_images", "lamdong_fb_real_eval"), "fb_real",
    ) + _load_labeled_rows(
        os.path.join(DOCS_DIR, "eval_manifest_lamdong_blind_imagelamdong.csv"),
        os.path.join(ROOT_DIR, "imagelamdong"), "blind_imagelamdong",
    )

    print(f"[V4-4 Eval] sets={sorted(want)} | A={len(ld_rows)} B={len(b_rows)} HCMC={len(hcmc_rows)}", flush=True)
    svc = VietnamPOIRetrievalService(root_dir=ROOT_DIR, offline=True, verify_checksums=True, enable_ood_guard_2a=True)
    ocr_ext = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
    router = MultiRegionRouter(shared_service=svc, region_ids=("hcmc", "lamdong"), ocr_extractor=ocr_ext, verify_checksums=True, enable_ocr=True)

    report: Dict[str, Any] = {"available_regions": router.available_regions()}

    if "A" in want:
        ld_cmp_loc = None
        if base_compare:
            ld_cmp_loc = RegionalLocalizer(shared_service=svc, region_config="lamdong", verify_checksums=True,
                                           load_base_for_compare=True, enable_ocr=False)
        a = eval_set_a(router, ld_cmp_loc, ld_rows)
        report["lamdong_cases"] = a.pop("cases")
        report["hard20_lamdong"] = a
        print("[V4-4 Eval] Set A done", flush=True)

    if "B" in want:
        anchor_norms: set = set()
        meta_p = os.path.join(ROOT_DIR, "weights", "geoclip_lamdong", "lamdong_visual_anchors_meta.json")
        if os.path.exists(meta_p):
            with open(meta_p, "r", encoding="utf-8") as f:
                anchor_norms = {normalize_vn_text(a["name"]) for a in (json.load(f).get("anchors") or [])}
        report["blind_fb_real_lamdong"] = eval_set_b(router, b_rows, anchor_norms)
        print("[V4-4 Eval] Set B done", flush=True)

    if "C" in want:
        c = eval_set_c(router, ld_rows, hcmc_rows)
        c.pop("_hcmc_correct_ids", None)
        report["cross_region_auto_routing"] = c
        kauai = os.path.join(ROOT_DIR, "data", "Kauai.png")
        if os.path.exists(kauai):
            report["ood_kauai_status"] = router.predict_bytes(_read(kauai), region_id="auto", top_k=5, skip_ood_guard=False, use_ocr=True).get("status")
        print("[V4-4 Eval] Set C done", flush=True)

    report["memory_mb"] = get_process_memory_mb()
    report["comparison"] = build_comparison(before, report)
    report["gates"] = evaluate_gates(report)

    # Only overwrite the canonical results file when the full A+C run happened
    out_path = RESULTS_JSON if {"A", "C"} <= want else os.path.join(DOCS_DIR, "lamdong_v4_4_partial_eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    printable = {k: v for k, v in report.items() if k not in ("lamdong_cases",)}
    if "blind_fb_real_lamdong" in printable:
        printable["blind_fb_real_lamdong"] = {k: v for k, v in printable["blind_fb_real_lamdong"].items() if k != "cases"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    print(f"[V4-4 Eval] wrote {os.path.relpath(out_path, ROOT_DIR)}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Lam Dong V4-4 three-set benchmark")
    ap.add_argument("--sets", default="A,B,C")
    ap.add_argument("--no-base-compare", action="store_true")
    args = ap.parse_args()
    run_eval(sets=args.sets, base_compare=not args.no_base_compare)
