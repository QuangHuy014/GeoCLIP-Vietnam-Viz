# ==============================================================================
# TOOL: Lam Dong V5-4 — re-ranking + calibrated % + open-set rejection experiment
# RESPONSIBILITY:
#   features : for every VAL / T1 / T4 query, Top-10 POI candidates from the
#              MegaLoc+LoRA gallery index, SIFT+RANSAC inliers against the 2 most
#              similar gallery photos of each candidate, OCR name match (cached
#              EasyOCR lines). Cached in ..\poi_gallery_cache\rerank_features.json
#   fit      : NullSoftmaxScorer ablations (retrieval / +geometry / +OCR / all)
#              trained on VAL + T4-cal (half of the unsupported POIs), temperature
#              from 5-fold out-of-fold predictions, decision threshold chosen on
#              the training side (<= 5 % of in-list queries rejected), then
#              reported ONCE on T1 + T4-test.
#   Outputs  : docs/places365/lamdong_v5_rerank_report.json and the chosen model
#              weights/lamdong_v5/poi_reranker.json
#
# Usage: python tools/eval_poi_rerank.py features
#        python tools/eval_poi_rerank.py fit
# ==============================================================================

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.poi_gallery_index import PoiGalleryIndex  # noqa: E402
from src.retrieval.poi_rerank import (  # noqa: E402
    CAND_FEATURES,
    NullSoftmaxScorer,
    SiftVerifier,
    add_geometry,
    add_ocr,
    cand_matrix,
    candidate_features,
    expected_calibration_error,
    poi_similarity_stats,
    query_features,
)
from tools.bench_poi_retrieval import CACHE_DIR, MASTER_CSV, load_sets  # noqa: E402

FEAT_CACHE = os.path.join(CACHE_DIR, "rerank_features.json")
OCR_CACHE = os.path.join(CACHE_DIR, "ocr_lines.json")
REPORT_JSON = os.path.join(ROOT_DIR, "docs", "places365", "lamdong_v5_rerank_report.json")
MODEL_JSON = os.path.join(ROOT_DIR, "weights", "lamdong_v5", "poi_reranker.json")
BACKBONE = "megaloc_lora"
TOP_K = 10
FEAT_VERSION = 2
MAX_FALSE_REJECT = 0.05

_RET = ("vote_share", "s_max", "s_mean3", "gap_to_top", "log_rank")
ABLATIONS: Dict[str, Tuple[str, ...]] = {
    "retrieval": _RET,
    "retrieval+poi_z": _RET + ("s_max_z",),
    "retrieval+poi_z+geometry": _RET + ("s_max_z", "log_inliers", "inliers_ge15"),
    "retrieval+poi_z+ocr": _RET + ("s_max_z", "ocr_score", "ocr_hit"),
    "all": CAND_FEATURES,
}
# indices into query_features(): 0 s1, 1 margin12, 2 vote1, 3 max_log_inliers, 4 max_ocr, 5 top1_z, 6 peak
NULL_BY_ABLATION = {"retrieval": (0, 1, 2), "retrieval+poi_z": (0, 1, 2, 5, 6),
                    "retrieval+poi_z+geometry": (0, 1, 2, 3, 5, 6), "retrieval+poi_z+ocr": (0, 1, 2, 4, 5, 6),
                    "all": (0, 1, 2, 3, 4, 5, 6)}


def _in_cal_half(poi_id: str) -> bool:
    return int(hashlib.sha1(poi_id.encode("utf-8")).hexdigest(), 16) % 2 == 0


# ------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------
def build_features() -> Dict[str, Any]:
    from PIL import Image
    from src.retrieval.ocr_poi_matcher import OCRPOIMatcher

    sets = load_sets()
    emb = {k: v.astype(np.float32) for k, v in np.load(os.path.join(CACHE_DIR, "emb", f"{BACKBONE}.npz")).items()}
    g = sets["gallery"]
    index = PoiGalleryIndex(np.stack([emb[r["cand_id"]] for r in g]), [r["poi_id"] for r in g],
                            [r["cand_id"] for r in g], backbone=BACKBONE)
    file_of = {r["cand_id"]: r["file"] for s in ("gallery", "val", "t1", "t4") for r in sets[s]}
    poi_stats = poi_similarity_stats(index)
    verifier = SiftVerifier(lambda cid: Image.open(os.path.join(CACHE_DIR, "images", file_of[cid])))

    with open(MASTER_CSV, "r", encoding="utf-8-sig", newline="") as f:
        supported = set(sets["supported_pois"])
        recs = [dict(r, lat=float(r["lat"]), lon=float(r["lon"]), aliases=[a for a in r["aliases"].split("|") if a])
                for r in csv.DictReader(f) if r["poi_id"] in supported and r["lat"]]
    matcher = OCRPOIMatcher(recs)
    ocr_lines = {}
    if os.path.exists(OCR_CACHE):
        with open(OCR_CACHE, "r", encoding="utf-8") as f:
            ocr_lines = json.load(f)

    cache: Dict[str, Any] = {}
    if os.path.exists(FEAT_CACHE):
        with open(FEAT_CACHE, "r", encoding="utf-8") as f:
            cache = json.load(f)
    t0 = time.time()
    n_new = 0
    for split in ("val", "t1", "t4"):
        for r in sets[split]:
            key = f"{split}|{r['cand_id']}"
            have = cache.get(key)
            if have and have.get("feat_version") == FEAT_VERSION and (have.get("ocr_available") or r["cand_id"] not in ocr_lines):
                continue
            cands = candidate_features(index, emb[r["cand_id"]], top_k=TOP_K, poi_stats=poi_stats)
            old = {c["poi_id"]: c for c in (have or {}).get("cands", [])}
            if old and all(c["poi_id"] in old and "inliers" in old[c["poi_id"]] for c in cands):
                for c in cands:  # geometry is the slow part: reuse it
                    c["inliers"] = old[c["poi_id"]]["inliers"]
                    c["log_inliers"], c["inliers_ge15"] = old[c["poi_id"]]["log_inliers"], old[c["poi_id"]]["inliers_ge15"]
            else:
                add_geometry(cands, verifier, r["cand_id"])
            lines = ocr_lines.get(r["cand_id"])
            ocr_by_poi = {m["poi_id"]: m["ocr_score"] for m in matcher.match_pois(lines, top_k=20)} if lines else {}
            add_ocr(cands, ocr_by_poi)
            cache[key] = {"feat_version": FEAT_VERSION, "split": split, "cand_id": r["cand_id"], "poi_id": r["poi_id"],
                          "fame_tier": r.get("fame_tier"), "group": r.get("group"),
                          "ocr_available": r["cand_id"] in ocr_lines,
                          "ocr_poi_ids": sorted(ocr_by_poi, key=lambda p: -ocr_by_poi[p])[:3], "cands": cands}
            n_new += 1
            if n_new % 50 == 0:
                print(f"[features] {n_new} new | {(time.time() - t0) / n_new:.2f} s/query", flush=True)
                _save(cache)
    _save(cache)
    return {"queries": len(cache), "new": n_new, "ocr_cached": len(ocr_lines)}


def _save(cache: Dict[str, Any]) -> None:
    tmp = FEAT_CACHE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, FEAT_CACHE)


# ------------------------------------------------------------------------------
# Fit / evaluate
# ------------------------------------------------------------------------------
def _label(q: Dict[str, Any]) -> int:
    if q["split"] == "t4":
        return len(q["cands"])
    ids = [c["poi_id"] for c in q["cands"]]
    return ids.index(q["poi_id"]) if q["poi_id"] in ids else len(ids)


def _xy(qs: Sequence[Dict[str, Any]], feats: Sequence[str], null_idx: Sequence[int]):
    Xs = [cand_matrix(q["cands"], feats) for q in qs]
    U = np.stack([query_features(q["cands"])[list(null_idx)] for q in qs])
    return Xs, U, [_label(q) for q in qs]


def _predict(model: NullSoftmaxScorer, qs, feats, null_idx):
    out = []
    for q in qs:
        pc, pn = model.predict(cand_matrix(q["cands"], feats), query_features(q["cands"])[list(null_idx)])
        order = np.argsort(-pc)
        out.append({"q": q, "ranked": [q["cands"][i]["poi_id"] for i in order], "p_top1": float(pc[order[0]]),
                    "p_null": pn})
    return out


def _metrics(preds: Sequence[Dict[str, Any]], theta: Optional[float]) -> Dict[str, Any]:
    inl = [p for p in preds if p["q"]["split"] != "t4"]
    ood = [p for p in preds if p["q"]["split"] == "t4"]

    def _rec(ps, k):
        return round(100.0 * float(np.mean([p["q"]["poi_id"] in p["ranked"][:k] for p in ps])), 2) if ps else None

    res: Dict[str, Any] = {"in_list": len(inl), "out_of_list": len(ood),
                           "recall@1": _rec(inl, 1), "recall@5": _rec(inl, 5),
                           "by_fame_tier": {t: {"count": len([p for p in inl if p["q"]["fame_tier"] == t]),
                                                "recall@1": _rec([p for p in inl if p["q"]["fame_tier"] == t], 1),
                                                "recall@5": _rec([p for p in inl if p["q"]["fame_tier"] == t], 5)}
                                            for t in ("famous", "long_tail")},
                           "by_group": {gname: {"count": len([p for p in inl if p["q"]["group"] == gname]),
                                                "recall@5": _rec([p for p in inl if p["q"]["group"] == gname], 5)}
                                        for gname in ("landmark", "cafe", "lodging")}}
    conf = [p["p_top1"] for p in inl]
    corr = [p["q"]["poi_id"] == p["ranked"][0] for p in inl]
    res["ece_top1"] = round(expected_calibration_error(conf, corr), 4) if inl else None
    res["mean_conf_top1"] = round(float(np.mean(conf)), 4) if inl else None
    res["acc_top1"] = round(float(np.mean(corr)), 4) if inl else None
    if inl and ood:
        a, b = np.array(conf), np.array([p["p_top1"] for p in ood])
        res["auroc_p_top1"] = round(float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()), 4)
    if theta is not None:
        res["threshold_p_top1"] = round(theta, 4)
        res["in_list_false_reject_pct"] = round(100.0 * float(np.mean([p["p_top1"] < theta for p in inl])), 2) if inl else None
        res["out_of_list_rejected_pct"] = round(100.0 * float(np.mean([p["p_top1"] < theta for p in ood])), 2) if ood else None
        acc = [p["q"]["poi_id"] in p["ranked"][:5] for p in inl if p["p_top1"] >= theta]
        res["answered_recall@5"] = round(100.0 * float(np.mean(acc)), 2) if acc else None
    return res


def _oof(train: Sequence[Dict[str, Any]], feats, null_idx, folds: int = 5, l2: float = 1.0):
    """Out-of-fold predictions grouped by POI (no POI in both train and held-out folds)."""
    pois = sorted({q["poi_id"] for q in train})
    fold_of = {p: int(hashlib.md5(p.encode()).hexdigest(), 16) % folds for p in pois}
    preds = []
    for f in range(folds):
        tr = [q for q in train if fold_of[q["poi_id"]] != f]
        te = [q for q in train if fold_of[q["poi_id"]] == f]
        if not te:
            continue
        m = NullSoftmaxScorer(l2=l2).fit(*_xy(tr, feats, null_idx))
        preds.extend((q, m) for q in te)
    return preds


def fit_all() -> Dict[str, Any]:
    with open(FEAT_CACHE, "r", encoding="utf-8") as f:
        cache = json.load(f)
    qs = list(cache.values())
    train = [q for q in qs if q["split"] == "val" or (q["split"] == "t4" and _in_cal_half(q["poi_id"]))]
    test = [q for q in qs if q["split"] == "t1" or (q["split"] == "t4" and not _in_cal_half(q["poi_id"]))]
    report: Dict[str, Any] = {
        "backbone": BACKBONE, "top_k": TOP_K,
        "train": {"val": sum(q["split"] == "val" for q in train), "t4_cal": sum(q["split"] == "t4" for q in train)},
        "test": {"t1": sum(q["split"] == "t1" for q in test), "t4_test": sum(q["split"] == "t4" for q in test)},
        "ocr_available_pct": round(100.0 * float(np.mean([q.get("ocr_available", False) for q in qs])), 1),
        "rule": f"threshold on p_top1 chosen on out-of-fold training predictions so that <= {int(MAX_FALSE_REJECT * 100)} % "
                "of in-list training queries are rejected; T1 / T4-test are scored once",
        "ablations": {},
    }

    # retrieval-only reference (no learning): rank = kNN vote order, confidence = vote share
    def _ref(sel):
        return [{"q": q, "ranked": [c["poi_id"] for c in q["cands"]], "p_top1": q["cands"][0]["vote_share"]} for q in sel]
    tr_ref = _ref([q for q in train])
    theta_ref = float(np.quantile([p["p_top1"] for p in tr_ref if p["q"]["split"] != "t4"], MAX_FALSE_REJECT))
    report["ablations"]["no_learning_vote_share"] = {"test": _metrics(_ref(test), theta_ref)}

    best_name, best_key = None, None
    models = {}
    for name, feats in ABLATIONS.items():
        null_idx = NULL_BY_ABLATION[name]
        oof = _oof(train, feats, null_idx)
        model = NullSoftmaxScorer(l2=1.0).fit(*_xy(train, feats, null_idx))
        # temperature on OOF (each held-out query scored by the model that did not see its POI)
        temps = []
        for t in np.exp(np.linspace(math.log(0.3), math.log(4.0), 40)):
            nll = 0.0
            for q, m in oof:
                m.temperature = float(t)
                pc, pn = m.predict(cand_matrix(q["cands"], feats), query_features(q["cands"])[list(null_idx)])
                y = _label(q)
                nll -= math.log(max(pc[y] if y < len(pc) else pn, 1e-12))
            temps.append((nll, float(t)))
        model.temperature = min(temps)[1]
        for _, m in oof:
            m.temperature = model.temperature
        oof_preds = []
        for q, m in oof:
            oof_preds.extend(_predict(m, [q], feats, null_idx))
        theta = float(np.quantile([p["p_top1"] for p in oof_preds if p["q"]["split"] != "t4"], MAX_FALSE_REJECT))
        test_m = _metrics(_predict(model, test, feats, null_idx), theta)
        report["ablations"][name] = {"features": list(feats), "temperature": round(model.temperature, 3),
                                     "train_oof": _metrics(oof_preds, theta), "test": test_m}
        models[name] = (model, feats, null_idx, theta)
        key = (report["ablations"][name]["train_oof"]["recall@5"], report["ablations"][name]["train_oof"]["recall@1"],
               report["ablations"][name]["train_oof"].get("out_of_list_rejected_pct") or 0)
        if best_key is None or key > best_key:
            best_name, best_key = name, key
        print(f"[fit] {name:20} OOF R@1 {report['ablations'][name]['train_oof']['recall@1']} R@5 {report['ablations'][name]['train_oof']['recall@5']} "
              f"| TEST R@1 {test_m['recall@1']} R@5 {test_m['recall@5']} ECE {test_m['ece_top1']} AUROC {test_m.get('auroc_p_top1')} "
              f"rej T4 {test_m.get('out_of_list_rejected_pct')} false-rej {test_m.get('in_list_false_reject_pct')}", flush=True)

    report["chosen_by_train_oof"] = best_name
    model, feats, null_idx, theta = models[best_name]
    os.makedirs(os.path.dirname(MODEL_JSON), exist_ok=True)
    with open(MODEL_JSON, "w", encoding="utf-8") as f:
        json.dump(dict(model.to_dict(), cand_features=list(feats), null_feature_idx=list(null_idx),
                       threshold_p_top1=theta, backbone=BACKBONE, top_k=TOP_K, ablation=best_name), f, indent=2)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="V5-4 re-ranking / calibration / open-set experiment")
    ap.add_argument("cmd", choices=["features", "fit"])
    args = ap.parse_args(argv)
    if args.cmd == "features":
        print(json.dumps(build_features(), ensure_ascii=False, indent=2))
    else:
        rep = fit_all()
        print(json.dumps({"chosen": rep["chosen_by_train_oof"], "test": rep["ablations"][rep["chosen_by_train_oof"]]["test"],
                          "no_learning": rep["ablations"]["no_learning_vote_share"]["test"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
