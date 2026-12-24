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


PARENT_DIR = os.path.dirname(ROOT_DIR)
EVAL_DIR = os.path.join(PARENT_DIR, "eval_images")
OOR_EMB = os.path.join(CACHE_DIR, "emb", f"{BACKBONE}_oor.npz")
OOR_POI = "__OUT_OF_REGION__"


def oor_rows() -> List[Dict[str, Any]]:
    """Photos that are NOT in Lâm Đồng: training negatives (oor_train) and the routing test set
    hcmc_hard20 (oor_test, never used for fitting). Photos without a resolved location are skipped
    (they could be anywhere, including Lâm Đồng)."""
    with open(os.path.join(ROOT_DIR, "configs", "regions", "lamdong.json"), "r", encoding="utf-8") as f:
        b = json.load(f)["bounds"]

    def _in_ld(r: Dict[str, str]) -> Optional[bool]:
        try:
            la, lo = float(r["gt_lat"]), float(r["gt_lon"])
        except (KeyError, TypeError, ValueError):
            return None
        return b["lat_min"] <= la <= b["lat_max"] and b["lon_min"] <= lo <= b["lon_max"]

    out: List[Dict[str, Any]] = []
    docs = os.path.join(ROOT_DIR, "docs", "places365")
    for man, d in (("eval_manifest_dev.csv", "v1_wikimedia"), ("eval_manifest_test.csv", "v1_wikimedia"),
                   ("eval_manifest_p6_holdout.csv", "p6_holdout_wikimedia")):
        with open(os.path.join(docs, man), "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                inside = _in_ld(r)
                region = str(r.get("gt_region") or "")
                keep = inside is False or (inside is None and region in ("FOREIGN", "NON_PLACE"))
                if keep and region != "Lâm Đồng":
                    out.append({"cand_id": f"oor:{d}/{r['file_reference']}", "path": os.path.join(EVAL_DIR, d, r["file_reference"]),
                                "split": "oor_train", "poi_id": OOR_POI, "fame_tier": "", "group": ""})
    st4 = os.path.join(EVAL_DIR, "hcmc_stage4_holdout", "images")
    for fn in sorted(os.listdir(st4)) if os.path.isdir(st4) else []:
        out.append({"cand_id": f"oor:hcmc_stage4_holdout/images/{fn}", "path": os.path.join(st4, fn),
                    "split": "oor_train", "poi_id": OOR_POI, "fame_tier": "", "group": ""})
    with open(os.path.join(docs, "eval_manifest_hcmc_hard20.csv"), "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out.append({"cand_id": f"oor:hcmc_hard20_eval/{r['file_reference']}",
                        "path": os.path.join(EVAL_DIR, "hcmc_hard20_eval", r["file_reference"]),
                        "split": "oor_test", "poi_id": OOR_POI, "fame_tier": "", "group": ""})
    seen, uniq = set(), []
    for r in out:
        if r["cand_id"] not in seen and os.path.exists(r["path"]):
            seen.add(r["cand_id"])
            uniq.append(r)
    return uniq


def prepare_oor() -> Dict[str, Any]:
    """LoRA embeddings + OCR lines for the out-of-region photos (cached)."""
    from PIL import Image

    rows = oor_rows()
    emb = {k: v for k, v in np.load(OOR_EMB).items()} if os.path.exists(OOR_EMB) else {}
    need = [r for r in rows if r["cand_id"] not in emb]
    if need:
        os.environ.setdefault("V5_MEGALOC_LORA", os.path.join(ROOT_DIR, "weights", "lamdong_v5", "megaloc_lora_poi.pt"))
        from src.core.place_encoder import PlaceEncoder
        enc = PlaceEncoder(BACKBONE)
        for i in range(0, len(need), 16):
            chunk = need[i:i + 16]
            for r, v in zip(chunk, enc.embed([Image.open(r["path"]).convert("RGB") for r in chunk])):
                emb[r["cand_id"]] = v.astype(np.float16)
        np.savez(OOR_EMB, **emb)
    ocr = {}
    if os.path.exists(OCR_CACHE):
        with open(OCR_CACHE, "r", encoding="utf-8") as f:
            ocr = json.load(f)
    todo = [r for r in rows if r["cand_id"] not in ocr]
    if todo:
        from src.core.ocr_extractor import SignboardOCRExtractor
        ex = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
        for r in todo:
            try:
                lines = ex.extract_lines_detailed(Image.open(r["path"]).convert("RGB"))
            except Exception:
                lines = []
            ocr[r["cand_id"]] = [{k: l.get(k) for k in ("text", "confidence", "bbox_area_ratio")} for l in lines]
        with open(OCR_CACHE, "w", encoding="utf-8") as f:
            json.dump(ocr, f, ensure_ascii=False)
    return {"oor_rows": len(rows), "oor_train": sum(r["split"] == "oor_train" for r in rows),
            "oor_test": sum(r["split"] == "oor_test" for r in rows), "embedded_new": len(need), "ocr_new": len(todo)}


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
    file_of = {r["cand_id"]: os.path.join(CACHE_DIR, "images", r["file"]) for s in ("gallery", "val", "t1", "t4") for r in sets[s]}
    poi_stats = poi_similarity_stats(index)
    oor = oor_rows()
    if os.path.exists(OOR_EMB):
        emb.update({k: v.astype(np.float32) for k, v in np.load(OOR_EMB).items()})
        file_of.update({r["cand_id"]: r["path"] for r in oor})
        sets = dict(sets, oor_train=[r for r in oor if r["split"] == "oor_train" and r["cand_id"] in emb],
                    oor_test=[r for r in oor if r["split"] == "oor_test" and r["cand_id"] in emb])
    verifier = SiftVerifier(lambda cid: Image.open(file_of[cid]))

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
    for split in ("val", "t1", "t4", "oor_train", "oor_test"):
        for r in sets.get(split, []):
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
OOD_SPLITS = ("t4", "oor_train", "oor_test")


def _label(q: Dict[str, Any]) -> int:
    if q["split"] in OOD_SPLITS:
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
    inl = [p for p in preds if p["q"]["split"] not in OOD_SPLITS]
    ood = [p for p in preds if p["q"]["split"] in OOD_SPLITS]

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
    train = [q for q in qs if q["split"] in ("val", "oor_train") or (q["split"] == "t4" and _in_cal_half(q["poi_id"]))]
    test = [q for q in qs if q["split"] == "t1" or (q["split"] == "t4" and not _in_cal_half(q["poi_id"]))]
    test_oor = [q for q in qs if q["split"] == "oor_test"]
    report: Dict[str, Any] = {
        "backbone": BACKBONE, "top_k": TOP_K,
        "train": {"val": sum(q["split"] == "val" for q in train), "t4_cal": sum(q["split"] == "t4" for q in train),
                  "out_of_region": sum(q["split"] == "oor_train" for q in train)},
        "test_out_of_region_hcmc_hard20": len(test_oor),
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
    theta_ref = float(np.quantile([p["p_top1"] for p in tr_ref if p["q"]["split"] not in OOD_SPLITS], MAX_FALSE_REJECT))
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
        theta = float(np.quantile([p["p_top1"] for p in oof_preds if p["q"]["split"] not in OOD_SPLITS], MAX_FALSE_REJECT))
        test_m = _metrics(_predict(model, test, feats, null_idx), theta)
        if test_oor:
            po = [p["p_top1"] for p in _predict(model, test_oor, feats, null_idx)]
            test_m["hcmc_hard20_p_top1_median"] = round(float(np.median(po)), 4)
            test_m["hcmc_hard20_ge_0.2_pct"] = round(100.0 * float(np.mean([x >= 0.2 for x in po])), 2)
            test_m["hcmc_hard20_ge_0.6_pct"] = round(100.0 * float(np.mean([x >= 0.6 for x in po])), 2)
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
    # Runtime keeps no gallery photos, so geometry features cannot be computed in production:
    # ship the best model (by training OOF) among the ablations that do not use them.
    runtime = [n for n, f in ABLATIONS.items() if "log_inliers" not in f and "inliers_ge15" not in f]
    runtime_name = max(runtime, key=lambda n: (report["ablations"][n]["train_oof"]["recall@5"],
                                               report["ablations"][n]["train_oof"]["recall@1"],
                                               report["ablations"][n]["train_oof"].get("out_of_list_rejected_pct") or 0))
    report["runtime_model"] = runtime_name
    model, feats, null_idx, theta = models[runtime_name]
    region = fit_region_model(train, test + test_oor)
    report["region_model"] = region["report"]
    os.makedirs(os.path.dirname(MODEL_JSON), exist_ok=True)
    with open(MODEL_JSON, "w", encoding="utf-8") as f:
        json.dump(dict(model.to_dict(), cand_features=list(feats), null_feature_idx=list(null_idx), region_model=region["model"],
                       threshold_p_top1=theta, backbone=BACKBONE, top_k=TOP_K, ablation=runtime_name,
                       confidence_tiers={"high": 0.6, "medium": 0.2}), f, indent=2)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def _logistic_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> Dict[str, Any]:
    from scipy.optimize import minimize
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd

    def f(th):
        w, b = th[:-1], th[-1]
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * l2 * (w @ w) / len(y)
        g = Z.T @ (p - y) / len(y) + l2 * w / len(y)
        return loss, np.append(g, np.mean(p - y))

    th = minimize(f, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B").x
    return {"w": th[:-1].tolist(), "b": float(th[-1]), "mu": mu.tolist(), "sd": sd.tolist()}


def region_probability(model: Dict[str, Any], qf: np.ndarray) -> float:
    z = ((np.asarray(qf, float) - np.asarray(model["mu"])) / np.asarray(model["sd"])) @ np.asarray(model["w"]) + model["b"]
    return float(1.0 / (1.0 + np.exp(-z)))


def fit_region_model(train: Sequence[Dict[str, Any]], test: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """P(photo is in Lâm Đồng) from the V5 query features: Lâm Đồng photos (VAL + T4-cal, in or not in
    the POI list) vs out-of-region photos. Used by the auto router instead of the POI confidence."""
    def _xy(qs):
        X = np.stack([query_features(q["cands"]) for q in qs])
        y = np.array([0.0 if q["split"] in ("oor_train", "oor_test") else 1.0 for q in qs])
        return X, y
    if not any(q["split"] == "oor_train" for q in train):
        return {"model": None, "report": {"skipped": "no out-of-region training photos"}}
    Xtr, ytr = _xy(train)
    m = _logistic_fit(Xtr, ytr)
    # threshold chosen on the TRAINING side: only 10 % of out-of-region training photos pass it
    p_tr = np.array([region_probability(m, x) for x in Xtr])
    m["threshold"] = float(np.quantile(p_tr[ytr == 0], 0.90))
    Xte, yte = _xy(test)
    p = np.array([region_probability(m, x) for x in Xte])
    pos, neg = p[yte == 1], p[yte == 0]
    thr = m["threshold"]
    auroc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(neg) else None
    rep = {"features": "query_features() (7)", "train_lamdong": int(ytr.sum()), "train_out_of_region": int((1 - ytr).sum()),
           "test_lamdong": int(yte.sum()), "test_hcmc_hard20": int((1 - yte).sum()),
           "auroc": round(auroc, 4) if auroc is not None else None,
           "lamdong_ge_0.5_pct": round(100.0 * float(np.mean(pos >= 0.5)), 2),
           "hcmc_hard20_ge_0.5_pct": round(100.0 * float(np.mean(neg >= 0.5)), 2) if len(neg) else None,
           "threshold_from_train": round(thr, 4),
           "lamdong_ge_threshold_pct": round(100.0 * float(np.mean(pos >= thr)), 2),
           "hcmc_hard20_ge_threshold_pct": round(100.0 * float(np.mean(neg >= thr)), 2) if len(neg) else None}
    return {"model": m, "report": rep}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="V5-4 re-ranking / calibration / open-set experiment")
    ap.add_argument("cmd", choices=["oor", "features", "fit"])
    args = ap.parse_args(argv)
    if args.cmd == "oor":
        print(json.dumps(prepare_oor(), ensure_ascii=False, indent=2))
    elif args.cmd == "features":
        print(json.dumps(build_features(), ensure_ascii=False, indent=2))
    else:
        rep = fit_all()
        print(json.dumps({"chosen": rep["chosen_by_train_oof"], "runtime_model": rep["runtime_model"],
                          "test_runtime": rep["ablations"][rep["runtime_model"]]["test"],
                          "no_learning": rep["ablations"]["no_learning_vote_share"]["test"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
