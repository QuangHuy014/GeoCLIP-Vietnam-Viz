# ==============================================================================
# TOOL: Lam Dong V5 — baseline of the frozen V4-4 system on the V5 T1 test set
# RESPONSIBILITY:
#   Run the production V4-4 path (MultiRegionRouter, region=lamdong, OOD guard +
#   OCR ON) on docs/places365/eval_manifest_lamdong_v5_t1.csv (team-confirmed
#   internet photos) and report Top-1 / Top-5 POI-name hits overall, by
#   fame_tier (famous / long_tail) and by group, plus failure reasons.
#   This is the "before" number every V5 stage is compared with.
#
# Usage:  python tools/eval_lamdong_v5_baseline.py [--limit N]
# Output: docs/places365/lamdong_v5_baseline_v44_t1.json
# ==============================================================================

import argparse
import csv
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from tools.eval_lamdong_v3 import _load_labeled_rows, eval_set_b  # noqa: E402

PARENT_DIR = os.path.dirname(ROOT_DIR)
T1_MANIFEST = os.path.join(ROOT_DIR, "docs", "places365", "eval_manifest_lamdong_v5_t1.csv")
T1_IMAGES = os.path.join(PARENT_DIR, "eval_images", "lamdong_v5_test_inbox")
OUT_JSON = os.path.join(ROOT_DIR, "docs", "places365", "lamdong_v5_baseline_v44_t1.json")


def summarize(cases: List[Dict[str, Any]], fame: Dict[str, str]) -> Dict[str, Any]:
    def _m(cs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(cs)
        if not n:
            return {"count": 0}
        return {
            "count": n,
            "top1_pct": round(100.0 * sum(c["top1_hit"] for c in cs) / n, 2),
            "top5_pct": round(100.0 * sum(c["top5_hit"] for c in cs) / n, 2),
            "all5_wrong_pct": round(100.0 * sum(not c["top5_hit"] for c in cs) / n, 2),
            "ood_blocked": sum(1 for c in cs if c["status"] == "UNKNOWN"),
        }

    conf = [c for c in cases if c["label_confidence"] == "confirmed"]
    for c in conf:
        c["fame_tier"] = fame.get(c["eval_id"], "")
    return {
        "all": _m(conf),
        "by_fame_tier": {t: _m([c for c in conf if c["fame_tier"] == t]) for t in ("famous", "long_tail")},
        "by_group": {g: _m([c for c in conf if c["group"] == g]) for g in ("landmark", "cafe", "lodging")},
        "failure_reasons": dict(Counter(c.get("failure_reason") for c in conf if not c["top1_hit"])),
        "decision_sources": dict(Counter(c.get("decision_source") for c in conf)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="V4-4 baseline on the V5 T1 test set")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from src.core.ocr_extractor import SignboardOCRExtractor
    from src.retrieval.hcmc_v3_engine import get_process_memory_mb
    from src.retrieval.multi_region_router import MultiRegionRouter
    from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
    from tools.build_hcmc_osm_pois import normalize_vn_text

    rows = _load_labeled_rows(T1_MANIFEST, T1_IMAGES, "v5_t1")
    if args.limit:
        rows = rows[: args.limit]
    with open(T1_MANIFEST, "r", encoding="utf-8-sig", newline="") as f:
        fame = {r["eval_id"]: r.get("fame_tier", "") for r in csv.DictReader(f)}
    print(f"[V5 baseline] T1 rows with images: {len(rows)}", flush=True)

    svc = VietnamPOIRetrievalService(root_dir=ROOT_DIR, offline=True, verify_checksums=True, enable_ood_guard_2a=True)
    ocr = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
    router = MultiRegionRouter(shared_service=svc, region_ids=("lamdong",), ocr_extractor=ocr,
                               verify_checksums=True, enable_ocr=True)
    anchor_norms: set = set()
    meta_p = os.path.join(ROOT_DIR, "weights", "geoclip_lamdong", "lamdong_visual_anchors_meta.json")
    if os.path.exists(meta_p):
        with open(meta_p, "r", encoding="utf-8") as f:
            anchor_norms = {normalize_vn_text(a["name"]) for a in (json.load(f).get("anchors") or [])}

    res = eval_set_b(router, rows, anchor_norms)
    cases = res.get("cases") or []
    report = {
        "system": "V4-4 frozen (tag v4-4-baseline): MultiRegionRouter region=lamdong, OOD guard ON, OCR ON",
        "test_set": "docs/places365/eval_manifest_lamdong_v5_t1.csv",
        "metric_note": "hit = POI name match (diacritics-insensitive) in Top-1 / Top-5",
        "summary": summarize(cases, fame),
        "median_latency_ms": res.get("median_latency_ms"),
        "memory_mb": get_process_memory_mb(),
        "cases": cases,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
