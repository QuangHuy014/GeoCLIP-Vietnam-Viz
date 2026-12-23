# ==============================================================================
# TOOL: P5 Scientific Benchmark & Decision Pipeline (P5-01..P5-08)
# RESPONSIBILITY: Audit splits, tune dev, run locked test, pool, score, decide G5
# ==============================================================================

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.evaluation.poi_v2_benchmark import (
    audit_manifests,
    build_blind_judgement_pool,
    compute_all_metrics,
    evaluate_g5_decision,
    load_manifest_csv,
    paired_group_bootstrap_ci,
    run_benchmark_split,
    tune_on_dev,
)
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService


def write_csv(path: str, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run P5 POI V2 Benchmark Pipeline")
    parser.add_argument("--dev-manifest", default=os.path.join(root_dir, "docs", "places365", "eval_manifest_dev.csv"))
    parser.add_argument("--test-manifest", default=os.path.join(root_dir, "docs", "places365", "eval_manifest_test.csv"))
    parser.add_argument("--eval-root", default=root_dir)
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    parser.add_argument("--run-dir", default=os.path.join(root_dir, "runs", "places365", "p5_local_eval"))
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    dev_rows = load_manifest_csv(args.dev_manifest)
    test_rows = load_manifest_csv(args.test_manifest)

    svc = VietnamPOIRetrievalService(
        root_dir=root_dir,
        catalog_version=args.catalog_version,
        variant="B",
        offline=True,
    )
    catalog_by_id = {r["poi_id"]: r for r in svc.index.records}

    # 1. Split & leakage audit (P5-01)
    audit = audit_manifests(dev_rows, test_rows, catalog_by_id, args.eval_root)
    with open(os.path.join(args.run_dir, "split_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    if not audit["leakage_clean"]:
        print("[WARN] Split audit detected issues (check split_audit.json)")

    # 2. Tune on dev ONLY and freeze config (P5-03)
    ablation_rows, frozen_cfg = tune_on_dev(svc, dev_rows, args.eval_root)
    write_csv(
        os.path.join(args.run_dir, "dev_ablation.csv"),
        ["variant", "w_geo", "w_text", "rrf_k", "alpha", "ood_max_geo", "ood_max_text", "dev_cat_top1", "dev_suitable_cov", "dev_id_r5", "dev_ood_false_rate", "dev_objective"],
        ablation_rows,
    )
    with open(os.path.join(args.run_dir, "frozen_eval_config.json"), "w", encoding="utf-8") as f:
        json.dump(frozen_cfg, f, ensure_ascii=False, indent=2)

    # 3. Single-pass test run across A0, T, A, B (P5-04)
    predictions, timings = run_benchmark_split(svc, test_rows, args.eval_root, frozen_cfg)
    with open(os.path.join(args.run_dir, "test_predictions.jsonl"), "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    write_csv(
        os.path.join(args.run_dir, "test_timings.csv"),
        ["eval_id", "variant", "is_cold", "latency_ms", "rss_mb"],
        timings,
    )

    # 4. Blind relevance pool & scoring (P5-05, P5-06)
    test_by_id = {r["eval_id"]: r for r in test_rows}
    judgements = build_blind_judgement_pool(predictions, test_by_id, seed=42)
    write_csv(
        os.path.join(args.run_dir, "relevance_judgements.csv"),
        ["pool_id", "eval_id", "poi_id", "cand_name", "cand_category", "cand_province", "adjudicated_grade"],
        judgements,
    )

    metrics, per_eval_p5 = compute_all_metrics(test_rows, predictions, judgements, catalog_by_id, timings)
    with open(os.path.join(args.run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 5. Subgroup metrics & failure cases & paired CI (P5-05, P5-07)
    subgroup_rows = []
    for grp_col in ("catalog_membership", "gt_category", "gt_region"):
        vals = sorted({r.get(grp_col, "") for r in test_rows})
        for val in vals:
            sub_rows = [r for r in test_rows if r.get(grp_col, "") == val]
            sub_ids = {r["eval_id"] for r in sub_rows}
            sub_preds = [p for p in predictions if p["eval_id"] in sub_ids]
            sub_timings = [t for t in timings if t["eval_id"] in sub_ids]
            sub_m, _ = compute_all_metrics(sub_rows, sub_preds, judgements, catalog_by_id, sub_timings)
            for v_name, vm in sub_m.items():
                subgroup_rows.append({
                    "subgroup_type": grp_col,
                    "subgroup_value": val,
                    "variant": v_name,
                    "n": len(sub_rows),
                    "cat_top1": vm["category"]["top1"],
                    "strict_p5": vm["relevance"]["strict_p5"],
                    "id_r5": vm["identity"]["all_recall_at_5"],
                    "ood_false": vm["coverage_and_ood"]["ood_false_suggestion_rate"],
                })
    write_csv(
        os.path.join(args.run_dir, "subgroup_metrics.csv"),
        ["subgroup_type", "subgroup_value", "variant", "n", "cat_top1", "strict_p5", "id_r5", "ood_false"],
        subgroup_rows,
    )

    groups = [r.get("group_id") or r["eval_id"] for r in test_rows]
    ci_a0_a = paired_group_bootstrap_ci(groups, per_eval_p5["A0"], per_eval_p5["A"], n_boot=2000, seed=42)
    ci_a_b = paired_group_bootstrap_ci(groups, per_eval_p5["A"], per_eval_p5["B"], n_boot=2000, seed=42)
    paired_ci = {"A0_vs_A": ci_a0_a, "A_vs_B": ci_a_b}
    with open(os.path.join(args.run_dir, "paired_ci.json"), "w", encoding="utf-8") as f:
        json.dump(paired_ci, f, ensure_ascii=False, indent=2)

    # Failure cases extraction
    failure_rows = []
    for p in predictions:
        if p["variant"] not in ("A", "B"):
            continue
        eid = p["eval_id"]
        gt = test_by_id[eid]
        kpid = (gt.get("known_poi_id") or "").strip()
        gt_cat = (gt.get("gt_category") or "").strip()
        mem = (gt.get("catalog_membership") or "").strip()
        cands = p["candidates"]
        top1_name = cands[0]["name"] if cands else ""
        top1_cat = cands[0]["category"] if cands else ""
        cause = None
        if mem in ("non_place_ood", "out_of_catalog_foreign") and cands:
            cause = "OOD_FALSE_SUGGESTION"
        elif kpid and not any(c["poi_id"] == kpid for c in cands):
            cause = "EXACT_ID_MISS"
        elif gt_cat not in ("ood", "unknown", "") and top1_cat != gt_cat:
            cause = "CATEGORY_MISS"
        if cause:
            failure_rows.append({
                "eval_id": eid,
                "variant": p["variant"],
                "cause": cause,
                "gt_category": gt_cat,
                "known_poi_id": kpid,
                "top1_name": top1_name,
                "top1_cat": top1_cat,
                "scene_top1": p["scene_categories"][0]["label"] if p["scene_categories"] else "",
            })
    write_csv(
        os.path.join(args.run_dir, "failure_cases.csv"),
        ["eval_id", "variant", "cause", "gt_category", "known_poi_id", "top1_name", "top1_cat", "scene_top1"],
        failure_rows,
    )

    # OOD summary
    ood_summary = {
        v: {
            "ood_queries": m["counts"]["ood_queries"],
            "ood_false_suggestion_rate": m["coverage_and_ood"]["ood_false_suggestion_rate"],
            "suitable_coverage": m["coverage_and_ood"]["suitable_coverage"],
            "status_counts": m["counts"]["status_counts"],
        }
        for v, m in metrics.items()
    }
    with open(os.path.join(args.run_dir, "ood_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(ood_summary, f, ensure_ascii=False, indent=2)

    # Decision G5 (P5-08)
    decision = evaluate_g5_decision(metrics, ci_a_b, locked_test_count=len(test_rows), min_locked_test_count=150)
    with open(os.path.join(args.run_dir, "g5_decision.json"), "w", encoding="utf-8") as f:
        json.dump(decision, f, ensure_ascii=False, indent=2)

    print("[OK] P5 benchmark completed:", json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()
