import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.image_input import InvalidImageError, decode_image_bytes
from src.evaluation.poi_v2_benchmark import (
    compute_dhash,
    hamming_hex,
    load_manifest_csv,
)
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService


def build_p6_holdout_manifest(root_dir: Path, holdout_dir: Path) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    attr_path = holdout_dir / "attributions.csv"
    if not attr_path.exists():
        raise FileNotFoundError(f"Missing holdout attributions.csv: {attr_path}")

    existing_sha = set()
    existing_dhash: List[Tuple[str, str]] = []
    existing_groups = set()
    existing_pois = set()
    v1_eval_root = root_dir.parent / "eval_images" / "v1_wikimedia"

    for split_name, fname in (("dev", "eval_manifest_dev.csv"), ("test", "eval_manifest_test.csv")):
        rows = load_manifest_csv(str(root_dir / "docs" / "places365" / fname))
        for r in rows:
            if r.get("group_id"):
                existing_groups.add(r["group_id"])
            if r.get("known_poi_id"):
                existing_pois.add(r["known_poi_id"])
            p = v1_eval_root / r["file_reference"]
            if p.exists():
                b = p.read_bytes()
                import hashlib
                existing_sha.add(hashlib.sha256(b).hexdigest())
                try:
                    existing_dhash.append((f"{split_name}:{r['eval_id']}", compute_dhash(decode_image_bytes(b))))
                except InvalidImageError:
                    pass

    manifest_rows: List[Dict[str, str]] = []
    sha_collisions = []
    dhash_collisions = []
    group_collisions = []
    poi_collisions = []

    with open(attr_path, "r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f), start=1):
            img_path = holdout_dir / row["file_rel"]
            if not img_path.exists():
                continue
            eid = f"P6H_{idx:03d}"
            sha = row["sha256"]
            dh = row["dhash"]
            gid = row["group_id"]
            pid = row.get("known_poi_id") or ""

            if sha in existing_sha:
                sha_collisions.append(eid)
            for ref_id, ref_dh in existing_dhash:
                if hamming_hex(dh, ref_dh) <= 4:
                    dhash_collisions.append((eid, ref_id, hamming_hex(dh, ref_dh)))
            if gid in existing_groups:
                group_collisions.append((eid, gid))
            if pid and pid in existing_pois:
                poi_collisions.append((eid, pid))

            manifest_rows.append(
                {
                    "eval_id": eid,
                    "file_reference": row["file_rel"],
                    "group_id": gid,
                    "catalog_membership": row["catalog_membership"],
                    "known_poi_id": pid,
                    "recognizable": row["recognizable"],
                    "gt_category": row["gt_category"],
                    "gt_region": row["gt_region"],
                    "gt_lat": row["gt_lat"],
                    "gt_lon": row["gt_lon"],
                    "source_note": f"wikimedia:{row['license']}",
                }
            )

    manifest_path = root_dir / "docs" / "places365" / "eval_manifest_p6_holdout.csv"
    fields = [
        "eval_id", "file_reference", "group_id", "catalog_membership",
        "known_poi_id", "recognizable", "gt_category", "gt_region",
        "gt_lat", "gt_lon", "source_note",
    ]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest_rows)

    audit = {
        "holdout_count": len(manifest_rows),
        "sha_collisions": sha_collisions,
        "dhash_collisions_le_4": dhash_collisions,
        "group_collisions": group_collisions,
        "poi_collisions": poi_collisions,
        "disjoint_clean": (
            len(sha_collisions) == 0
            and len(dhash_collisions) == 0
            and len(group_collisions) == 0
            and len(poi_collisions) == 0
        ),
    }
    return manifest_rows, audit


def run_locked_p5_parity_check(root_dir: Path, svc_off: VietnamPOIRetrievalService) -> Dict[str, Any]:
    test_rows = load_manifest_csv(str(root_dir / "docs" / "places365" / "eval_manifest_test.csv"))
    frozen_path = root_dir / "runs" / "places365" / "p5_full_eval" / "frozen_eval_config.json"
    with open(frozen_path, "r", encoding="utf-8") as f:
        frozen_cfg = json.load(f)

    # Pick 20 stratified rows across buckets from locked test set (5 per bucket up to 20)
    buckets: defaultdict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in test_rows:
        buckets[r["catalog_membership"]].append(r)
    sample_rows: List[Dict[str, str]] = []
    for k in ("in_catalog", "ambiguous", "out_of_catalog_foreign", "non_place_ood"):
        sample_rows.extend(buckets[k][:5])
    selected_ids = {r["eval_id"] for r in sample_rows}

    # Stream baseline P5 predictions without loading entire 386 MB JSONL at once
    ref_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pred_jsonl = root_dir / "runs" / "places365" / "p5_full_eval" / "test_predictions.jsonl"
    with open(pred_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj["eval_id"] in selected_ids:
                ref_map[(obj["eval_id"], obj["variant"])] = {
                    "status": obj["status"],
                    "top5_ids": [c["poi_id"] for c in obj["candidates"][:5]],
                    "top5_scores": [c["ranking_score"] for c in obj["candidates"][:5]],
                }

    v1_eval_root = root_dir.parent / "eval_images" / "v1_wikimedia"
    orig_cfg = dict(svc_off.ranking_cfg)
    svc_off.ranking_cfg = {
        **orig_cfg,
        "w_geo": frozen_cfg["w_geo"],
        "w_text": frozen_cfg["w_text"],
        "rrf_k": frozen_cfg["rrf_k"],
        "places365_alpha": frozen_cfg["places365_alpha"],
        "abstention": frozen_cfg["abstention"],
        "neutral_categories": frozen_cfg.get("neutral_categories", ["unknown", "other"]),
    }

    total_checks = 0
    status_matches = 0
    top5_id_matches = 0
    max_score_diff = 0.0
    mismatches = []

    try:
        for row in sample_rows:
            eid = row["eval_id"]
            raw = (v1_eval_root / row["file_reference"]).read_bytes()
            for var in ("A0", "T", "A", "B"):
                res = svc_off.predict_bytes(raw, top_k=5, variant=var, include_diagnostics=False)
                cur_ids = [c["poi_id"] for c in res["candidates"][:5]]
                cur_scores = [c["ranking_score"] for c in res["candidates"][:5]]
                ref = ref_map[(eid, var)]
                total_checks += 1
                s_ok = res["status"] == ref["status"]
                id_ok = cur_ids == ref["top5_ids"]
                if s_ok:
                    status_matches += 1
                if id_ok:
                    top5_id_matches += 1
                for a, b in zip(cur_scores, ref["top5_scores"]):
                    max_score_diff = max(max_score_diff, abs(a - b))
                if not (s_ok and id_ok):
                    mismatches.append({"eval_id": eid, "variant": var, "cur": res["status"], "ref": ref["status"]})
    finally:
        svc_off.ranking_cfg = orig_cfg

    return {
        "sample_images": len(sample_rows),
        "total_variant_checks": total_checks,
        "status_exact_matches": status_matches,
        "top5_id_exact_matches": top5_id_matches,
        "max_top5_score_diff": round(max_score_diff, 8),
        "parity_pass": (status_matches == total_checks and top5_id_matches == total_checks),
        "mismatches": mismatches,
    }


def eval_holdout_mode(
    svc: VietnamPOIRetrievalService,
    holdout_rows: List[Dict[str, str]],
    holdout_dir: Path,
    parent_by_poi: Dict[str, str],
) -> Dict[str, Any]:
    results = []
    for row in holdout_rows:
        raw = (holdout_dir / row["file_reference"]).read_bytes()
        out = svc.predict_bytes(raw, top_k=5, variant="B", include_diagnostics=False)
        results.append((row, out))

    ood_rows = [(r, o) for r, o in results if r["catalog_membership"] in ("non_place_ood", "out_of_catalog_foreign")]
    suit_rows = [(r, o) for r, o in results if r["catalog_membership"] in ("in_catalog", "ambiguous")]
    in_cat_rows = [(r, o) for r, o in results if r["catalog_membership"] == "in_catalog"]

    ood_false_sugg = sum(1 for _, o in ood_rows if o["status"] != "UNKNOWN")
    suit_covered = sum(1 for _, o in suit_rows if o["status"] == "SUGGESTIONS_ONLY" and len(o["candidates"]) > 0)

    non_place_rows = [(r, o) for r, o in results if r["catalog_membership"] == "non_place_ood"]
    foreign_rows = [(r, o) for r, o in results if r["catalog_membership"] == "out_of_catalog_foreign"]
    non_place_false = sum(1 for _, o in non_place_rows if o["status"] != "UNKNOWN")
    foreign_false = sum(1 for _, o in foreign_rows if o["status"] != "UNKNOWN")

    cat_top1 = 0
    parent_top1 = 0
    exact_top5 = 0
    for r, o in in_cat_rows:
        cands = o["candidates"]
        if not cands:
            continue
        if r["gt_category"] and cands[0]["category"] == r["gt_category"]:
            cat_top1 += 1
        if r["gt_category"]:
            c_parent = parent_by_poi.get(cands[0]["category"], cands[0]["category"])
            gt_parent = parent_by_poi.get(r["gt_category"], r["gt_category"])
            if c_parent == gt_parent:
                parent_top1 += 1
        if r["known_poi_id"] and r["known_poi_id"] in [c["poi_id"] for c in cands[:5]]:
            exact_top5 += 1

    region_breakdown = {}
    by_reg: defaultdict[str, list] = defaultdict(list)
    for r, o in results:
        by_reg[r["gt_region"] or "UNRESOLVED"].append((r, o))
    for reg, pairs in sorted(by_reg.items()):
        region_breakdown[reg] = {
            "count": len(pairs),
            "suggestions_count": sum(1 for _, o in pairs if o["status"] == "SUGGESTIONS_ONLY"),
            "unknown_count": sum(1 for _, o in pairs if o["status"] == "UNKNOWN"),
        }

    per_item = []
    for r, o in results:
        top1 = o["candidates"][0] if o["candidates"] else None
        per_item.append(
            {
                "eval_id": r["eval_id"],
                "membership": r["catalog_membership"],
                "gt_region": r["gt_region"],
                "status": o["status"],
                "warnings": o["warnings"],
                "top1_name": top1["name"] if top1 else "NONE",
                "top1_category": top1["category"] if top1 else "",
            }
        )

    return {
        "total": len(results),
        "suitable_total": len(suit_rows),
        "suitable_covered": suit_covered,
        "suitable_coverage": round(suit_covered / max(1, len(suit_rows)), 4),
        "ood_total": len(ood_rows),
        "ood_rejected": len(ood_rows) - ood_false_sugg,
        "ood_false_suggestion_rate": round(ood_false_sugg / max(1, len(ood_rows)), 4),
        "non_place_ood_false_rate": round(non_place_false / max(1, len(non_place_rows)), 4),
        "foreign_ood_false_rate": round(foreign_false / max(1, len(foreign_rows)), 4),
        "in_catalog_total": len(in_cat_rows),
        "category_top1": round(cat_top1 / max(1, len(in_cat_rows)), 4),
        "parent_group_top1": round(parent_top1 / max(1, len(in_cat_rows)), 4),
        "exact_top5_hits": exact_top5,
        "region_breakdown": region_breakdown,
        "per_item": per_item,
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    holdout_dir = ROOT.parent / "eval_images" / "p6_holdout_wikimedia"
    holdout_rows, audit = build_p6_holdout_manifest(ROOT, holdout_dir)
    if not audit["disjoint_clean"]:
        raise RuntimeError(f"P6 holdout leaked into dev/test! Audit: {audit}")

    with open(ROOT / "configs" / "places365" / "poi_taxonomy.json", "r", encoding="utf-8") as f:
        tax = json.load(f)
    parent_by_poi = tax.get("parent_group_by_category", {})

    svc_off = VietnamPOIRetrievalService(
        root_dir=str(ROOT),
        catalog_version="v2_8a77f63ed007",
        variant="B",
        offline=True,
        verify_checksums=False,
        enable_ood_guard_2a=False,
    )
    parity = run_locked_p5_parity_check(ROOT, svc_off)

    svc_on = VietnamPOIRetrievalService(
        root_dir=str(ROOT),
        catalog_version="v2_8a77f63ed007",
        variant="B",
        offline=True,
        verify_checksums=True,
        enable_ood_guard_2a=True,
    )

    # Evaluate Holdout with BOTH OOD Guard 2A OFF (baseline P4/P5 abstention) vs ON (P6 + OOD Guard 2A)
    res_off_p4 = eval_holdout_mode(svc_off, holdout_rows, holdout_dir, parent_by_poi)

    # Also test OFF with P5 frozen_eval_config thresholds (0.20 / 0.24) for fair comparison
    with open(ROOT / "runs" / "places365" / "p5_full_eval" / "frozen_eval_config.json", "r", encoding="utf-8") as f:
        frozen_cfg = json.load(f)
    orig_off_cfg = dict(svc_off.ranking_cfg)
    svc_off.ranking_cfg = {**orig_off_cfg, "places365_alpha": frozen_cfg["places365_alpha"], "abstention": frozen_cfg["abstention"]}
    res_off_p5 = eval_holdout_mode(svc_off, holdout_rows, holdout_dir, parent_by_poi)
    svc_off.ranking_cfg = orig_off_cfg

    res_on_default = eval_holdout_mode(svc_on, holdout_rows, holdout_dir, parent_by_poi)

    docs_dir = ROOT / "docs" / "places365"
    reg_payload = {
        "p5_locked_parity": parity,
        "p6_holdout_disjoint_audit": audit,
        "holdout_ood_guard_off_p4_cfg": {k: v for k, v in res_off_p4.items() if k != "per_item"},
        "holdout_ood_guard_off_p5_cfg": {k: v for k, v in res_off_p5.items() if k != "per_item"},
        "holdout_ood_guard_2a_on": {k: v for k, v in res_on_default.items() if k != "per_item"},
    }
    with open(docs_dir / "p6_regression.json", "w", encoding="utf-8") as f:
        json.dump(reg_payload, f, ensure_ascii=False, indent=2)

    lines = [
        "# P6-05: Regression Parity & Disjoint Multi-Region Holdout Report",
        "",
        "## 1. Disjointness & Leakage Audit (vs `dev=58` and `locked_test=152`)",
        f"- **Fresh P6 holdout images collected:** `{audit['holdout_count']}` (`../eval_images/p6_holdout_wikimedia`)",
        f"- **SHA256 collisions:** `{len(audit['sha_collisions'])}` | **dHash (<=4) collisions:** `{len(audit['dhash_collisions_le_4'])}`",
        f"- **Group ID collisions:** `{len(audit['group_collisions'])}` | **POI ID collisions:** `{len(audit['poi_collisions'])}`",
        f"- **Disjoint & clean (`disjoint_clean`):** **{'PASS' if audit['disjoint_clean'] else 'FAIL'}**",
        "",
        "## 2. Locked P5 Regression Parity (`enable_ood_guard_2a=False`, `frozen_eval_config.json`)",
        f"- **Sampled locked test images:** `{parity['sample_images']}` across all 4 buckets (`{parity['total_variant_checks']}` predictions across `A0/T/A/B`)",
        f"- **Status exact matches:** `{parity['status_exact_matches']}/{parity['total_variant_checks']}`",
        f"- **Top-5 POI ID order exact matches:** `{parity['top5_id_exact_matches']}/{parity['total_variant_checks']}`",
        f"- **Max Top-5 score diff:** `{parity['max_top5_score_diff']}` -> **{'PASS' if parity['parity_pass'] else 'FAIL'}**",
        "",
        "## 3. Fresh Holdout Evaluation: `OOD Guard 2A` OFF vs ON",
        "| Mode | Suitable Coverage | OOD False-Suggestion Rate | Non-Place False Rate | Foreign Landmark False Rate | Cat@1 (`in_catalog`) | Parent@1 (`in_catalog`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `OOD Guard OFF` (P4 defaults `0.05/0.14`) | {res_off_p4['suitable_coverage']:.1%} ({res_off_p4['suitable_covered']}/{res_off_p4['suitable_total']}) | {res_off_p4['ood_false_suggestion_rate']:.1%} | {res_off_p4['non_place_ood_false_rate']:.1%} | {res_off_p4['foreign_ood_false_rate']:.1%} | {res_off_p4['category_top1']:.1%} | {res_off_p4['parent_group_top1']:.1%} |",
        f"| `OOD Guard OFF` (P5 `0.20/0.24`) | {res_off_p5['suitable_coverage']:.1%} ({res_off_p5['suitable_covered']}/{res_off_p5['suitable_total']}) | {res_off_p5['ood_false_suggestion_rate']:.1%} | {res_off_p5['non_place_ood_false_rate']:.1%} | {res_off_p5['foreign_ood_false_rate']:.1%} | {res_off_p5['category_top1']:.1%} | {res_off_p5['parent_group_top1']:.1%} |",
        f"| **`OOD Guard 2A ON` (P6)** | **{res_on_default['suitable_coverage']:.1%} ({res_on_default['suitable_covered']}/{res_on_default['suitable_total']})** | **{res_on_default['ood_false_suggestion_rate']:.1%}** | **{res_on_default['non_place_ood_false_rate']:.1%}** | **{res_on_default['foreign_ood_false_rate']:.1%}** | **{res_on_default['category_top1']:.1%}** | **{res_on_default['parent_group_top1']:.1%}** |",
        "",
        "## 4. Regional & Bucket Breakdown (`OOD Guard 2A ON`)",
        "| Bucket / Region | Images | `SUGGESTIONS_ONLY` | `UNKNOWN` |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for reg, info in res_on_default["region_breakdown"].items():
        lines.append(f"| `{reg}` | {info['count']} | {info['suggestions_count']} | {info['unknown_count']} |")

    lines.extend([
        "",
        "## 5. Per-Image Holdout Trace (`OOD Guard 2A ON`)",
        "| Eval ID | Membership | Region | Status | Warnings | Top-1 POI |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for item in res_on_default["per_item"]:
        warns = ", ".join(item["warnings"])
        lines.append(f"| {item['eval_id']} | {item['membership']} | {item['gt_region']} | {item['status']} | `{warns}` | {item['top1_name']} |")

    with open(docs_dir / "p6_region_holdout.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"[P6-05] disjoint={audit['disjoint_clean']} (n={audit['holdout_count']}) | "
        f"parity={parity['top5_id_exact_matches']}/{parity['total_variant_checks']} | "
        f"OOD_2A: suit_cov={res_on_default['suitable_coverage']:.1%}, "
        f"ood_false={res_on_default['ood_false_suggestion_rate']:.1%} "
        f"(vs OFF_P5={res_off_p5['ood_false_suggestion_rate']:.1%})"
    )


if __name__ == "__main__":
    main()
