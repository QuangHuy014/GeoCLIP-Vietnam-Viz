# ==============================================================================
# TOOL: Build P5 Dev/Test Manifests & Verify Zero Leakage (P5 Task 3)
# RESPONSIBILITY: Group-stratified split into eval_manifest_dev.csv & eval_manifest_test.csv
# ==============================================================================

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.evaluation.poi_v2_benchmark import audit_manifests

MANIFEST_FIELDS = [
    "eval_id", "file_reference", "group_id", "catalog_membership",
    "known_poi_id", "recognizable", "gt_category", "gt_region",
    "gt_lat", "gt_lon", "source_note",
]

DEFAULT_TEST_QUOTAS = {
    "in_catalog": 70,
    "ambiguous": 40,
    "out_of_catalog_foreign": 20,
    "non_place_ood": 20,
}


def load_catalog_by_id(catalog_jsonl: str) -> Dict[str, Dict[str, Any]]:
    by_id = {}
    with open(catalog_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_id[r["poi_id"]] = r
    return by_id


def build_group_stratified_splits(
    attr_rows: List[Dict[str, str]],
    catalog_by_id: Dict[str, Dict[str, Any]],
    test_quotas: Dict[str, int] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    quotas = test_quotas or dict(DEFAULT_TEST_QUOTAS)
    rng = random.Random(seed)

    # Validate known_poi_id and group atomically by (catalog_membership, group_id)
    # Also ensure identical known_poi_id never spans different group_ids
    poi_to_group: Dict[str, str] = {}
    buckets_by_mem: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))

    for row in attr_rows:
        kpid = (row.get("known_poi_id") or "").strip()
        gid = (row.get("group_id") or "").strip() or row["image_uid"]
        if kpid:
            if kpid not in catalog_by_id:
                raise ValueError(f"Unknown known_poi_id in attributions: {kpid}")
            if kpid in poi_to_group and poi_to_group[kpid] != gid:
                gid = poi_to_group[kpid]
            else:
                poi_to_group[kpid] = gid
        mem = row["catalog_membership"]
        buckets_by_mem[mem][gid].append(row)

    dev_raw: List[Dict[str, str]] = []
    test_raw: List[Dict[str, str]] = []

    for mem, grp_map in sorted(buckets_by_mem.items()):
        groups = list(grp_map.values())
        rng.shuffle(groups)
        target_test = quotas.get(mem, int(round(0.7 * sum(len(g) for g in groups))))

        # Respect explicit preferred_split if set
        forced_test = [g for g in groups if g[0].get("preferred_split") == "test"]
        forced_dev = [g for g in groups if g[0].get("preferred_split") == "dev"]
        auto_groups = [g for g in groups if g[0].get("preferred_split") not in ("test", "dev")]

        mem_test: List[Dict[str, str]] = [r for g in forced_test for r in g]
        mem_dev: List[Dict[str, str]] = [r for g in forced_dev for r in g]

        for g in auto_groups:
            if len(mem_test) < target_test:
                mem_test.extend(g)
            else:
                mem_dev.extend(g)

        test_raw.extend(mem_test)
        dev_raw.extend(mem_dev)

    def _to_manifest(rows: List[Dict[str, str]], prefix: str) -> List[Dict[str, str]]:
        out = []
        for idx, r in enumerate(rows):
            out.append({
                "eval_id": f"{prefix}_{idx + 1:03d}",
                "file_reference": r["file_rel"],
                "group_id": r["group_id"],
                "catalog_membership": r["catalog_membership"],
                "known_poi_id": r.get("known_poi_id", ""),
                "recognizable": r.get("recognizable", "false"),
                "gt_category": r.get("gt_category", ""),
                "gt_region": r.get("gt_region", "UNRESOLVED"),
                "gt_lat": r.get("gt_lat", ""),
                "gt_lon": r.get("gt_lon", ""),
                "source_note": f"wikimedia:{r.get('license', '')}",
            })
        return out

    return _to_manifest(dev_raw, "DEV"), _to_manifest(test_raw, "TST")


def write_manifest_csv(path: str, rows: List[Dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Build leakage-free P5 dev/test manifests")
    parser.add_argument("--images-dir", default=os.path.abspath(os.path.join(root_dir, "..", "eval_images", "v1_wikimedia")))
    parser.add_argument("--catalog", default=os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007", "catalog.jsonl"))
    parser.add_argument("--dev-out", default=os.path.join(root_dir, "docs", "places365", "eval_manifest_dev.csv"))
    parser.add_argument("--test-out", default=os.path.join(root_dir, "docs", "places365", "eval_manifest_test.csv"))
    parser.add_argument("--card-out", default=os.path.join(root_dir, "docs", "places365", "eval_dataset_card.md"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    attr_path = os.path.join(args.images_dir, "attributions.csv")
    with open(attr_path, "r", encoding="utf-8") as f:
        attr_rows = list(csv.DictReader(f))

    catalog_by_id = load_catalog_by_id(args.catalog)
    dev_rows, test_rows = build_group_stratified_splits(attr_rows, catalog_by_id, seed=args.seed)

    audit = audit_manifests(dev_rows, test_rows, catalog_by_id, args.images_dir)
    if not audit["leakage_clean"]:
        raise RuntimeError(f"Split audit failed leakage_clean: {json.dumps(audit, ensure_ascii=False)}")

    write_manifest_csv(args.dev_out, dev_rows)
    write_manifest_csv(args.test_out, test_rows)

    lic_counts = Counter(r.get("license", "") for r in attr_rows)
    card = [
        "# P5 Evaluation Dataset Card (`v1_wikimedia`)",
        "",
        f"- **External Storage Directory:** `{args.images_dir}` (outside `source/`, NOT indexed or committed)",
        f"- **Total Clean Images:** `{len(attr_rows)}` (`dev={len(dev_rows)}`, `locked_test={len(test_rows)}`)",
        f"- **Leakage Audit (`audit_manifests`):** `leakage_clean = {audit['leakage_clean']}` (0 exact duplicates, 0 cross-split dHash near-duplicates, 0 group/POI overlaps)",
        "",
        "## Split Breakdown",
        f"- **Dev Membership:** `{audit['membership_counts'].get('dev', {})}`",
        f"- **Locked Test Membership:** `{audit['membership_counts'].get('test', {})}`",
        f"- **Locked Test Categories:** `{audit['category_counts'].get('test', {})}`",
        f"- **Locked Test Regions:** `{audit['region_counts'].get('test', {})}`",
        "",
        "## Licenses (Wikimedia Commons)",
    ]
    for lic, cnt in lic_counts.most_common():
        card.append(f"- `{lic}`: {cnt} images")
    with open(args.card_out, "w", encoding="utf-8") as f:
        f.write("\n".join(card) + "\n")

    print(f"[OK] Built Dev={len(dev_rows)} & Test={len(test_rows)} manifests (leakage_clean={audit['leakage_clean']})")


if __name__ == "__main__":
    main()
