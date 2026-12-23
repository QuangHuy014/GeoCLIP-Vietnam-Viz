# ==============================================================================
# TOOL: Audit & Build Vietnam POI Catalog V2 (P2-V)
# RESPONSIBILITY: Run full audit on data/vietnam_landmarks.csv and emit deterministic snapshot
# ==============================================================================

import argparse
import csv
import json
import os
import sys
from collections import Counter

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from data_pipeline.poi_catalog_v2 import build_catalog_v2, sha256_file


def write_csv(path: str, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Audit and build Vietnam POI Catalog V2")
    parser.add_argument("--csv", default=os.path.join(root_dir, "data", "vietnam_landmarks.csv"))
    parser.add_argument("--taxonomy", default=os.path.join(root_dir, "configs", "places365", "poi_taxonomy.json"))
    parser.add_argument("--admin-aliases", default=os.path.join(root_dir, "configs", "places365", "admin_aliases.json"))
    parser.add_argument("--geojson", default=os.path.join(root_dir, "data", "hotosm_vnm_points_of_interest_points_geojson.geojson"))
    parser.add_argument("--out-data-dir", default=os.path.join(root_dir, "data", "poi_v2"))
    parser.add_argument("--out-docs-dir", default=os.path.join(root_dir, "docs", "places365"))
    parser.add_argument("--no-geojson-match", action="store_true")
    args = parser.parse_args()

    res = build_catalog_v2(
        csv_path=args.csv,
        taxonomy_path=args.taxonomy,
        admin_aliases_path=args.admin_aliases,
        geojson_path=args.geojson,
        match_geojson=not args.no_geojson_match,
    )

    version = res["catalog_version"]
    snap_dir = os.path.join(args.out_data_dir, version)
    os.makedirs(snap_dir, exist_ok=True)
    os.makedirs(args.out_docs_dir, exist_ok=True)

    # 1. Write catalog.jsonl
    catalog_jsonl_path = os.path.join(snap_dir, "catalog.jsonl")
    with open(catalog_jsonl_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in res["active_records"]:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    # 2. Write row_audit.csv (both in snapshot and docs)
    row_audit_rows = [
        {
            "source_row_id": r["source_row_id"],
            "poi_id": r["poi_id"],
            "record_status": r["record_status"],
            "reason_codes": "|".join(r["reason_codes"]),
            "category_raw": r["category_raw"],
            "category": r["category"],
            "admin_status": r["admin_status"],
            "description_kind": r["description_kind"],
        }
        for r in res["all_records"]
    ]
    audit_fields = [
        "source_row_id", "poi_id", "record_status", "reason_codes",
        "category_raw", "category", "admin_status", "description_kind",
    ]
    snap_row_audit_path = os.path.join(snap_dir, "row_audit.csv")
    docs_row_audit_path = os.path.join(args.out_docs_dir, "row_audit.csv")
    write_csv(snap_row_audit_path, audit_fields, row_audit_rows)
    write_csv(docs_row_audit_path, audit_fields, row_audit_rows)

    # 3. Write dedup_review.csv
    dedup_fields = ["name_norm", "poi_id_a", "poi_id_b", "cat_a", "cat_b", "dist_m", "decision"]
    write_csv(os.path.join(args.out_docs_dir, "dedup_review.csv"), dedup_fields, res["dedup_review_rows"])

    # 4. Write source_match_report.csv
    match_fields = ["source_row_id", "poi_id", "name", "match_status", "osm_type", "osm_id", "dist_m", "address_attached"]
    write_csv(os.path.join(args.out_docs_dir, "source_match_report.csv"), match_fields, res["source_match_rows"])

    # 5. Category audit & Description audit & Admin resolution report
    status_counts = Counter(r["record_status"] for r in res["all_records"])
    cat_counts = Counter((r["category_raw"], r["category"], r["category_group"]) for r in res["all_records"])
    cat_audit_rows = [
        {
            "category_raw": k[0],
            "category": k[1],
            "category_group": k[2],
            "count": v,
        }
        for k, v in sorted(cat_counts.items(), key=lambda x: -x[1])
    ]
    write_csv(
        os.path.join(args.out_docs_dir, "category_audit.csv"),
        ["category_raw", "category", "category_group", "count"],
        cat_audit_rows,
    )

    desc_counts = Counter(r["description_kind"] for r in res["all_records"])
    with open(os.path.join(args.out_docs_dir, "description_audit.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_rows": res["input_rows"],
                "description_kind_counts": dict(desc_counts),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    admin_counts = Counter(r["admin_status"] for r in res["all_records"])
    prov_counts = Counter(r["province"] for r in res["all_records"] if r["province"] is not None)
    with open(os.path.join(args.out_docs_dir, "admin_resolution_report.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "admin_version": res["admin_version"],
                "total_rows": res["input_rows"],
                "admin_status_counts": dict(admin_counts),
                "resolved_province_distribution": dict(prov_counts.most_common()),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 6. Raw catalog audit + manifest
    match_status_counts = Counter(r["match_status"] for r in res["source_match_rows"])
    raw_audit = {
        "input_csv_path": os.path.relpath(args.csv, root_dir).replace("\\", "/"),
        "input_csv_sha256": sha256_file(args.csv),
        "input_rows": res["input_rows"],
        "record_status_counts": dict(status_counts),
        "accounted_total": sum(status_counts.values()),
        "active_unique_poi_ids": len({r["poi_id"] for r in res["active_records"]}),
        "near_duplicate_pairs_under_15m": len(res["dedup_review_rows"]),
        "geojson_total_features": res["geojson_total_features"],
        "geojson_match_counts": dict(match_status_counts),
        "catalog_version": version,
    }
    with open(os.path.join(args.out_docs_dir, "raw_catalog_audit.json"), "w", encoding="utf-8") as f:
        json.dump(raw_audit, f, ensure_ascii=False, indent=2)

    manifest = {
        "catalog_version": version,
        "catalog_content_sha256": res["catalog_content_sha256"],
        "source_csv_sha256": raw_audit["input_csv_sha256"],
        "taxonomy_version": res["taxonomy_version"],
        "admin_version": res["admin_version"],
        "input_rows": res["input_rows"],
        "active_rows": status_counts.get("ACTIVE", 0),
        "excluded_rows": status_counts.get("EXCLUDED_DUPLICATE", 0) + status_counts.get("EXCLUDED_OUT_OF_SCOPE", 0),
        "quarantined_rows": status_counts.get("QUARANTINED", 0),
        "artifacts": {
            "catalog.jsonl": sha256_file(catalog_jsonl_path),
            "row_audit.csv": sha256_file(snap_row_audit_path),
        },
        "license_and_provenance": {
            "primary_catalog": "data/vietnam_landmarks.csv (internal capstone dataset)",
            "optional_enrichment": "HOTOSM Vietnam Points of Interest (OpenStreetMap ODbL attribution required when displaying OSM-matched fields)",
        },
    }
    with open(os.path.join(snap_dir, "catalog_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[OK] Catalog V2 built: {version}")
    print(f"     Input={res['input_rows']} | Active={manifest['active_rows']} | Excluded={manifest['excluded_rows']} | Quarantined={manifest['quarantined_rows']}")
    print(f"     Snapshot dir: {snap_dir}")
    print(f"     GeoJSON matches: {dict(match_status_counts)}")
    print(f"     Near-dup pairs (<=15m): {len(res['dedup_review_rows'])}")


if __name__ == "__main__":
    main()
