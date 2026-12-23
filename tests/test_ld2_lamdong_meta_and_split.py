# ==============================================================================
# UNIT & DATA TESTS: Stage LD-2 (Lam Dong 3-Zone Metadata, Split & Colab Bundle)
# ==============================================================================

import json
import os
import sys
import tempfile
import unittest
import zipfile

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.region_config import load_region_config
from training.collect_lamdong_meta import build_lamdong_crawl_cells
from training.hcmc_meta_utils import read_meta_csv
from training.split_hcmc_dataset import split_by_sequence_groups
from training.split_lamdong_dataset import extract_lamdong_hard20_exclusions


class TestLD2LamDongMetaAndSplit(unittest.TestCase):
    def test_multi_zone_crawl_cells_cover_all_zones_and_stay_within_mapillary_limit(self):
        cfg = load_region_config("lamdong", root_dir=root_dir)
        with open(os.path.join(root_dir, "configs", "places365", "lamdong_anchor_pois.json"), "r", encoding="utf-8") as f:
            anchors = json.load(f)["anchors"]
        groups = build_lamdong_crawl_cells(cfg, anchors=anchors, corridor_pois=anchors)

        self.assertGreater(len(groups["dalat_core"]), 100)
        self.assertGreater(len(groups["baoloc_core"]), 80)
        self.assertGreater(len(groups["ql20_corridor"]), 5)
        for s, w, n, e in groups["all"]:
            self.assertLessEqual((n - s) * (e - w), 0.009 + 1e-9)

    def test_split_by_sequence_groups_zero_leakage(self):
        rows = [
            {"record_uid": f"r_{i}", "source": "mapillary_v4", "source_image_id": f"id_{i}", "sequence_id": f"seq_{i // 3}", "lat": 11.94, "lon": 108.45, "image_url": f"https://example.com/{i}.jpg"}
            for i in range(60)
        ]
        tr, va, te, audit = split_by_sequence_groups(rows, train_ratio=0.85, val_ratio=0.075, test_ratio=0.075, seed=42)
        self.assertTrue(audit["leakage_clean"])
        self.assertEqual(audit["sequence_overlap_count"], 0)
        self.assertEqual(audit["record_uid_overlap_count"], 0)
        self.assertEqual(len(tr) + len(va) + len(te), 60)

    def test_real_lamdong_metadata_split_and_bundle_if_collected(self):
        meta_dir = os.path.join(root_dir, "training", "data_meta")
        audit_path = os.path.join(meta_dir, "lamdong_v3_split_audit.json")
        if not os.path.exists(audit_path):
            self.skipTest("Lam Dong LD-2 metadata collection/split not run yet")

        with open(audit_path, "r", encoding="utf-8") as f:
            audit = json.load(f)

        self.assertTrue(audit["leakage_clean"])
        self.assertEqual(audit["v3_split"]["sequence_overlap_count"], 0)
        self.assertEqual(audit["v3_split"]["record_uid_overlap_count"], 0)
        self.assertEqual(audit["geoclip_split"]["sequence_overlap_count"], 0)

        cov = audit["coverage"]
        self.assertGreater(cov["zone_counts"]["dalat_core"], 500)
        self.assertGreater(cov["zone_counts"]["baoloc_core"], 100)
        self.assertGreater(cov["zone_counts"]["ql20_corridor_and_outer"], 100)

        _, excl_urls, excl_seqs = extract_lamdong_hard20_exclusions(root_dir)
        for split_csv in ("lamdong_v3_train_meta.csv", "lamdong_v3_val_meta.csv", "lamdong_v3_test_meta.csv"):
            rows = read_meta_csv(os.path.join(meta_dir, split_csv))
            self.assertGreater(len(rows), 100)
            for r in rows:
                self.assertNotIn(r["image_url"].strip(), excl_urls)
                if r.get("sequence_id"):
                    self.assertNotIn(r["sequence_id"].strip(), excl_seqs)

        bundle_zip = os.path.join(root_dir, "training", "lamdong_v3_colab_bundle.zip")
        self.assertTrue(os.path.exists(bundle_zip))
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            names = set(zf.namelist())
            for req in (
                "configs/regions/lamdong.json",
                "configs/places365/lamdong_anchor_pois.json",
                "data/lamdong_v1/lamdong_osm_pois.jsonl",
                "training/data_meta/lamdong_v3_train_meta.csv",
                "training/data_meta/lamdong_anchor_urls.json",
            ):
                self.assertIn(req, names)
            self.assertFalse(any(n.lower().endswith((".jpg", ".jpeg", ".png")) for n in names))


if __name__ == "__main__":
    unittest.main()
