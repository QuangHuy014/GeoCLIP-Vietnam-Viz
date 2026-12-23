import csv
import json
import os
import sys
import unittest

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from tools.build_hcmc_hard20_eval import HARD20_SPECS, resolve_hard20_pois
from tools.build_hcmc_osm_pois import classify_osm_tags, parse_overpass_elements


class TestHCMCStageV3Setup(unittest.TestCase):
    def test_osm_parses_railway_bridge_and_cu_xa_chung_cu(self):
        bounds = {"lat_min": 10.69, "lat_max": 10.89, "lon_min": 106.59, "lon_max": 106.82}
        elements = [
            {
                "type": "way",
                "id": 9001,
                "center": {"lat": 10.8217, "lon": 106.6987},
                "tags": {"name": "Cầu Rạch Lăng", "bridge": "yes", "railway": "rail"},
            },
            {
                "type": "way",
                "id": 9002,
                "center": {"lat": 10.8171, "lon": 106.7170},
                "tags": {"name": "Cư xá Thanh Đa", "building": "yes", "addr:street": "Thanh Đa"},
            },
            {
                "type": "way",
                "id": 9003,
                "center": {"lat": 10.8215, "lon": 106.7011},
                "tags": {"name": "Chung cư Cửu Long", "building": "yes"},
            },
        ]
        recs = parse_overpass_elements(elements, bounds=bounds)
        self.assertEqual(len(recs), 3)
        by_name = {r["name"]: r for r in recs}
        self.assertEqual(by_name["Cầu Rạch Lăng"]["category"], "landmark")
        self.assertEqual(by_name["Cư xá Thanh Đa"]["category"], "architecture")
        self.assertEqual(by_name["Cư xá Thanh Đa"]["street_norm"], "thanh da")
        self.assertEqual(by_name["Chung cư Cửu Long"]["category"], "architecture")

    def test_all_20_hard20_locations_present_in_hcmc_catalog(self):
        osm_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        sub_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
        pois = load_hcmc_combined_pois(osm_path, sub_path)
        resolved = resolve_hard20_pois(pois)
        self.assertEqual(len(resolved), 20)
        self.assertEqual(len(HARD20_SPECS), 20)

    def test_benchmark_b_plan_and_manifest_integrity(self):
        plan_path = os.path.join(root_dir, "configs", "places365", "eval_query_plan_hcmc_hard20.json")
        manifest_path = os.path.join(root_dir, "docs", "places365", "eval_manifest_hcmc_hard20.csv")
        img_root = os.path.abspath(os.path.join(root_dir, "..", "eval_images", "hcmc_hard20_eval"))
        self.assertTrue(os.path.exists(plan_path))
        self.assertTrue(os.path.exists(manifest_path))

        with open(plan_path, "r", encoding="utf-8") as f:
            plan = json.load(f)
        self.assertEqual(plan["total_locations"], 20)

        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({int(r["hard20_idx"]) for r in rows}), 20)
        self.assertEqual(len({r["sha256"] for r in rows}), 40)
        for r in rows:
            self.assertIn(r["has_readable_text"], ("true", "false"))
            self.assertTrue(os.path.exists(os.path.join(img_root, r["file_reference"])))


if __name__ == "__main__":
    unittest.main()
