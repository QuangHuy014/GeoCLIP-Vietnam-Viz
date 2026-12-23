# ==============================================================================
# UNIT & INTEGRATION TESTS: P2-V Catalog V2 & Audit
# ==============================================================================

import json
import os
import sys
import tempfile
import unittest

import pandas as pd

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from data_pipeline.poi_catalog_v2 import (
    build_catalog_v2,
    classify_description,
    is_valid_coordinate,
    load_json,
    make_deterministic_poi_id,
)

TAXONOMY_PATH = os.path.join(root_dir, "configs", "places365", "poi_taxonomy.json")
ADMIN_PATH = os.path.join(root_dir, "configs", "places365", "admin_aliases.json")
CSV_PATH = os.path.join(root_dir, "data", "vietnam_landmarks.csv")


class TestPOICatalogV2(unittest.TestCase):
    def test_taxonomy_covers_all_48_csv_categories(self):
        taxonomy = load_json(TAXONOMY_PATH)["mappings"]
        df = pd.read_csv(CSV_PATH, encoding="utf-8")
        csv_cats = set(df["CATEGORY"].astype(str).str.strip().unique())
        self.assertEqual(len(csv_cats), 48)
        missing = csv_cats - set(taxonomy.keys())
        self.assertEqual(missing, set(), f"Unmapped categories: {missing}")

    def test_invalid_coordinates_and_zero_zero(self):
        self.assertEqual(is_valid_coordinate(0.0, 0.0)[0], False)
        self.assertEqual(is_valid_coordinate(float("nan"), 106.0)[0], False)
        self.assertEqual(is_valid_coordinate(95.0, 106.0)[0], False)
        self.assertEqual(is_valid_coordinate(10.77, 106.70)[0], True)

    def test_description_classification(self):
        self.assertEqual(
            classify_description("Nhà hàng ẩm thực tại Việt Nam", "Nhà hàng ẩm thực"),
            "GENERIC_TEMPLATE",
        )
        self.assertEqual(
            classify_description("Tòa nhà cao nhất Việt Nam tại quận Bình Thạnh", "Tòa nhà chọc trời"),
            "DESCRIPTIVE",
        )
        self.assertEqual(classify_description("", "Nhà hàng ẩm thực"), "MISSING")

    def test_order_shuffle_deterministic_and_same_brand_kept(self):
        rows = [
            {
                "NAME": "Highlands Coffee",
                "CATEGORY": "Quán Cà phê / Check-in",
                "PROVINCE": "Việt Nam",
                "LAT": 10.7769,
                "LON": 106.7009,
                "DESCRIPTION": "Quán Cà phê / Check-in tại Việt Nam",
            },
            {
                "NAME": "Highlands Coffee",
                "CATEGORY": "Quán Cà phê / Check-in",
                "PROVINCE": "Ha Noi",
                "LAT": 21.0285,
                "LON": 105.8542,
                "DESCRIPTION": "Quán Cà phê / Check-in tại Hà Nội",
            },
            {
                "NAME": "Bad Coords Place",
                "CATEGORY": "Điểm du lịch",
                "PROVINCE": "Việt Nam",
                "LAT": 0.0,
                "LON": 0.0,
                "DESCRIPTION": "",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "c1.csv")
            p2 = os.path.join(tmp, "c2.csv")
            pd.DataFrame(rows).to_csv(p1, index=False, encoding="utf-8")
            pd.DataFrame(list(reversed(rows))).to_csv(p2, index=False, encoding="utf-8")

            r1 = build_catalog_v2(p1, TAXONOMY_PATH, ADMIN_PATH, match_geojson=False)
            r2 = build_catalog_v2(p2, TAXONOMY_PATH, ADMIN_PATH, match_geojson=False)

            self.assertEqual(r1["catalog_version"], r2["catalog_version"])
            self.assertEqual(r1["catalog_content_sha256"], r2["catalog_content_sha256"])
            self.assertEqual(len(r1["active_records"]), 2)
            self.assertEqual(len(r1["all_records"]), 3)

            # Check admin resolution
            by_lat = {round(r["lat"], 4): r for r in r1["active_records"]}
            self.assertIsNone(by_lat[10.7769]["province"])
            self.assertEqual(by_lat[10.7769]["admin_status"], "UNRESOLVED")
            self.assertEqual(by_lat[21.0285]["province"], "Hà Nội")
            self.assertEqual(by_lat[21.0285]["admin_status"], "ALIAS_NORMALIZED")

    def test_vietnamese_unicode_id_stability(self):
        id_nfc = make_deterministic_poi_id("pho di bo nguyen hue", "Không gian công cộng", 10.774, 106.703)
        id_same = make_deterministic_poi_id("pho di bo nguyen hue", "Không gian công cộng", 10.774, 106.703)
        self.assertEqual(id_nfc, id_same)


if __name__ == "__main__":
    unittest.main()
