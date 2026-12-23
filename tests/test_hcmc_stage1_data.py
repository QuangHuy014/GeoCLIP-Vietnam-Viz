import json
import os
import sys
import unittest
from unittest.mock import patch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from tools.build_hcmc_osm_pois import classify_osm_tags, parse_overpass_elements
from training.collect_hcmc_mapillary_meta import collect_mapillary_metadata, parse_mapillary_item
from training.collect_hcmc_wikimedia_meta import is_valid_wiki_imageinfo
from training.hcmc_meta_utils import compute_balance_cell_id, generate_bbox_grid, spatial_balance_records
from training.split_hcmc_dataset import split_by_sequence_groups


class TestHCMCStage1Pipeline(unittest.TestCase):
    def test_bbox_grid_under_mapillary_limit(self):
        cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cells = generate_bbox_grid(
            cfg["bounds"],
            step_deg=cfg["mapillary"]["bbox_step_deg"],
            max_bbox_area_deg2=cfg["mapillary"]["max_bbox_area_deg2"],
        )
        self.assertGreater(len(cells), 50)
        for s, w, n, e in cells:
            area = (n - s) * (e - w)
            self.assertLess(area, 0.01)
            self.assertGreater(n, s)
            self.assertGreater(e, w)

    def test_osm_classification_and_spatial_dedup(self):
        bounds = {"lat_min": 10.69, "lat_max": 10.89, "lon_min": 106.59, "lon_max": 106.82}
        elements = [
            {
                "type": "way",
                "id": 1001,
                "center": {"lat": 10.8165, "lon": 106.7185},
                "tags": {"name": "Cầu Thanh Đa", "bridge": "yes", "highway": "secondary"},
            },
            {
                "type": "node",
                "id": 1002,
                "lat": 10.8166,
                "lon": 106.7186,
                "tags": {"name": "Cầu Thanh Đa", "man_made": "bridge"},
            },
            {
                "type": "way",
                "id": 2001,
                "center": {"lat": 10.8115, "lon": 106.6762},
                "tags": {"name": "Công viên Gia Định", "leisure": "park", "addr:district": "Gò Vấp"},
            },
            {
                "type": "node",
                "id": 3001,
                "lat": 10.95,  # outside bounds -> filtered out
                "lon": 106.70,
                "tags": {"name": "Outside Park", "leisure": "park"},
            },
        ]
        recs = parse_overpass_elements(elements, bounds=bounds, dedup_radius_m=80.0)
        self.assertEqual(len(recs), 2)
        cats = {r["name"]: r["category"] for r in recs}
        self.assertEqual(cats["Cầu Thanh Đa"], "landmark")
        self.assertEqual(cats["Công viên Gia Định"], "park")
        self.assertIsNotNone(classify_osm_tags({"name": "Chợ Bà Chiểu", "amenity": "marketplace"}))

    def test_mapillary_parser_rejects_pano_and_balances_cells(self):
        bounds = {"lat_min": 10.69, "lat_max": 10.89, "lon_min": 106.59, "lon_max": 106.82}
        pano = {
            "id": "111",
            "is_pano": True,
            "geometry": {"coordinates": [106.7, 10.8]},
            "thumb_1024_url": "https://example.com/pano.jpg",
        }
        self.assertIsNone(parse_mapillary_item(pano, bounds, reject_is_pano=True))

        recs = []
        for i in range(30):
            valid = {
                "id": f"img_{i}",
                "sequence": f"seq_{i % 5}",
                "is_pano": False,
                "computed_geometry": {"coordinates": [106.7185, 10.8165]},
                "compass_angle": (i * 45) % 360,
                "thumb_1024_url": f"https://example.com/{i}.jpg",
            }
            parsed = parse_mapillary_item(valid, bounds)
            self.assertIsNotNone(parsed)
            recs.append(parsed)

        balanced = spatial_balance_records(recs, max_per_cell=12, angle_bins=4, seed=42)
        self.assertEqual(len(balanced), 12)

    def test_mapillary_dry_run_no_token_required(self):
        cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
        res = collect_mapillary_metadata(cfg_path, out_dir=".", token=None, dry_run=True)
        self.assertTrue(res["dry_run"])
        self.assertGreater(res["total_grid_cells"], 50)

    def test_wikimedia_filter_blocks_maps_and_nonfree(self):
        allowed = {"cc0", "cc by-sa 4.0"}
        ok, _, _ = is_valid_wiki_imageinfo(
            "File:Gia Dinh Park.jpg",
            {
                "mime": "image/jpeg",
                "width": 1200,
                "height": 800,
                "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "NonFree": {"value": "false"}},
            },
            allowed,
        )
        self.assertTrue(ok)
        bad_map, _, _ = is_valid_wiki_imageinfo(
            "File:HCMC locator map.png",
            {
                "mime": "image/png",
                "width": 1200,
                "height": 800,
                "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "NonFree": {"value": "false"}},
            },
            allowed,
        )
        self.assertFalse(bad_map)

    def test_zero_sequence_leakage_split(self):
        rows = []
        for s_idx in range(30):
            for k in range(3):
                uid = f"u_{s_idx}_{k}"
                rows.append(
                    {
                        "record_uid": uid,
                        "source": "mapillary_v4",
                        "source_image_id": uid,
                        "sequence_id": f"seq_{s_idx}",
                        "lat": 10.77,
                        "lon": 106.70,
                        "image_url": f"https://example.com/{uid}.jpg",
                        "balance_cell_id": compute_balance_cell_id(10.77, 106.70),
                    }
                )
        tr, va, te, audit = split_by_sequence_groups(rows, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        self.assertTrue(audit["leakage_clean"])
        self.assertEqual(audit["sequence_overlap_count"], 0)
        self.assertEqual(audit["record_uid_overlap_count"], 0)
        self.assertEqual(len(tr) + len(va) + len(te), 90)


if __name__ == "__main__":
    unittest.main()
