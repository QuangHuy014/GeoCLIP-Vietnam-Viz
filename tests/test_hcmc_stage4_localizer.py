import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.hcmc_localizer import (
    compute_weighted_centroid_and_spread,
    is_valid_landmark_poi,
    load_hcmc_combined_pois,
    snap_pois_around_point,
)


class TestHCMCStage4Localizer(unittest.TestCase):
    def test_load_combined_pois_includes_bridges_and_parks(self):
        osm_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        sub_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
        recs = load_hcmc_combined_pois(osm_path, sub_path)
        self.assertGreater(len(recs), 4000)
        names = {r["name"] for r in recs}
        self.assertIn("Cầu Kinh Thanh Đa", names)
        self.assertIn("Công viên Gia Định", names)
        self.assertIn("Hồ Con Rùa", names)

    def test_weighted_centroid_and_spread_math(self):
        # Tight cluster near Cau Kinh Thanh Da
        c_lat, c_lon, spread_tight = compute_weighted_centroid_and_spread(
            [(10.8152, 106.7185), (10.8155, 106.7188), (10.8149, 106.7182)],
            [0.85, 0.80, 0.78],
        )
        self.assertAlmostEqual(c_lat, 10.8152, places=3)
        self.assertAlmostEqual(c_lon, 106.7185, places=3)
        self.assertLess(spread_tight, 0.2)

        # Dispersed hits across city -> spread > 5km
        _, _, spread_wide = compute_weighted_centroid_and_spread(
            [(10.8152, 106.7185), (10.7500, 106.6600)],
            [0.60, 0.59],
        )
        self.assertGreater(spread_wide, 5.0)

    def test_snap_pois_places365_boosts_bridge_over_cafe(self):
        pois = [
            {
                "poi_id": "cafe_1",
                "name": "Random Cafe",
                "name_norm": "random cafe",
                "category": "cafe",
                "category_raw": "Quán Cà phê",
                "lat": 10.8152,
                "lon": 106.7185,
                "source_dataset": "vietnam_landmarks_csv",
            },
            {
                "poi_id": "bridge_1",
                "name": "Cầu Kinh Thanh Đa",
                "name_norm": "cau kinh thanh da",
                "category": "landmark",
                "category_raw": "Cầu / Công trình giao thông",
                "lat": 10.8153,
                "lon": 106.7186,
                "source_dataset": "osm_overpass_hcmc",
            },
        ]
        coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in pois], dtype=np.float64))
        ranked = snap_pois_around_point(
            pred_lat=10.8152,
            pred_lon=106.7185,
            z_clip=torch.zeros(768),
            poi_records=pois,
            poi_coords_rad=coords_rad,
            clip_model=None,
            tokenizer=None,
            prompt_cfg=None,
            scene_compat={"informative": True, "scores": {"landmark": 0.9, "cafe": 0.05}},
            top_k=2,
        )
        self.assertEqual(ranked[0]["poi_id"], "bridge_1")

    def test_snap_pois_visual_anchor_boosts_notre_dame_over_neighbor(self):
        pois = [
            {
                "poi_id": "opera_1",
                "name": "Nhà hát Thành phố",
                "name_norm": "nha hat thanh pho",
                "category": "landmark",
                "category_raw": "Di tích",
                "lat": 10.7769,
                "lon": 106.7031,
                "source_dataset": "osm_overpass_hcmc",
            },
            {
                "poi_id": "nd_1",
                "name": "Nhà thờ Đức Bà",
                "name_norm": "nha tho duc ba",
                "category": "religious",
                "category_raw": "Di tích tôn giáo",
                "lat": 10.7798,
                "lon": 106.6990,
                "source_dataset": "vietnam_landmarks_csv",
            },
        ]
        coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in pois], dtype=np.float64))
        ranked = snap_pois_around_point(
            pred_lat=10.7775,
            pred_lon=106.7020,
            z_clip=torch.zeros(768),
            poi_records=pois,
            poi_coords_rad=coords_rad,
            clip_model=None,
            tokenizer=None,
            prompt_cfg=None,
            scene_compat={"informative": True, "scores": {"religious": 0.85, "landmark": 0.2}},
            top_k=2,
            visual_anchor_scores={"nd_1": 0.84, "opera_1": 0.52},
        )
        self.assertEqual(ranked[0]["poi_id"], "nd_1")
        self.assertIn("VISUAL_ANCHOR_MATCH", ranked[0]["reason_codes"])

    def test_filter_excludes_osm_alley_and_street_bridge_noise(self):
        osm_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        sub_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
        clean_recs = load_hcmc_combined_pois(osm_path, sub_path, exclude_street_bridge_noise=True)
        names = {r["name"] for r in clean_recs}
        for noise in ("Hẻm 311 Nguyễn Xí", "Nhánh B2", "Đường số 54"):
            self.assertNotIn(noise, names)
        for keep in ("Cầu Rạch Lăng", "Cầu Băng Ky", "Cầu Bình Lợi", "Cầu Công Lý"):
            self.assertIn(keep, names)
        self.assertTrue(is_valid_landmark_poi({"name": "Cầu vượt Hàng Xanh", "category_raw": "Cầu / Công trình giao thông", "category": "landmark"}))
        self.assertFalse(is_valid_landmark_poi({"name": "Phạm Văn Bạch", "category_raw": "Cầu / Công trình giao thông", "category": "landmark"}))

    def test_scene_mismatch_penalty_prefers_park_over_closer_restaurant(self):
        pois = [
            {
                "poi_id": "cafe_close",
                "name": "Hẻm Quán",
                "category": "cafe",
                "category_raw": "Quán ăn / Cà phê",
                "lat": 10.7423,
                "lon": 106.6288,
                "source_dataset": "vietnam_landmarks_csv",
            },
            {
                "poi_id": "park_bp",
                "name": "Công viên Bình Phú",
                "category": "park",
                "category_raw": "Công viên",
                "lat": 10.7427,
                "lon": 106.6322,
                "source_dataset": "osm_overpass_hcmc",
            },
        ]
        coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in pois], dtype=np.float64))
        ranked = snap_pois_around_point(
            pred_lat=10.7423,
            pred_lon=106.6288,  # right at Hẻm Quán, ~374m from Công viên Bình Phú
            z_clip=torch.zeros(768),
            poi_records=pois,
            poi_coords_rad=coords_rad,
            clip_model=None,
            tokenizer=None,
            prompt_cfg=None,
            scene_compat={"informative": True, "scores": {"park": 0.85, "cafe": 0.04}},
            top_k=2,
        )
        self.assertEqual(ranked[0]["poi_id"], "park_bp")
        self.assertEqual(ranked[0]["scene_match_level"], "MATCH")
        self.assertEqual(ranked[1]["scene_match_level"], "MISMATCH")
        self.assertIn("SCENE_MISMATCH_PENALTY", ranked[1]["reason_codes"])


if __name__ == "__main__":
    unittest.main()
