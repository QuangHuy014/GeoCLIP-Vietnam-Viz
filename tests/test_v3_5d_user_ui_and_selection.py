# ==============================================================================
# UNIT & SECURITY TESTS: Stage V3-5d (Clean Vietnamese Address, Anti-Leak &
#                          Top-5 Place Selection UX)
# ==============================================================================

import ast
import os
import re
import sys
import unittest
from typing import Any, Set

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.address_formatter import (
    OfflineDistrictResolver,
    format_poi_address_fields,
    normalize_address_text,
    normalize_hcmc_district,
)
from src.retrieval.hcmc_localizer import is_valid_landmark_poi, load_hcmc_combined_pois
from src.retrieval.public_response import (
    FORBIDDEN_INTERNAL_KEYS,
    PUBLIC_CANDIDATE_KEYS,
    PUBLIC_ROOT_KEYS,
    build_selected_place_payload,
    sanitize_public_response,
)
from src.viz.map_builder import create_hcmc_v3_map


def _collect_all_keys(obj: Any) -> Set[str]:
    keys: Set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


class TestV35dUserUIAndSelection(unittest.TestCase):
    def test_gate1_address_normalization_and_short_noise_filter(self):
        self.assertEqual(normalize_hcmc_district("District 1"), "Quận 1")
        self.assertEqual(normalize_hcmc_district("11"), "Quận 11")
        self.assertEqual(normalize_hcmc_district("Binh Thanh District"), "Quận Bình Thạnh")
        self.assertEqual(normalize_hcmc_district("Gò Vấp,"), "Quận Gò Vấp")
        self.assertEqual(normalize_hcmc_district("Gò Vấp district"), "Quận Gò Vấp")
        self.assertEqual(normalize_hcmc_district("Thu Duc City"), "TP. Thủ Đức")

        addr_en = normalize_address_text("District 1, Ho Chi Minh City", district_vn="Quận 1")
        self.assertEqual(addr_en, "Quận 1, TP. Hồ Chí Minh")

        # Short OSM noise filter
        self.assertFalse(is_valid_landmark_poi({
            "poi_id": "osm_fpt",
            "name": "fpt",
            "category": "landmark",
            "category_raw": "Di tích / Điểm tham quan",
            "source_dataset": "osm_overpass_hcmc",
        }))
        self.assertFalse(is_valid_landmark_poi({
            "poi_id": "osm_cau",
            "name": "Cầu",
            "category": "landmark",
            "category_raw": "Di tích / Điểm tham quan",
            "source_dataset": "osm_overpass_hcmc",
        }))
        self.assertTrue(is_valid_landmark_poi({
            "poi_id": "osm_239",
            "name": "Công viên 23 tháng 9",
            "category": "park",
            "category_raw": "Công viên",
            "source_dataset": "osm_overpass_hcmc",
        }))

        # Full coverage across all combined valid HCMC POIs
        osm_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        sub_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
        recs = load_hcmc_combined_pois(osm_path, sub_path, exclude_street_bridge_noise=True)
        self.assertGreater(len(recs), 5500)
        self.assertNotIn("fpt", {r["name"].strip().lower() for r in recs})

        resolver = OfflineDistrictResolver(recs)
        bad_english_re = re.compile(r"\bDistrict\s+\d+|\bHo Chi Minh City\b", re.IGNORECASE)
        for r in recs:
            fields = format_poi_address_fields(r, resolver=resolver)
            self.assertTrue(len(fields["address"].strip()) > 0, msg=f"Empty address for {r.get('poi_id')}")
            self.assertIsNone(bad_english_re.search(fields["address"]), msg=f"English leak in {fields['address']}")
            self.assertIsNone(bad_english_re.search(fields["district"]), msg=f"English leak in {fields['district']}")

    def test_gate2_public_sanitizer_strips_all_internal_fields_and_reason_codes(self):
        mock_raw = {
            "request_id": "req-123",
            "status": "CONFIRMED_VPR_MATCH",
            "scope": "hcmc_v3",
            "uncertainty": {"expected_error_meters": 220, "error_tier_label": "Street-Level (Hội tụ MegaLoc đa-sequence)"},
            "arbiter_decision": {"selected_branch": "MEGALOC_VPR_CONSENSUS", "reason": "secret formula"},
            "vpr_evidence": {"top1_sim": 0.48, "distinct_sequences": 3},
            "geoclip_evidence": {"top1_lat": 10.77, "top1_lon": 106.70},
            "ocr_evidence": {"clean_text": "CHO THI NGHE"},
            "ood_signals": {"clip_margin": 0.12},
            "scene_categories": [{"label": "market", "scene_score": 0.91}],
            "warnings": ["VPR_MULTI_SEQ_CONSENSUS"],
            "candidate_diversity_mode": "SINGLE_CONFIRMED_CENTER",
            "candidates": [
                {
                    "rank": 1,
                    "poi_id": "osm_1",
                    "name": "Công viên 23 tháng 9",
                    "category": "park",
                    "category_label": "Công viên",
                    "district": "District 1",
                    "province": "Ho Chi Minh City",
                    "address": "District 1, TP. Hồ Chí Minh",
                    "lat": 10.7691,
                    "lon": 106.6934,
                    "distance_to_pred_m": 0,
                    "hypothesis_id": "VA",
                    "hypothesis_sim": 0.864,
                    "scene_match_level": "NEUTRAL",
                    "combined_score": 1.3847,
                    "reason_codes": ["GEOCLIP_HCMC_LOCAL_PROXIMITY", "VISUAL_ANCHOR_MATCH", "SEMANTIC_NAME_MATCH"],
                    "map_url": "https://www.google.com/maps?q=10.769100,106.693400",
                }
            ],
        }

        pub = sanitize_public_response(mock_raw)
        self.assertEqual(set(pub.keys()), set(PUBLIC_ROOT_KEYS))
        self.assertEqual(pub["status_code"], "MATCHED")
        self.assertEqual(len(pub["candidates"]), 1)
        c0 = pub["candidates"][0]
        self.assertEqual(set(c0.keys()), set(PUBLIC_CANDIDATE_KEYS))
        self.assertEqual(c0["address"], "Quận 1, TP. Hồ Chí Minh")

        all_keys = _collect_all_keys(pub)
        leaked = all_keys.intersection(FORBIDDEN_INTERNAL_KEYS)
        self.assertEqual(leaked, set(), msg=f"Leaked internal keys: {leaked}")

        # Unknown / empty case
        unk_pub = sanitize_public_response({"request_id": "r2", "status": "UNKNOWN", "candidates": [], "ood_signals": {"x": 1}})
        self.assertEqual(unk_pub["status_code"], "NOT_FOUND")
        self.assertEqual(unk_pub["candidates"], [])
        self.assertIsNone(unk_pub["estimated_radius_text"])
        self.assertEqual(_collect_all_keys(unk_pub).intersection(FORBIDDEN_INTERNAL_KEYS), set())

    def test_gate3_selected_place_payload_and_folium_map_clean_and_highlight(self):
        cands = [
            {
                "rank": 1,
                "poi_id": "p1",
                "name": "Chợ Thị Nghè",
                "category_label": "Chợ truyền thống",
                "address": "Phan Văn Hân, Quận Bình Thạnh, TP. Hồ Chí Minh",
                "district": "Quận Bình Thạnh",
                "province": "TP. Hồ Chí Minh",
                "lat": 10.7921,
                "lon": 106.7051,
                "hypothesis_id": "C1",
                "hypothesis_sim": 0.412,
                "scene_match_level": "NEUTRAL",
                "distance_to_pred_m": 45,
                "reason_codes": ["GEOCLIP_HCMC_LOCAL_PROXIMITY"],
                "map_url": "https://www.google.com/maps?q=10.792100,106.705100",
            },
            {
                "rank": 2,
                "poi_id": "p2",
                "name": "Cầu Thị Nghè",
                "category_label": "Cầu / Công trình giao thông",
                "address": "Khu vực Quận Bình Thạnh, TP. Hồ Chí Minh",
                "district": "Quận Bình Thạnh",
                "province": "TP. Hồ Chí Minh",
                "lat": 10.7905,
                "lon": 106.7055,
                "map_url": "https://www.google.com/maps?q=10.790500,106.705500",
            },
        ]

        sel = build_selected_place_payload(cands[1], request_id="req-sel-1")
        self.assertEqual(sel["poi_id"], "p2")
        self.assertEqual(sel["selected_rank"], 2)
        self.assertEqual(sel["selection_source"], "user_top5_pick")
        self.assertEqual(_collect_all_keys(sel).intersection(FORBIDDEN_INTERNAL_KEYS), set())

        # User mode map (debug_mode=False, no ground_truth): no internal codes, highlights selected POI
        user_map = create_hcmc_v3_map(
            pred_center=(10.7921, 106.7051),
            candidates=cands,
            expected_error_meters=400,
            status="SUGGESTIONS",
            ground_truth=None,
            geoclip_center=(10.77, 106.69),
            selected_poi_id="p2",
            debug_mode=False,
        )
        html_user = user_map._repr_html_()
        self.assertIn("Chợ Thị Nghè", html_user)
        self.assertIn("ĐỊA ĐIỂM ĐÃ CHỌN", html_user)
        self.assertIn("darkgreen", html_user)
        for forbidden_txt in ("NEUTRAL", "Cách tâm cụm", "Ground Truth", "GeoCLIP đối chứng", "0.412", "GEOCLIP_HCMC"):
            self.assertNotIn(forbidden_txt, html_user)

        # User mode map WITH ground_truth: shows real distance comparison + green selected pin, still hides internal debug fields
        user_map_gt = create_hcmc_v3_map(
            pred_center=(10.7921, 106.7051),
            candidates=cands,
            expected_error_meters=400,
            status="SUGGESTIONS",
            ground_truth=(10.7906, 106.7056),
            geoclip_center=(10.77, 106.69),
            selected_poi_id="p2",
            debug_mode=False,
        )
        html_user_gt = user_map_gt._repr_html_()
        self.assertIn("Vị trí thực tế", html_user_gt)
        self.assertIn("Cách vị trí thực tế", html_user_gt)
        self.assertIn("ĐỊA ĐIỂM ĐÃ CHỌN", html_user_gt)
        for forbidden_txt in ("NEUTRAL", "Cách tâm cụm", "GeoCLIP đối chứng", "0.412", "GEOCLIP_HCMC"):
            self.assertNotIn(forbidden_txt, html_user_gt)

    def test_gate4_app_v2_test_syntax_and_user_selection_hooks(self):
        app_path = os.path.join(root_dir, "app_v2_test.py")
        with open(app_path, "r", encoding="utf-8") as f:
            src = f.read()
        ast.parse(src)
        for required in (
            "sanitize_public_response",
            "build_selected_place_payload",
            "Chế độ Kỹ thuật / Debug",
            "Chọn địa điểm này",
            "v35d_pred_cache",
            "selected_place_payload",
        ):
            self.assertIn(required, src)


if __name__ == "__main__":
    unittest.main()
