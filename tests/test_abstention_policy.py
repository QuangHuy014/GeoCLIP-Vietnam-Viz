# ==============================================================================
# UNIT TESTS: Abstention & Evidence Policy (P4-08)
# ==============================================================================

import os
import sys
import unittest

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.abstention_policy import apply_abstention_policy
from src.retrieval.scene_fusion import fuse_and_rank, load_ranking_config


class TestAbstentionPolicy(unittest.TestCase):
    def test_low_evidence_triggers_unknown_no_candidates(self):
        cfg = load_ranking_config()
        records = [
            {
                "poi_id": "p1",
                "name": "Cafe X",
                "name_norm": "cafe x",
                "category": "cafe",
                "category_raw": "Quán Cà phê / Check-in",
                "lat": 10.77,
                "lon": 106.70,
                "admin_status": "UNRESOLVED",
            }
        ]
        fusion_out = fuse_and_rank(records, ["p1"], [0.01], [0.05], variant="A")
        dec = apply_abstention_policy(fusion_out, [0.01], [0.05], cfg, top_k=5)
        self.assertEqual(dec["status"], "UNKNOWN")
        self.assertEqual(dec["candidates"], [])
        self.assertIsNone(dec["expected_error_meters"])
        self.assertIn("LOW_EVIDENCE_OOD", dec["warnings"])

    def test_multi_branch_ambiguity_and_no_fake_confidence(self):
        cfg = load_ranking_config()
        records = [
            {
                "poi_id": "hc_1",
                "name": "Highlands Coffee",
                "name_norm": "highlands coffee",
                "category": "cafe",
                "category_raw": "Quán Cà phê / Check-in",
                "lat": 10.77,
                "lon": 106.70,
                "admin_status": "UNRESOLVED",
                "description_kind": "GENERIC_TEMPLATE",
                "description": None,
                "source_dataset": "vietnam_landmarks_csv",
            },
            {
                "poi_id": "hc_2",
                "name": "Highlands Coffee",
                "name_norm": "highlands coffee",
                "category": "cafe",
                "category_raw": "Quán Cà phê / Check-in",
                "lat": 21.02,
                "lon": 105.85,
                "admin_status": "ALIAS_NORMALIZED",
                "province": "Hà Nội",
                "description_kind": "GENERIC_TEMPLATE",
                "description": None,
                "source_dataset": "vietnam_landmarks_csv",
            },
        ]
        fusion_out = fuse_and_rank(records, ["hc_1", "hc_2"], [0.35, 0.30], [0.28, 0.28], variant="A")
        dec = apply_abstention_policy(fusion_out, [0.35, 0.30], [0.28, 0.28], cfg, top_k=5)
        self.assertEqual(dec["status"], "SUGGESTIONS_ONLY")
        self.assertEqual(len(dec["candidates"]), 2)
        self.assertIsNone(dec["expected_error_meters"])
        for c in dec["candidates"]:
            self.assertIsNone(c["identity_confidence"])
        self.assertIn("MULTI_BRANCH_BRAND_AMBIGUITY", dec["warnings"])
        self.assertIn("PREVIEW_UNVALIDATED_THRESHOLDS", dec["warnings"])


if __name__ == "__main__":
    unittest.main()
