# ==============================================================================
# UNIT & INTEGRATION TESTS: OOD Guard 2A & Fast Ranking Parity (P6)
# ==============================================================================

import os
import sys
import unittest

import torch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.ood_guard import OODGuard2A
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
from src.retrieval.scene_fusion import fuse_and_rank


class TestOODGuard2AAndFastFusion(unittest.TestCase):
    def test_fast_top_n_matches_full_sort_exactly(self):
        records = [
            {"poi_id": f"id_{99 - i:03d}", "name": f"P{i}", "category": "cafe"}
            for i in range(100)
        ]
        poi_ids = [r["poi_id"] for r in records]
        geo = [float((i * 7) % 13) / 13.0 for i in range(100)]
        txt = [float((i * 5) % 11) / 11.0 for i in range(100)]
        full = fuse_and_rank(records, poi_ids, geo, txt, variant="A", top_n=None)
        top5 = fuse_and_rank(records, poi_ids, geo, txt, variant="A", top_n=5)
        self.assertEqual([r["poi_id"] for r in full["ranked"][:5]], [r["poi_id"] for r in top5["ranked"]])
        self.assertEqual([r["ranking_score"] for r in full["ranked"][:5]], [r["ranking_score"] for r in top5["ranked"]])

    def test_ood_guard_2a_real_service_blocks_kauai_keeps_vn_landmarks(self):
        svc = VietnamPOIRetrievalService(
            root_dir=root_dir,
            catalog_version="v2_8a77f63ed007",
            variant="B",
            offline=True,
            enable_ood_guard_2a=True,
        )
        # Foreign landscape Kauai.png must be rejected as UNKNOWN
        r_kauai = svc.predict(os.path.join(root_dir, "data", "sample_images", "Kauai.png"), top_k=5)
        self.assertEqual(r_kauai["status"], "UNKNOWN")
        self.assertEqual(r_kauai["candidates"], [])
        self.assertIn("OOD_OUTSIDE_VIETNAM_GEO", r_kauai["warnings"])

        # Real Vietnam landmark images.jpg (Landmark 81) must still return SUGGESTIONS_ONLY
        r_lm81 = svc.predict(os.path.join(root_dir, "data", "images.jpg"), top_k=5)
        self.assertEqual(r_lm81["status"], "SUGGESTIONS_ONLY")
        self.assertGreaterEqual(len(r_lm81["candidates"]), 1)


if __name__ == "__main__":
    unittest.main()
