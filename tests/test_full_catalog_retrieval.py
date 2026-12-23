# ==============================================================================
# UNIT TESTS: Full-Catalog Retrieval & Rank Fusion A0/T/A/B (P4-06, P4-07)
# ==============================================================================

import os
import sys
import unittest

import torch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.image_to_poi import (
    compute_full_catalog_scores,
    compute_tied_midranks,
)
from src.retrieval.scene_fusion import fuse_and_rank


class TestFullCatalogRetrievalAndFusion(unittest.TestCase):
    def test_chunked_cosine_matches_bruteforce_exactly(self):
        torch.manual_seed(0)
        text_m = torch.nn.functional.normalize(torch.randn(500, 16), dim=1)
        geo_m = torch.nn.functional.normalize(torch.randn(500, 8), dim=1)
        z_clip = torch.nn.functional.normalize(torch.randn(1, 16), dim=1)
        z_geo = torch.nn.functional.normalize(torch.randn(1, 8), dim=1)

        t_full, g_full = compute_full_catalog_scores(z_clip, z_geo, text_m, geo_m, chunk_size=None)
        t_chunk, g_chunk = compute_full_catalog_scores(z_clip, z_geo, text_m, geo_m, chunk_size=73)
        self.assertTrue(torch.allclose(t_full, t_chunk, atol=1e-6))
        self.assertTrue(torch.allclose(g_full, g_chunk, atol=1e-6))

    def test_tied_midrank_math(self):
        ranks = compute_tied_midranks([0.9, 0.8, 0.8, 0.5], ["a", "b", "c", "d"])
        self.assertEqual(ranks, [1.0, 2.5, 2.5, 4.0])

    def test_alpha_zero_and_unavailable_fallback_reproduce_a(self):
        records = [
            {"poi_id": "p1", "name": "Cafe A", "category": "cafe"},
            {"poi_id": "p2", "name": "Temple B", "category": "religious"},
            {"poi_id": "p3", "name": "Unknown C", "category": "unknown"},
        ]
        poi_ids = [r["poi_id"] for r in records]
        geo_scores = [0.4, 0.8, 0.6]
        text_scores = [0.7, 0.5, 0.6]

        out_a = fuse_and_rank(records, poi_ids, geo_scores, text_scores, variant="A")
        out_b0 = fuse_and_rank(
            records,
            poi_ids,
            geo_scores,
            text_scores,
            variant="B",
            scene_result={"status": "AVAILABLE"},
            scene_compat={"informative": True, "scores": {"cafe": 0.9, "religious": 0.0}},
            alpha=0.0,
        )
        self.assertEqual([r["poi_id"] for r in out_a["ranked"]], [r["poi_id"] for r in out_b0["ranked"]])
        self.assertEqual([r["ranking_score"] for r in out_a["ranked"]], [r["ranking_score"] for r in out_b0["ranked"]])

        out_unavail = fuse_and_rank(
            records,
            poi_ids,
            geo_scores,
            text_scores,
            variant="B",
            scene_result={"status": "UNAVAILABLE"},
            scene_compat=None,
            alpha=0.25,
        )
        self.assertEqual(out_unavail["alpha_effective"], 0.0)
        self.assertIn("SCENE_UNAVAILABLE_FALLBACK_A", out_unavail["warnings"])
        self.assertEqual([r["poi_id"] for r in out_a["ranked"]], [r["poi_id"] for r in out_unavail["ranked"]])

        # Neutral handling for unknown category: score_B(p3) == score_A(p3)
        out_b_active = fuse_and_rank(
            records,
            poi_ids,
            geo_scores,
            text_scores,
            variant="B",
            scene_result={"status": "AVAILABLE"},
            scene_compat={"informative": True, "scores": {"cafe": 0.95, "religious": 0.01}},
            alpha=0.2,
        )
        score_a_p3 = next(r["ranking_score"] for r in out_a["ranked"] if r["poi_id"] == "p3")
        score_b_p3 = next(r["ranking_score"] for r in out_b_active["ranked"] if r["poi_id"] == "p3")
        self.assertEqual(score_a_p3, score_b_p3)


if __name__ == "__main__":
    unittest.main()
