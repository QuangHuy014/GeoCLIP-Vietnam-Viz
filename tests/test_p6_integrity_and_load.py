import json
import os
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.image_to_poi import compute_full_catalog_scores, compute_tied_midranks
from src.retrieval.ood_guard import OODGuard2A
from src.retrieval.scene_fusion import fuse_and_rank


def _make_mock_guard() -> OODGuard2A:
    guard = OODGuard2A.__new__(OODGuard2A)
    guard.device = "cpu"
    cfg_path = os.path.join(root_dir, "configs", "places365", "ood_guard_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        guard.cfg = json.load(f)
    guard.thresholds = guard.cfg["thresholds"]
    guard.bounds = guard.cfg["vietnam_bounds"]
    # Orthonormal basis axes in R^4 for deterministic unit tests:
    # axis 0 = negative OOD prompt, axis 1 = positive VN prompt
    guard.neg_vecs = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    guard.pos_vecs = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    # Global GeoCLIP ref rows: idx 0..4 outside Vietnam (Paris 48.85, 2.35), idx 5..9 in Vietnam (Hanoi 21.03, 105.85)
    g_mat = torch.zeros((10, 4), dtype=torch.float32)
    g_mat[:5, 2] = 1.0
    g_mat[5:, 3] = 1.0
    guard.global_matrix = g_mat
    coords = np.zeros((10, 2), dtype=np.float32)
    coords[:5] = [48.85, 2.35]
    coords[5:] = [21.03, 105.85]
    guard.global_coords = coords
    return guard


class TestP6IntegrityAndOOD(unittest.TestCase):
    def test_vectorized_chunked_and_topn_exact_parity(self):
        rng = np.random.default_rng(123)
        n = 500
        text_m = F.normalize(torch.from_numpy(rng.standard_normal((n, 32)).astype(np.float32)), p=2, dim=-1)
        geo_m = F.normalize(torch.from_numpy(rng.standard_normal((n, 16)).astype(np.float32)), p=2, dim=-1)
        z_clip = F.normalize(torch.from_numpy(rng.standard_normal((1, 32)).astype(np.float32)), p=2, dim=-1)
        z_geo = F.normalize(torch.from_numpy(rng.standard_normal((1, 16)).astype(np.float32)), p=2, dim=-1)

        t_full, g_full = compute_full_catalog_scores(z_clip, z_geo, text_m, geo_m, chunk_size=None)
        t_chunk, g_chunk = compute_full_catalog_scores(z_clip, z_geo, text_m, geo_m, chunk_size=128)
        self.assertLess(float((t_full - t_chunk).abs().max().item()), 1e-6)
        self.assertLess(float((g_full - g_chunk).abs().max().item()), 1e-6)

        records = [
            {
                "poi_id": f"vnp2_{i:04d}",
                "name": f"POI {i}",
                "name_norm": f"poi {i}",
                "category": "landmark" if i % 2 == 0 else "cafe",
                "lat": 21.0,
                "lon": 105.8,
                "admin_status": "ALIAS_NORMALIZED",
            }
            for i in range(n)
        ]
        poi_ids = [r["poi_id"] for r in records]
        scene_res = {"status": "AVAILABLE", "probs": [], "top_scenes": []}
        scene_compat = {"informative": True, "scores": {"landmark": 0.9, "cafe": 0.1}}

        for var in ("A0", "T", "A", "B"):
            full_out = fuse_and_rank(
                records=records,
                poi_ids=poi_ids,
                geo_scores=g_full.tolist(),
                text_scores=t_full.tolist(),
                variant=var,
                scene_result=scene_res,
                scene_compat=scene_compat,
                top_n=None,
            )
            top5_out = fuse_and_rank(
                records=records,
                poi_ids=poi_ids,
                geo_scores=g_chunk.tolist(),
                text_scores=t_chunk.tolist(),
                variant=var,
                scene_result=scene_res,
                scene_compat=scene_compat,
                top_n=5,
            )
            self.assertEqual([r["poi_id"] for r in full_out["ranked"][:5]], [r["poi_id"] for r in top5_out["ranked"]])
            for a, b in zip(full_out["ranked"][:5], top5_out["ranked"]):
                self.assertAlmostEqual(a["ranking_score"], b["ranking_score"], places=5)

    def test_vectorized_tied_midranks_edge_case(self):
        ranks = compute_tied_midranks([0.9, 0.8, 0.8, 0.5], ["a", "b", "c", "d"])
        self.assertEqual(ranks, [1.0, 2.5, 2.5, 4.0])

    def test_ood_guard_2a_all_rules(self):
        guard = _make_mock_guard()

        # 1) Hard negative non-place -> OOD_CLIP_NEGATIVE
        out_neg = guard.evaluate(
            z_clip=torch.tensor([0.25, 0.0, 0.0, 0.0]),
            z_geo=torch.tensor([0.0, 0.0, 0.0, 0.25]),
            cat_text_max=0.22,
            cat_geo_max=0.25,
            scene_result={"status": "AVAILABLE", "mapped_mass": 0.40},
        )
        self.assertTrue(out_neg["is_ood"])
        self.assertIn("OOD_CLIP_NEGATIVE", out_neg["reasons"])

        # 2) Margin negative + low scene mass -> OOD_CLIP_NEGATIVE_LOW_SCENE
        out_margin = guard.evaluate(
            z_clip=torch.tensor([0.16, 0.05, 0.0, 0.0]),
            z_geo=torch.tensor([0.0, 0.0, 0.0, 0.25]),
            cat_text_max=0.22,
            cat_geo_max=0.25,
            scene_result={"status": "AVAILABLE", "mapped_mass": 0.20},
        )
        self.assertTrue(out_margin["is_ood"])
        self.assertIn("OOD_CLIP_NEGATIVE_LOW_SCENE", out_margin["reasons"])

        # 3) Foreign landmark via Global GeoCLIP -> OOD_OUTSIDE_VIETNAM_GEO
        out_foreign = guard.evaluate(
            z_clip=torch.tensor([0.05, 0.15, 0.0, 0.0]),
            z_geo=torch.tensor([0.0, 0.0, 0.50, 0.0]),
            cat_text_max=0.26,
            cat_geo_max=0.25,
            scene_result={"status": "AVAILABLE", "mapped_mass": 0.60},
        )
        self.assertTrue(out_foreign["is_ood"])
        self.assertIn("OOD_OUTSIDE_VIETNAM_GEO", out_foreign["reasons"])

        # 4) Genuine Vietnam place in bounds -> NOT OOD
        out_vn = guard.evaluate(
            z_clip=torch.tensor([0.05, 0.18, 0.0, 0.0]),
            z_geo=torch.tensor([0.0, 0.0, 0.0, 0.50]),
            cat_text_max=0.30,
            cat_geo_max=0.45,
            scene_result={"status": "AVAILABLE", "mapped_mass": 0.65},
        )
        self.assertFalse(out_vn["is_ood"])
        self.assertEqual(out_vn["reasons"], [])

    def test_p6_release_artifacts_present(self):
        cfg_path = os.path.join(root_dir, "configs", "places365", "ood_guard_config.json")
        g_manifest = os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007", "global_geo_manifest.json")
        self.assertTrue(os.path.exists(cfg_path))
        self.assertTrue(os.path.exists(g_manifest))
        with open(g_manifest, "r", encoding="utf-8") as f:
            gm = json.load(f)
        self.assertEqual(gm["num_rows"], 94123)


if __name__ == "__main__":
    unittest.main()
