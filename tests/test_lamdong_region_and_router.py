# ==============================================================================
# TEST SUITE: Stage LD-4 — MultiRegionRouter & Streamlit Multi-Region Checks
# ==============================================================================

import ast
import os
import sys
import unittest

import numpy as np
from PIL import Image
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.retrieval.multi_region_router import MultiRegionRouter, _score_ocr_for_region
from src.retrieval.public_response import PUBLIC_ROOT_KEYS, FORBIDDEN_INTERNAL_KEYS, sanitize_public_response
from tools.build_hcmc_osm_pois import normalize_vn_text


class _StubImageEncoder:
    def preprocess_image(self, img):
        return torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    def _extract_clip_projected(self, pix):
        v = torch.ones((1, 768), dtype=torch.float32)
        return v / v.norm(dim=-1, keepdim=True)

    def mlp(self, proj):
        v = torch.ones((1, 512), dtype=torch.float32)
        return v / v.norm(dim=-1, keepdim=True)


class _StubCatalogIndex:
    def __init__(self, records, text_mat, geo_mat):
        self.records = records
        self.text_matrix = text_mat
        self.geo_matrix = geo_mat


class _StubService:
    def __init__(self, records, text_mat, geo_mat):
        self.root_dir = ROOT_DIR
        self.device = "cpu"
        self.offline = True
        self.chunk_size = None
        self.image_encoder = _StubImageEncoder()
        self.index = _StubCatalogIndex(records, text_mat, geo_mat)

    def predict_pil(self, img, top_k=5, variant="B", include_diagnostics=False):
        return {
            "status": "MATCHED",
            "scope": "national_catalog_v2",
            "candidates": [],
        }


class _StubLocalizer:
    def __init__(self, va_sim: float, geo_sim: float):
        self._va_sim = va_sim
        self.ocr_matcher = None
        self.gal_emb = torch.ones((2, 512), dtype=torch.float32) * (geo_sim / np.sqrt(512.0))

        class _MLP:
            def __call__(self, x):
                v = torch.ones((1, 512), dtype=torch.float32)
                return v / v.norm(dim=-1, keepdim=True)

        self.hcmc_img_mlp = _MLP()

    def _score_visual_anchors(self, z_clip):
        if self._va_sim <= 0.0:
            return {}, []
        return {"p1": self._va_sim}, [(self._va_sim, "p1", "Anchor")]


class _StubEngine:
    def __init__(self, rid: str, va_sim: float = 0.5, vpr_sim: float = 0.1, geo_sim: float = 0.3, vpr_converged: bool = False):
        self.region_id = rid
        self.scope_v3 = f"{rid}_v3"
        self.localizer = _StubLocalizer(va_sim=va_sim, geo_sim=geo_sim)
        self.pca_artifacts = {
            "mean": np.zeros((16,), dtype=np.float32),
            "components": np.eye(16, 16, dtype=np.float32),
            "scales": np.ones((16,), dtype=np.float32),
        }
        self._vpr_sim = vpr_sim
        self._vpr_converged = vpr_converged
        self.consensus_radius_km = 0.25
        self.vpr_sim_threshold = 0.30
        if vpr_converged:
            self.ref_coords = np.asarray([[11.94, 108.44], [11.9401, 108.4401]], dtype=np.float32)
            self.ref_seq_ids = np.asarray([1, 2], dtype=np.int32)
        else:
            self.ref_coords = np.asarray([[10.78, 106.70], [10.95, 106.85]], dtype=np.float32)
            self.ref_seq_ids = np.asarray([1, 1], dtype=np.int32)

    def _search_vpr_top_k(self, q_pca, k=20):
        return [0, 1], [self._vpr_sim, self._vpr_sim - 0.01]

    def predict_pil(self, img, **kwargs):
        return {
            "request_id": f"req-{self.region_id}",
            "status": "CONFIRMED_LOCAL_AREA",
            "scope": self.scope_v3,
            "region_id": self.region_id,
            "province": "Tỉnh Lâm Đồng" if self.region_id == "lamdong" else "TP. Hồ Chí Minh",
            "prediction": {"lat": 11.94 if self.region_id == "lamdong" else 10.78, "lon": 108.44 if self.region_id == "lamdong" else 106.70},
            "candidates": [],
        }


class _StubMegaLoc:
    def encode_pil(self, img):
        v = np.zeros((1, 16), dtype=np.float32)
        v[0, 0] = 1.0
        return v


class _StubOCR:
    def __init__(self, lines):
        self._lines = lines

    def extract_lines_detailed(self, img, max_side=640, min_conf=0.45):
        return list(self._lines)


class TestLD4MultiRegionRouter(unittest.TestCase):
    def _make_service(self, rec_lat: float = 11.94, rec_lon: float = 108.44, geo_val: float = 0.20, text_val: float = 0.30):
        records = [{"poi_id": "p_test", "name": "Test POI", "province": "Test", "lat": rec_lat, "lon": rec_lon}]
        t_mat = torch.ones((1, 768), dtype=torch.float32) * (text_val / np.sqrt(768.0))
        g_mat = torch.ones((1, 512), dtype=torch.float32) * (geo_val / np.sqrt(512.0))
        return _StubService(records, t_mat, g_mat)

    def test_ocr_keyword_scoring_for_regions(self):
        self.assertGreater(_score_ocr_for_region("lamdong", normalize_vn_text("Quảng trường Lâm Viên Đà Lạt"), None), 0)
        self.assertGreater(_score_ocr_for_region("hcmc", normalize_vn_text("Chợ Thị Nghè Quận Bình Thạnh TP.HCM"), None), 0)
        self.assertGreater(_score_ocr_for_region("hcmc", normalize_vn_text("Ngã tư Quận 1"), None), 0)
        self.assertEqual(_score_ocr_for_region("lamdong", normalize_vn_text("Ngã tư Quận 1"), None), 0)

    def test_router_explicit_and_auto_ocr_and_va_and_vpr_and_national_fallback(self):
        img = Image.new("RGB", (64, 64), color=(120, 120, 120))

        # 1) Explicit region bypasses auto scoring
        svc = self._make_service()
        r_exp = MultiRegionRouter(
            shared_service=svc,
            region_engines={"hcmc": _StubEngine("hcmc"), "lamdong": _StubEngine("lamdong")},
            megaloc_encoder=_StubMegaLoc(),
            enable_ocr=False,
        )
        out_ld = r_exp.predict_pil(img, region_id="lamdong")
        self.assertEqual(out_ld["region_id"], "lamdong")
        self.assertEqual(out_ld["routing"]["routing_reason"], "EXPLICIT_REGION")

        # Auto response passes sanitize_public_response with zero forbidden internal leaks
        pub = sanitize_public_response(out_ld)
        self.assertEqual(tuple(pub.keys()), PUBLIC_ROOT_KEYS)
        for k in FORBIDDEN_INTERNAL_KEYS:
            self.assertNotIn(k, pub)

        # 2) Auto OCR routes clearly to Lam Dong
        r_ocr = MultiRegionRouter(
            shared_service=svc,
            region_engines={"hcmc": _StubEngine("hcmc"), "lamdong": _StubEngine("lamdong")},
            ocr_extractor=_StubOCR([{"text": "TP. Đà Lạt — Hồ Xuân Hương", "conf": 0.95}]),
            megaloc_encoder=_StubMegaLoc(),
            enable_ocr=True,
        )
        out_ocr = r_ocr.predict_pil(img, region_id="auto")
        self.assertEqual(out_ocr["routing"]["selected_region"], "lamdong")
        self.assertEqual(out_ocr["routing"]["routing_reason"], "OCR_REGION_MATCH")

        # 3) Auto Visual Anchor win routes to HCMC even without OCR
        r_va = MultiRegionRouter(
            shared_service=svc,
            region_engines={"hcmc": _StubEngine("hcmc", va_sim=0.88), "lamdong": _StubEngine("lamdong", va_sim=0.52)},
            megaloc_encoder=_StubMegaLoc(),
            enable_ocr=False,
        )
        out_va = r_va.predict_pil(img, region_id="auto")
        self.assertEqual(out_va["routing"]["selected_region"], "hcmc")
        self.assertEqual(out_va["routing"]["routing_reason"], "VISUAL_ANCHOR_REGION_MATCH")

        # 4) Auto Converged VPR win routes to Lam Dong
        r_vpr = MultiRegionRouter(
            shared_service=svc,
            region_engines={
                "hcmc": _StubEngine("hcmc", va_sim=0.50, vpr_sim=0.22, vpr_converged=False),
                "lamdong": _StubEngine("lamdong", va_sim=0.50, vpr_sim=0.45, vpr_converged=True),
            },
            megaloc_encoder=_StubMegaLoc(),
            enable_ocr=False,
        )
        out_vpr = r_vpr.predict_pil(img, region_id="auto")
        self.assertEqual(out_vpr["routing"]["selected_region"], "lamdong")
        self.assertEqual(out_vpr["routing"]["routing_reason"], "VPR_CONVERGED_REGION_MATCH")

        # 5) Outside HCMC & Lam Dong (e.g. Hanoi lat=21.028, lon=105.854) falls back to National Catalog V2
        svc_hanoi = self._make_service(rec_lat=21.028, rec_lon=105.854, geo_val=0.40, text_val=0.70)
        r_nat = MultiRegionRouter(
            shared_service=svc_hanoi,
            region_engines={
                "hcmc": _StubEngine("hcmc", va_sim=0.50, vpr_sim=0.18, vpr_converged=False),
                "lamdong": _StubEngine("lamdong", va_sim=0.50, vpr_sim=0.15, vpr_converged=False),
            },
            megaloc_encoder=_StubMegaLoc(),
            enable_ocr=False,
        )
        out_nat = r_nat.predict_pil(img, region_id="auto")
        self.assertEqual(out_nat["routing"]["selected_region"], "national")
        self.assertTrue(out_nat["routing"]["fallback_national"])

    def test_app_v2_test_multi_region_syntax_and_hooks(self):
        app_path = os.path.join(ROOT_DIR, "app_v2_test.py")
        with open(app_path, "r", encoding="utf-8") as f:
            src = f.read()
        ast.parse(src)
        for token in (
            "MultiRegionRouter",
            "has_lamdong_weights",
            "get_multi_region_router",
            "eval_manifest_lamdong_hard20.csv",
            "endswith(\"_v3\")",
        ):
            self.assertIn(token, src)


if __name__ == "__main__":
    unittest.main()
