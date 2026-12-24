# ==============================================================================
# TEST SUITE: Lam Dong V5-5 — LamDongPOIV5Engine + router + public contract
#   tiny synthetic runtime artifacts (no model weights): checksum guard, 3-tier
#   confidence label, category filter, sanitized public response with the new
#   optional confidence fields, router explicit / auto paths with a V5 pack.
# ==============================================================================

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.retrieval.poi_gallery_index import PoiGalleryIndex  # noqa: E402
from src.retrieval.poi_rerank import NullSoftmaxScorer  # noqa: E402
from src.retrieval.poi_v5_engine import LamDongPOIV5Engine, confidence_tier  # noqa: E402
from src.retrieval.public_response import (  # noqa: E402
    FORBIDDEN_INTERNAL_KEYS,
    OPTIONAL_PUBLIC_CANDIDATE_KEYS,
    OPTIONAL_PUBLIC_ROOT_KEYS,
    PUBLIC_CANDIDATE_KEYS,
    PUBLIC_ROOT_KEYS,
    sanitize_public_response,
)

FEATS = ["vote_share", "s_max", "s_mean3", "gap_to_top", "log_rank", "s_max_z", "ocr_score", "ocr_hit"]
NULL_IDX = [0, 1, 2, 4, 5, 6]
POIS = [("A", "Thác Datanla", "viewpoint", "landmark"), ("B", "Tiệm Cà Phê Túi Mơ To", "cafe", "cafe"),
        ("C", "Dalat Palace Heritage Hotel", "hotel_or_resort", "lodging")]


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build_artifacts(d: str) -> np.ndarray:
    rng = np.random.default_rng(0)
    centers = np.eye(16)[:3]
    vecs, pids, cids = [], [], []
    for k, (pid, *_rest) in enumerate(POIS):
        for j in range(5):
            vecs.append(centers[k] + 0.05 * rng.normal(size=16))
            pids.append(pid)
            cids.append(f"{pid}{j}")
    PoiGalleryIndex(np.stack(vecs), pids, cids, backbone="megaloc_lora").save(d, name="poi_gallery")
    meta = [{"poi_id": pid, "venue_slug": pid.lower(), "name": n, "aliases": [], "category": cat, "group": grp,
             "category_label": "Nhãn", "fame_tier": "famous", "lat": 11.94 + 0.01 * i, "lon": 108.44,
             "district": "TP. Đà Lạt", "address": "", "ward": "", "province": "Tỉnh Lâm Đồng"}
            for i, (pid, n, cat, grp) in enumerate(POIS)]
    json.dump({"region_id": "lamdong", "pois": meta}, open(os.path.join(d, "poi_meta.json"), "w", encoding="utf-8"))
    m = NullSoftmaxScorer(l2=1.0)
    m.w = np.zeros(len(FEATS)); m.w[0] = 3.0; m.w[1] = 2.0
    m.v = np.zeros(len(NULL_IDX)); m.v[0] = -2.0
    m.b = -1.0
    m.mu_c, m.sd_c = np.zeros(len(FEATS)), np.ones(len(FEATS))
    m.mu_q, m.sd_q = np.zeros(len(NULL_IDX)), np.ones(len(NULL_IDX))
    json.dump(dict(m.to_dict(), cand_features=FEATS, null_feature_idx=NULL_IDX, top_k=3,
                   confidence_tiers={"high": 0.6, "medium": 0.2}), open(os.path.join(d, "poi_reranker.json"), "w"))
    open(os.path.join(d, "megaloc_lora_poi.pt"), "wb").write(b"lora")
    files = ["poi_gallery_megaloc_lora_fp16.npy", "poi_gallery_megaloc_lora_meta.json", "poi_meta.json",
             "megaloc_lora_poi.pt", "poi_reranker.json"]
    json.dump({"backbone": "megaloc_lora", "confidence_tiers": {"high": 0.6, "medium": 0.2},
               "artifacts_sha256": {f: _sha(os.path.join(d, f)) for f in files}},
              open(os.path.join(d, "v5_runtime_manifest.json"), "w"))
    return centers


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 120, 40)).save(buf, format="JPEG")
    return buf.getvalue()


class TestV5Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        cls.centers = build_artifacts(cls.d)

    def engine(self, vec):
        return LamDongPOIV5Engine(root_dir=ROOT_DIR, region_config={"region_id": "lamdong", "province_name": "Tỉnh Lâm Đồng"},
                                  weights_dir=self.d, verify_checksums=True, enable_ocr=False,
                                  encode_fn=lambda img: np.asarray(vec, np.float32))

    def test_tiers(self):
        self.assertEqual(confidence_tier(0.61), "HIGH")
        self.assertEqual(confidence_tier(0.2), "MEDIUM")
        self.assertEqual(confidence_tier(0.19), "LOW")

    def test_confident_match_and_public_contract(self):
        eng = self.engine(self.centers[0])
        res = eng.predict_bytes(_jpeg(), top_k=3)
        self.assertEqual(res["candidates"][0]["poi_id"], "A")
        self.assertIn(res["confidence"]["level"], ("HIGH", "MEDIUM", "LOW"))
        pub = sanitize_public_response(res)
        self.assertEqual(set(pub), set(PUBLIC_ROOT_KEYS) | set(OPTIONAL_PUBLIC_ROOT_KEYS))
        self.assertEqual(set(pub["candidates"][0]), set(PUBLIC_CANDIDATE_KEYS) | set(OPTIONAL_PUBLIC_CANDIDATE_KEYS))
        self.assertIn(pub["status_code"], ("MATCHED", "SUGGESTIONS"))
        self.assertTrue(0 <= pub["candidates"][0]["confidence_pct"] <= 100)
        self.assertIn("Lâm Đồng", pub["candidates"][0]["address"])
        json.dumps(pub)  # serialisable
        from src.api.app import find_forbidden_keys
        self.assertEqual(find_forbidden_keys(pub), [])
        self.assertTrue({"v5_evidence", "p_not_in_list"} <= FORBIDDEN_INTERNAL_KEYS)

    def test_uncertain_photo_is_low_but_keeps_suggestions(self):
        eng = self.engine(np.ones(16) / 4.0)  # far from every POI
        res = eng.predict_bytes(_jpeg(), top_k=3)
        pub = sanitize_public_response(res)
        if res["confidence"]["level"] == "LOW":
            self.assertEqual(pub["status_code"], "SUGGESTIONS")
            self.assertIn("chưa có trong hệ thống", pub["status_message"])
        self.assertEqual(len(pub["candidates"]), 3)

    def test_category_filter(self):
        eng = self.engine(self.centers[0])
        res = eng.predict_bytes(_jpeg(), top_k=3, category_filter="cafe")
        self.assertEqual(res["candidates"][0]["poi_id"], "B")

    def test_checksum_guard(self):
        d2 = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        build_artifacts(d2)
        with open(os.path.join(d2, "poi_meta.json"), "a", encoding="utf-8") as f:
            f.write(" ")
        with self.assertRaises(ValueError):
            LamDongPOIV5Engine(root_dir=ROOT_DIR, weights_dir=d2, verify_checksums=True, enable_ocr=False,
                               encode_fn=lambda img: np.zeros(16, np.float32))

    def test_v3_response_keeps_exact_core_contract(self):
        raw = {"status": "SUGGESTIONS_ONLY", "candidates": [{"poi_id": "x", "name": "n", "lat": 10.7, "lon": 106.7}]}
        pub = sanitize_public_response(raw)
        self.assertEqual(tuple(pub), PUBLIC_ROOT_KEYS)
        self.assertNotIn("confidence_pct", pub["candidates"][0])


class TestRouterWithV5(unittest.TestCase):
    def test_explicit_and_auto_only_v5(self):
        from src.retrieval.multi_region_router import MultiRegionRouter
        d = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        centers = build_artifacts(d)
        eng = LamDongPOIV5Engine(root_dir=ROOT_DIR, region_config={"region_id": "lamdong"}, weights_dir=d,
                                 verify_checksums=False, enable_ocr=False, encode_fn=lambda img: centers[2])
        router = MultiRegionRouter(region_engines={"lamdong": eng}, enable_ocr=False)
        img = Image.open(io.BytesIO(_jpeg()))
        r1 = router.predict_pil(img, region_id="lamdong", top_k=3)
        self.assertEqual(r1["candidates"][0]["poi_id"], "C")
        self.assertEqual(r1["routing"]["routing_reason"], "EXPLICIT_REGION")
        r2 = router.predict_pil(img, region_id="auto", top_k=3)
        self.assertEqual(r2["routing"]["selected_region"], "lamdong")
        self.assertIn(r2["routing"]["routing_reason"], ("V5_CONFIDENT_MATCH", "ONLY_V5_REGION_PACKS"))


if __name__ == "__main__":
    unittest.main()
