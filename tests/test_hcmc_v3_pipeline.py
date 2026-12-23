# ==============================================================================
# UNIT & INTEGRATION TESTS: Stage V3-5 (HCMC V3 Multi-Stage Fusion & UI)
# ==============================================================================

import ast
import hashlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.megaloc_encoder import MegaLocEncoder, save_pca_artifacts
from src.core.ocr_extractor import SignboardOCRExtractor
from src.gis.distance_metrics import haversine_distance
from src.retrieval.hcmc_localizer import estimate_uncertainty_radius_m
from src.retrieval.hcmc_v3_engine import (
    HCMCV3Engine,
    compute_vpr_consensus,
    extract_spatial_hypotheses,
    get_process_memory_mb,
    select_primary_anchor,
)
from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
from src.viz.map_builder import create_hcmc_v3_map


class _MockImageEncoder:
    CLIP = None

    def preprocess_image(self, _img):
        return torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    def _extract_clip_projected(self, _pix):
        v = torch.zeros((1, 768), dtype=torch.float32)
        v[0, 0] = 1.0
        return v

    def mlp(self, _proj):
        v = torch.zeros((1, 512), dtype=torch.float32)
        v[0, 0] = 1.0
        return v


class _MockSceneClassifier:
    labels = ["bridge", "market", "park"]

    def predict_tensor(self, _t, top_k=3, mapped_indices=None):
        return {
            "status": "AVAILABLE",
            "probs": np.asarray([0.8, 0.1, 0.1], dtype=np.float32),
            "top_scenes": [{"label": "bridge", "scene_score": 0.8}],
        }


class _MockSceneMapper:
    def compute_compatibility(self, _probs, _labels):
        return {"informative": True, "scores": {"landmark": 0.85, "market": 0.1, "park": 0.1}}


class _MockOODGuard:
    def __init__(self, mode: str = "pass"):
        self.mode = mode

    def evaluate(self, **_kwargs):
        if self.mode == "clip_negative":
            return {"is_ood": True, "reasons": ["OOD_CLIP_NEGATIVE"], "signals": {"clip_ood": 1}}
        if self.mode == "clip_plus_unmapped":
            return {
                "is_ood": True,
                "reasons": ["OOD_CLIP_NEGATIVE", "OOD_UNMAPPED_SCENE"],
                "signals": {"clip_ood": 1, "mapped_mass": 0.1},
            }
        if self.mode == "foreign_geo":
            return {"is_ood": True, "reasons": ["OOD_OUTSIDE_VIETNAM_GEO"], "signals": {"dist": 999}}
        return {"is_ood": False, "reasons": [], "signals": {}}


class _MockService:
    def __init__(self, ood_mode: str = "pass"):
        self.root_dir = root_dir
        self.device = "cpu"
        self.offline = True
        self.chunk_size = None
        self.image_encoder = _MockImageEncoder()
        self.scene_classifier = _MockSceneClassifier()
        self.scene_mapper = _MockSceneMapper()
        self.mapped_scene_indices = [0, 1, 2]
        self.ood_guard = _MockOODGuard(mode=ood_mode)
        self.index = type("Idx", (), {"text_matrix": torch.zeros((2, 768)), "geo_matrix": torch.zeros((2, 512))})()


class _MockLocalizer:
    def __init__(self, ood_mode: str = "pass"):
        self.service = _MockService(ood_mode=ood_mode)
        self.hcmc_img_mlp = lambda x: torch.ones((1, 512), dtype=torch.float32) * 0.1
        self.gal_emb = torch.nn.functional.normalize(torch.tensor([[1.0] + [0.0] * 511, [0.0, 1.0] + [0.0] * 510]), dim=-1)
        self.gps_coords = np.asarray([[10.7420, 106.6320], [10.8188, 106.6970]], dtype=np.float32)
        self.base_loc_gal_emb = None
        self.poi_records = [
            {
                "poi_id": "poi_bang_ky",
                "name": "Cầu Băng Ky",
                "name_norm": "cau bang ky",
                "category": "landmark",
                "category_raw": "Cầu",
                "lat": 10.81884,
                "lon": 106.69703,
                "address": "Nơ Trang Long, Bình Thạnh, TP.HCM",
                "district": "Bình Thạnh",
                "source_dataset": "osm_overpass_hcmc",
            },
            {
                "poi_id": "poi_dinh_bt",
                "name": "Đình Bình Hòa",
                "name_norm": "dinh binh hoa",
                "category": "religious",
                "lat": 10.81173,
                "lon": 106.69643,
                "district": "Bình Thạnh",
                "source_dataset": "osm_overpass_hcmc",
            },
            {
                "poi_id": "poi_dinh_d7",
                "name": "Đình Bình Hòa",
                "name_norm": "dinh binh hoa",
                "category": "religious",
                "lat": 10.73500,
                "lon": 106.72000,
                "district": "Quận 7",
                "source_dataset": "osm_overpass_hcmc",
            },
        ]
        self.poi_coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in self.poi_records], dtype=np.float64))
        self.prompt_cfg = None
        self.tokenizer = None
        self.ocr_extractor = None
        self.ocr_matcher = OCRPOIMatcher(self.poi_records)

    def _score_visual_anchors(self, _z_clip):
        return {}, []


class _DeterministicVPRNet(nn.Module):
    def __init__(self, target_vec: np.ndarray):
        super().__init__()
        self.register_buffer("vec", torch.from_numpy(target_vec.astype(np.float32)).unsqueeze(0))

    def forward(self, _x):
        return self.vec.repeat(_x.shape[0], 1)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


class TestHCMCStageV3Pipeline(unittest.TestCase):
    def test_vpr_consensus_and_memory_helper(self):
        # 3 hits: 2 tightly converged sequences at (10.8188, 106.6970), 1 far noise
        res = compute_vpr_consensus(
            top_coords=[(10.8188, 106.6970), (10.8189, 106.6971), (10.7400, 106.6300)],
            top_sims=[0.52, 0.50, 0.45],
            top_seq_ids=[11, 22, 33],
            consensus_radius_km=0.25,
        )
        self.assertEqual(res["cluster_count"], 2)
        self.assertEqual(res["distinct_sequences"], 2)
        self.assertLessEqual(res["cluster_radius_m"], 250)

        mem = get_process_memory_mb()
        self.assertGreater(mem["rss_mb"], 0.0)
        self.assertGreaterEqual(mem["peak_rss_mb"], mem["rss_mb"])

    def _build_engine_in_tmpdir(self, tmp: str, ref_feats: np.ndarray, ref_coords: np.ndarray, ref_seqs: np.ndarray, query_vec_16d: np.ndarray, ood_mode: str = "pass", ocr_lines=None):
        v3_dir = os.path.join(tmp, "v3_idx")
        os.makedirs(v3_dir, exist_ok=True)
        # Identity PCA-16 projection from 16-D raw
        pca_dict = {
            "mean": np.zeros((16,), dtype=np.float16),
            "components": np.eye(16, dtype=np.float16),
            "scales": np.ones((16,), dtype=np.float32),
        }
        save_pca_artifacts(v3_dir, pca_dict)
        p_ref = os.path.join(v3_dir, "megaloc_ref_pca512_fp16.npy")
        p_coo = os.path.join(v3_dir, "megaloc_ref_coords.npy")
        p_seq = os.path.join(v3_dir, "megaloc_ref_seq_ids.npy")
        np.save(p_ref, ref_feats.astype(np.float16))
        np.save(p_coo, ref_coords.astype(np.float32))
        np.save(p_seq, ref_seqs.astype(np.int32))

        manifest = {
            "schema_version": "hcmc_v3_megaloc_v1.0",
            "artifacts_sha256": {
                "megaloc_ref_pca512_fp16.npy": _sha256(p_ref),
                "megaloc_ref_coords.npy": _sha256(p_coo),
                "megaloc_ref_seq_ids.npy": _sha256(p_seq),
                "pca_mean.npy": _sha256(os.path.join(v3_dir, "pca_mean.npy")),
                "pca_components.npy": _sha256(os.path.join(v3_dir, "pca_components.npy")),
                "pca_scales.npy": _sha256(os.path.join(v3_dir, "pca_scales.npy")),
            },
        }
        with open(os.path.join(v3_dir, "megaloc_v3_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)

        enc = MegaLocEncoder(custom_model=_DeterministicVPRNet(query_vec_16d), device="cpu")
        enc.feat_dim = 16
        loc = _MockLocalizer(ood_mode=ood_mode)
        ocr_ext = SignboardOCRExtractor(custom_ocr_fn=(lambda _im: list(ocr_lines or [])))
        return HCMCV3Engine(
            localizer=loc,
            v3_weights_dir=v3_dir,
            megaloc_encoder=enc,
            verify_checksums=True,
            enable_ocr=True,
            ocr_extractor=ocr_ext,
        )

    def test_four_decision_statuses_and_ocr_vpr_arbitration(self):
        with tempfile.TemporaryDirectory() as tmp:
            q_vec = np.zeros((16,), dtype=np.float32)
            q_vec[0] = 1.0
            far_vec = np.zeros((16,), dtype=np.float32)
            far_vec[1] = 1.0

            # 2 converged multi-sequence ref hits near Cầu Băng Ky / Đình Bình Hòa (Bình Thạnh)
            ref_feats = np.stack([q_vec, q_vec * 0.99, far_vec], axis=0)
            ref_coords = np.asarray([[10.8188, 106.6970], [10.8189, 106.6971], [10.7350, 106.7200]], dtype=np.float32)
            ref_seqs = np.asarray([101, 202, 303], dtype=np.int32)
            im = Image.new("RGB", (200, 200), color=(120, 130, 140))

            # 1) Ambiguous OCR ("Đình Bình Hòa" exists in Binh Thanh & Q7) arbitrated by MegaLoc VPR -> CONFIRMED_OCR_MATCH
            eng_ocr = self._build_engine_in_tmpdir(
                tmp, ref_feats, ref_coords, ref_seqs, q_vec,
                ocr_lines=[{"text": "ĐÌNH BÌNH HÒA", "confidence": 0.95, "bbox_area_ratio": 0.1}],
            )
            res_ocr = eng_ocr.predict_pil(im, top_k=3)
            self.assertEqual(res_ocr["status"], "CONFIRMED_OCR_MATCH")
            self.assertTrue(res_ocr["ocr_evidence"]["arbitrated_by_coords"])
            self.assertEqual(res_ocr["candidates"][0]["district"], "Bình Thạnh")

            # 2) Multi-seq MegaLoc VPR >= 0.38 with foreign geo OOD -> smart override -> CONFIRMED_VPR_MATCH
            eng_vpr = self._build_engine_in_tmpdir(
                tmp, ref_feats, ref_coords, ref_seqs, q_vec,
                ood_mode="foreign_geo", ocr_lines=[],
            )
            res_vpr = eng_vpr.predict_pil(im, top_k=3)
            self.assertEqual(res_vpr["status"], "CONFIRMED_VPR_MATCH")
            self.assertIn("HCMC_VPR_CONFIRMED", res_vpr["warnings"])
            self.assertEqual(res_vpr["candidates"][0]["poi_id"], "poi_bang_ky")

            # 3) Single-sequence hit -> never falsely confirmed -> SUGGESTIONS_ONLY
            single_seqs = np.asarray([101, 101, 303], dtype=np.int32)
            eng_sug = self._build_engine_in_tmpdir(tmp, ref_feats, ref_coords, single_seqs, q_vec, ocr_lines=[])
            res_sug = eng_sug.predict_pil(im, top_k=3)
            self.assertEqual(res_sug["status"], "SUGGESTIONS_ONLY")
            self.assertIn("V3_UNCERTAIN_SUGGESTIONS_ONLY", res_sug["warnings"])

            # 4a) OOD_CLIP_NEGATIVE without strong VPR (>=0.65) or valid POI text -> UNKNOWN
            ood_vec = np.zeros((16,), dtype=np.float32)
            ood_vec[5] = 1.0  # orthogonal to ref_feats (top1_sim=0.0)
            eng_ood = self._build_engine_in_tmpdir(
                tmp, ref_feats, ref_coords, ref_seqs, ood_vec,
                ood_mode="clip_negative",
                ocr_lines=[{"text": "HIGHLANDS COFFEE", "confidence": 0.99, "bbox_area_ratio": 0.2}],
            )
            res_ood = eng_ood.predict_pil(im, top_k=3)
            self.assertEqual(res_ood["status"], "UNKNOWN")
            self.assertEqual(res_ood["candidates"], [])

            # 4b) OOD_CLIP_NEGATIVE + OOD_UNMAPPED_SCENE blocks even if signboard text exists -> UNKNOWN
            eng_ood2 = self._build_engine_in_tmpdir(
                tmp, ref_feats, ref_coords, ref_seqs, ood_vec,
                ood_mode="clip_plus_unmapped",
                ocr_lines=[{"text": "CẦU BĂNG KY", "confidence": 0.99, "bbox_area_ratio": 0.2}],
            )
            res_ood2 = eng_ood2.predict_pil(im, top_k=3)
            self.assertEqual(res_ood2["status"], "UNKNOWN")

            # 4c) Synthetic signboard banner (OOD_CLIP_NEGATIVE alone) with strong unique OCR POI -> rescued!
            eng_sign = self._build_engine_in_tmpdir(
                tmp, ref_feats, ref_coords, ref_seqs, ood_vec,
                ood_mode="clip_negative",
                ocr_lines=[{"text": "CẦU BĂNG KY", "confidence": 0.99, "bbox_area_ratio": 0.2}],
            )
            res_sign = eng_sign.predict_pil(im, top_k=3)
            self.assertEqual(res_sign["status"], "CONFIRMED_OCR_MATCH")
            self.assertIn("HCMC_OCR_CONFIRMED", res_sign["warnings"])

            # 4d) Exact HCMC VPR match (top1_sim >= 0.65) rescues OOD_CLIP_NEGATIVE false reject (e.g. park foliage)
            eng_vpr_rescue = self._build_engine_in_tmpdir(
                tmp, ref_feats, ref_coords, ref_seqs, q_vec,
                ood_mode="clip_negative", ocr_lines=[],
            )
            res_vpr_rescue = eng_vpr_rescue.predict_pil(im, top_k=3)
            self.assertEqual(res_vpr_rescue["status"], "CONFIRMED_VPR_MATCH")
            self.assertIn("HCMC_VPR_CONFIRMED", res_vpr_rescue["warnings"])

    def test_extract_spatial_hypotheses_and_three_diversity_modes(self):
        # Verify spatial NMS clustering + distant GeoCLIP hypothesis
        coords = [
            (10.8188, 106.6970),  # C1 main
            (10.8189, 106.6971),  # inside 250m of C1 -> merged into C1
            (10.7426, 106.6321),  # C2 (~9 km away)
            (10.7940, 106.6630),  # C3 (~4 km away)
            (10.7230, 106.6978),  # C4 (~10 km away)
        ]
        sims = [0.42, 0.39, 0.36, 0.33, 0.30]
        seqs = [1, 2, 3, 4, 5]
        gc_ev = {"top1_lat": 10.8400, "top1_lon": 106.6560, "top1_sim": 0.55, "cluster_spread_km": 1.2}

        hyps = extract_spatial_hypotheses(coords, sims, seqs, geoclip_evidence=gc_ev, min_sep_km=0.8)
        self.assertEqual([h["hypothesis_id"] for h in hyps], ["C1", "C2", "C3", "C4", "GEOCLIP"])
        self.assertEqual(hyps[0]["cluster_count"], 2)
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertGreaterEqual(
                    haversine_distance((hyps[i]["lat"], hyps[i]["lon"]), (hyps[j]["lat"], hyps[j]["lon"])),
                    0.8,
                )

        # Build engine with 6 distinct POIs across 4 clusters to test SINGLE / HYBRID / MULTI_CLUSTER_DIVERSE
        with tempfile.TemporaryDirectory() as tmp:
            q_vec = np.zeros((16,), dtype=np.float32); q_vec[0] = 1.0
            q_high = q_vec.copy()
            # 4 distinct normalized cluster vectors
            v1 = np.zeros((16,), dtype=np.float32); v1[0] = 1.0
            v2 = np.zeros((16,), dtype=np.float32); v2[0] = 0.85; v2[1] = 0.5268
            v3 = np.zeros((16,), dtype=np.float32); v3[0] = 0.80; v3[2] = 0.60
            v4 = np.zeros((16,), dtype=np.float32); v4[0] = 0.75; v4[3] = 0.6614

            # Low similarity query (<0.45) to trigger MULTI_CLUSTER_DIVERSE
            q_low = np.zeros((16,), dtype=np.float32); q_low[0] = 0.35; q_low[10] = 0.9367
            # Medium similarity query (>=0.45, single seq) to trigger HYBRID_DOMINANT_PLUS_ALT
            q_mid = np.zeros((16,), dtype=np.float32); q_mid[0] = 0.55; q_mid[11] = 0.8352

            ref_feats = np.stack([v1, v2, v3, v4], axis=0)
            ref_coords = np.asarray([
                [10.8188, 106.6970],
                [10.7426, 106.6321],
                [10.7940, 106.6630],
                [10.7230, 106.6978],
            ], dtype=np.float32)
            single_seqs = np.asarray([10, 20, 30, 40], dtype=np.int32)

            multi_pois = [
                {"poi_id": "p1a", "name": "Cầu Băng Ky", "name_norm": "cau bang ky", "category": "landmark", "lat": 10.8188, "lon": 106.6970},
                {"poi_id": "p1b", "name": "Cầu Rạch Lăng", "name_norm": "cau rach lang", "category": "landmark", "lat": 10.8195, "lon": 106.6980},
                {"poi_id": "p1c", "name": "Đình Bình Hòa", "name_norm": "dinh binh hoa", "category": "religious", "lat": 10.8170, "lon": 106.6964},
                {"poi_id": "p2", "name": "Công viên Bình Phú", "name_norm": "cong vien binh phu", "category": "park", "lat": 10.7426, "lon": 106.6321},
                {"poi_id": "p3", "name": "Chợ Phạm Văn Hai", "name_norm": "cho pham van hai", "category": "market", "lat": 10.7940, "lon": 106.6630},
                {"poi_id": "p4", "name": "Cầu Rạch Đỉa", "name_norm": "cau rach dia", "category": "landmark", "lat": 10.7230, "lon": 106.6978},
            ]
            im = Image.new("RGB", (200, 200), color=(90, 90, 90))

            def _make(q_arr, seqs_arr):
                eng = self._build_engine_in_tmpdir(tmp, ref_feats, ref_coords, seqs_arr, q_arr, ocr_lines=[])
                eng.localizer.poi_records = multi_pois
                eng.localizer.poi_coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in multi_pois], dtype=np.float64))
                return eng

            res_div = _make(q_low, single_seqs).predict_pil(im, top_k=5)
            self.assertEqual(res_div["candidate_diversity_mode"], "MULTI_CLUSTER_DIVERSE")
            self.assertEqual(len(res_div["candidates"]), 5)
            self.assertEqual(len({c["poi_id"] for c in res_div["candidates"]}), 5)
            hyps_div = {c["hypothesis_id"] for c in res_div["candidates"]}
            self.assertGreaterEqual(len(hyps_div), 3)

            res_hyb = _make(q_mid, single_seqs).predict_pil(im, top_k=5)
            self.assertEqual(res_hyb["candidate_diversity_mode"], "HYBRID_DOMINANT_PLUS_ALT")
            self.assertGreaterEqual(sum(1 for c in res_hyb["candidates"] if c["hypothesis_id"] == "C1"), 3)

            # Converged 2-seq at C1 -> SINGLE_CONFIRMED_CENTER
            conv_feats = np.stack([v1, v1, v2, v3], axis=0)
            conv_coords = np.asarray([
                [10.8188, 106.6970], [10.8189, 106.6971], [10.7426, 106.6321], [10.7940, 106.6630]
            ], dtype=np.float32)
            conv_seqs = np.asarray([10, 11, 20, 30], dtype=np.int32)
            res_conf = self._build_engine_in_tmpdir(tmp, conv_feats, conv_coords, conv_seqs, q_high, ocr_lines=[])
            res_conf.localizer.poi_records = multi_pois
            res_conf.localizer.poi_coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in multi_pois], dtype=np.float64))
            out_conf = res_conf.predict_pil(im, top_k=5)
            self.assertEqual(out_conf["status"], "CONFIRMED_VPR_MATCH")
            self.assertEqual(out_conf["candidate_diversity_mode"], "SINGLE_CONFIRMED_CENTER")

    def test_uncertainty_radius_and_folium_map_with_error_line(self):
        self.assertEqual(estimate_uncertainty_radius_m("CONFIRMED_OCR_MATCH")["expected_error_meters"], 50)
        self.assertEqual(estimate_uncertainty_radius_m("CONFIRMED_VPR_MATCH", cluster_radius_m=120)["expected_error_meters"], 170)
        self.assertEqual(estimate_uncertainty_radius_m("SUGGESTIONS_ONLY", vpr_top1_sim=0.50)["expected_error_meters"], 400)
        self.assertEqual(estimate_uncertainty_radius_m("SUGGESTIONS_ONLY", vpr_top1_sim=0.30)["expected_error_meters"], 1000)
        self.assertEqual(estimate_uncertainty_radius_m("SUGGESTIONS_ONLY", vpr_top1_sim=0.18)["expected_error_meters"], 2500)
        self.assertIsNone(estimate_uncertainty_radius_m("UNKNOWN"))

        cands = [
            {"rank": 1, "name": "Cầu Băng Ky", "lat": 10.8188, "lon": 106.6970, "hypothesis_id": "C1", "hypothesis_sim": 0.35, "scene_match_level": "MATCH", "distance_to_pred_m": 20},
            {"rank": 2, "name": "Công viên Bình Phú", "lat": 10.7426, "lon": 106.6321, "hypothesis_id": "C2", "hypothesis_sim": 0.31, "scene_match_level": "NEUTRAL", "distance_to_pred_m": 150},
        ]
        fmap_gt = create_hcmc_v3_map(
            pred_center=(10.8188, 106.6970),
            candidates=cands,
            expected_error_meters=1000,
            status="SUGGESTIONS_ONLY",
            ground_truth=(10.7426, 106.6321),
            geoclip_center=(10.7900, 106.6800),
        )
        html_gt = fmap_gt._repr_html_()
        self.assertIn("Sai số AI vs GT: 11.05 km", html_gt)
        self.assertIn("Gợi ý gần GT nhất (#2: 0 m)", html_gt)
        self.assertIn("Ground Truth", html_gt)
        self.assertIn("Cầu Băng Ky", html_gt)

        fmap_nogt = create_hcmc_v3_map(pred_center=(10.8188, 106.6970), candidates=cands, expected_error_meters=250, ground_truth=None)
        self.assertIn("Cầu Băng Ky", fmap_nogt._repr_html_())

        from app_v2_test import parse_lat_lon_paste
        self.assertEqual(parse_lat_lon_paste("10.792024, 106.707553"), (10.792024, 106.707553))
        self.assertIsNone(parse_lat_lon_paste("invalid text"))

    def test_smart_arbiter_all_branches_and_name_dedup(self):
        gc_ev = {"top1_lat": 10.7770, "top1_lon": 106.6950, "top1_sim": 0.63, "cluster_spread_km": 0.8}
        va_strong = [(0.86, {"poi_id": "va_dinh", "name": "Dinh Độc Lập", "lat": 10.7769, "lon": 106.6953}), (0.72, {"poi_id": "va_2", "lat": 10.78, "lon": 106.70})]

        # 1) When vpr_top1_sim >= 0.20, Visual Anchor & GeoCLIP MUST NOT steal priority
        a_vpr = select_primary_anchor(
            ocr_confirmed_poi=None,
            vpr_consensus={"top1_lat": 10.8166, "top1_lon": 106.7153, "center_lat": 10.8166, "center_lon": 106.7153, "top1_sim": 0.2466, "distinct_sequences": 1},
            vpr_converged=False,
            corridor_vpr_hit=None,
            va_ranked=va_strong,
            va_strong_global=True,
            geoclip_evidence=gc_ev,
        )
        self.assertEqual(a_vpr["decision_source"], "MEGALOC_TOP1_SUGGESTION")

        # 2) When vpr_top1_sim < 0.20 and VA strong -> VISUAL_ANCHOR_RESCUE
        a_va = select_primary_anchor(
            ocr_confirmed_poi=None,
            vpr_consensus={"top1_lat": 10.7500, "top1_lon": 106.6300, "center_lat": 10.7500, "center_lon": 106.6300, "top1_sim": 0.1950, "distinct_sequences": 1},
            vpr_converged=False,
            corridor_vpr_hit=None,
            va_ranked=va_strong,
            va_strong_global=True,
            geoclip_evidence=gc_ev,
        )
        self.assertEqual(a_va["decision_source"], "VISUAL_ANCHOR_RESCUE")
        self.assertEqual(a_va["status"], "CONFIRMED_LOCAL_AREA")

        # 3) When vpr_top1_sim < 0.185 and VA weak -> GEOCLIP_REGIONAL_RESCUE
        a_gc = select_primary_anchor(
            ocr_confirmed_poi=None,
            vpr_consensus={"top1_lat": 10.7500, "top1_lon": 106.6300, "center_lat": 10.7500, "center_lon": 106.6300, "top1_sim": 0.1650, "distinct_sequences": 1},
            vpr_converged=False,
            corridor_vpr_hit=None,
            va_ranked=[(0.62, {"poi_id": "x", "lat": 10.77, "lon": 106.69})],
            va_strong_global=False,
            geoclip_evidence=gc_ev,
        )
        self.assertEqual(a_gc["decision_source"], "GEOCLIP_REGIONAL_RESCUE")
        self.assertEqual(a_gc["status"], "CONFIRMED_LOCAL_AREA")

        # 4) Name deduplication: 3 duplicate bridge spans of "Cầu Bình Lợi" >40m apart yield only 1 in Top-5
        with tempfile.TemporaryDirectory() as tmp:
            q_vec = np.zeros((16,), dtype=np.float32); q_vec[0] = 1.0
            ref_feats = np.stack([q_vec, q_vec * 0.99], axis=0)
            ref_coords = np.asarray([[10.8239, 106.7064], [10.8240, 106.7065]], dtype=np.float32)
            seqs = np.asarray([1, 2], dtype=np.int32)
            dup_pois = [
                {"poi_id": "bl_1", "name": "Cầu Bình Lợi", "name_norm": "cau binh loi", "category": "landmark", "lat": 10.8239, "lon": 106.7064},
                {"poi_id": "bl_2", "name": "Cầu Bình Lợi", "name_norm": "cau binh loi", "category": "landmark", "lat": 10.8243, "lon": 106.7070},
                {"poi_id": "bl_3", "name": "Cầu Bình Lợi", "name_norm": "cau binh loi", "category": "landmark", "lat": 10.8247, "lon": 106.7076},
                {"poi_id": "other_1", "name": "Công viên Chân Cầu Bình Lợi", "name_norm": "cong vien chan cau binh loi", "category": "park", "lat": 10.8235, "lon": 106.7060},
                {"poi_id": "other_2", "name": "Cầu Rạch Lăng", "name_norm": "cau rach lang", "category": "landmark", "lat": 10.8217, "lon": 106.6988},
            ]
            eng = self._build_engine_in_tmpdir(tmp, ref_feats, ref_coords, seqs, q_vec, ocr_lines=[])
            eng.localizer.poi_records = dup_pois
            eng.localizer.poi_coords_rad = np.radians(np.asarray([[p["lat"], p["lon"]] for p in dup_pois], dtype=np.float64))
            res = eng.predict_pil(Image.new("RGB", (180, 180)), top_k=5)
            names = [c["name"] for c in res["candidates"]]
            self.assertEqual(names.count("Cầu Bình Lợi"), 1)
            self.assertIn("arbiter_decision", res)

    def test_app_v2_test_syntax_and_v3_hooks_valid(self):
        app_path = os.path.join(root_dir, "app_v2_test.py")
        with open(app_path, "r", encoding="utf-8") as f:
            src = f.read()
        ast.parse(src)
        self.assertIn("HCMCV3Engine", src)
        self.assertIn("_render_v3_evidence_inspector", src)
        self.assertIn("create_hcmc_v3_map", src)
        self.assertIn("parse_lat_lon_paste", src)
        self.assertIn("Smart Arbiter", src)
        self.assertIn("TP. Hồ Chí Minh (HCMC Unified V3)", src)
        self.assertIn("MultiRegionRouter", src)


if __name__ == "__main__":
    unittest.main()
