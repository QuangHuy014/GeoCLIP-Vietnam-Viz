# ==============================================================================
# UNIT & INTEGRATION TESTS: Stage LD-0 (Multi-Region Architecture & Lam Dong)
# ==============================================================================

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

from src.core.hcmc_location_encoder import HCMCGeoLocationEncoder, TrainableImageEncoderMLP
from src.core.megaloc_encoder import MegaLocEncoder, save_pca_artifacts
from src.core.ocr_extractor import SignboardOCRExtractor
from src.retrieval.address_formatter import OfflineRegionAdminResolver, format_poi_address_fields
from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
from src.retrieval.public_response import FORBIDDEN_INTERNAL_KEYS, sanitize_public_response
from src.retrieval.region_config import list_configured_regions, load_region_config, resolve_region_paths
from src.retrieval.regional_localizer import RegionalLocalizer
from src.retrieval.regional_v3_engine import RegionalV3Engine


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _MockClip:
    pass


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
    labels = ["waterfall", "lake", "park"]

    def predict_tensor(self, _t, top_k=3, mapped_indices=None):
        return {
            "status": "AVAILABLE",
            "probs": np.asarray([0.8, 0.1, 0.1], dtype=np.float32),
            "top_scenes": [{"label": "waterfall", "scene_score": 0.8}],
        }


class _MockSceneMapper:
    def compute_compatibility(self, _probs, _labels):
        return {"informative": True, "scores": {"viewpoint": 0.85, "landmark": 0.8, "cafe": 0.1}}


class _MockOODGuard:
    def evaluate(self, **_kwargs):
        return {"is_ood": False, "reasons": [], "signals": {}}


class _MockService:
    def __init__(self, rdir: str):
        self.root_dir = rdir
        self.device = "cpu"
        self.offline = True
        self.chunk_size = None
        self.image_encoder = _MockImageEncoder()
        self.scene_classifier = _MockSceneClassifier()
        self.scene_mapper = _MockSceneMapper()
        self.mapped_scene_indices = [0, 1, 2]
        self.ood_guard = _MockOODGuard()
        self.index = type("Idx", (), {"text_matrix": torch.zeros((2, 768)), "geo_matrix": torch.zeros((2, 512)), "poi_ids": []})()


class _FakeMegaLocModel(nn.Module):
    def __init__(self, vec: np.ndarray):
        super().__init__()
        self.register_buffer("vec", torch.from_numpy(vec.astype(np.float32)))

    def forward(self, x):
        return self.vec.unsqueeze(0).expand(x.shape[0], -1)


class _DummyOCRExtractor(SignboardOCRExtractor):
    def __init__(self):
        super().__init__(backend="easyocr", lazy_init=True)

    def extract_lines_detailed(self, image, max_side=1024, min_conf=0.4):
        return []


class TestLD0MultiRegionFoundation(unittest.TestCase):
    def test_region_configs_and_discovery(self):
        hcmc_cfg = load_region_config("hcmc", root_dir=root_dir)
        ld_cfg = load_region_config("lamdong", root_dir=root_dir)

        self.assertEqual(hcmc_cfg["province_name"], "TP. Hồ Chí Minh")
        self.assertEqual(ld_cfg["province_name"], "Tỉnh Lâm Đồng")
        self.assertEqual(len(ld_cfg["zones"]), 3)
        self.assertEqual(len(ld_cfg["admin_units"]), 12)
        unit_names = {u["name"] for u in ld_cfg["admin_units"]}
        for expected in ("TP. Đà Lạt", "TP. Bảo Lộc", "Huyện Lạc Dương", "Huyện Đức Trọng", "Huyện Đơn Dương", "Huyện Di Linh", "Huyện Lâm Hà"):
            self.assertIn(expected, unit_names)

        regions = {r["region_id"]: r for r in list_configured_regions(root_dir)}
        self.assertIn("hcmc", regions)
        self.assertIn("lamdong", regions)
        self.assertTrue(regions["hcmc"]["geoclip_ready"])
        self.assertTrue(regions["hcmc"]["v3_ready"])
        self.assertTrue(regions["lamdong"]["geoclip_ready"])
        self.assertTrue(regions["lamdong"]["v3_ready"])

    def test_lamdong_offline_admin_resolver_and_normalization(self):
        ld_cfg = load_region_config("lamdong", root_dir=root_dir)
        sample_pois = [
            {"poi_id": "ld_1", "name": "Hồ Xuân Hương", "lat": 11.9415, "lon": 108.4422, "district": "TP. Đà Lạt", "province": "Tỉnh Lâm Đồng"},
            {"poi_id": "ld_2", "name": "Thác Pongour", "lat": 11.6886, "lon": 108.3344, "district": None, "province": "Lâm Đồng", "address": None},
            {"poi_id": "ld_3", "name": "Thác Đamb'ri", "lat": 11.6130, "lon": 107.7520, "district": "Bao Loc City", "province": "Lam Dong Province"},
            {"poi_id": "ld_4", "name": "Đỉnh LangBiang", "lat": 12.0468, "lon": 108.4396, "district": None, "province": "Đà Lạt", "address": "Ward 3, Da Lat City, Lam Dong Province"},
            {"poi_id": "ld_5", "name": "Thác Voi", "lat": 11.8255, "lon": 108.3360, "district": None, "province": None},
        ]
        resolver = OfflineRegionAdminResolver(ld_cfg, sample_pois)

        f1 = format_poi_address_fields(sample_pois[0], resolver=resolver)
        self.assertEqual(f1["district"], "TP. Đà Lạt")
        self.assertEqual(f1["province"], "Tỉnh Lâm Đồng")
        self.assertEqual(f1["address"], "TP. Đà Lạt, Tỉnh Lâm Đồng")

        f2 = format_poi_address_fields(sample_pois[1], resolver=resolver)
        self.assertEqual(f2["district"], "Huyện Đức Trọng")
        self.assertEqual(f2["address"], "Khu vực Huyện Đức Trọng, Tỉnh Lâm Đồng")
        self.assertNotIn("TP. Hồ Chí Minh", f2["address"])

        f3 = format_poi_address_fields(sample_pois[2], resolver=resolver)
        self.assertEqual(f3["district"], "TP. Bảo Lộc")
        self.assertEqual(f3["address"], "TP. Bảo Lộc, Tỉnh Lâm Đồng")

        f4 = format_poi_address_fields(sample_pois[3], resolver=resolver)
        self.assertEqual(f4["address"], "Phường 3, TP. Đà Lạt, Tỉnh Lâm Đồng")
        self.assertEqual(f4["province"], "Tỉnh Lâm Đồng")

        f5 = format_poi_address_fields(sample_pois[4], resolver=resolver)
        self.assertEqual(f5["district"], "Huyện Lâm Hà")
        self.assertEqual(f5["address"], "Khu vực Huyện Lâm Hà, Tỉnh Lâm Đồng")

        # Stop-word guard blocks generic city-only OCR matches in Lam Dong
        matcher = OCRPOIMatcher([{"poi_id": "cafe_dl", "name": "Đà Lạt", "name_norm": "da lat", "lat": 11.94, "lon": 108.45, "category": "cafe"}])
        self.assertEqual(matcher.match_pois("Chào mừng đến Đà Lạt"), [])

    def test_regional_localizer_and_v3_engine_work_for_lamdong_in_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ld_cfg = load_region_config("lamdong", root_dir=root_dir)
            # Point paths inside isolated tempdir
            gc_dir = os.path.join(tmp, "weights", "geoclip_lamdong")
            v3_dir = os.path.join(tmp, "weights", "lamdong_v3")
            data_dir = os.path.join(tmp, "data", "lamdong_v1")
            os.makedirs(gc_dir, exist_ok=True)
            os.makedirs(v3_dir, exist_ok=True)
            os.makedirs(data_dir, exist_ok=True)

            # Build synthetic Lam Dong POIs
            osm_path = os.path.join(data_dir, "lamdong_osm_pois.jsonl")
            sub_path = os.path.join(data_dir, "lamdong_catalog_v2_subset.jsonl")
            pois = [
                {
                    "poi_id": "ld_osm_datanla",
                    "name": "Thác Datanla",
                    "name_norm": "thac datanla",
                    "category": "viewpoint",
                    "category_raw": "Thác nước / Thắng cảnh",
                    "lat": 11.9022,
                    "lon": 108.4495,
                    "province": "Lâm Đồng",
                    "district": "Da Lat City",
                    "address": None,
                    "source_dataset": "osm_overpass_lamdong",
                },
                {
                    "poi_id": "ld_osm_hxh",
                    "name": "Hồ Xuân Hương",
                    "name_norm": "ho xuan huong",
                    "category": "park",
                    "category_raw": "Hồ / Cảnh quan",
                    "lat": 11.9415,
                    "lon": 108.4422,
                    "province": "Tỉnh Lâm Đồng",
                    "district": None,
                    "address": "Phường 1, TP. Đà Lạt",
                    "source_dataset": "osm_overpass_lamdong",
                },
            ]
            with open(osm_path, "w", encoding="utf-8") as f:
                for p in pois:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            with open(sub_path, "w", encoding="utf-8") as f:
                f.write("")

            # Build valid GeoCLIP-LamDong weights + SHA256 manifest
            mlp = TrainableImageEncoderMLP(base_mlp_weights_path=None, dropout_p=0.0)
            loc = HCMCGeoLocationEncoder(sigmas=(1.0, 16.0, 256.0, 2048.0, 8192.0), device="cpu")
            mlp_path = os.path.join(gc_dir, "image_encoder_mlp_lamdong.pth")
            loc_path = os.path.join(gc_dir, "location_encoder_lamdong.pth")
            coords_path = os.path.join(gc_dir, "lamdong_gps_coords.npy")
            emb_path = os.path.join(gc_dir, "lamdong_geo_embeddings.npy")
            torch.save(mlp.mlp.state_dict(), mlp_path)
            torch.save(loc.state_dict(), loc_path)
            np.save(coords_path, np.asarray([[11.9022, 108.4495], [11.9415, 108.4422]], dtype=np.float32))
            gal = np.zeros((2, 512), dtype=np.float32)
            gal[0, 0] = 1.0
            gal[1, 1] = 1.0
            np.save(emb_path, gal)
            with open(os.path.join(gc_dir, "model_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "schema_version": "geoclip_lamdong_v1.0",
                    "clip_model_name": "openai/clip-vit-large-patch14",
                    "artifacts": {
                        "image_encoder_mlp_lamdong.pth": _sha256(mlp_path),
                        "lamdong_gps_coords.npy": _sha256(coords_path),
                        "lamdong_geo_embeddings.npy": _sha256(emb_path),
                    },
                }, f)

            # Build valid Lam Dong V3 PCA index + SHA256 manifest
            raw_dim, pca_dim = 16, 16
            pca_dict = {
                "mean": np.zeros((raw_dim,), dtype=np.float16),
                "components": np.eye(pca_dim, dtype=np.float16),
                "scales": np.ones((pca_dim,), dtype=np.float32),
            }
            save_pca_artifacts(v3_dir, pca_dict)
            q_vec = np.zeros((pca_dim,), dtype=np.float32)
            q_vec[0] = 1.0
            ref_feats = np.stack([q_vec, q_vec * 0.99], axis=0).astype(np.float16)
            ref_coords = np.asarray([[11.9022, 108.4495], [11.9024, 108.4497]], dtype=np.float32)
            ref_seqs = np.asarray([10, 20], dtype=np.int32)
            f_p = os.path.join(v3_dir, "megaloc_ref_pca512_fp16.npy")
            c_p = os.path.join(v3_dir, "megaloc_ref_coords.npy")
            s_p = os.path.join(v3_dir, "megaloc_ref_seq_ids.npy")
            np.save(f_p, ref_feats)
            np.save(c_p, ref_coords)
            np.save(s_p, ref_seqs)
            with open(os.path.join(v3_dir, "megaloc_v3_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "schema_version": "lamdong_v3_megaloc_v1.0",
                    "artifacts_sha256": {
                        "megaloc_ref_pca512_fp16.npy": _sha256(f_p),
                        "megaloc_ref_coords.npy": _sha256(c_p),
                        "megaloc_ref_seq_ids.npy": _sha256(s_p),
                        "pca_mean.npy": _sha256(os.path.join(v3_dir, "pca_mean.npy")),
                        "pca_components.npy": _sha256(os.path.join(v3_dir, "pca_components.npy")),
                        "pca_scales.npy": _sha256(os.path.join(v3_dir, "pca_scales.npy")),
                    },
                }, f)

            # Copy prompt config & patch region_cfg paths inside tmp
            os.makedirs(os.path.join(tmp, "configs", "places365"), exist_ok=True)
            src_prompts = os.path.join(root_dir, "configs", "places365", "text_prompts.json")
            with open(src_prompts, "r", encoding="utf-8") as f:
                pr_txt = f.read()
            with open(os.path.join(tmp, "configs", "places365", "text_prompts.json"), "w", encoding="utf-8") as f:
                f.write(pr_txt)

            ld_cfg_tmp = dict(ld_cfg)
            ld_cfg_tmp["paths"] = {
                "osm_pois_jsonl": osm_path,
                "catalog_subset_jsonl": sub_path,
                "geoclip_weights_dir": gc_dir,
                "v3_weights_dir": v3_dir,
            }

            svc = _MockService(tmp)
            localizer = RegionalLocalizer(
                shared_service=svc,
                load_base_for_compare=False,
                enable_ocr=True,
                ocr_extractor=_DummyOCRExtractor(),
                region_config=ld_cfg_tmp,
            )
            # Attach dummy tokenizer behavior safely by setting tokenizer=None for CLIP text skip in mock
            localizer.tokenizer = None

            raw_vec = np.zeros((raw_dim,), dtype=np.float32)
            raw_vec[0] = 1.0
            megaloc = MegaLocEncoder(custom_model=_FakeMegaLocModel(raw_vec), offline=True, device="cpu")
            megaloc.feat_dim = raw_dim
            engine = RegionalV3Engine(
                localizer=localizer,
                megaloc_encoder=megaloc,
                verify_checksums=True,
                enable_ocr=True,
                ocr_extractor=_DummyOCRExtractor(),
            )

            res = engine.predict_pil(Image.new("RGB", (224, 224)), top_k=2, skip_ood_guard=True)
            self.assertEqual(res["scope"], "lamdong_v3")
            self.assertEqual(res["region_id"], "lamdong")
            self.assertEqual(res["province"], "Tỉnh Lâm Đồng")
            self.assertEqual(res["status"], "CONFIRMED_VPR_MATCH")
            self.assertEqual(res["candidates"][0]["name"], "Thác Datanla")
            self.assertEqual(res["candidates"][0]["province"], "Tỉnh Lâm Đồng")
            self.assertIn("TP. Đà Lạt", res["candidates"][0]["address"])
            self.assertNotIn("TP. Hồ Chí Minh", res["candidates"][0]["address"])

            pub = sanitize_public_response(res)
            self.assertEqual(pub["status_code"], "MATCHED")
            self.assertEqual(pub["candidates"][0]["province"], "Tỉnh Lâm Đồng")
            self.assertFalse(set(pub.keys()).intersection(FORBIDDEN_INTERNAL_KEYS))


if __name__ == "__main__":
    unittest.main()
