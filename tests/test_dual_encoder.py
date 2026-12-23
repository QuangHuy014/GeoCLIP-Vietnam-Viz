# ==============================================================================
# UNIT TESTS: Dual Image Encoder & Text Prompt Generator (P4-01, P4-02)
# ==============================================================================

import os
import sys
import unittest

import numpy as np
import torch
from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.image_encoder import StandaloneImageEncoder
from src.retrieval.poi_text_index import (
    build_poi_prompt,
    build_unique_prompt_table,
    load_prompt_config,
)


class TestDualEncoderAndPrompts(unittest.TestCase):
    def test_require_pretrained_mlp_fails_fast(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        with self.assertRaises(FileNotFoundError):
            StandaloneImageEncoder(
                mlp_weights_path=os.path.join(root_dir, "weights", "nonexistent_mlp.pth"),
                device="cpu",
                offline=True,
                require_pretrained_mlp=True,
            )

    def test_encode_dual_single_clip_forward_and_forward_parity(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        mlp_path = os.path.join(root_dir, "weights", "image_encoder_mlp_weights.pth")
        enc = StandaloneImageEncoder(
            mlp_weights_path=mlp_path,
            device="cpu",
            offline=True,
            require_pretrained_mlp=True,
        )
        self.assertTrue(enc.mlp_loaded)

        img = Image.fromarray(np.full((224, 224, 3), 120, dtype=np.uint8))
        pix = enc.preprocess_image(img)

        call_count = {"n": 0}
        orig_fn = enc.CLIP.get_image_features

        def spy_get_image_features(*args, **kwargs):
            call_count["n"] += 1
            return orig_fn(*args, **kwargs)

        enc.CLIP.get_image_features = spy_get_image_features
        with torch.inference_mode():
            z_clip, z_geo_raw = enc.encode_dual(pix)
        self.assertEqual(call_count["n"], 1, "encode_dual must invoke CLIP vision backbone only once")

        with torch.inference_mode():
            z_legacy = enc(pix)
        self.assertEqual(tuple(z_clip.shape), (1, 768))
        self.assertEqual(tuple(z_geo_raw.shape), (1, 512))
        self.assertAlmostEqual(float(z_clip.norm(dim=-1)), 1.0, places=5)
        self.assertTrue(torch.allclose(z_geo_raw, z_legacy, atol=1e-6))

    def test_prompt_builder_rules(self):
        cfg = load_prompt_config()
        r_generic = {
            "poi_id": "id1",
            "name": "Highlands Coffee",
            "category": "cafe",
            "category_label_en": "coffee shop or cafe",
            "description_kind": "GENERIC_TEMPLATE",
            "description": None,
            "description_raw": "Quán Cà phê / Check-in tại Việt Nam",
            "lat": 10.77,
            "lon": 106.70,
        }
        r_generic_2 = dict(r_generic, poi_id="id2", lat=21.02, lon=105.85)
        r_desc = {
            "poi_id": "id3",
            "name": "Landmark 81",
            "category": "architecture",
            "category_label_en": "skyscraper or modern tower",
            "description_kind": "DESCRIPTIVE",
            "description": "Tòa nhà cao nhất Việt Nam tại quận Bình Thạnh",
        }
        r_unk = {
            "poi_id": "id4",
            "name": "Địa Điểm Lạ",
            "category": "unknown",
            "category_label_en": "",
            "description_kind": "MISSING",
            "description": None,
        }

        p1 = build_poi_prompt(r_generic, cfg)
        self.assertEqual(p1, "a photo of a coffee shop or cafe named Highlands Coffee")
        self.assertNotIn("tại Việt Nam", p1)
        self.assertNotIn("10.77", p1)

        p3 = build_poi_prompt(r_desc, cfg)
        self.assertIn("Tòa nhà cao nhất Việt Nam", p3)

        p4 = build_poi_prompt(r_unk, cfg)
        self.assertEqual(p4, "a photo of a place named Địa Điểm Lạ")

        unique_prompts, row_to_idx, _ = build_unique_prompt_table(
            [r_generic, r_generic_2, r_desc, r_unk], cfg
        )
        self.assertEqual(len(unique_prompts), 3)
        self.assertEqual(row_to_idx[0], row_to_idx[1])
        self.assertEqual(len(row_to_idx), 4)


if __name__ == "__main__":
    unittest.main()
