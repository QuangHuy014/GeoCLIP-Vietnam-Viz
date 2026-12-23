# ==============================================================================
# END-TO-END & OFFLINE SANDBOX TESTS: VietnamPOIRetrievalService V2 (P4-09, P4-10)
# ==============================================================================

import io
import json
import os
import shutil
import sys
import tempfile
import unittest

from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.image_input import InvalidImageError
from src.core.pipeline import GeoCLIPService
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService


class TestPOIV2EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cat_dir = os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007")
        if not os.path.exists(os.path.join(cat_dir, "index_manifest.json")):
            raise unittest.SkipTest("Full Catalog V2 indices not built yet.")
        cls.service = VietnamPOIRetrievalService(
            root_dir=root_dir,
            catalog_version="v2_8a77f63ed007",
            variant="B",
            offline=True,
        )
        cls.catalog_by_id = {r["poi_id"]: r for r in cls.service.index.records}

    def test_full_catalog_variants_and_metadata_fidelity(self):
        thien_mu = os.path.abspath(
            os.path.join(root_dir, "..", "UI", "web", "public", "images", "landmarks", "thien-mu.jpg")
        )
        img_path = thien_mu if os.path.exists(thien_mu) else os.path.join(root_dir, "data", "images.jpg")

        for variant in ("A0", "T", "A", "B"):
            res = self.service.predict(img_path, top_k=5, variant=variant)
            self.assertEqual(res["scope"], "vietnam_poi_v2")
            self.assertEqual(res["catalog_count"], 26353)
            self.assertEqual(res["model_variant"], variant)
            self.assertIsNone(res["expected_error_meters"])
            self.assertIn(res["status"], {"SUGGESTIONS_ONLY", "UNKNOWN"})
            seen_ids = set()
            for cand in res["candidates"]:
                pid = cand["poi_id"]
                self.assertNotIn(pid, seen_ids)
                seen_ids.add(pid)
                self.assertIn(pid, self.catalog_by_id)
                rec = self.catalog_by_id[pid]
                self.assertEqual(cand["name"], rec["name"])
                self.assertEqual(cand["lat"], float(rec["lat"]))
                self.assertEqual(cand["lon"], float(rec["lon"]))
                self.assertIsNone(cand["identity_confidence"])

    def test_identical_pixels_different_filename_and_exif_produce_identical_ranking(self):
        sample_path = os.path.join(root_dir, "data", "sample_images", "Kauai.png")
        img = Image.open(sample_path).convert("RGB")
        buf1 = io.BytesIO()
        img.save(buf1, format="JPEG", quality=95)
        raw1 = buf1.getvalue()

        exif = Image.Exif()
        exif[0x010E] = "Highlands Coffee Ho Chi Minh"
        buf2 = io.BytesIO()
        img.save(buf2, format="JPEG", quality=95, exif=exif.tobytes())
        raw2 = buf2.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "landmark_81_saigon.jpg")
            p2 = os.path.join(tmp, "random_name_999.jpg")
            with open(p1, "wb") as f:
                f.write(raw1)
            with open(p2, "wb") as f:
                f.write(raw2)

            r1 = self.service.predict(p1, top_k=5, variant="B")
            r2 = self.service.predict(p2, top_k=5, variant="B")
            self.assertEqual(
                [c["poi_id"] for c in r1["candidates"]],
                [c["poi_id"] for c in r2["candidates"]],
            )
            self.assertEqual(
                [c["ranking_score"] for c in r1["candidates"]],
                [c["ranking_score"] for c in r2["candidates"]],
            )

    def test_single_clip_vision_forward_and_invalid_bytes(self):
        sample_path = os.path.join(root_dir, "data", "images.jpg")
        calls = {"n": 0}
        orig = self.service.image_encoder.CLIP.get_image_features

        def spy(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        self.service.image_encoder.CLIP.get_image_features = spy
        try:
            _ = self.service.predict(sample_path, top_k=5, variant="B")
        finally:
            self.service.image_encoder.CLIP.get_image_features = orig
        self.assertEqual(calls["n"], 1)

        with self.assertRaises(InvalidImageError):
            self.service.predict_bytes(b"corrupt-bytes")

    def test_isolated_runtime_no_gallery_no_ocr_no_csv(self):
        """
        Verify V2 runs offline in an isolated root directory containing NO data/images,
        NO visual_index.pt, NO pilot_pn_gv, and NO vietnam_landmarks.csv.
        """
        with tempfile.TemporaryDirectory() as iso_root:
            # Copy only configs, weights, and data/poi_v2/<version> via symlinks/junctions or minimal copies
            os.makedirs(os.path.join(iso_root, "data", "poi_v2"), exist_ok=True)
            os.makedirs(os.path.join(iso_root, "weights", "places365"), exist_ok=True)
            shutil.copytree(
                os.path.join(root_dir, "configs"),
                os.path.join(iso_root, "configs"),
            )
            shutil.copy2(
                os.path.join(root_dir, "weights", "image_encoder_mlp_weights.pth"),
                os.path.join(iso_root, "weights", "image_encoder_mlp_weights.pth"),
            )
            for fn in ("categories_places365.txt", "model_manifest.json", "resnet18_places365_state_dict.pt"):
                shutil.copy2(
                    os.path.join(root_dir, "weights", "places365", fn),
                    os.path.join(iso_root, "weights", "places365", fn),
                )
            shutil.copytree(
                os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007"),
                os.path.join(iso_root, "data", "poi_v2", "v2_8a77f63ed007"),
            )

            self.assertFalse(os.path.exists(os.path.join(iso_root, "data", "images")))
            self.assertFalse(os.path.exists(os.path.join(iso_root, "data", "vietnam_landmarks.csv")))

            geo_svc = GeoCLIPService(root_dir=iso_root, scope="vietnam_poi_v2", variant="B", offline=True)
            self.assertIsNone(geo_svc.ocr_extractor)
            self.assertIsNone(geo_svc.hybrid_retriever)
            res = geo_svc.predict(os.path.join(root_dir, "data", "images.jpg"), top_k=5)
            self.assertEqual(res["catalog_count"], 26353)
            self.assertLessEqual(len(res["candidates"]), 5)


if __name__ == "__main__":
    unittest.main()
