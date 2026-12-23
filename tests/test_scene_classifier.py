# ==============================================================================
# UNIT & FAILURE TESTS: Places365 SceneClassifier & Safe Image Input (P3-02,03,04,07)
# ==============================================================================

import hashlib
import io
import json
import os
import pickle
import sys
import tempfile
import unittest

import numpy as np
import torch
import torchvision.models as models
from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.image_input import (
    InvalidImageError,
    decode_image_bytes,
    preprocess_for_places365,
)
from src.core.scene_classifier import (
    NUM_PLACES365_CLASSES,
    SceneClassifier,
    get_scene_classifier,
    load_places365_labels,
)

LABELS_PATH = os.path.join(root_dir, "weights", "places365", "categories_places365.txt")


def _encode_pil(img: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


class _UnsafePicklePayload:
    pass


class TestImageInputAndPreprocessing(unittest.TestCase):
    def test_official_places365_preprocessing_exact_math(self):
        # Constant mid-gray RGB=128 image -> 128/255 = 0.5019608
        arr = np.full((300, 400, 3), 128, dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        t = preprocess_for_places365(img)
        self.assertEqual(t.shape, (1, 3, 224, 224))
        self.assertEqual(t.dtype, torch.float32)

        val = 128.0 / 255.0
        exp_r = (val - 0.485) / 0.229
        exp_g = (val - 0.456) / 0.224
        exp_b = (val - 0.406) / 0.225
        self.assertAlmostEqual(float(t[0, 0].mean()), exp_r, places=4)
        self.assertAlmostEqual(float(t[0, 1].mean()), exp_g, places=4)
        self.assertAlmostEqual(float(t[0, 2].mean()), exp_b, places=4)

    def test_grayscale_rgba_and_exif_stripping_parity(self):
        gray = Image.fromarray(np.full((120, 120), 200, dtype=np.uint8), mode="L")
        rgba = Image.fromarray(np.full((120, 120, 4), 200, dtype=np.uint8), mode="RGBA")
        t_gray = preprocess_for_places365(decode_image_bytes(_encode_pil(gray, "PNG")))
        t_rgba = preprocess_for_places365(decode_image_bytes(_encode_pil(rgba, "PNG")))
        self.assertEqual(t_gray.shape, (1, 3, 224, 224))
        self.assertEqual(t_rgba.shape, (1, 3, 224, 224))

        # Same pixels with vs without EXIF must yield identical tensor
        rgb = Image.fromarray(np.random.default_rng(42).integers(0, 255, (160, 160, 3), dtype=np.uint8))
        raw_no_exif = _encode_pil(rgb, "JPEG", quality=95)
        exif = Image.Exif()
        exif[0x010E] = "Secret GPS / Location Hint"
        raw_with_exif = _encode_pil(rgb, "JPEG", quality=95, exif=exif.tobytes())

        img_a = decode_image_bytes(raw_no_exif)
        img_b = decode_image_bytes(raw_with_exif)
        self.assertEqual(img_a.info, {})
        self.assertEqual(img_b.info, {})
        self.assertTrue(torch.allclose(preprocess_for_places365(img_a), preprocess_for_places365(img_b)))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(InvalidImageError) as ctx:
            decode_image_bytes(b"")
        self.assertEqual(ctx.exception.code, "EMPTY_IMAGE")

        with self.assertRaises(InvalidImageError) as ctx2:
            decode_image_bytes(b"not-an-image")
        self.assertEqual(ctx2.exception.code, "CORRUPT_IMAGE")

        gif = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        with self.assertRaises(InvalidImageError) as ctx3:
            decode_image_bytes(_encode_pil(gif, "GIF"))
        self.assertEqual(ctx3.exception.code, "UNSUPPORTED_FORMAT")

        small = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        with self.assertRaises(InvalidImageError) as ctx4:
            decode_image_bytes(_encode_pil(small, "PNG"), max_bytes=10)
        self.assertEqual(ctx4.exception.code, "IMAGE_TOO_LARGE")

        with self.assertRaises(InvalidImageError) as ctx5:
            decode_image_bytes(_encode_pil(small, "PNG"), max_pixels=3000)
        self.assertEqual(ctx5.exception.code, "IMAGE_PIXELS_EXCEEDED")

        with self.assertRaises(InvalidImageError) as ctx6:
            decode_image_bytes(_encode_pil(small, "PNG"), max_pixels=1000)
        self.assertEqual(ctx6.exception.code, "DECOMPRESSION_BOMB")

        # Multi-frame animated WebP rejected
        f1 = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        f2 = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8))
        buf_anim = io.BytesIO()
        f1.save(buf_anim, format="WEBP", save_all=True, append_images=[f2])
        with self.assertRaises(InvalidImageError) as ctx7:
            decode_image_bytes(buf_anim.getvalue())
        self.assertEqual(ctx7.exception.code, "MULTI_FRAME_UNSUPPORTED")


class TestSceneClassifier(unittest.TestCase):
    def test_labels_365_valid(self):
        labels = load_places365_labels(LABELS_PATH)
        self.assertEqual(len(labels), 365)
        self.assertEqual(labels[0], "airfield")
        self.assertEqual(labels[99], "coffee_shop")
        self.assertEqual(labels[364], "zen_garden")

    def test_missing_weights_sets_unavailable(self):
        clf = SceneClassifier(
            weights_path=os.path.join(root_dir, "weights", "places365", "does_not_exist.pt"),
            labels_path=LABELS_PATH,
            device="cpu",
        )
        self.assertEqual(clf.status, "UNAVAILABLE")
        self.assertIn("MISSING_WEIGHTS", clf.unavailable_reason)
        res = clf.predict_tensor(torch.zeros((1, 3, 224, 224)))
        self.assertEqual(res["status"], "UNAVAILABLE")
        self.assertEqual(res["top_scenes"], [])

    def test_corrupt_and_unsafe_pickle_rejected_by_weights_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_pt = os.path.join(tmp, "unsafe.pt")
            with open(bad_pt, "wb") as f:
                pickle.dump({"state_dict": _UnsafePicklePayload()}, f)

            clf = SceneClassifier(
                weights_path=bad_pt,
                labels_path=LABELS_PATH,
                manifest_path=None,
                device="cpu",
            )
            self.assertEqual(clf.status, "UNAVAILABLE")
            self.assertIn("LOAD_FAILED", clf.unavailable_reason)

    def test_checksum_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "r18.pt")
            m = models.resnet18(weights=None, num_classes=365)
            torch.save(m.state_dict(), pt_path)

            manifest_path = os.path.join(tmp, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({"checkpoint": {"sha256": "0" * 64}}, f)

            clf = SceneClassifier(
                weights_path=pt_path,
                labels_path=LABELS_PATH,
                manifest_path=manifest_path,
                device="cpu",
            )
            self.assertEqual(clf.status, "UNAVAILABLE")
            self.assertIn("SHA256 mismatch", clf.unavailable_reason)

    def test_strict_state_dict_module_strip_softmax_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = models.resnet18(weights=None, num_classes=NUM_PLACES365_CLASSES)
            prefixed_sd = {f"module.{k}": v for k, v in m.state_dict().items()}
            pt_path = os.path.join(tmp, "r18_clean.pt")
            torch.save({"state_dict": prefixed_sd}, pt_path)

            with open(pt_path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            manifest_path = os.path.join(tmp, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({"checkpoint": {"sha256": sha}}, f)

            clf1 = get_scene_classifier(pt_path, LABELS_PATH, manifest_path, device="cpu")
            clf2 = get_scene_classifier(pt_path, LABELS_PATH, manifest_path, device="cpu")
            self.assertIs(clf1, clf2)
            self.assertIn(clf1.status, {"AVAILABLE", "UNCERTAIN"})

            img = Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8))
            r1 = clf1.predict_image(img, top_k=5, mapped_indices=[99, 254, 284])
            r2 = clf1.predict_image(img, top_k=5, mapped_indices=[99, 254, 284])

            self.assertEqual(len(r1["top_scenes"]), 5)
            self.assertAlmostEqual(float(r1["probs"].sum()), 1.0, places=5)
            self.assertTrue(torch.allclose(r1["probs"], r2["probs"], atol=1e-6))
            self.assertIsNotNone(r1["mapped_mass"])

            with self.assertRaises(ValueError):
                clf1.predict_tensor(torch.zeros((1, 3, 100, 100)))

    def test_real_provisioned_checkpoint_if_present(self):
        real_pt = os.path.join(root_dir, "weights", "places365", "resnet18_places365_state_dict.pt")
        real_manifest = os.path.join(root_dir, "weights", "places365", "model_manifest.json")
        sample_img = os.path.join(root_dir, "data", "sample_images", "Kauai.png")
        if not os.path.exists(real_pt):
            self.skipTest("Real Places365 weights not provisioned in this environment.")
        clf = SceneClassifier(weights_path=real_pt, labels_path=LABELS_PATH, manifest_path=real_manifest, device="cpu")
        self.assertEqual(clf.status, "AVAILABLE", clf.unavailable_reason)
        with open(sample_img, "rb") as f:
            res = clf.predict_bytes(f.read(), top_k=5)
        self.assertEqual(res["status"], "AVAILABLE")
        self.assertAlmostEqual(float(res["probs"].sum()), 1.0, places=5)
        self.assertIn(res["top_scenes"][0]["label"], {"valley", "mountain", "cliff", "butte", "canyon"})


if __name__ == "__main__":
    unittest.main()
