# ==============================================================================
# TEST SUITE: Lam Dong V5-3 — MegaLoc LoRA POI training components
#   internet-photo augmentation, P x K class-balanced sampler, Multi-Similarity
#   loss behaviour, and the megaloc_lora backbone guard. No model weights loaded.
# ==============================================================================

import os
import random
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from training.train_poi_retrieval import MultiSimilarityLoss, PKSampler, augment_internet_pil  # noqa: E402


class TestAugmentation(unittest.TestCase):
    def test_returns_rgb_and_varies(self):
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8))
        outs = [augment_internet_pil(img, random.Random(s)) for s in range(12)]
        self.assertTrue(all(o.mode == "RGB" and min(o.size) >= 50 for o in outs))
        self.assertGreater(len({o.size for o in outs}), 1)


class TestPKSampler(unittest.TestCase):
    def test_batches_have_p_classes_times_k(self):
        labels = [0] * 10 + [1] * 3 + [2] * 6 + [3] * 1  # class 3 (1 photo) cannot form positives
        s = PKSampler(labels, p=3, k=4, batches_per_epoch=5, seed=1)
        batches = list(iter(s))
        self.assertEqual(len(batches), 5)
        for b in batches:
            self.assertEqual(len(b), 12)
            cls = [labels[i] for i in b]
            self.assertEqual(len(set(cls)), 3)
            self.assertNotIn(3, cls)


class TestMultiSimilarityLoss(unittest.TestCase):
    def test_lower_for_well_separated_classes(self):
        torch.manual_seed(0)
        y = torch.tensor([0, 0, 1, 1, 2, 2])
        centers = F.normalize(torch.randn(3, 16), dim=-1)
        good = F.normalize(centers[y] + 0.01 * torch.randn(6, 16), dim=-1)
        bad = F.normalize(torch.randn(6, 16), dim=-1)
        crit = MultiSimilarityLoss()
        self.assertLess(float(crit(good, y)), float(crit(bad, y)))

    def test_gradient_flows_and_single_class_is_zero(self):
        z = torch.randn(4, 8, requires_grad=True)
        loss = MultiSimilarityLoss()(F.normalize(z, dim=-1), torch.tensor([0, 0, 1, 1]))
        loss.backward()
        self.assertIsNotNone(z.grad)
        same = MultiSimilarityLoss()(F.normalize(torch.randn(3, 8), dim=-1), torch.tensor([5, 5, 5]))
        self.assertEqual(float(same), 0.0)


class TestLoraBackboneGuard(unittest.TestCase):
    def test_missing_checkpoint_is_reported(self):
        from src.core.place_encoder import PlaceEncoder
        old = os.environ.get("V5_MEGALOC_LORA")
        os.environ["V5_MEGALOC_LORA"] = os.path.join(ROOT_DIR, "no_such_dir", "x.pt")
        try:
            with self.assertRaises(FileNotFoundError):
                PlaceEncoder("megaloc_lora")
        finally:
            if old is None:
                os.environ.pop("V5_MEGALOC_LORA", None)
            else:
                os.environ["V5_MEGALOC_LORA"] = old


if __name__ == "__main__":
    unittest.main()
