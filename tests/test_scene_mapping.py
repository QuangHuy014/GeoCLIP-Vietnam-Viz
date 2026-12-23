# ==============================================================================
# UNIT TESTS: Places365 365/365 Scene-to-Taxonomy Mapping (P3-05, P3-07)
# ==============================================================================

import os
import sys
import unittest

import torch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.scene_classifier import load_places365_labels
from src.retrieval.scene_mapping import SceneCategoryMapper

LABELS_PATH = os.path.join(root_dir, "weights", "places365", "categories_places365.txt")


class TestSceneMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = load_places365_labels(LABELS_PATH)
        cls.mapper = SceneCategoryMapper(labels=cls.labels)

    def test_365_complete_and_weights_valid(self):
        self.mapper.validate_against_labels(self.labels)
        mapped = self.mapper.mapped_scene_indices(self.labels)
        self.assertGreater(len(mapped), 100)
        self.assertLess(len(mapped), 365)

    def test_coffee_shop_and_hotel_room_compatibility(self):
        probs = torch.zeros(365, dtype=torch.float32)
        coffee_idx = self.labels.index("coffee_shop")
        probs[coffee_idx] = 0.85
        probs[self.labels.index("restaurant")] = 0.15
        res = self.mapper.compute_compatibility(probs, self.labels)
        self.assertTrue(res["informative"])
        self.assertAlmostEqual(res["mapped_mass"], 1.0, places=5)
        self.assertGreater(res["scores"]["cafe"], res["scores"]["restaurant"])

        # hotel_room must NOT falsely confirm resort
        probs_h = torch.zeros(365, dtype=torch.float32)
        probs_h[self.labels.index("hotel_room")] = 1.0
        res_h = self.mapper.compute_compatibility(probs_h, self.labels)
        self.assertGreater(res_h["scores"]["hotel_or_resort"], 0.8)
        self.assertEqual(res_h["scores"]["resort"], 0.0)

    def test_unmapped_dominant_scene_does_not_renormalize_fake_confidence(self):
        probs = torch.zeros(365, dtype=torch.float32)
        probs[self.labels.index("server_room")] = 0.96
        probs[self.labels.index("coffee_shop")] = 0.04
        res = self.mapper.compute_compatibility(probs, self.labels)
        self.assertFalse(res["informative"])
        self.assertAlmostEqual(res["mapped_mass"], 0.04, places=4)
        self.assertAlmostEqual(res["scores"]["cafe"], 0.04, places=4)

    def test_unavailable_probs_returns_non_informative_fallback(self):
        res = self.mapper.compute_compatibility(None, self.labels)
        self.assertFalse(res["informative"])
        self.assertEqual(res["scores"], {})


if __name__ == "__main__":
    unittest.main()
