# ==============================================================================
# UNIT TESTS: P5 Benchmark Splits, Metrics, Paired Bootstrap CI & G5 Decision
# ==============================================================================

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.evaluation.poi_v2_benchmark import (
    audit_manifests,
    build_blind_judgement_pool,
    compute_all_metrics,
    compute_dhash,
    compute_inter_annotator_kappa,
    evaluate_g5_decision,
    hamming_hex,
    paired_group_bootstrap_ci,
)


class TestPOIV2BenchmarkLogic(unittest.TestCase):
    def test_dhash_near_duplicate_and_split_leakage_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            arr1 = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
            img1 = Image.fromarray(arr1)
            # Identical / near-identical image with minor 1-pixel tweak
            arr2 = arr1.copy()
            arr2[0, 0, 0] = (int(arr2[0, 0, 0]) + 1) % 255
            img2 = Image.fromarray(arr2)

            p1 = os.path.join(tmp, "a.png")
            p2 = os.path.join(tmp, "b.png")
            img1.save(p1)
            img2.save(p2)

            self.assertLessEqual(hamming_hex(compute_dhash(img1), compute_dhash(img2)), 4)

            dev = [{"eval_id": "d1", "file_reference": "a.png", "group_id": "g1", "known_poi_id": "p1", "gt_category": "cafe", "gt_region": "Hà Nội", "catalog_membership": "in_catalog"}]
            test = [{"eval_id": "t1", "file_reference": "b.png", "group_id": "g1", "known_poi_id": "p1", "gt_category": "cafe", "gt_region": "Hà Nội", "catalog_membership": "in_catalog"}]
            cat = {"p1": {"poi_id": "p1", "name": "Cafe 1", "lat": 21.0, "lon": 105.8}}

            audit = audit_manifests(dev, test, cat, tmp)
            self.assertFalse(audit["leakage_clean"])
            self.assertEqual(audit["group_overlap"], ["g1"])
            self.assertEqual(audit["poi_overlap"], ["p1"])
            self.assertTrue(any(nd["cross_split"] for nd in audit["near_duplicates"]))

    def test_metrics_blind_pool_kappa_and_integrity(self):
        cat = {
            "p1": {"poi_id": "p1", "name": "Cafe X", "lat": 10.77, "lon": 106.70},
            "p2": {"poi_id": "p2", "name": "Temple Y", "lat": 16.45, "lon": 107.54},
        }
        rows = [
            {"eval_id": "e1", "gt_category": "cafe", "gt_region": "TP. Hồ Chí Minh", "gt_lat": "10.77", "gt_lon": "106.70", "known_poi_id": "p1", "recognizable": "true", "catalog_membership": "in_catalog"},
            {"eval_id": "e2", "gt_category": "ood", "gt_region": "UNRESOLVED", "gt_lat": "", "gt_lon": "", "known_poi_id": "", "recognizable": "false", "catalog_membership": "non_place_ood"},
        ]
        preds = [
            {
                "eval_id": "e1",
                "variant": "A",
                "status": "SUGGESTIONS_ONLY",
                "expected_error_meters": None,
                "candidates": [{"poi_id": "p1", "name": "Cafe X", "category": "cafe", "province": "TP. Hồ Chí Minh", "lat": 10.77, "lon": 106.70, "identity_confidence": None}],
                "geo_top100": ["p1"],
                "text_top100": ["p1"],
                "full_ranked_ids": ["p1", "p2"],
            },
            {
                "eval_id": "e2",
                "variant": "A",
                "status": "UNKNOWN",
                "expected_error_meters": None,
                "candidates": [],
                "geo_top100": [],
                "text_top100": [],
                "full_ranked_ids": ["p2", "p1"],
            },
        ]
        timings = [
            {"eval_id": "e1", "variant": "A", "is_cold": True, "latency_ms": 100.0, "rss_mb": 400.0},
            {"eval_id": "e2", "variant": "A", "is_cold": False, "latency_ms": 50.0, "rss_mb": 402.0},
        ]
        pool = build_blind_judgement_pool(preds, {r["eval_id"]: r for r in rows}, seed=42)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool[0]["adjudicated_grade"], "2")

        m, p5_vec = compute_all_metrics(rows, preds, pool, cat, timings)
        ma = m["A"]
        self.assertEqual(ma["category"]["top1"], 1.0)
        self.assertEqual(ma["relevance"]["strict_p5"], 0.2)  # 1 slot grade 2 out of 5 = 0.2
        self.assertEqual(ma["identity"]["recognizable_recall_at_1"], 1.0)
        self.assertEqual(ma["coverage_and_ood"]["ood_false_suggestion_rate"], 0.0)
        self.assertEqual(ma["integrity_violations"], 0)
        self.assertEqual(p5_vec["A"], [0.2, 1.0])

        kappa = compute_inter_annotator_kappa([2, 1, 0, 2], [2, 1, 0, 2])
        self.assertEqual(kappa, 1.0)

    def test_paired_bootstrap_ci_and_g5_gate_enforces_sample_quota(self):
        groups = [f"g{i}" for i in range(10)]
        base = [0.4] * 10
        better = [0.6] * 10
        ci = paired_group_bootstrap_ci(groups, base, better, n_boot=500, seed=42)
        self.assertAlmostEqual(ci["delta"], 0.2, places=4)
        self.assertGreater(ci["ci95_low"], 0.0)

        # Must HOLD_QUALITY if locked_test_count < 150
        dummy_m = {
            "A": {
                "category": {"macro_f1": 0.9},
                "relevance": {"strict_p5": 0.8},
                "coverage_and_ood": {"suitable_coverage": 0.9, "ood_false_suggestion_rate": 0.0},
                "geographic": {"within_25km_rate": 0.9},
                "identity": {"all_recall_at_5": 0.8, "recognizable_recall_at_5": 0.8},
                "integrity_violations": 0,
                "efficiency": {"warm_p95_ms": 100.0},
            },
            "B": {
                "category": {"macro_f1": 0.92},
                "relevance": {"strict_p5": 0.9},
                "coverage_and_ood": {"suitable_coverage": 0.9, "ood_false_suggestion_rate": 0.0},
                "geographic": {"within_25km_rate": 0.9},
                "identity": {"all_recall_at_5": 0.85, "recognizable_recall_at_5": 0.85},
                "integrity_violations": 0,
                "efficiency": {"warm_p95_ms": 110.0},
            },
        }
        g5_small = evaluate_g5_decision(dummy_m, ci, locked_test_count=10, min_locked_test_count=150)
        self.assertEqual(g5_small["g5_status"], "HOLD_QUALITY")
        self.assertFalse(g5_small["checks"]["sample_quota_met"])

        g5_full = evaluate_g5_decision(dummy_m, ci, locked_test_count=150, min_locked_test_count=150)
        self.assertEqual(g5_full["g5_status"], "GO_B_RELATED")
        self.assertEqual(g5_full["selected_variant"], "B")
        self.assertEqual(g5_full["identity_recognizable_gate"], "PASS")


if __name__ == "__main__":
    unittest.main()
