# ==============================================================================
# UNIT & INTEGRATION TESTS: Stage 0 Metrics + Stage 1 Phu Nhuan & Go Vap Pilot
# ==============================================================================

import os
import sqlite3
import sys
import unittest

import torch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from data_pipeline.poi_schema import detect_brand, normalize_vi_text
from src.core.calibration import CalibrationParams, ConfidenceCalibrator
from src.evaluation.pilot_benchmark import evaluate_pilot_cases
from src.gis.distance_metrics import (
    compute_calibration_ece,
    compute_urban_accuracy_metrics,
    estimate_expected_error_radius_km,
)
from src.retrieval.hybrid_retriever import HybridPOIRetriever


PILOT_SQLITE = os.path.join(root_dir, "data", "pilot_pn_gv", "poi_pn_gv.sqlite")


class TestPilotPhuNhuanGoVap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(PILOT_SQLITE):
            from tools.build_pilot_pn_gv import build_pilot_pn_gv
            build_pilot_pn_gv()
        cls.retriever = HybridPOIRetriever(PILOT_SQLITE)

    def test_01_sqlite_snapshot_has_fts5_rtree_and_both_districts(self):
        con = sqlite3.connect(PILOT_SQLITE)
        try:
            total = con.execute("SELECT COUNT(*) FROM pois").fetchone()[0]
            self.assertGreater(total, 500)
            districts = dict(
                con.execute("SELECT district_code, COUNT(*) FROM pois GROUP BY district_code").fetchall()
            )
            self.assertIn("PHU_NHUAN", districts)
            self.assertIn("GO_VAP", districts)
            self.assertGreater(districts["PHU_NHUAN"], 100)
            self.assertGreater(districts["GO_VAP"], 100)

            rtree_cnt = con.execute("SELECT COUNT(*) FROM pois_rtree").fetchone()[0]
            self.assertEqual(rtree_cnt, total)
        finally:
            con.close()

    def test_02_brand_detection_and_vi_normalization(self):
        self.assertEqual(detect_brand("Phê La - Phan Xích Long")[0], "PHE_LA")
        self.assertEqual(detect_brand("Highlands Coffee Nguyễn Kiệm")[0], "HIGHLANDS")
        self.assertEqual(detect_brand("Trà Sữa Phúc Long")[0], "PHUC_LONG")
        self.assertEqual(normalize_vi_text("CV Gia Định Q.2"), "cong vien gia dinh quan 2")

    def test_03_urban_metrics_and_expected_error_radius(self):
        targets = [(10.812640, 106.676520), (10.799580, 106.688420)]
        preds = [(10.812700, 106.676550), (10.799700, 106.688500)]
        m = compute_urban_accuracy_metrics(targets, preds)
        self.assertEqual(m["Acc@50m"], 100.0)
        self.assertEqual(m["Acc@200m"], 100.0)
        self.assertLess(m["mean_error_meters"], 50.0)

        err = estimate_expected_error_radius_km([
            {"lat": 10.799580, "lon": 106.688420, "calibrated_confidence_percent": 88.0, "spatial_radius_m": 35.0},
            {"lat": 10.799410, "lon": 106.688290, "calibrated_confidence_percent": 12.0, "spatial_radius_m": 35.0},
        ])
        self.assertLess(err["expected_error_meters"], 100.0)
        self.assertEqual(err["accuracy_tier"], "ACC_50M")

        ece = compute_calibration_ece([90.0, 10.0], [True, False])
        self.assertEqual(ece, 10.0)

    def test_04_retrieve_gia_dinh_park_and_exact_chain_branches(self):
        # 1) Công viên Gia Định
        res_park = self.retriever.retrieve(ocr_text="Công viên Gia Định Hoàng Minh Giám", top_k=5)
        self.assertTrue(len(res_park["predictions"]) >= 1)
        self.assertIn("Gia Định", res_park["predictions"][0]["name"])
        self.assertEqual(res_park["predictions"][0]["poi_granularity"], "URBAN_PARK")

        # 2) Phê La Phan Xích Long vs Phê La Quang Trung
        res_pl_pn = self.retriever.retrieve(ocr_text="Phê La 195 Phan Xích Long Phú Nhuận", top_k=5)
        self.assertEqual(res_pl_pn["predictions"][0]["name"], "Phê La - Phan Xích Long")
        self.assertEqual(res_pl_pn["predictions"][0]["district"], "Phú Nhuận")
        self.assertEqual(res_pl_pn["match_mode"], "EXACT_POI")

        res_pl_gv = self.retriever.retrieve(ocr_text="Phê La 272 Quang Trung Gò Vấp", top_k=5)
        self.assertEqual(res_pl_gv["predictions"][0]["name"], "Phê La - Quang Trung Gò Vấp")
        self.assertEqual(res_pl_gv["predictions"][0]["district"], "Gò Vấp")

        # 3) Highlands Nguyễn Kiệm (Gò Vấp)
        res_hl = self.retriever.retrieve(ocr_text="Highlands Coffee 785 Nguyễn Kiệm", top_k=5)
        self.assertEqual(res_hl["predictions"][0]["name"], "Highlands Coffee - Nguyễn Kiệm")

    def test_05_brand_only_ambiguity_and_ood_guard(self):
        # Chỉ có tên thương hiệu Phê La, không có địa chỉ -> BRAND_MULTI_BRANCH
        res_brand = self.retriever.retrieve(ocr_text="Phê La Trà Ô Long", top_k=5)
        self.assertEqual(res_brand["predictions"][0]["brand_code"], "PHE_LA")
        self.assertEqual(res_brand["match_mode"], "BRAND_MULTI_BRANCH")
        self.assertGreater(res_brand["expected_error"]["expected_error_meters"], 500.0)

        # Ảnh/text hoàn toàn ngoài vùng (OOD)
        res_ood = self.retriever.retrieve(ocr_text="Tháp Eiffel Paris France", top_k=5)
        self.assertEqual(res_ood["match_mode"], "LOW_CONFIDENCE_OOD")
        self.assertLess(res_ood["calibrated_confidence_percent"], 25.0)

    def test_06_visual_embedding_fusion_and_benchmark_gate(self):
        # Tạo mini visual index cho 3 POI anchor để kiểm thử luồng fusion + Quality Gate 1
        con = sqlite3.connect(PILOT_SQLITE)
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT poi_id, lat, lon, brand_code FROM pois LIMIT 3").fetchall()
        con.close()

        pids = [r["poi_id"] for r in rows]
        embs = torch.eye(3, 8)  # 3 orthogonal unit vectors
        vis_retriever = HybridPOIRetriever(PILOT_SQLITE, visual_embeddings=embs, visual_poi_ids=pids)

        cases = [
            {
                "image_embedding": embs[0],
                "ocr_text": "Công viên Gia Định Hoàng Minh Giám",
                "expected_poi_id": rows[0]["poi_id"],
                "expected_lat": rows[0]["lat"],
                "expected_lon": rows[0]["lon"],
                "is_ood": False,
            },
            {
                "image_embedding": embs[1],
                "ocr_text": "Công viên Hoàng Văn Thụ Phan Đình Giót",
                "expected_poi_id": rows[1]["poi_id"],
                "expected_lat": rows[1]["lat"],
                "expected_lon": rows[1]["lon"],
                "is_ood": False,
            },
            {
                "ocr_text": "xyz_unknown_indoor_wall_999",
                "is_ood": True,
            },
        ]
        report = evaluate_pilot_cases(vis_retriever, cases)
        self.assertEqual(report["top1_poi_acc"], 100.0)
        self.assertEqual(report["urban_metrics"]["Acc@50m"], 100.0)
        self.assertEqual(report["ood_rejection_rate"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
