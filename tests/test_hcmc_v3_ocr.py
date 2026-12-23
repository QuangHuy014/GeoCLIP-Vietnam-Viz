# ==============================================================================
# UNIT & INTEGRATION TESTS: Stage V3-1 (Vietnamese OCR & POI/Street Matcher)
# ==============================================================================

import os
import sys
import unittest

from PIL import Image, ImageDraw, ImageFont

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.ocr_extractor import SignboardOCRExtractor, sanitize_ocr_line, sanitize_signboard_text
from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
from tools.build_hcmc_hard20_eval import resolve_hard20_pois


class TestHCMCStageV3OCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        osm_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        sub_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_catalog_v2_subset.jsonl")
        cls.pois = load_hcmc_combined_pois(osm_path, sub_path)
        cls.matcher = OCRPOIMatcher(cls.pois)

    def test_sanitize_filters_plates_phones_prices_dates_and_short_noise(self):
        self.assertEqual(sanitize_ocr_line("0908 339103"), "")
        self.assertEqual(sanitize_ocr_line("59-X1 12345"), "")
        self.assertEqual(sanitize_ocr_line("51F-987.65"), "")
        self.assertEqual(sanitize_ocr_line("45k"), "")
        self.assertEqual(sanitize_ocr_line("21/12/2026"), "")
        self.assertEqual(sanitize_ocr_line("70 B"), "")
        self.assertEqual(sanitize_ocr_line("C11"), "")

        cleaned = sanitize_signboard_text([
            "59-X1 12345",
            "CHỢ THỊ NGHÈ",
            "0908 111 222",
            "45.000đ",
        ])
        self.assertEqual(cleaned, "CHỢ THỊ NGHÈ")

    def test_custom_ocr_detailed_filters_low_confidence(self):
        def fake_ocr(_img):
            return [
                {"text": "UBND", "confidence": 0.90, "bbox_area_ratio": 0.02},
                {"text": "CHỢ BÀU CÁT", "confidence": 0.88, "bbox_area_ratio": 0.08},
                {"text": "59-P1 45678", "confidence": 0.95, "bbox_area_ratio": 0.03},
                {"text": "Chợ Giả LowConf", "confidence": 0.30, "bbox_area_ratio": 0.05},
            ]

        ext = SignboardOCRExtractor(custom_ocr_fn=fake_ocr)
        img = Image.new("RGB", (640, 480), color=(255, 255, 255))
        detailed = ext.extract_lines_detailed(img, min_conf=0.45)
        texts = [d["text"] for d in detailed]
        self.assertEqual(texts, ["UBND", "CHỢ BÀU CÁT"])

    def test_stop_words_and_noise_produce_zero_false_positives(self):
        traps = [
            "Win Media",
            "RuDy club",
            "sound",
            "Chợ",
            "Công viên",
            "Cầu",
            "Cà phê",
            "Trà sữa",
            "Highlands Coffee",
            "Phúc Long",
            "70 BAN",
            "TP HỒ CHÍ MINH CÔNG VIÊN BÌNH",
        ]
        for t in traps:
            res = self.matcher.match_detailed(t)
            self.assertEqual(res["poi_matches"], [], f"False POI match on trap: {t}")
            self.assertEqual(res["street_matches"], [], f"False street match on trap: {t}")

    def test_all_20_hard20_names_and_street_corridors_match(self):
        hard20 = resolve_hard20_pois(self.pois)
        for h in hard20:
            res = self.matcher.match_detailed(h["name"], ref_coords=(h["lat"], h["lon"]))
            self.assertIsNotNone(res["confirmed_poi"], f"Missed Hard-20 POI: {h['name']}")

        # Alias & minor OCR typo checks
        res_alias = self.matcher.match_detailed("CHÙA GIÀ LAM TP HCM")
        self.assertIsNotNone(res_alias["confirmed_poi"])
        self.assertIn("Già Lam", res_alias["confirmed_poi"]["name"])

        res_typo = self.matcher.match_detailed("CHO THI NGHEE")
        self.assertIsNotNone(res_typo["confirmed_poi"])
        self.assertEqual(res_typo["confirmed_poi"]["name"], "Chợ Thị Nghè")

        # Street corridor checks
        for st in ("Đường Nơ Trang Long", "Hoàng Hoa Thám", "Phạm Văn Hai", "Phạm Văn Đồng"):
            res_st = self.matcher.match_detailed(st)
            self.assertGreaterEqual(len(res_st["street_matches"]), 1, f"Street corridor missed: {st}")
            self.assertGreaterEqual(res_st["street_matches"][0]["poi_count"], 1)

    def test_multi_branch_spatial_arbitration(self):
        # "Đình Bình Hòa" xuất hiện ở nhiều quận (>1 km): khi chưa có tọa độ VPR không đoán bừa
        res_no_ref = self.matcher.match_detailed("ĐÌNH BÌNH HÒA")
        self.assertTrue(res_no_ref["ambiguous_multi_branch"])
        self.assertIsNone(res_no_ref["confirmed_poi"])
        self.assertGreaterEqual(len(res_no_ref["ambiguous_candidates"]), 2)

        # Khi truyền tọa độ gợi ý Bình Thạnh (~10.8117, 106.6964) -> chốt đúng Đình Bình Hòa ở gần nhất
        res_with_ref = self.matcher.match_detailed("ĐÌNH BÌNH HÒA", ref_coords=(10.811734, 106.696432))
        self.assertTrue(res_with_ref["arbitrated_by_coords"])
        self.assertIsNotNone(res_with_ref["confirmed_poi"])
        self.assertLess(res_with_ref["confirmed_poi"]["distance_to_ref_km"], 0.2)

    def test_real_easyocr_signboard_end_to_end(self):
        img = Image.new("RGB", (640, 220), color=(245, 248, 250))
        draw = ImageDraw.Draw(img)
        font_path = r"C:\Windows\Fonts\arialbd.ttf"
        font = ImageFont.truetype(font_path, 44) if os.path.exists(font_path) else ImageFont.load_default()
        draw.text((40, 75), "CHỢ THỊ NGHÈ", fill=(10, 35, 110), font=font)

        ext = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
        lines = ext.extract_lines_detailed(img, max_side=1024, min_conf=0.45)
        self.assertGreaterEqual(len(lines), 1)
        res = self.matcher.match_detailed(lines)
        self.assertIsNotNone(res["confirmed_poi"])
        self.assertEqual(res["confirmed_poi"]["name"], "Chợ Thị Nghè")


if __name__ == "__main__":
    unittest.main()
