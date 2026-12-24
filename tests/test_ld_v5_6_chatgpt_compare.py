# ==============================================================================
# TEST SUITE: Lam Dong V5 GĐ 6.1 — V5 vs ChatGPT comparison tool
#             (sampling, EXIF-free copies, answer parsing, POI name matching,
#             review overrides, exact McNemar). Synthetic data, no model weights.
# ==============================================================================

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest

from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tools import eval_chatgpt_comparison as cmp  # noqa: E402

POIS = [
    {"poi_id": "p_xh", "name": "Hồ Xuân Hương", "aliases": "Xuan Huong Lake", "group": "landmark", "lat": 11.9419, "lon": 108.4416},
    {"poi_id": "p_cho", "name": "Chợ Đà Lạt", "aliases": "Dalat Market", "group": "landmark", "lat": 11.9429, "lon": 108.4373},
    {"poi_id": "p_dtl", "name": "Thác Datanla", "aliases": "Datanla Falls", "group": "landmark", "lat": 11.9020, "lon": 108.4490},
    {"poi_id": "p_ml_cafe", "name": "Mê Linh Coffee Garden", "aliases": "Me Linh Coffee", "group": "cafe", "lat": 11.8999, "lon": 108.3471},
    {"poi_id": "p_ml_lake", "name": "Hồ Mê Linh", "aliases": "", "group": "landmark", "lat": 11.90, "lon": 108.35},
    {"poi_id": "p_palace", "name": "Dalat Palace Heritage Hotel", "aliases": "Dalat Palace Hotel", "group": "lodging", "lat": 11.9375, "lon": 108.4410},
]


def _t1_rows():
    rows, k = [], 0
    spec = [("famous", "landmark", 12), ("long_tail", "landmark", 9), ("long_tail", "cafe", 3), ("long_tail", "lodging", 4)]
    for tier, group, n in spec:
        for i in range(n):
            for j in range(2):  # 2 photos per POI
                k += 1
                rows.append({"eval_id": f"E{k:04d}", "poi_id": f"{tier}_{group}_{i}", "poi_name_ref": f"POI {k}",
                             "fame_tier": tier, "group": group, "gt_lat": "11.9", "gt_lon": "108.4",
                             "label_confidence": "confirmed", "file_reference": f"{group}/x/{k}.jpg"})
    return rows


class TestSampling(unittest.TestCase):
    def test_allocate_is_proportional_and_exact(self):
        a = cmp._allocate({"landmark": 45, "lodging": 14, "cafe": 12}, 40)
        self.assertEqual(sum(a.values()), 40)
        self.assertEqual(a, {"landmark": 25, "lodging": 8, "cafe": 7})
        self.assertEqual(sum(cmp._allocate({"a": 2, "b": 1}, 10).values()), 3)  # never above the pool

    def test_sample_quotas_one_photo_per_poi_and_deterministic(self):
        q1 = cmp.sample_queries(_t1_rows(), n_famous=8, n_long_tail=8, n_variant_b=6)
        q2 = cmp.sample_queries(_t1_rows(), n_famous=8, n_long_tail=8, n_variant_b=6)
        self.assertEqual([q["eval_id"] for q in q1], [q["eval_id"] for q in q2])
        self.assertEqual(len(q1), 16)
        self.assertEqual(len({q["poi_id"] for q in q1}), 16)
        self.assertEqual(sum(q["fame_tier"] == "famous" for q in q1), 8)
        lt = [q for q in q1 if q["fame_tier"] == "long_tail"]
        self.assertEqual({g: sum(q["group"] == g for q in lt) for g in ("landmark", "cafe", "lodging")},
                         {"landmark": 4, "cafe": 2, "lodging": 2})
        b = [q for q in q1 if q["ask_variant_b"] == "yes"]
        self.assertEqual(len(b), 6)
        self.assertEqual(sum(q["fame_tier"] == "famous" for q in b), 3)
        self.assertEqual([q["query_id"] for q in q1][:2], ["Q001", "Q002"])


class TestCleanCopy(unittest.TestCase):
    def test_exif_and_gps_are_removed(self):
        tmp = tempfile.mkdtemp()
        try:
            src = os.path.join(tmp, "Thac Datanla 2024.jpg")
            exif = Image.Exif()
            exif[0x010F] = "PhoneMaker"
            exif[0x8825] = {2: (11.0, 54.0, 7.0), 4: (108.0, 26.0, 56.0)}  # GPS IFD
            Image.new("RGB", (64, 48), (10, 120, 40)).save(src, exif=exif)
            with Image.open(src) as im:
                self.assertTrue(len(im.getexif()) > 0)
            dst = os.path.join(tmp, "out", "Q001.jpg")
            sha = cmp.clean_copy(src, dst)
            with Image.open(dst) as im:
                self.assertEqual(len(im.getexif()), 0)
                self.assertNotIn("exif", im.info)
                self.assertEqual(im.size, (64, 48))
            self.assertEqual(len(sha), 64)
        finally:
            shutil.rmtree(tmp)


class TestParsingAndMatching(unittest.TestCase):
    def test_parse_numbered_bold_and_dash(self):
        raw = ("Có thể là:\n\n1. **Thác Datanla** – gần đèo Prenn\n2. Thác Pongour (Đức Trọng)\n"
               "3) Thác Prenn: gần Đà Lạt\n4. Thác Voi\n5. Thác Cam Ly\n6. Thác Bảo Đại\n\nGiải thích ...")
        self.assertEqual(cmp.parse_answer(raw), ["Thác Datanla", "Thác Pongour", "Thác Prenn", "Thác Voi", "Thác Cam Ly"])

    def test_parse_without_list_takes_first_bold_or_line(self):
        self.assertEqual(cmp.parse_answer("Ảnh này là **Hồ Xuân Hương** ở trung tâm."), ["Hồ Xuân Hương"])
        self.assertEqual(cmp.parse_answer("- Chợ Đà Lạt\n- Hồ Xuân Hương"), ["Chợ Đà Lạt", "Hồ Xuân Hương"])
        self.assertEqual(cmp.parse_answer(""), [])

    def test_match_names_aliases_generic_and_ties(self):
        m = cmp.match_item("Hồ Xuân Hương", POIS)
        self.assertEqual((m["status"], m["poi_ids"]), ("matched", ["p_xh"]))
        self.assertEqual(cmp.match_item("Datanla Falls", POIS)["poi_ids"], ["p_dtl"])
        self.assertEqual(cmp.match_item("Một quán cà phê ở Đà Lạt", POIS)["status"], "generic")
        self.assertEqual(cmp.match_item("Đà Lạt, Lâm Đồng", POIS)["status"], "generic")
        self.assertEqual(cmp.match_item("Vịnh Hạ Long", POIS)["status"], "unmatched")
        self.assertEqual(cmp.match_item("Mê Linh Coffee", POIS)["poi_ids"], ["p_ml_cafe"])  # cafe word breaks the tie
        self.assertEqual(cmp.match_item("Khách sạn Dalat Palace", POIS)["poi_ids"], ["p_palace"])

    def test_score_answer_verdicts(self):
        by = {p["poi_id"]: p for p in POIS}
        gt = {"poi_id": "p_xh", "gt_lat": "11.9419", "gt_lon": "108.4416"}
        self.assertEqual(cmp.score_answer("1. Hồ Xuân Hương\n2. Chợ Đà Lạt", gt, by, POIS)["verdict"], "EXACT")
        s = cmp.score_answer("1. Chợ Đà Lạt\n2. Thác Datanla\n3. Hồ Xuân Hương", gt, by, POIS)
        self.assertEqual((s["verdict"], s["rank"]), ("RIGHT_AREA", 3))  # market is ~500 m from the lake
        s = cmp.score_answer("1. Thác Datanla", gt, by, POIS)
        self.assertEqual((s["verdict"], s["rank"]), ("WRONG", 0))
        self.assertEqual(cmp.score_answer("1. Đà Lạt", gt, by, POIS)["verdict"], "GENERIC")
        self.assertTrue(cmp.score_answer("1. Vịnh Hạ Long", gt, by, POIS)["reasons"])


class TestScoreEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        p = lambda n: os.path.join(self.tmp, n)  # noqa: E731
        self.paths = {k: p(k) for k in ("key.csv", "answers.csv", "v5.json", "review.csv", "out.json", "master.csv")}
        with open(self.paths["master.csv"], "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["poi_id", "name", "aliases", "group", "lat", "lon", "review_status"])
            w.writeheader()
            for r in POIS:
                w.writerow(dict(r, review_status="pending"))
        keys = [("Q001", "p_xh", "famous"), ("Q002", "p_dtl", "famous"), ("Q003", "p_ml_cafe", "long_tail")]
        cmp._write_csv(self.paths["key.csv"], cmp.KEY_FIELDS, [
            {"query_id": q, "poi_id": pid, "poi_name": pid, "fame_tier": t, "group": "landmark",
             "gt_lat": "11.9419", "gt_lon": "108.4416"} for q, pid, t in keys])
        cmp._write_csv(self.paths["answers.csv"], cmp.ANSWER_FIELDS, [
            {"query_id": "Q001", "answer_A": "1. Hồ Xuân Hương", "answer_B": "1. Đà Lạt", "model_version": "GPT-test"},
            {"query_id": "Q002", "answer_A": "1. Thác Pongour\n2. Datanla"},
            {"query_id": "Q003", "answer_A": "1. Một quán cà phê sân vườn ở Đà Lạt"},
        ], bom=True)
        with open(self.paths["v5.json"], "w", encoding="utf-8") as f:
            json.dump({"ocr": True, "predictions": {"Q001": {"top5": ["p_xh"]}, "Q002": {"top5": ["p_cho", "p_dtl"]},
                                                    "Q003": {"top5": ["p_ml_cafe"]}}}, f)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _score(self):
        return cmp.score(answers_csv=self.paths["answers.csv"], key_csv=self.paths["key.csv"], v5_json=self.paths["v5.json"],
                         review_csv=self.paths["review.csv"], out_json=self.paths["out.json"],
                         master_csv=self.paths["master.csv"], answers_copy=None)

    def test_score_compare_and_review_override(self):
        res = self._score()
        a = res["variant_A"]["all"]
        self.assertEqual(res["answered"], {"A": 3, "B": 1})
        self.assertEqual((a["v5_top1"], a["v5_top5"]), (66.67, 100.0))
        self.assertEqual((a["gpt_top1"], a["gpt_top5"]), (33.33, 66.67))
        self.assertEqual(res["variant_B"]["all"]["gpt_generic"], 100.0)
        self.assertEqual(res["chatgpt"]["model_version"], ["GPT-test"])
        # a reviewer decides ChatGPT's Q003 answer actually named the right cafe at rank 1
        with open(self.paths["review.csv"], "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r["query_id"] == "Q003" and r["variant"] == "A":
                r["override_rank"] = "1"
        cmp._write_csv(self.paths["review.csv"], cmp.REVIEW_FIELDS, rows, bom=True)
        res = self._score()
        self.assertEqual(res["variant_A"]["all"]["gpt_top1"], 66.67)
        with open(self.paths["review.csv"], "r", encoding="utf-8-sig", newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["query_id"] == "Q003" and r["variant"] == "A"][0]
        self.assertEqual(kept["override_rank"], "1")  # overrides survive a re-run


class TestMcNemar(unittest.TestCase):
    def test_matches_gd3_numbers(self):
        a = [True] * 13 + [False] * 3 + [True] * 50
        b = [False] * 13 + [True] * 3 + [True] * 50
        r = cmp.mcnemar_exact(a, b)
        self.assertEqual((r["a_only"], r["b_only"]), (13, 3))
        self.assertAlmostEqual(r["p_value"], 0.0213, places=3)  # GĐ 3: T1 Top-5, p = 0.021
        self.assertEqual(cmp.mcnemar_exact([True], [True])["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
