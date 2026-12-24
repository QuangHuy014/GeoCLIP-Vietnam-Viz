# ==============================================================================
# TEST SUITE: Lam Dong V5 (25/12/2026) — OCR area hint + adding one POI later
#   1) area hints: alias matching (commune before district, main city skipped),
#      engine re-ordering (in-area first, area POIs added without a %), public
#      "area_hint" string, unchanged result when no area is written on the photo.
#   2) collector: team inbox import, gallery-only split for a POI added after T1
#      was frozen, per-POI download filter, `split` refused with --poi-ids.
#   Synthetic data only, no model weights.
# ==============================================================================

import io
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.retrieval.poi_v5_engine import (  # noqa: E402
    LamDongPOIV5Engine,
    build_area_hints,
    build_compact_terms,
    compact_ocr_matches,
    match_area_hint,
)
from src.retrieval.public_response import AREA_HINT_PUBLIC_KEY, sanitize_public_response  # noqa: E402
from tests.test_ld_v5_5_engine import build_artifacts  # noqa: E402
from tools import collect_poi_reference_images as col  # noqa: E402

# POIs of build_artifacts(): A at lat 11.94, B at 11.95, C at 11.96 (lon 108.44)
CFG = {
    "region_id": "lamdong", "province_name": "Tỉnh Lâm Đồng",
    "area_hints": [{"name": "Xã Thử", "parent": "TP. Đà Lạt", "aliases": ["xa thu nghiem", "thu nghiem"],
                    "lat": 11.96, "lon": 108.44, "radius_km": 0.5}],
    "area_hints_from_admin_units": True, "area_hint_skip_units": ["TP. Đà Lạt"],
    "admin_units": [
        {"name": "TP. Đà Lạt", "aliases": ["da lat", "dalat"], "centroids": [[11.94, 108.44]]},
        {"name": "Huyện Đức Trọng", "aliases": ["duc trong", "pongour", "d ran"], "centroids": [[11.73, 108.37]]},
    ],
}


class _FakeOCR:
    def __init__(self, text):
        self.text = text

    def extract_lines_detailed(self, img, max_side=640, min_conf=0.45):
        return [{"text": self.text, "confidence": 0.9, "bbox_area_ratio": 0.05}] if self.text else []


class TestAreaHintMatching(unittest.TestCase):
    def test_commune_before_district_and_main_city_skipped(self):
        hints = build_area_hints(CFG)
        self.assertEqual([h["level"] for h in hints], ["commune", "district"])
        self.assertNotIn("d ran", hints[1]["aliases"])  # too short to trust in OCR text
        m = match_area_hint([{"text": "XÃ THỬ NGHIỆM — Đức Trọng"}], hints)
        self.assertEqual((m["label"], m["matched_alias"]), ("Xã Thử, TP. Đà Lạt", "xa thu nghiem"))
        self.assertEqual(match_area_hint([{"text": "Thác Pongour"}], hints)["label"], "Huyện Đức Trọng")
        self.assertIsNone(match_area_hint([{"text": "Đà Lạt"}], hints))
        self.assertIsNone(match_area_hint([], hints))
        self.assertEqual(build_area_hints({"region_id": "x"}), [])


class TestEngineWithAreaHint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        cls.centers = build_artifacts(cls.d)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def engine(self, vec, text, cfg=CFG):
        return LamDongPOIV5Engine(root_dir=ROOT_DIR, region_config=cfg, weights_dir=self.d, verify_checksums=True,
                                  enable_ocr=True, ocr_extractor=_FakeOCR(text),
                                  encode_fn=lambda img: np.asarray(vec, np.float32))

    def _img(self):
        return Image.new("RGB", (64, 48), (10, 120, 40))

    def test_no_area_text_keeps_the_result(self):
        r1 = self.engine(self.centers[0], "").predict_pil(self._img(), top_k=3)
        r0 = self.engine(self.centers[0], "", cfg={"region_id": "lamdong"}).predict_pil(self._img(), top_k=3)
        self.assertIsNone(r1["area_hint"])
        self.assertEqual([c["poi_id"] for c in r1["candidates"]], [c["poi_id"] for c in r0["candidates"]])
        self.assertNotIn(AREA_HINT_PUBLIC_KEY, sanitize_public_response(r1))

    def test_hint_moves_area_poi_first(self):
        # the photo looks like A, but the sign says it is in "Xã Thử" (only C is within 0.5 km)
        res = self.engine(self.centers[0], "Chào mừng đến Xã Thử Nghiệm").predict_pil(self._img(), top_k=3)
        self.assertEqual(res["candidates"][0]["poi_id"], "C")
        self.assertEqual(res["area_hint"]["label"], "Xã Thử, TP. Đà Lạt")
        self.assertEqual(res["area_hint"]["retrieved_in_area"], 1)
        self.assertEqual(res["confidence"]["p_top1"], res["candidates"][0]["confidence"])  # tier follows the shown #1
        self.assertIn("Xã Thử", res["status_message"])
        self.assertLessEqual(res["uncertainty"]["expected_error_meters"], 500)
        pub = sanitize_public_response(res)
        self.assertEqual(pub[AREA_HINT_PUBLIC_KEY], "Xã Thử, TP. Đà Lạt")
        from src.api.app import find_forbidden_keys
        self.assertEqual(find_forbidden_keys(pub), [])

    def test_area_without_supported_poi_keeps_the_order(self):
        # the area named on the sign holds none of our POIs -> hint reported, nothing moved or added
        cfg = dict(CFG, area_hints=[{"name": "Xã Xa", "parent": "", "aliases": ["lang xa xoi"],
                                     "lat": 11.0, "lon": 107.0, "radius_km": 1.0}])
        res = self.engine(self.centers[0], "Làng Xa Xôi", cfg=cfg).predict_pil(self._img(), top_k=3)
        self.assertEqual(res["area_hint"]["retrieved_in_area"], 0)
        self.assertEqual(res["area_hint"]["added_from_area"], 0)
        self.assertEqual(res["candidates"][0]["poi_id"], "A")

    def test_added_area_poi_has_no_confidence(self):
        eng = self.engine(self.centers[0], "Xã Thử Nghiệm")
        eng.top_k_candidates = 1  # retrieval returns only A -> C must come from the area list
        res = eng.predict_pil(self._img(), top_k=3)
        self.assertEqual(res["candidates"][0]["poi_id"], "C")
        self.assertIsNone(res["candidates"][0]["confidence_pct"])
        self.assertEqual(res["confidence"]["level"], "LOW")
        self.assertEqual(res["area_hint"]["added_from_area"], 1)
        pub = sanitize_public_response(res)
        self.assertNotIn("confidence_pct", pub["candidates"][0])
        self.assertIn("confidence_pct", pub["candidates"][1])
        self.assertNotIn("from_area_hint", pub["candidates"][0])


class TestCollectorAddOnePoi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        self.poi = {"poi_id": "p_new", "venue_slug": "new_place", "name": "Vòng xoay Thử", "aliases": "", "lat": "11.9",
                    "lon": "108.5", "category": "public_space", "group": "landmark"}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ingest_inbox_is_idempotent_and_labels_by_folder(self):
        inbox = os.path.join(self.tmp, "inbox")
        os.makedirs(os.path.join(inbox, "new_place"))
        os.makedirs(os.path.join(inbox, "unknown_place"))
        for i in range(2):
            Image.new("RGB", (320, 240), (40 * i, 90, 160)).save(os.path.join(inbox, "new_place", f"a{i}.png"))
        Image.new("RGB", (50, 50)).save(os.path.join(inbox, "new_place", "tiny.jpg"))
        open(os.path.join(inbox, "new_place", "notes.txt"), "w").close()
        manifest = {}
        with unittest.mock.patch.object(col, "save_manifest", lambda m: None):
            s1 = col.ingest_inbox(manifest, [self.poi], inbox=inbox, cache_dir=self.tmp)
            s2 = col.ingest_inbox(manifest, [self.poi], inbox=inbox, cache_dir=self.tmp)
        self.assertEqual((s1["added"], s1["rejected"], s1["unknown_folders"]), (2, 1, ["unknown_place"]))
        self.assertEqual((s2["added"], s2["already"]), (0, 2))
        r = next(iter(manifest.values()))
        self.assertEqual((r["poi_id"], r["source"], r["match"], r["status"]), ("p_new", "inbox", "text", "downloaded"))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "images", r["file"])))

    def test_gallery_only_split_touches_only_the_new_poi(self):
        manifest = {
            "1": {"poi_id": "p_new", "status": "kept", "split": ""},
            "2": {"poi_id": "p_new", "status": "rejected", "split": "gallery"},
            "3": {"poi_id": "p_old", "status": "kept", "split": "t1_candidate"},
        }
        self.assertEqual(col.assign_gallery_only(manifest, {"p_new"}), {"gallery": 1})
        self.assertEqual([manifest[k]["split"] for k in "123"], ["gallery", "", "t1_candidate"])

    def test_download_only_selected_pois(self):
        manifest = {"a": {"poi_id": "p_new", "venue_slug": "new_place", "cand_id": "a", "url": "http://x/a.jpg",
                          "status": "candidate"},
                    "b": {"poi_id": "p_old", "venue_slug": "old_place", "cand_id": "b", "url": "http://x/b.jpg",
                          "status": "candidate"}}
        buf = io.BytesIO()
        Image.new("RGB", (320, 240), (1, 2, 3)).save(buf, format="JPEG")
        with unittest.mock.patch.object(col, "save_manifest", lambda m: None):
            st = col.download_all(manifest, {}, cache_dir=self.tmp, fetch=lambda u: buf.getvalue(), only_pois={"p_new"})
        self.assertEqual(st["todo"], 1)
        self.assertEqual((manifest["a"]["status"], manifest["b"]["status"]), ("downloaded", "candidate"))

    def test_split_with_poi_ids_is_refused(self):
        with self.assertRaises(SystemExit):
            col.main(["split", "--poi-ids", "curated_vong_xoay_xuan_truong"])


class TestCompactOcrNames(unittest.TestCase):
    POIS = [{"poi_id": "lb", "name": "Núi Lang Biang", "aliases": ["Langbiang Mountain"]},
            {"poi_id": "mp", "name": "MerPerle Dalat Hotel", "aliases": []},
            {"poi_id": "dl", "name": "Đà Lạt", "aliases": []}]

    def test_one_word_and_one_wrong_letter_match(self):
        terms = build_compact_terms(self.POIS)
        self.assertEqual(set(compact_ocr_matches([{"text": "LANGBIANG"}], terms)), {"lb"})
        self.assertEqual(set(compact_ocr_matches([{"text": "Langeiang"}], terms)), {"lb"})  # OCR misread
        self.assertGreaterEqual(compact_ocr_matches([{"text": "Chào mừng LANGBIANG"}], terms)["lb"], 99.0)
        self.assertIn("mp", compact_ocr_matches(["MerPerle"], terms))

    def test_short_or_generic_text_does_not_match(self):
        terms = build_compact_terms(self.POIS)
        self.assertNotIn(("dalat", "dl"), terms)  # < 7 letters: never used
        for t in ("DALAT", "Da Lat", "PHAM ANH DUNG", "KOMESTAY", "Lang"):
            self.assertEqual(compact_ocr_matches([{"text": t}], terms), {}, t)


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
