# ==============================================================================
# TEST SUITE: Lam Dong V4-4 — FB-Real eval tooling, Multi-Crop background views,
#             neon OCR contrast, CLIP anchor quality gate, embedding-level leak
#             guard (prune + build), curated venue registry 60-80, eval gates.
# All tests are CPU-only and load NO model weights.
# ==============================================================================

import csv
import json
import os
import sys
import tempfile
import time
import unittest

import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.social_image_adapter import adapt_social_image, build_background_crops, enhance_ocr_contrast
from tools.build_hcmc_osm_pois import normalize_vn_text
from tools.build_lamdong_fb_real_manifest import (
    build_manifest,
    check_embedding_leakage,
    check_leakage,
)
from tools.eval_lamdong_v3 import _failure_reason, _name_hit, evaluate_gates
from tools.ingest_tourism_reference_bank import (
    EMBED_LEAK_COS,
    build_quality_prompts,
    leak_keep_mask,
    passes_quality_gate,
    prune_bank_arrays,
)

CURATED_CSV = os.path.join(ROOT_DIR, "data", "lamdong_v1", "lamdong_curated_venues.csv")


def _textured(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8))


def _checkin_portrait() -> Image.Image:
    """Tall frame: calm side columns, very busy center column (a 'person')."""
    w, h = 360, 540
    img = Image.new("RGB", (w, h), (120, 150, 190))
    d = ImageDraw.Draw(img)
    for y in range(0, h, 3):
        for x in range(int(w * 0.36), int(w * 0.64), 3):
            c = (x * 7 + y * 13) % 255
            d.point((x, y), fill=(c, 255 - c, (c * 3) % 255))
    return img


class TestCuratedRegistryV44(unittest.TestCase):
    def test_registry_has_60_to_80_clean_venues_across_three_groups(self):
        with open(CURATED_CSV, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 60)
        self.assertLessEqual(len(rows), 80)
        self.assertEqual(len({r["venue_slug"] for r in rows}), len(rows), "duplicate venue_slug")
        self.assertEqual(len({r["poi_id"] for r in rows}), len(rows), "duplicate poi_id")
        cats = [r["category"] for r in rows]
        self.assertGreaterEqual(sum(c == "cafe" for c in cats), 10)
        self.assertGreaterEqual(sum(c in ("hotel_or_resort", "homestay") for c in cats), 10)
        self.assertGreaterEqual(sum(c not in ("cafe", "hotel_or_resort", "homestay") for c in cats), 25)
        for r in rows:
            lat, lon = float(r["lat"]), float(r["lon"])
            self.assertTrue(10.9 < lat < 12.4 and 107.2 < lon < 108.9, f"{r['venue_slug']} outside Lam Dong")
            self.assertIn("Lâm Đồng", r["address"])
            self.assertTrue(r["aliases"].strip(), f"{r['venue_slug']} missing OCR aliases")
            # aliases must be ASCII-foldable (no-diacritic variants for OCR)
            self.assertTrue(any(normalize_vn_text(a) for a in r["aliases"].split("|")))


class TestMultiCropAndOCRContrast(unittest.TestCase):
    def test_landscape_photo_gets_zero_extra_crops(self):
        views = adapt_social_image(_textured(480, 320, 1))
        self.assertFalse(views["is_checkin_portrait"])
        self.assertEqual(build_background_crops(views, budget=2), [])

    def test_checkin_portrait_gets_budgeted_background_crops(self):
        views = adapt_social_image(_checkin_portrait())
        self.assertTrue(views["is_checkin_portrait"])
        crops = build_background_crops(views, budget=2)
        self.assertEqual(len(crops), 2)  # latency budget respected
        names = [n for n, _ in crops]
        self.assertEqual(names[0], "center_masked")
        scene = np.asarray(views["scene_image"], dtype=np.float32)
        masked = np.asarray(crops[0][1], dtype=np.float32)
        h, w = scene.shape[:2]
        center = (slice(int(h * 0.5), int(h * 0.9)), slice(int(w * 0.4), int(w * 0.6)))
        # the busy 'person' column is neutralized, the sides are untouched
        per_channel_std = lambda a: float(a.reshape(-1, a.shape[-1]).std(axis=0).max())  # noqa: E731
        self.assertLess(per_channel_std(masked[center]), 1.0)
        self.assertGreater(per_channel_std(scene[center]), 20.0)
        self.assertTrue(np.array_equal(masked[:, : int(w * 0.2)], scene[:, : int(w * 0.2)]))
        self.assertEqual(build_background_crops(views, budget=0), [])

    def test_adapter_is_cheap_on_cpu(self):
        img = _checkin_portrait().resize((1080, 1620))
        t0 = time.perf_counter()
        for _ in range(5):
            build_background_crops(adapt_social_image(img), budget=2)
        per_call_ms = (time.perf_counter() - t0) * 1000.0 / 5
        self.assertLess(per_call_ms, 250.0)

    def test_neon_contrast_boost_keeps_size_and_raises_local_contrast(self):
        # dim, low-contrast 'night signboard'
        base = Image.new("RGB", (200, 80), (40, 30, 45))
        d = ImageDraw.Draw(base)
        d.text((20, 30), "Hoa do HOMESTAY", fill=(58, 44, 60))
        out = enhance_ocr_contrast(base)
        self.assertEqual(out.size, base.size)
        self.assertEqual(out.mode, "RGB")
        self.assertGreater(np.asarray(out.convert("L"), dtype=np.float32).std(),
                           np.asarray(base.convert("L"), dtype=np.float32).std())


class TestAnchorQualityGate(unittest.TestCase):
    def test_lake_negative_is_category_aware(self):
        _, hotel_negs = build_quality_prompts({"name": "Dalat Palace", "category": "hotel_or_resort"})
        _, lake_negs = build_quality_prompts({"name": "Hồ Xuân Hương", "category": "viewpoint"})
        self.assertTrue(any("lake" in p for p in hotel_negs))
        self.assertFalse(any("lake" in p for p in lake_negs))

    def test_gate_rejects_offtopic_and_low_agreement(self):
        self.assertTrue(passes_quality_gate(0.26, 0.21))
        self.assertFalse(passes_quality_gate(0.26, 0.30))   # better explained by an off-topic prompt
        self.assertFalse(passes_quality_gate(0.15, 0.05))   # too weak overall


class TestEmbeddingLeakGuard(unittest.TestCase):
    def _bank(self):
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(6, 16)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        rows = [
            {"poi_id": "a", "name": "A", "vec_start": 0, "vec_end": 3, "num_views": 3},
            {"poi_id": "b", "name": "B", "vec_start": 3, "vec_end": 4, "num_views": 1},
            {"poi_id": "c", "name": "C", "vec_start": 4, "vec_end": 6, "num_views": 2},
        ]
        return vecs, rows

    def test_keep_mask_flags_only_near_duplicates(self):
        vecs, _ = self._bank()
        eval_embs = np.vstack([vecs[1] * 1.0 + 1e-3, -vecs[0]])  # copy of #1, opposite of #0
        keep = leak_keep_mask(vecs, eval_embs, EMBED_LEAK_COS)
        self.assertEqual(keep.tolist(), [True, False, True, True, True, True])
        self.assertTrue(leak_keep_mask(vecs, None).all())

    def test_prune_reindexes_rows_and_drops_empty_anchors(self):
        vecs, rows = self._bank()
        vpr = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
        eval_embs = np.vstack([vecs[1], vecs[3]])  # one view of A, the only view of B
        clip2, vpr2, rows2, stats = prune_bank_arrays(vecs, vpr, rows, eval_embs)
        self.assertEqual(stats["vectors_pruned"], 2)
        self.assertEqual([r["poi_id"] for r in rows2], ["a", "c"])
        self.assertEqual([(r["vec_start"], r["vec_end"]) for r in rows2], [(0, 2), (2, 4)])
        self.assertEqual(clip2.shape, (4, 16))
        self.assertEqual(clip2.dtype, np.float16)
        self.assertEqual(vpr2[:, 0].tolist(), [0.0, 8.0, 16.0, 20.0])  # rows 0,2,4,5 kept in sync

    def test_merge_banks_unions_by_poi_and_dedups_views(self):
        from tools.ingest_tourism_reference_bank import merge_bank_arrays

        e = np.eye(8, dtype=np.float32)
        bank_a = (e[[0, 1, 2]], e[[0, 1, 2]] * 2, [
            {"poi_id": "x", "name": "X", "vec_start": 0, "vec_end": 2, "num_views": 2},
            {"poi_id": "y", "name": "Y", "vec_start": 2, "vec_end": 3, "num_views": 1},
        ])
        bank_b = (e[[1, 3, 4]], e[[1, 3, 4]] * 2, [
            {"poi_id": "x", "name": "X", "vec_start": 0, "vec_end": 2, "num_views": 2},  # view e1 duplicates bank_a
            {"poi_id": "z", "name": "Z", "vec_start": 2, "vec_end": 3, "num_views": 1},
        ])
        clip, vpr, rows, stats = merge_bank_arrays([bank_a, bank_b], max_views=10)
        self.assertEqual([r["poi_id"] for r in rows], ["x", "y", "z"])
        self.assertEqual([(r["vec_start"], r["vec_end"]) for r in rows], [(0, 3), (3, 4), (4, 5)])
        self.assertEqual(stats["near_duplicate_views_skipped"], 1)
        self.assertEqual(np.argmax(clip.astype(np.float32), axis=1).tolist(), [0, 1, 3, 2, 4])
        self.assertTrue(np.array_equal(np.argmax(vpr.astype(np.float32), axis=1), np.argmax(clip.astype(np.float32), axis=1)))
        _, _, rows_cap, stats_cap = merge_bank_arrays([bank_a, bank_b], max_views=2)
        self.assertEqual(rows_cap[0]["num_views"], 2)
        self.assertEqual(stats_cap["views_over_cap_skipped"], 2)  # both of bank_b's X views exceed the cap

    def test_build_blocks_same_photo_that_dhash_misses(self):
        from tools.ingest_tourism_reference_bank import build_dual_reference_bank, compute_dhash_pil, hamming_hex

        tmp = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        cur_csv = os.path.join(tmp, "curated.csv")
        with open(cur_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["venue_slug", "poi_id", "name", "category", "lat", "lon", "district",
                                              "province", "address", "aliases", "wiki_query"])
            w.writeheader()
            w.writerow({"venue_slug": "ga_da_lat", "poi_id": "x_ga", "name": "Ga Đà Lạt", "category": "landmark",
                        "lat": "11.941638", "lon": "108.454489", "district": "TP. Đà Lạt", "province": "Tỉnh Lâm Đồng",
                        "address": "01 Quang Trung, TP. Đà Lạt, Tỉnh Lâm Đồng", "aliases": "Ga Da Lat", "wiki_query": ""})
        eval_dir = os.path.join(tmp, "eval")
        inbox = os.path.join(tmp, "inbox", "ga_da_lat")
        os.makedirs(eval_dir)
        os.makedirs(inbox)
        eval_img = _textured(96, 96, 11)
        eval_img.save(os.path.join(eval_dir, "e.png"))
        leaked = eval_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)  # same photo, mirrored re-upload
        leaked.save(os.path.join(inbox, "01_leaked.png"))
        _textured(96, 96, 99).save(os.path.join(inbox, "02_clean.png"))
        self.assertGreater(hamming_hex(compute_dhash_pil(eval_img), compute_dhash_pil(leaked)), 4)  # dHash misses it

        eval_sig = np.asarray(eval_img, dtype=np.float32).mean()

        def fake_clip(imgs):  # same pixel statistics -> same 'photo' embedding
            out = []
            for im in imgs:
                same = abs(np.asarray(im, dtype=np.float32).mean() - eval_sig) < 1e-3
                v = np.zeros(768, dtype=np.float32)
                v[0 if same else 1] = 1.0
                out.append(v)
            return np.vstack(out)

        meta = build_dual_reference_bank(
            region_id="lamdong", curated_csv_path=cur_csv, anchor_pois_path="none.json",
            anchor_urls_path="none.json", inbox_dir=os.path.join(tmp, "inbox"), out_dir=os.path.join(tmp, "out"),
            eval_manifests=[], fetch_wikimedia=False, custom_clip_fn=fake_clip,
            custom_megaloc_fn=lambda ims: np.ones((len(ims), 8), dtype=np.float16),
            eval_image_dirs=[eval_dir], enable_quality_gate=False,
        )
        self.assertEqual(meta["blocked_eval_near_dups"], 0)
        self.assertEqual(meta["blocked_eval_embedding_leaks"], 1)
        self.assertEqual(meta["total_vectors"], 1)
        self.assertEqual(meta["embedding_leak_guard_cos"], EMBED_LEAK_COS)

    def test_check_embedding_leakage_reports_suspects(self):
        vecs, rows = self._bank()
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        npy = os.path.join(tmp, "va.npy")
        meta = os.path.join(tmp, "meta.json")
        np.save(npy, vecs.astype(np.float16))
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"anchors": rows}, f)
        ev = os.path.join(tmp, "eval")
        os.makedirs(ev)
        Image.new("RGB", (32, 32), (255, 0, 0)).save(os.path.join(ev, "dup.png"))
        Image.new("RGB", (32, 32), (0, 0, 255)).save(os.path.join(ev, "clean.png"))

        def fake_clip(img):  # red image -> exact copy of anchor vector 4 (owner C)
            return vecs[4] if img.getpixel((0, 0))[0] > 200 else -vecs[4]

        rep = check_embedding_leakage({"blind": ev}, npy, meta, clip_fn=fake_clip, out_json=None)
        self.assertEqual(rep["eval_images_checked"], 2)
        self.assertFalse(rep["passed"])
        self.assertEqual([s["file"] for s in rep["suspected_near_duplicates"]], ["dup.png"])
        self.assertEqual(rep["suspected_near_duplicates"][0]["nearest_anchor"], "C")


class TestFBRealManifestAndLeakage(unittest.TestCase):
    def test_manifest_from_tree_and_sha_dhash_audit(self):
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        root = os.path.join(tmp, "fb_real")
        cafe_dir = os.path.join(root, "cafe", "tui_mo_to_cafe")
        os.makedirs(cafe_dir)
        img = _textured(120, 160, 3)
        img.save(os.path.join(cafe_dir, "a.jpg"))
        out_csv = os.path.join(tmp, "manifest.csv")
        summary = build_manifest(root, out_csv, "LDFB")
        self.assertEqual(summary["num_rows"], 1)
        with open(out_csv, "r", encoding="utf-8", newline="") as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["group"], "cafe")
        self.assertEqual(row["venue_slug"], "tui_mo_to_cafe")
        self.assertAlmostEqual(float(row["gt_lat"]), 11.946518, places=5)
        self.assertEqual(len(row["sha256"]), 64)

        # Leakage audit: identical file in two eval sets + resized copy in the inbox
        other = os.path.join(tmp, "blind")
        os.makedirs(other)
        img.save(os.path.join(other, "same.jpg"))
        inbox = os.path.join(tmp, "inbox", "tui_mo_to_cafe")
        os.makedirs(inbox)
        img.resize((240, 320)).save(os.path.join(inbox, "ref.jpg"))
        weights = os.path.join(tmp, "weights")
        os.makedirs(weights)
        rep = check_leakage({"fb_real": root, "blind": other}, os.path.join(tmp, "inbox"), weights, out_json=None)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["rules"]["sha256_unique"])
        self.assertFalse(rep["rules"]["dhash_gt_threshold_all_pairs"])
        self.assertTrue(rep["rules"]["weights_have_no_raw_images"])


class TestEvalReportingHelpers(unittest.TestCase):
    def test_name_hit_tolerates_diacritics_and_prefixes(self):
        self.assertTrue(_name_hit("Hồ Xuân Hương", ["Ho Xuan Huong Da Lat"]))
        self.assertTrue(_name_hit("Tiệm Cà Phê Túi Mơ To", ["Tiệm Cà Phê Túi Mơ To"]))
        self.assertFalse(_name_hit("Thác Datanla", ["Ga Đà Lạt"]))

    def test_failure_reasons_are_explicit(self):
        base = {"status": "SUGGESTIONS", "top1_hit": False, "top5_hit": False, "best5_err_km": 5.0, "venue_in_reference_bank": True}
        self.assertEqual(_failure_reason(dict(base, status="UNKNOWN")), "OOD_GUARD_BLOCKED")
        self.assertEqual(_failure_reason(dict(base, top5_hit=True)), "CORRECT_IN_TOP5_NOT_TOP1")
        self.assertEqual(_failure_reason(dict(base, best5_err_km=0.4)), "RIGHT_AREA_WRONG_POI_NAME")
        self.assertEqual(_failure_reason(dict(base, venue_in_reference_bank=False)), "VENUE_HAS_NO_REFERENCE_PHOTOS_IN_BANK")
        self.assertEqual(_failure_reason(base), "WRONG_AREA")

    def test_gates(self):
        report = {
            "hard20_lamdong": {"lamdong_unified_v3": {"median_error_km": 0.12, "poi_name_top1_pct": 66.0, "poi_name_top5_pct": 84.0}},
            "blind_fb_real_lamdong": {"ood_false_block_cafe_lodging": {"pct": 0.0}},
            "cross_region_auto_routing": {"overall_acc_pct": 92.41},
            "comparison": {"set_c": {"hcmc_new_regressions": []}, "set_a_latency_delta_pct": 9.0},
        }
        g = evaluate_gates(report)
        self.assertTrue(g["A_median_le_150m"])
        self.assertTrue(g["A_top1_ge_65"])
        self.assertFalse(g["A_top5_ge_85"])
        self.assertTrue(g["B_ood_false_block_le_5"])
        self.assertTrue(g["C_overall_ge_92"])
        self.assertTrue(g["C_hcmc_zero_regression"])
        self.assertTrue(g["latency_delta_le_15pct"])


if __name__ == "__main__":
    unittest.main()
