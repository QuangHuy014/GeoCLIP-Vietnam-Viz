# ==============================================================================
# TEST SUITE: Lam Dong V5-2 — PoiGalleryIndex aggregation / persistence,
#             PlaceEncoder plumbing (fake backend) and the backbone benchmark
#             end-to-end on a tiny synthetic gallery. No model weights loaded.
# ==============================================================================

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.place_encoder import PlaceEncoder  # noqa: E402
from src.retrieval.poi_gallery_index import PoiGalleryIndex  # noqa: E402
import json  # noqa: E402
import zipfile  # noqa: E402

from tools.bench_poi_retrieval import auroc, evaluate, leaderboard, merge_results, run_bench  # noqa: E402


def _tmp() -> str:
    return tempfile.mkdtemp(dir=os.environ.get("TMP") or None)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class TestPoiGalleryIndex(unittest.TestCase):
    def setUp(self):
        # POI A: 3 photos near e0, POI B: 1 photo exactly at the query + 2 far away
        e0, e1 = np.eye(4)[0], np.eye(4)[1]
        vecs = [_unit(e0 + 0.1 * e1), _unit(e0 + 0.12 * e1), _unit(e0 + 0.15 * e1),
                _unit(e0 + 0.01 * e1), _unit(e1), _unit(e1 + 0.1 * e0)]
        self.index = PoiGalleryIndex(np.stack(vecs), ["A", "A", "A", "B", "B", "B"], list("abcdef"), backbone="t")
        self.q = _unit(e0)

    def test_max_prefers_single_lucky_photo_mean3_prefers_consistent_poi(self):
        self.assertEqual(self.index.rank(self.q, aggregation="max")[0]["poi_id"], "B")
        self.assertEqual(self.index.rank(self.q, aggregation="mean3")[0]["poi_id"], "A")

    def test_knn_vote_and_exclusion(self):
        top = self.index.rank(self.q, aggregation="knn_vote", tau=0.5)[0]
        self.assertEqual(top["poi_id"], "A")
        r = self.index.rank(self.q, aggregation="max", exclude_cand_ids={"d"})
        self.assertEqual(r[0]["poi_id"], "A")

    def test_save_load_with_checksums(self):
        d = _tmp()
        self.index.save(d)
        back = PoiGalleryIndex.load(d, "t")
        self.assertEqual(back.poi_ids, self.index.poi_ids)
        with open(os.path.join(d, "poi_gallery_t_meta.json"), "a", encoding="utf-8") as f:
            f.write(" ")
        with self.assertRaises(ValueError):
            PoiGalleryIndex.load(d, "t")


class TestPlaceEncoder(unittest.TestCase):
    def test_fake_backend_normalizes_and_tta(self):
        enc = PlaceEncoder("fake", encode_fn=lambda imgs: np.stack([np.asarray(im, np.float32).mean(axis=(0, 1)) for im in imgs]),
                           tta_flip=True)
        imgs = [Image.new("RGB", (8, 8), (10 * i, 20, 30)) for i in range(1, 5)]
        z = enc.embed(imgs, batch_size=3)
        self.assertEqual(z.shape, (4, 3))
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, rtol=1e-5)

    def test_unknown_backbone_rejected(self):
        with self.assertRaises(ValueError):
            PlaceEncoder("nope")


class TestBenchMetrics(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(auroc([0.5], [0.5]), 0.5)
        self.assertIsNone(auroc([], [0.1]))

    def test_run_bench_end_to_end_with_fake_encoder(self):
        d = _tmp()
        img_root = os.path.join(d, "images")
        os.makedirs(img_root)
        rng = np.random.default_rng(0)
        centers = {p: rng.normal(size=16) for p in ("A", "B", "C", "X")}
        rows = {"gallery": [], "val": [], "t1": [], "t4": []}
        vec_of = {}
        k = 0
        for split, pois, n in (("gallery", "ABC", 6), ("val", "ABC", 1), ("t1", "ABC", 2), ("t4", "X", 3)):
            for p in pois:
                for _ in range(n):
                    cid = f"c{k}"
                    k += 1
                    Image.new("RGB", (4, 4)).save(os.path.join(img_root, f"{cid}.jpg"))
                    vec_of[cid] = centers[p] + 0.3 * rng.normal(size=16)
                    rows[split].append({"cand_id": cid, "poi_id": p, "file": f"{cid}.jpg",
                                        "fame_tier": "famous" if p == "A" else "long_tail", "group": "landmark"})
        order = [r["cand_id"] for s in ("gallery", "val", "t1", "t4") for r in rows[s]]
        it = iter(order)
        enc = PlaceEncoder("fake", encode_fn=lambda imgs: np.stack([vec_of[next(it)] for _ in imgs]))
        sets = dict(rows, supported_pois=["A", "B", "C"])
        out = os.path.join(d, "bench.json")
        res = run_bench("fake", sets=sets, encoder=enc, images_root=img_root, cache_dir=d, out_json=out)
        self.assertEqual(res["sizes"]["gallery_pois"], 3)
        self.assertGreaterEqual(res["headline_t1"]["recall@5"], 99.0)
        self.assertIn(res["best_aggregation_by_val"], ("max", "mean3", "knn_vote"))
        self.assertTrue(os.path.exists(out))
        # second run reuses the embedding cache (no encoder needed)
        res2 = run_bench("fake", sets=sets, encoder=None, images_root=img_root, cache_dir=d, out_json=out)
        self.assertEqual(res2["headline_t1"], res["headline_t1"])
        self.assertIsNone(res2["embed_ms_per_image"])

    def test_merge_colab_results_keeps_local_and_adds_new(self):
        d = _tmp()
        res = {"best_aggregation_by_val": "max", "embed_ms_per_image": 10,
               "aggregations": {"max": {"t1": {"all": {"recall@1": 1, "recall@5": 2, "recall@20": 3},
                                               "by_fame_tier": {"long_tail": {"recall@5": 2}}},
                                        "val": {"all": {"recall@5": 2}}, "open_set": {"auroc_top1_score": 0.5}}}}
        local = os.path.join(d, "bench.json")
        with open(local, "w", encoding="utf-8") as f:
            json.dump({"results": {"megaloc": dict(res, tag="local")}}, f)
        zp = os.path.join(d, "r.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("bundle/docs/places365/lamdong_v5_backbone_bench.json",
                       json.dumps({"results": {"megaloc": dict(res, tag="colab"), "dinov2_vitl14": res}}))
            z.writestr("cache/emb/dinov2_vitl14.npz", b"x")
        out = merge_results(zp, out_json=local, cache_dir=d)
        self.assertEqual(out["added"], ["dinov2_vitl14"])
        self.assertEqual(out["kept_local"], ["megaloc"])
        self.assertTrue(os.path.exists(os.path.join(d, "emb", "dinov2_vitl14.npz")))
        with open(local, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["results"]["megaloc"]["tag"], "local")
        self.assertEqual(len(leaderboard(local)), 2)

    def test_evaluate_counts_ranks(self):
        idx = PoiGalleryIndex(np.eye(3), ["A", "B", "C"], ["a", "b", "c"])
        q = [{"cand_id": "q", "poi_id": "B", "fame_tier": "famous", "group": "cafe"}]
        r = evaluate(idx, q, {"q": np.array([0.1, 1.0, 0.0])}, "max")
        self.assertEqual(r["all"]["recall@1"], 100.0)
        self.assertEqual(r["by_group"]["cafe"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
