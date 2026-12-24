# ==============================================================================
# TEST SUITE: Lam Dong V5-4 — candidate features, SIFT+RANSAC verification,
#             null-option softmax scorer (ranking + calibrated % + open-set) and ECE.
#             Synthetic data only, no model weights.
# ==============================================================================

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.retrieval.poi_gallery_index import PoiGalleryIndex  # noqa: E402
from src.retrieval.poi_rerank import (  # noqa: E402
    NullSoftmaxScorer,
    SiftVerifier,
    add_geometry,
    add_ocr,
    candidate_features,
    expected_calibration_error,
    query_features,
)


def _scene(seed: int, shift: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (420, 320), (200, 200, 200))
    d = ImageDraw.Draw(img)
    for _ in range(120):
        x, y = int(rng.integers(0, 400)), int(rng.integers(0, 300))
        w, h = int(rng.integers(6, 40)), int(rng.integers(6, 40))
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        d.rectangle((x + shift, y, x + shift + w, y + h), fill=col, outline=(0, 0, 0))
    return img


class TestCandidates(unittest.TestCase):
    def test_vote_ranking_and_features(self):
        e = np.eye(8)
        vecs = [e[0] + 0.05 * e[1], e[0] + 0.06 * e[1], e[0] + 0.3 * e[2], e[3], e[4]]
        idx = PoiGalleryIndex(np.stack(vecs), ["A", "A", "B", "C", "D"], list("abcde"))
        c = candidate_features(idx, e[0], top_k=3)
        self.assertEqual([x["poi_id"] for x in c][:2], ["A", "B"])
        self.assertAlmostEqual(c[0]["gap_to_top"], 0.0, places=6)
        self.assertEqual(len(c[0]["photo_cand_ids"]), 2)
        self.assertGreater(c[0]["vote_share"], c[1]["vote_share"])


class TestSiftVerifier(unittest.TestCase):
    def test_same_scene_has_many_more_inliers_than_other_scene(self):
        imgs = {"q": _scene(1, shift=6), "same": _scene(1), "other": _scene(2)}
        v = SiftVerifier(lambda k: imgs[k])
        same = v.inliers(v.features("q"), v.features("same"))
        other = v.inliers(v.features("q"), v.features("other"))
        self.assertGreater(same, 30)
        self.assertGreater(same, 3 * max(other, 1))

    def test_add_geometry_and_ocr_fill_features(self):
        imgs = {"q": _scene(1, shift=4), "a": _scene(1), "b": _scene(3)}
        v = SiftVerifier(lambda k: imgs[k])
        cands = [{"poi_id": "A", "photo_cand_ids": ["a"]}, {"poi_id": "B", "photo_cand_ids": ["b"]}]
        add_geometry(cands, v, "q")
        add_ocr(cands, {"B": 95.0})
        self.assertGreater(cands[0]["inliers"], cands[1]["inliers"])
        self.assertEqual(cands[1]["ocr_hit"], 1.0)
        self.assertEqual(cands[0]["ocr_score"], 0.0)


class TestNullSoftmaxScorer(unittest.TestCase):
    def _data(self, n=300, seed=0):
        rng = np.random.default_rng(seed)
        Xs, U, y = [], [], []
        for i in range(n):
            X = rng.normal(size=(5, 2))
            in_list = i % 3 != 0
            if in_list:
                j = int(rng.integers(0, 5))
                X[j, 0] += 3.0  # the correct candidate has a high feature 0
                y.append(j)
            else:
                y.append(5)  # none of the candidates is right
            Xs.append(X)
            U.append(np.array([X[:, 0].max(), X[:, 0].max() - np.sort(X[:, 0])[-2]]))
        return Xs, np.stack(U), y

    def test_learns_ranking_and_null_option(self):
        Xs, U, y = self._data()
        m = NullSoftmaxScorer(l2=0.1).fit(Xs, U, y)
        Xt, Ut, yt = self._data(seed=1)
        hit, null_hi = 0, []
        for X, u, yi in zip(Xt, Ut, yt):
            pc, pn = m.predict(X, u)
            if yi < 5:
                hit += int(np.argmax(pc) == yi)
            null_hi.append((yi == 5, pn))
        self.assertGreater(hit / sum(1 for v in yt if v < 5), 0.8)
        p_null_out = np.mean([pn for is_out, pn in null_hi if is_out])
        p_null_in = np.mean([pn for is_out, pn in null_hi if not is_out])
        self.assertGreater(p_null_out, p_null_in)

    def test_roundtrip_and_temperature(self):
        Xs, U, y = self._data(n=120)
        m = NullSoftmaxScorer(l2=0.1).fit(Xs, U, y)
        t = m.fit_temperature(Xs, U, y)
        self.assertGreater(t, 0)
        m2 = NullSoftmaxScorer.from_dict(m.to_dict())
        np.testing.assert_allclose(m.predict(Xs[0], U[0])[0], m2.predict(Xs[0], U[0])[0], rtol=1e-9)

    def test_query_features_shape(self):
        c = [{"s_max": 0.9, "vote_share": 0.7, "log_inliers": 2.0, "ocr_score": 0.0},
             {"s_max": 0.7, "vote_share": 0.2, "log_inliers": 0.0, "ocr_score": 0.95}]
        q = query_features(c)
        self.assertEqual(q.shape, (7,))
        self.assertAlmostEqual(q[1], 0.2)
        self.assertAlmostEqual(q[4], 0.95)


class TestECE(unittest.TestCase):
    def test_perfect_and_overconfident(self):
        self.assertAlmostEqual(expected_calibration_error([1.0, 1.0], [True, True]), 0.0)
        self.assertGreater(expected_calibration_error([0.95] * 10, [True] * 5 + [False] * 5), 0.4)


if __name__ == "__main__":
    unittest.main()
