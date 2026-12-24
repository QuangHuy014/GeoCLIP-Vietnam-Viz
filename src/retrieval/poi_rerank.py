# ==============================================================================
# MODULE: V5-4 POI re-ranking, calibrated confidence and open-set rejection
# RESPONSIBILITY:
#   1) candidate_features(): Top-K POIs from the gallery index with retrieval
#      features (kNN vote share, best / mean-of-3 similarity, gap to #1, rank)
#      plus the 2 most similar gallery photos per POI (for geometric checks).
#   2) SiftVerifier: RootSIFT + ratio test + RANSAC (fundamental matrix) inlier
#      count between the query and those photos (OpenCV, CPU, no extra weights).
#   3) NullSoftmaxScorer: one multinomial logistic model over the K candidates
#      PLUS a "not in my list" option. It gives at once the new ranking, a
#      probability per candidate (= the % shown to users) and the open-set
#      decision (P(not in list) high -> NOT_FOUND). Pure numpy / scipy.
#   4) expected_calibration_error() for reliability checks.
# ==============================================================================

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CAND_FEATURES = ("vote_share", "s_max", "s_mean3", "gap_to_top", "log_rank", "s_max_z", "log_inliers",
                 "inliers_ge15", "ocr_score", "ocr_hit")
NULL_FEATURES = ("q_s1", "q_margin12", "q_vote1", "q_max_log_inliers", "q_max_ocr", "q_top1_z", "q_peak")


def poi_similarity_stats(index: Any) -> Dict[str, Tuple[float, float]]:
    """Per POI: mean / std of the best similarity of each gallery photo to the OTHER photos of the
    same POI. Some POIs (lakes, pine hills) look like everything, others are very distinctive; the
    z-score of a query against this "typical match" is a per-POI calibrated similarity."""
    stats: Dict[str, Tuple[float, float]] = {}
    for p_idx, poi in enumerate(index.pois):
        rows = np.where(index._row_poi == p_idx)[0]
        if len(rows) < 3:
            stats[poi] = (0.6, 0.1)
            continue
        V = index.vectors[rows]
        S = V @ V.T
        np.fill_diagonal(S, -np.inf)
        best = S.max(axis=1)
        stats[poi] = (float(best.mean()), float(max(best.std(), 0.03)))
    return stats


# ------------------------------------------------------------------------------
# 1) Retrieval candidates
# ------------------------------------------------------------------------------
def candidate_features(index: Any, query: np.ndarray, top_k: int = 10, knn: int = 50,
                       tau: float = 0.03, poi_stats: Optional[Dict[str, Tuple[float, float]]] = None) -> List[Dict[str, Any]]:
    """Rank POIs by kNN vote (the VAL-best aggregation of the LoRA model) and attach features."""
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    sims = index.vectors @ q
    order = np.argsort(-sims)
    s1 = float(sims[order[0]])
    votes: Dict[int, float] = {}
    for r in order[:knn]:
        p = int(index._row_poi[r])
        votes[p] = votes.get(p, 0.0) + math.exp((float(sims[r]) - s1) / tau)
    total = sum(votes.values()) or 1.0
    per_poi: Dict[int, List[Tuple[float, int]]] = {}
    for r in order:
        p = int(index._row_poi[r])
        lst = per_poi.setdefault(p, [])
        if len(lst) < 3:
            lst.append((float(sims[r]), int(r)))
    # POIs without votes still get a (small) chance through s_max ordering
    ranked = sorted(per_poi, key=lambda p: (-votes.get(p, 0.0), -per_poi[p][0][0]))[:top_k]
    peak = s1 - float(np.mean(sims[order[:knn]]))
    out = []
    for rank, p in enumerate(ranked, 1):
        top = per_poi[p]
        mu, sd = (poi_stats or {}).get(index.pois[p], (0.6, 0.1))
        out.append({
            "s_max_z": (top[0][0] - mu) / sd, "q_peak": peak,
            "poi_id": index.pois[p], "rank": rank,
            "vote_share": votes.get(p, 0.0) / total,
            "s_max": top[0][0], "s_mean3": float(np.mean([t[0] for t in top])),
            "gap_to_top": top[0][0] - s1, "log_rank": math.log(rank),
            "photo_cand_ids": [index.cand_ids[t[1]] for t in top[:2]],
        })
    return out


# ------------------------------------------------------------------------------
# 2) Geometric verification
# ------------------------------------------------------------------------------
class SiftVerifier:
    """RootSIFT + Lowe ratio + RANSAC fundamental-matrix inliers. Features are cached per key."""

    def __init__(self, load_image: Callable[[str], Any], max_side: int = 640, n_features: int = 1500,
                 ratio: float = 0.8, ransac_thresh: float = 3.0):
        import cv2
        self.cv2 = cv2
        self.load_image = load_image
        self.max_side, self.ratio, self.ransac_thresh = max_side, ratio, ransac_thresh
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def features(self, key: str, image: Any = None) -> Tuple[np.ndarray, np.ndarray]:
        if key in self._cache:
            return self._cache[key]
        img = image if image is not None else self.load_image(key)
        g = np.asarray(img.convert("L"))
        h, w = g.shape
        sc = self.max_side / max(h, w)
        if sc < 1.0:
            g = self.cv2.resize(g, (int(w * sc), int(h * sc)), interpolation=self.cv2.INTER_AREA)
        kps, des = self.sift.detectAndCompute(g, None)
        if des is None or len(kps) == 0:
            res = (np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
        else:
            des = des / np.maximum(des.sum(axis=1, keepdims=True), 1e-7)  # RootSIFT
            des = np.sqrt(des).astype(np.float32)
            res = (np.array([k.pt for k in kps], np.float32), des)
        self._cache[key] = res
        return res

    def inliers(self, a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray]) -> int:
        pa, da = a
        pb, db = b
        if len(da) < 8 or len(db) < 8:
            return 0
        knn = self.matcher.knnMatch(da, db, k=2)
        good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < self.ratio * n.distance]
        if len(good) < 8:
            return 0
        src = pa[[m.queryIdx for m in good]]
        dst = pb[[m.trainIdx for m in good]]
        F, mask = self.cv2.findFundamentalMat(src, dst, self.cv2.FM_RANSAC, self.ransac_thresh, 0.999)
        return int(mask.sum()) if mask is not None else 0


def add_geometry(cands: List[Dict[str, Any]], verifier: SiftVerifier, query_key: str, query_image: Any = None,
                 top_n: int = 10) -> None:
    qf = verifier.features(query_key, query_image)
    for c in cands[:top_n]:
        best = max((verifier.inliers(qf, verifier.features(pid)) for pid in c["photo_cand_ids"]), default=0)
        c["inliers"] = best
    for c in cands[top_n:]:
        c["inliers"] = 0
    for c in cands:
        c["log_inliers"] = math.log1p(c["inliers"])
        c["inliers_ge15"] = 1.0 if c["inliers"] >= 15 else 0.0


def add_ocr(cands: List[Dict[str, Any]], ocr_by_poi: Dict[str, float]) -> None:
    """ocr_by_poi: poi_id -> OCRPOIMatcher score (0-100) for the query's text lines."""
    for c in cands:
        s = float(ocr_by_poi.get(c["poi_id"], 0.0))
        c["ocr_score"] = s / 100.0
        c["ocr_hit"] = 1.0 if s >= 90.0 else 0.0


def query_features(cands: List[Dict[str, Any]]) -> np.ndarray:
    s = [c["s_max"] for c in cands]
    return np.array([
        s[0] if s else 0.0,
        (cands[0]["s_max"] - cands[1]["s_max"]) if len(cands) > 1 else 0.0,
        cands[0]["vote_share"] if cands else 0.0,
        max((c.get("log_inliers", 0.0) for c in cands), default=0.0),
        max((c.get("ocr_score", 0.0) for c in cands), default=0.0),
        cands[0].get("s_max_z", 0.0) if cands else 0.0,
        cands[0].get("q_peak", 0.0) if cands else 0.0,
    ], dtype=np.float64)


def cand_matrix(cands: List[Dict[str, Any]], features: Sequence[str] = CAND_FEATURES) -> np.ndarray:
    return np.array([[float(c.get(f, 0.0)) for f in features] for c in cands], dtype=np.float64)


# ------------------------------------------------------------------------------
# 3) Multinomial logistic model with a "not in list" option
# ------------------------------------------------------------------------------
class NullSoftmaxScorer:
    """
    For a query with candidates X (K x d) and query features u (d0):
        z_i    = w . x_i                    (candidate i)
        z_null = v . u + b                  ("the place is not among the candidates")
        p      = softmax([z_1..z_K, z_null])
    Trained by L2-regularised maximum likelihood. Label = index of the correct
    candidate, or K (null) when the right POI is not in the Top-K / not supported.
    """

    def __init__(self, l2: float = 1.0, temperature: float = 1.0):
        self.l2, self.temperature = l2, temperature
        self.mu_c = self.sd_c = self.mu_q = self.sd_q = None
        self.w = self.v = None
        self.b = 0.0

    def _std(self, Xs: Sequence[np.ndarray], U: np.ndarray, fit: bool):
        if fit:
            allx = np.concatenate(Xs, axis=0)
            self.mu_c, self.sd_c = allx.mean(axis=0), allx.std(axis=0) + 1e-6
            self.mu_q, self.sd_q = U.mean(axis=0), U.std(axis=0) + 1e-6
        return [(x - self.mu_c) / self.sd_c for x in Xs], (U - self.mu_q) / self.sd_q

    def fit(self, Xs: Sequence[np.ndarray], U: np.ndarray, y: Sequence[int]) -> "NullSoftmaxScorer":
        from scipy.optimize import minimize

        Xs, U = self._std(Xs, np.asarray(U, np.float64), fit=True)
        d, d0 = Xs[0].shape[1], U.shape[1]
        y = np.asarray(y)

        def nll(theta: np.ndarray):
            w, v, b = theta[:d], theta[d:d + d0], theta[-1]
            loss, gw, gv, gb = 0.0, np.zeros(d), np.zeros(d0), 0.0
            for X, u, yi in zip(Xs, U, y):
                z = np.append(X @ w, u @ v + b)
                z -= z.max()
                p = np.exp(z) / np.exp(z).sum()
                loss -= math.log(max(p[yi], 1e-12))
                g = p.copy()
                g[yi] -= 1.0
                gw += X.T @ g[:-1]
                gv += u * g[-1]
                gb += g[-1]
            n = len(y)
            reg = 0.5 * self.l2 * (w @ w + v @ v)
            return loss / n + reg / n, np.concatenate([gw / n + self.l2 * w / n, gv / n + self.l2 * v / n, [gb / n]])

        theta0 = np.zeros(d + d0 + 1)
        res = minimize(nll, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.w, self.v, self.b = res.x[:d], res.x[d:d + d0], float(res.x[-1])
        return self

    def predict(self, X: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (probability per candidate, probability of 'not in list')."""
        (Xn,), un = self._std([np.asarray(X, np.float64)], np.asarray(u, np.float64).reshape(1, -1), fit=False)
        z = np.append(Xn @ self.w, un[0] @ self.v + self.b) / self.temperature
        z -= z.max()
        p = np.exp(z) / np.exp(z).sum()
        return p[:-1], float(p[-1])

    def fit_temperature(self, Xs: Sequence[np.ndarray], U: np.ndarray, y: Sequence[int]) -> float:
        """Temperature scaling on held-out predictions (keeps the ranking, fixes over/under-confidence)."""
        best_t, best = 1.0, float("inf")
        for t in np.exp(np.linspace(math.log(0.3), math.log(4.0), 60)):
            self.temperature = float(t)
            nll = 0.0
            for X, u, yi in zip(Xs, U, y):
                pc, pn = self.predict(X, u)
                nll -= math.log(max((pc[yi] if yi < len(pc) else pn), 1e-12))
            if nll < best:
                best, best_t = nll, float(t)
        self.temperature = best_t
        return best_t

    def to_dict(self) -> Dict[str, Any]:
        return {"cand_features": list(CAND_FEATURES), "null_features": list(NULL_FEATURES),
                "w": self.w.tolist(), "v": self.v.tolist(), "b": self.b, "temperature": self.temperature,
                "mu_c": self.mu_c.tolist(), "sd_c": self.sd_c.tolist(), "mu_q": self.mu_q.tolist(),
                "sd_q": self.sd_q.tolist(), "l2": self.l2}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NullSoftmaxScorer":
        m = cls(l2=d.get("l2", 1.0), temperature=d.get("temperature", 1.0))
        for k in ("w", "v", "mu_c", "sd_c", "mu_q", "sd_q"):
            setattr(m, k, np.asarray(d[k], np.float64))
        m.b = float(d["b"])
        return m


def region_probability(model: Optional[Dict[str, Any]], qf: np.ndarray) -> Optional[float]:
    """P(photo is in the region pack's province) from query_features() (logistic, GĐ 5)."""
    if not model:
        return None
    z = ((np.asarray(qf, float) - np.asarray(model["mu"])) / np.asarray(model["sd"])) @ np.asarray(model["w"]) + model["b"]
    return float(1.0 / (1.0 + np.exp(-z)))


# ------------------------------------------------------------------------------
# 4) Calibration metric
# ------------------------------------------------------------------------------
def expected_calibration_error(conf: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)
