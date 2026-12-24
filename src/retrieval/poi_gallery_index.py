# ==============================================================================
# MODULE: V5 POI Gallery Index — image kNN + per-POI score aggregation
# RESPONSIBILITY: Hold the reference descriptors of every supported POI photo and
#                 rank POIs for a query descriptor. Aggregations:
#                   max      best single photo of the POI
#                   mean3    mean of the POI's 3 best photos (robust to one lucky match)
#                   knn_vote sum of exp((sim - s1) / tau) over the global top-k photos
#                 Saved as fp16 vectors + JSON meta with SHA-256 checksums.
# ==============================================================================

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

AGGREGATIONS = ("max", "mean3", "knn_vote")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PoiGalleryIndex:
    def __init__(self, vectors: np.ndarray, poi_ids: Sequence[str], cand_ids: Optional[Sequence[str]] = None,
                 backbone: str = ""):
        v = np.asarray(vectors, dtype=np.float32)
        self.vectors = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
        self.poi_ids = list(poi_ids)
        self.cand_ids = list(cand_ids) if cand_ids is not None else [str(i) for i in range(len(self.poi_ids))]
        self.backbone = backbone
        self.pois = sorted(set(self.poi_ids))
        self._poi_index = {p: i for i, p in enumerate(self.pois)}
        self._row_poi = np.array([self._poi_index[p] for p in self.poi_ids], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.poi_ids)

    def rank(self, query: np.ndarray, top_k: int = 20, aggregation: str = "mean3",
             knn: int = 50, tau: float = 0.03, exclude_cand_ids: Optional[set] = None) -> List[Dict[str, Any]]:
        """Return [{poi_id, score, best_cand_id}] sorted by score (desc)."""
        if aggregation not in AGGREGATIONS:
            raise ValueError(aggregation)
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        sims = self.vectors @ q
        if exclude_cand_ids:
            mask = np.array([c in exclude_cand_ids for c in self.cand_ids])
            sims = np.where(mask, -np.inf, sims)
        n_poi = len(self.pois)
        best = np.full(n_poi, -np.inf, dtype=np.float32)
        best_row = np.full(n_poi, -1, dtype=np.int64)
        order = np.argsort(-sims)
        if aggregation == "knn_vote":
            s1 = float(sims[order[0]]) if len(order) else 0.0
            score = np.zeros(n_poi, dtype=np.float64)
            for r in order[:knn]:
                if not np.isfinite(sims[r]):
                    continue
                p = self._row_poi[r]
                score[p] += float(np.exp((sims[r] - s1) / tau))
                if best_row[p] < 0:
                    best_row[p], best[p] = r, sims[r]
            final = np.where(score > 0, score, -np.inf)
        else:
            m = 1 if aggregation == "max" else 3
            acc: List[List[float]] = [[] for _ in range(n_poi)]
            for r in order:
                if not np.isfinite(sims[r]):
                    break
                p = self._row_poi[r]
                if len(acc[p]) < m:
                    acc[p].append(float(sims[r]))
                    if best_row[p] < 0:
                        best_row[p] = r
            final = np.array([np.mean(a) if a else -np.inf for a in acc], dtype=np.float64)
        top = np.argsort(-final)[:top_k]
        return [{"poi_id": self.pois[p], "score": float(final[p]),
                 "best_cand_id": self.cand_ids[best_row[p]] if best_row[p] >= 0 else None}
                for p in top if np.isfinite(final[p])]

    # -- persistence -------------------------------------------------------------
    def save(self, out_dir: str, name: str = "poi_gallery") -> Dict[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        npy = os.path.join(out_dir, f"{name}_{self.backbone}_fp16.npy")
        meta = os.path.join(out_dir, f"{name}_{self.backbone}_meta.json")
        np.save(npy, self.vectors.astype(np.float16))
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"backbone": self.backbone, "poi_ids": self.poi_ids, "cand_ids": self.cand_ids,
                       "num_vectors": len(self), "num_pois": len(self.pois)}, f, ensure_ascii=False)
        manifest = {os.path.basename(npy): _sha256(npy), os.path.basename(meta): _sha256(meta)}
        with open(os.path.join(out_dir, f"{name}_{self.backbone}_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    @classmethod
    def load(cls, out_dir: str, backbone: str, name: str = "poi_gallery", verify: bool = True) -> "PoiGalleryIndex":
        npy = os.path.join(out_dir, f"{name}_{backbone}_fp16.npy")
        meta = os.path.join(out_dir, f"{name}_{backbone}_meta.json")
        if verify:
            with open(os.path.join(out_dir, f"{name}_{backbone}_manifest.json"), "r", encoding="utf-8") as f:
                man = json.load(f)
            for p in (npy, meta):
                if _sha256(p) != man[os.path.basename(p)]:
                    raise ValueError(f"checksum mismatch: {os.path.basename(p)}")
        with open(meta, "r", encoding="utf-8") as f:
            m = json.load(f)
        return cls(np.load(npy).astype(np.float32), m["poi_ids"], m["cand_ids"], backbone=backbone)
