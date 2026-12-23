# ==============================================================================
# MODULE: Exhaustive Full-Catalog Image-to-POI Retrieval (P4-06)
# RESPONSIBILITY: Exact cosine scoring over all N active POIs + tied midranks
# ==============================================================================

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _matvec_cosine(
    query_vec: torch.Tensor,
    matrix: torch.Tensor,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Compute exact cosine scores [N] between query_vec (1, D) or (D,) and L2-normalized matrix (N, D).
    Optional chunk_size produces mathematically identical scores under tighter RAM.
    """
    q = F.normalize(query_vec.float().reshape(1, -1), p=2, dim=-1).squeeze(0)
    if q.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Dimension mismatch: query dim {q.shape[0]} != matrix dim {matrix.shape[1]}"
        )
    n = matrix.shape[0]
    if n == 0:
        return torch.empty((0,), dtype=torch.float32, device=matrix.device)
    if chunk_size is None or chunk_size <= 0 or chunk_size >= n:
        return torch.matmul(matrix, q)
    parts = []
    for start in range(0, n, chunk_size):
        parts.append(torch.matmul(matrix[start:start + chunk_size], q))
    return torch.cat(parts, dim=0)


def compute_full_catalog_scores(
    z_clip: torch.Tensor,
    z_geo: torch.Tensor,
    text_matrix: torch.Tensor,
    geo_matrix: torch.Tensor,
    chunk_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Score all N active POIs in both CLIP text space and GeoCLIP coordinate space.
    Never mixes 768D and 512D vectors; returns (text_scores [N], geo_scores [N]).
    """
    text_scores = _matvec_cosine(z_clip, text_matrix, chunk_size=chunk_size)
    geo_scores = _matvec_cosine(z_geo, geo_matrix, chunk_size=chunk_size)
    return text_scores, geo_scores


def compute_tied_midranks(
    scores: List[float],
    poi_ids: List[str],
    tie_tol: float = 1e-12,
) -> List[float]:
    """
    Compute 1-based descending ranks where exact/near-tied scores share the same midrank.
    Example: scores [0.9, 0.8, 0.8, 0.5] -> ranks [1.0, 2.5, 2.5, 4.0].
    """
    n = len(scores)
    if n != len(poi_ids):
        raise ValueError("scores and poi_ids length mismatch")
    if n == 0:
        return []

    arr = np.asarray(scores, dtype=np.float64)
    # Stable descending argsort; exact/near ties are resolved by midrank regardless of poi_id order
    order = np.argsort(-arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)

    pos = 0
    while pos < n:
        end = pos + 1
        base = sorted_vals[pos]
        while end < n and abs(sorted_vals[end] - base) <= tie_tol:
            end += 1
        midrank = (pos + 1 + end) / 2.0
        ranks[order[pos:end]] = midrank
        pos = end
    return ranks.tolist()


def extract_diagnostic_top_k(
    scores: List[float],
    poi_ids: List[str],
    k: int = 100,
) -> List[Tuple[str, float]]:
    """Deterministic top-K (poi_id, score) list sorted by (-score, poi_id)."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], poi_ids[i]))
    return [(poi_ids[i], float(scores[i])) for i in order[:k]]
