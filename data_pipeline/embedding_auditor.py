# ==============================================================================
# MODULE: Embedding Auditor
# RESPONSIBILITY: Audit visual & geo embedding tensors for NaN/Inf, zero norms, duplicates
# ==============================================================================

from typing import Dict, List
import torch
import torch.nn.functional as F


def audit_embeddings(
    embeddings: torch.Tensor,
    poi_ids: List[str],
    expected_dim: int = 512,
    near_dup_threshold: float = 0.995,
) -> Dict:
    """
    Kiểm định chất lượng ma trận vector trước khi đưa vào HybridPOIRetriever:
    - Kiểm tra shape, NaN/Inf, vector chuẩn 0 (zero-norm)
    - Kiểm tra tỷ lệ vector quá giống nhau giữa các POI khác nhau
    """
    if embeddings is None or len(poi_ids) == 0:
        return {
            "valid": False,
            "total": 0,
            "reason": "empty_embeddings",
        }

    if embeddings.ndim != 2 or embeddings.shape[0] != len(poi_ids):
        return {
            "valid": False,
            "total": len(poi_ids),
            "reason": f"shape_mismatch:{tuple(embeddings.shape)} vs {len(poi_ids)}",
        }

    if embeddings.shape[1] != expected_dim:
        return {
            "valid": False,
            "total": len(poi_ids),
            "reason": f"dim_mismatch:{embeddings.shape[1]} != {expected_dim}",
        }

    nan_count = int(torch.isnan(embeddings).any(dim=1).sum().item())
    inf_count = int(torch.isinf(embeddings).any(dim=1).sum().item())
    norms = torch.linalg.norm(embeddings.float(), dim=1)
    zero_norm_count = int((norms <= 1e-6).sum().item())

    # Kiểm tra trùng lặp chéo (giới hạn mẫu <= 2000 để tránh O(N^2) lớn)
    near_dup_pairs = 0
    if nan_count == 0 and inf_count == 0 and zero_norm_count == 0 and len(poi_ids) <= 2000:
        normed = F.normalize(embeddings.float(), dim=1)
        sim_mat = normed @ normed.t()
        sim_mat.fill_diagonal_(0.0)
        near_dup_pairs = int((sim_mat >= near_dup_threshold).sum().item() // 2)

    valid = (nan_count == 0 and inf_count == 0 and zero_norm_count == 0)
    return {
        "valid": valid,
        "total": len(poi_ids),
        "dim": int(embeddings.shape[1]),
        "nan_rows": nan_count,
        "inf_rows": inf_count,
        "zero_norm_rows": zero_norm_count,
        "near_duplicate_pairs": near_dup_pairs,
    }
