# ==============================================================================
# MODULE: Generalized Regional V3 Engine (Re-export)
# RESPONSIBILITY: Provide region-agnostic import `RegionalV3Engine` backed by
#                 the single-source-of-truth parameterized V3 fusion engine.
# ==============================================================================

from src.retrieval.hcmc_v3_engine import (
    HCMCV3Engine,
    RegionalV3Engine,
    compute_vpr_consensus,
    extract_spatial_hypotheses,
    get_process_memory_mb,
    select_primary_anchor,
)

__all__ = [
    "RegionalV3Engine",
    "HCMCV3Engine",
    "compute_vpr_consensus",
    "extract_spatial_hypotheses",
    "get_process_memory_mb",
    "select_primary_anchor",
]
