# ==============================================================================
# MODULE: Generalized Regional GeoCLIP Localizer (Re-export)
# RESPONSIBILITY: Provide region-agnostic import `RegionalLocalizer` backed by
#                 the single-source-of-truth parameterized localizer.
# ==============================================================================

from src.retrieval.hcmc_localizer import (
    HCMCLocalizer,
    RegionalLocalizer,
    compute_weighted_centroid_and_spread,
    estimate_uncertainty_radius_m,
    is_valid_landmark_poi,
    load_hcmc_combined_pois,
    snap_pois_around_point,
)

__all__ = [
    "RegionalLocalizer",
    "HCMCLocalizer",
    "compute_weighted_centroid_and_spread",
    "estimate_uncertainty_radius_m",
    "is_valid_landmark_poi",
    "load_hcmc_combined_pois",
    "snap_pois_around_point",
]
