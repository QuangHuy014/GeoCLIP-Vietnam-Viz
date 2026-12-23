# ==============================================================================
# MODULE: HCMC V3 Multi-Stage Visual Place Recognition Engine (Stage V3-5)
# RESPONSIBILITY: Fuse OOD Guard 2A -> EasyOCR + Corridor Matcher ->
#                 MegaLoc (DINOv2-SALAD + PCA-1024) Consensus VPR ->
#                 GeoCLIP-HCMC Cross-Check -> Places365 + HCMC POIs
# ==============================================================================

import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
import sys
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.core.image_input import decode_image_bytes, preprocess_for_places365, strip_pil_metadata
from src.core.megaloc_encoder import MegaLocEncoder, load_pca_artifacts, project_with_artifacts
from src.core.ocr_extractor import SignboardOCRExtractor
from src.core.social_image_adapter import adapt_social_image, build_background_crops, enhance_ocr_contrast
from src.gis.distance_metrics import haversine_distance
from src.retrieval.address_formatter import OfflineDistrictResolver, OfflineRegionAdminResolver
from src.retrieval.hcmc_localizer import (
    HCMCLocalizer,
    _normalize_name,
    compute_weighted_centroid_and_spread,
    estimate_uncertainty_radius_m,
    snap_pois_around_point,
)
from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
from src.retrieval.region_config import load_region_config, resolve_region_paths


# Calibrated on HCMC Val (n=3,327, 0 sequence overlap with Ref/Test):
# th_vpr=0.30 + multi_seq>=2 -> ~92.9% precision within 250m (n=269)
# th_vpr_strict=0.38 + multi_seq>=2 -> ~92.2% precision for OOD-Geo override
DEFAULT_VPR_SIM_THRESHOLD = 0.30
DEFAULT_VPR_STRICT_THRESHOLD = 0.38
DEFAULT_VPR_FALLBACK_LEAD_THRESHOLD = 0.24
DEFAULT_VPR_CONSENSUS_RADIUS_KM = 0.25


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_process_memory_mb() -> Dict[str, float]:
    """Return current RSS and peak RSS in MB without external dependencies (Windows & Linux)."""
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        hproc = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return {
                "rss_mb": round(counters.WorkingSetSize / (1024.0 * 1024.0), 1),
                "peak_rss_mb": round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 1),
            }
    try:
        rss_kb, peak_kb = 0.0, 0.0
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    peak_kb = float(line.split()[1])
        return {"rss_mb": round(rss_kb / 1024.0, 1), "peak_rss_mb": round(peak_kb / 1024.0, 1)}
    except Exception:
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0}


def compute_vpr_consensus(
    top_coords: Sequence[Tuple[float, float]],
    top_sims: Sequence[float],
    top_seq_ids: Sequence[int],
    consensus_radius_km: float = DEFAULT_VPR_CONSENSUS_RADIUS_KM,
    sim_floor_delta: float = 0.08,
) -> Dict[str, Any]:
    """
    Evaluate Top-K MegaLoc street hits for spatial convergence within consensus_radius_km
    and count distinct sequence IDs so repetitive dashcam frames cannot inflate confidence.
    """
    if not top_coords or not top_sims:
        raise ValueError("top_coords and top_sims cannot be empty")

    top1_lat, top1_lon = float(top_coords[0][0]), float(top_coords[0][1])
    top1_sim = float(top_sims[0])
    sim_floor = top1_sim - float(sim_floor_delta)

    best_cluster: Optional[Dict[str, Any]] = None
    best_rank_score = -1.0

    # Candidate anchors constrained to strong top hits to avoid weak tail hijack
    for idx, (ala, alo) in enumerate(top_coords[:8]):
        asim = float(top_sims[idx])
        if asim < top1_sim - 0.04:
            break

        members_lat: List[float] = []
        members_lon: List[float] = []
        members_w: List[float] = []
        members_sims: List[float] = []
        seq_set: Set[int] = set()

        for m_i, (mla, mlo) in enumerate(top_coords):
            msim = float(top_sims[m_i])
            if msim < sim_floor:
                continue
            if haversine_distance((float(ala), float(alo)), (float(mla), float(mlo))) <= consensus_radius_km:
                w = math.exp((msim - top1_sim) * 20.0)
                members_lat.append(float(mla))
                members_lon.append(float(mlo))
                members_w.append(w)
                members_sims.append(msim)
                if m_i < len(top_seq_ids):
                    seq_set.add(int(top_seq_ids[m_i]))

        w_sum = sum(members_w)
        if w_sum <= 0.0:
            continue
        c_lat = sum(w * x for w, x in zip(members_w, members_lat)) / w_sum
        c_lon = sum(w * y for w, y in zip(members_w, members_lon)) / w_sum
        rad_km = max(
            (haversine_distance((c_lat, c_lon), (x, y)) for x, y in zip(members_lat, members_lon)),
            default=0.0,
        )

        # Prefer tight multi-sequence clusters near Top-1
        rank_score = w_sum + (0.20 if len(seq_set) >= 2 else 0.0) + (0.10 if idx == 0 else 0.0)
        if rank_score > best_rank_score:
            best_rank_score = rank_score
            best_cluster = {
                "center_lat": round(c_lat, 6),
                "center_lon": round(c_lon, 6),
                "anchor_sim": round(asim, 4),
                "cluster_count": len(members_sims),
                "distinct_sequences": len(seq_set),
                "cluster_radius_m": int(round(rad_km * 1000.0)),
                "top1_lat": round(top1_lat, 6),
                "top1_lon": round(top1_lon, 6),
                "top1_sim": round(top1_sim, 4),
            }

    assert best_cluster is not None
    return best_cluster


def extract_spatial_hypotheses(
    top_coords: Sequence[Tuple[float, float]],
    top_sims: Sequence[float],
    top_seq_ids: Sequence[int],
    geoclip_evidence: Optional[Dict[str, Any]] = None,
    min_sep_km: float = 0.8,
    intra_radius_km: float = 0.25,
    max_vpr_clusters: int = 4,
) -> List[Dict[str, Any]]:
    """
    Separate Top-K VPR street hits into spatially independent hypothesis clusters via greedy NMS
    (separated by >= min_sep_km) and optionally append GeoCLIP-HCMC regional hypothesis if distant.
    """
    hyps: List[Dict[str, Any]] = []
    if top_coords and top_sims:
        for anchor_idx, ((ala, alo), asim) in enumerate(zip(top_coords, top_sims)):
            ala_f, alo_f, asim_f = float(ala), float(alo), float(asim)
            if any(haversine_distance((ala_f, alo_f), (h["lat"], h["lon"])) < min_sep_km for h in hyps):
                continue

            sim_floor = asim_f - 0.08
            m_lat: List[float] = []
            m_lon: List[float] = []
            m_w: List[float] = []
            seq_set: Set[int] = set()
            for m_i, ((mla, mlo), msim) in enumerate(zip(top_coords, top_sims)):
                msim_f = float(msim)
                if msim_f < sim_floor:
                    continue
                if haversine_distance((ala_f, alo_f), (float(mla), float(mlo))) <= intra_radius_km:
                    w = math.exp((msim_f - asim_f) * 20.0)
                    m_lat.append(float(mla))
                    m_lon.append(float(mlo))
                    m_w.append(w)
                    if m_i < len(top_seq_ids):
                        seq_set.add(int(top_seq_ids[m_i]))

            w_sum = sum(m_w)
            if w_sum <= 0.0:
                continue
            c_lat = sum(w * x for w, x in zip(m_w, m_lat)) / w_sum
            c_lon = sum(w * y for w, y in zip(m_w, m_lon)) / w_sum
            rad_km = max(
                (haversine_distance((c_lat, c_lon), (x, y)) for x, y in zip(m_lat, m_lon)),
                default=0.0,
            )
            hyps.append(
                {
                    "hypothesis_id": f"C{len(hyps) + 1}",
                    "source": "MEGALOC",
                    "lat": round(c_lat, 6),
                    "lon": round(c_lon, 6),
                    "anchor_lat": round(ala_f, 6),
                    "anchor_lon": round(alo_f, 6),
                    "top_sim": round(asim_f, 4),
                    "cluster_count": len(m_w),
                    "distinct_sequences": len(seq_set),
                    "cluster_radius_m": int(round(rad_km * 1000.0)),
                }
            )
            if len(hyps) >= max_vpr_clusters:
                break

    if geoclip_evidence:
        gc_lat = float(geoclip_evidence["top1_lat"])
        gc_lon = float(geoclip_evidence["top1_lon"])
        if not hyps or all(haversine_distance((gc_lat, gc_lon), (h["lat"], h["lon"])) >= 1.0 for h in hyps):
            hyps.append(
                {
                    "hypothesis_id": "GEOCLIP",
                    "source": "GEOCLIP_REGIONAL",
                    "lat": round(gc_lat, 6),
                    "lon": round(gc_lon, 6),
                    "anchor_lat": round(gc_lat, 6),
                    "anchor_lon": round(gc_lon, 6),
                    "top_sim": round(float(geoclip_evidence.get("top1_sim", 0.0)), 4),
                    "cluster_count": 1,
                    "distinct_sequences": 1,
                    "cluster_radius_m": int(round(float(geoclip_evidence.get("cluster_spread_km", 2.0)) * 1000.0)),
                }
            )
    return hyps


def _annotate_hypothesis(
    cand: Dict[str, Any],
    hyp_id: str,
    hyp_source: str,
    hyp_sim: Optional[float],
    hyp_lat: float,
    hyp_lon: float,
    is_alt: bool = False,
) -> Dict[str, Any]:
    out = dict(cand)
    out["hypothesis_id"] = hyp_id
    out["hypothesis_source"] = hyp_source
    out["hypothesis_sim"] = round(float(hyp_sim), 4) if hyp_sim is not None else None
    out["hypothesis_lat"] = round(float(hyp_lat), 6)
    out["hypothesis_lon"] = round(float(hyp_lon), 6)
    if is_alt:
        reasons = list(out.get("reason_codes") or [])
        if "MULTI_CLUSTER_HYPOTHESIS" not in reasons:
            reasons.append("MULTI_CLUSTER_HYPOTHESIS")
        out["reason_codes"] = reasons
    return out


DEFAULT_VPR_RESCUE_VA_THRESHOLD = 0.20
DEFAULT_VPR_RESCUE_GEOCLIP_THRESHOLD = 0.185


def select_primary_anchor(
    ocr_confirmed_poi: Optional[Dict[str, Any]],
    vpr_consensus: Optional[Dict[str, Any]],
    vpr_converged: bool,
    corridor_vpr_hit: Optional[Dict[str, Any]],
    va_ranked: Sequence[Tuple[float, Dict[str, Any]]],
    va_strong_global: bool,
    geoclip_evidence: Dict[str, Any],
    vpr_rescue_va_threshold: float = DEFAULT_VPR_RESCUE_VA_THRESHOLD,
    vpr_rescue_geoclip_threshold: float = DEFAULT_VPR_RESCUE_GEOCLIP_THRESHOLD,
    va_priority_min_sim: float = 0.78,
    va_priority_min_margin: float = 0.02,
    va_override_unconverged_vpr_max: float = 0.0,
) -> Dict[str, Any]:
    """
    Smart Arbiter uniting OCR + MegaLoc VPR + GeoCLIP-HCMC Visual Anchors + Regional GeoCLIP
    into 5 priority tiers calibrated on real test sets + optional region-calibrated VA priority.
    """
    gc_lat = float(geoclip_evidence["top1_lat"])
    gc_lon = float(geoclip_evidence["top1_lon"])
    gc_sim = float(geoclip_evidence.get("top1_sim", 0.0))
    gc_spread = float(geoclip_evidence.get("cluster_spread_km", 99.0))
    vpr_sim = float(vpr_consensus["top1_sim"]) if vpr_consensus is not None else None

    va_top1_sim = float(va_ranked[0][0]) if va_ranked else 0.0
    va_top2_sim = float(va_ranked[1][0]) if len(va_ranked) >= 2 else 0.0
    va_margin = va_top1_sim - va_top2_sim
    va_row = va_ranked[0][1] if va_ranked else None
    va_eligible = False
    if va_row is not None:
        d_va_geo = haversine_distance((float(va_row["lat"]), float(va_row["lon"])), (gc_lat, gc_lon))
        va_eligible = bool(
            va_strong_global
            or (va_top1_sim >= float(va_priority_min_sim) and va_margin >= float(va_priority_min_margin) and d_va_geo <= 4.0)
            or (va_top1_sim >= 0.75 and va_margin >= 0.02 and d_va_geo <= 4.0)
        )

    if ocr_confirmed_poi is not None:
        return {
            "status": "CONFIRMED_OCR_MATCH",
            "decision_source": "OCR_MATCH",
            "lat": float(ocr_confirmed_poi["lat"]),
            "lon": float(ocr_confirmed_poi["lon"]),
            "c1_id": "OCR",
            "reason": f"OCR khớp POI đặc trưng ({ocr_confirmed_poi['name']})",
            "warning": "OCR_POI_MATCH",
            "vpr_top1_sim": vpr_sim,
            "va_top1_sim": round(va_top1_sim, 4) if va_row else None,
            "gc_spread_km": round(gc_spread, 3),
        }

    if vpr_converged and vpr_consensus is not None:
        use_lat = float(corridor_vpr_hit["lat"]) if corridor_vpr_hit is not None else float(vpr_consensus["center_lat"])
        use_lon = float(corridor_vpr_hit["lon"]) if corridor_vpr_hit is not None else float(vpr_consensus["center_lon"])
        return {
            "status": "CONFIRMED_VPR_MATCH",
            "decision_source": "MEGALOC_VPR_CONSENSUS",
            "lat": use_lat,
            "lon": use_lon,
            "c1_id": "C1",
            "reason": f"MegaLoc hội tụ đa-sequence ({vpr_consensus['distinct_sequences']} seq, sim={vpr_sim:.4f})",
            "warning": "OCR_STREET_CORRIDOR" if corridor_vpr_hit is not None else "VPR_MULTI_SEQ_CONSENSUS",
            "extra_warning": "VPR_MULTI_SEQ_CONSENSUS" if corridor_vpr_hit is not None else None,
            "vpr_top1_sim": vpr_sim,
            "va_top1_sim": round(va_top1_sim, 4) if va_row else None,
            "gc_spread_km": round(gc_spread, 3),
        }

    if corridor_vpr_hit is not None:
        return {
            "status": "SUGGESTIONS_ONLY",
            "decision_source": "VPR_CORRIDOR_ASSISTED",
            "lat": float(corridor_vpr_hit["lat"]),
            "lon": float(corridor_vpr_hit["lon"]),
            "c1_id": "C1",
            "reason": f"MegaLoc khớp gần hành lang đường OCR (sim={corridor_vpr_hit['sim']})",
            "warning": "OCR_STREET_CORRIDOR",
            "vpr_top1_sim": vpr_sim,
            "va_top1_sim": round(va_top1_sim, 4) if va_row else None,
            "gc_spread_km": round(gc_spread, 3),
        }

    # Optional region-calibrated Dual-VA priority override when MegaLoc did NOT achieve multi-sequence convergence
    va_priority_margin_ok = bool(
        (va_margin >= float(va_priority_min_margin))
        or (va_top1_sim >= 0.85 and va_margin >= 0.005)
        or (va_top1_sim >= 0.90)
    )
    if (
        float(va_override_unconverged_vpr_max) > 0.0
        and va_row is not None
        and (va_strong_global or (va_top1_sim >= float(va_priority_min_sim) and va_priority_margin_ok))
        and (vpr_sim is None or vpr_sim < float(va_override_unconverged_vpr_max))
    ):
        vpr_txt = f"{vpr_sim:.4f}" if vpr_sim is not None else "N/A"
        return {
            "status": "CONFIRMED_LOCAL_AREA" if va_strong_global else "SUGGESTIONS_ONLY",
            "decision_source": "VISUAL_ANCHOR_RESCUE",
            "lat": float(va_row["lat"]),
            "lon": float(va_row["lon"]),
            "c1_id": "VA",
            "reason": (
                f"MegaLoc chưa hội tụ ({vpr_txt} < {va_override_unconverged_vpr_max}) "
                f"→ ưu tiên Visual Anchor ({va_row.get('name')}, sim={va_top1_sim:.4f})"
            ),
            "warning": "VISUAL_ANCHOR_MATCH",
            "vpr_top1_sim": vpr_sim,
            "va_top1_sim": round(va_top1_sim, 4),
            "gc_spread_km": round(gc_spread, 3),
        }

    # Tier 4a: Rescue via GeoCLIP Visual Anchors ONLY when MegaLoc is weak (< 0.20)
    if (vpr_sim is None or vpr_sim < vpr_rescue_va_threshold) and va_eligible and va_row is not None:
        vpr_txt = f"{vpr_sim:.4f}" if vpr_sim is not None else "N/A"
        return {
            "status": "CONFIRMED_LOCAL_AREA" if va_strong_global else "SUGGESTIONS_ONLY",
            "decision_source": "VISUAL_ANCHOR_RESCUE",
            "lat": float(va_row["lat"]),
            "lon": float(va_row["lon"]),
            "c1_id": "VA",
            "reason": f"MegaLoc yếu ({vpr_txt} < {vpr_rescue_va_threshold}) → chuyển sang GeoCLIP Visual Anchor (va={va_top1_sim:.4f})",
            "warning": "VISUAL_ANCHOR_MATCH",
            "vpr_top1_sim": vpr_sim,
            "va_top1_sim": round(va_top1_sim, 4),
            "gc_spread_km": round(gc_spread, 3),
        }

    # Tier 4b: Rescue via GeoCLIP-HCMC regional estimate when MegaLoc is very weak (< 0.185)
    if vpr_sim is None or vpr_sim < vpr_rescue_geoclip_threshold:
        vpr_txt = f"{vpr_sim:.4f}" if vpr_sim is not None else "N/A"
        gc_confirmed = bool(gc_spread <= 1.0 and gc_sim >= 0.60)
        return {
            "status": "CONFIRMED_LOCAL_AREA" if gc_confirmed else "SUGGESTIONS_ONLY",
            "decision_source": "GEOCLIP_REGIONAL_RESCUE",
            "lat": gc_lat,
            "lon": gc_lon,
            "c1_id": "GEOCLIP",
            "reason": f"MegaLoc rất yếu ({vpr_txt} < {vpr_rescue_geoclip_threshold}) → chuyển sang GeoCLIP-HCMC (sim={gc_sim:.4f}, spread={gc_spread:.2f}km)",
            "warning": "GEOCLIP_REGIONAL_RESCUE",
            "vpr_top1_sim": vpr_sim,
            "va_top1_sim": round(va_top1_sim, 4) if va_row else None,
            "gc_spread_km": round(gc_spread, 3),
        }

    # Tier 5: MegaLoc VPR leads cleanly (>= 0.185 without VA override, or >= 0.20 always)
    return {
        "status": "SUGGESTIONS_ONLY",
        "decision_source": "MEGALOC_TOP1_SUGGESTION",
        "lat": float(vpr_consensus["top1_lat"]),
        "lon": float(vpr_consensus["top1_lon"]),
        "c1_id": "C1",
        "reason": f"MegaLoc VPR dẫn đầu (sim={vpr_sim:.4f} >= {vpr_rescue_geoclip_threshold})",
        "warning": None,
        "vpr_top1_sim": vpr_sim,
        "va_top1_sim": round(va_top1_sim, 4) if va_row else None,
        "gc_spread_km": round(gc_spread, 3),
    }


class HCMCV3Engine:
    """
    HCMC V3 Unified Localization Engine combining:
      Tier 0: OOD Guard 2A (with strict OCR / Visual Anchor / Multi-Seq VPR geo-override)
      Tier 1: Vietnamese EasyOCR + POI & Street Corridor Matcher
      Tier 2: MegaLoc (DINOv2-ViT-B/14 + SALAD -> PCA-1024) + Spatial 250m Consensus
      Tier 3: GeoCLIP-HCMC v2 Regional Cross-Check
      Tier 4: Places365 + HCMC OSM/Catalog POI Snapper
    """

    def __init__(
        self,
        localizer: HCMCLocalizer,
        v3_weights_dir: Optional[str] = None,
        megaloc_encoder: Optional[MegaLocEncoder] = None,
        megaloc_weights_path: Optional[str] = None,
        lora_weights_path: Optional[str] = None,
        verify_checksums: bool = True,
        vpr_sim_threshold: float = DEFAULT_VPR_SIM_THRESHOLD,
        vpr_strict_threshold: float = DEFAULT_VPR_STRICT_THRESHOLD,
        vpr_fallback_lead_threshold: float = DEFAULT_VPR_FALLBACK_LEAD_THRESHOLD,
        consensus_radius_km: float = DEFAULT_VPR_CONSENSUS_RADIUS_KM,
        enable_ocr: bool = True,
        ocr_extractor: Optional[SignboardOCRExtractor] = None,
        ocr_matcher: Optional[OCRPOIMatcher] = None,
        region_config: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        self.localizer = localizer
        self.service = localizer.service
        root = self.service.root_dir

        if region_config is not None:
            self.region_cfg: Optional[Dict[str, Any]] = load_region_config(region_config, root_dir=root)
            self.region_paths = resolve_region_paths(root, self.region_cfg)
        else:
            self.region_cfg = getattr(localizer, "region_cfg", None)
            self.region_paths = dict(getattr(localizer, "region_paths", {}) or {})

        self.region_id = str(
            (self.region_cfg or {}).get("region_id") or getattr(localizer, "region_id", "hcmc")
        ).lower()
        self.province_name = str(
            (self.region_cfg or {}).get("province_name") or getattr(localizer, "province_name", "TP. Hồ Chí Minh")
        )
        self.scope_v3 = "hcmc_v3" if self.region_id == "hcmc" else f"{self.region_id}_v3"

        af = self.region_paths.get("artifacts_filenames") or {}
        arb_cfg = (self.region_cfg or {}).get("arbiter_thresholds") or {}
        self.v3_dir = v3_weights_dir or self.region_paths.get("v3_weights_dir") or os.path.join(root, "weights", "hcmc_v3")
        self.vpr_sim_threshold = float(arb_cfg.get("vpr_sim_threshold", vpr_sim_threshold))
        self.vpr_strict_threshold = float(arb_cfg.get("vpr_strict_threshold", vpr_strict_threshold))
        self.vpr_fallback_lead_threshold = float(arb_cfg.get("vpr_fallback_lead_threshold", vpr_fallback_lead_threshold))
        self.vpr_rescue_va_threshold = float(arb_cfg.get("vpr_rescue_va_threshold", DEFAULT_VPR_RESCUE_VA_THRESHOLD))
        self.vpr_rescue_geoclip_threshold = float(arb_cfg.get("vpr_rescue_geoclip_threshold", DEFAULT_VPR_RESCUE_GEOCLIP_THRESHOLD))
        self.va_priority_min_sim = float(arb_cfg.get("va_priority_min_sim", 0.78))
        self.va_priority_min_margin = float(arb_cfg.get("va_priority_min_margin", 0.02))
        self.va_override_unconverged_vpr_max = float(arb_cfg.get("va_priority_override_unconverged_vpr_max", 0.0))
        self.use_social_adapter_default = bool(arb_cfg.get("use_social_adapter", self.region_id != "hcmc"))
        self.consensus_radius_km = float(consensus_radius_km)

        manifest_name = af.get("v3_manifest", "megaloc_v3_manifest.json")
        manifest_path = os.path.join(self.v3_dir, manifest_name)
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Missing V3-3 manifest at {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.v3_manifest = json.load(f)

        feats_name = af.get("v3_ref_feats", "megaloc_ref_pca512_fp16.npy")
        coords_name = af.get("v3_ref_coords", "megaloc_ref_coords.npy")
        seqs_name = af.get("v3_ref_seqs", "megaloc_ref_seq_ids.npy")

        ref_feat_path = os.path.join(self.v3_dir, feats_name)
        ref_coords_path = os.path.join(self.v3_dir, coords_name)
        ref_seqs_path = os.path.join(self.v3_dir, seqs_name)

        for p in (ref_feat_path, ref_coords_path, ref_seqs_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing V3-3 index file: {p}")

        if verify_checksums:
            exp_sha = self.v3_manifest.get("artifacts_sha256") or {}
            for fn in (
                feats_name,
                coords_name,
                seqs_name,
                "pca_mean.npy",
                "pca_components.npy",
                "pca_scales.npy",
            ):
                fp = os.path.join(self.v3_dir, fn)
                if exp_sha.get(fn) and exp_sha[fn].lower() != _sha256_file(fp).lower():
                    raise RuntimeError(f"Checksum mismatch for {self.region_id} V3 artifact: {fn}")

        # Keep fp16 matrix (~77 MB for HCMC 37,697x1024) on CPU and score in chunks to preserve RAM
        self.ref_feats_fp16 = np.load(ref_feat_path, allow_pickle=False)
        self.ref_coords = np.load(ref_coords_path, allow_pickle=False).astype(np.float32)
        self.ref_seq_ids = np.load(ref_seqs_path, allow_pickle=False).astype(np.int32)
        self.pca_artifacts = load_pca_artifacts(self.v3_dir)

        self.megaloc = megaloc_encoder or MegaLocEncoder(
            weights_path=megaloc_weights_path,
            root_dir=root,
            offline=self.service.offline,
            device=self.service.device,
            lora_weights_path=lora_weights_path,
            merge_lora=True,
        )

        # Ensure OCR extractor & matcher are wired without duplicating instances
        if enable_ocr:
            if ocr_extractor is not None:
                self.localizer.ocr_extractor = ocr_extractor
            elif self.localizer.ocr_extractor is None:
                self.localizer.ocr_extractor = SignboardOCRExtractor(lazy_init=True)
            if ocr_matcher is not None:
                self.localizer.ocr_matcher = ocr_matcher
            elif self.localizer.ocr_matcher is None:
                self.localizer.ocr_matcher = OCRPOIMatcher(self.localizer.poi_records)
        self.enable_ocr = bool(enable_ocr)

        # Ensure admin/district resolver exists even when localizer is mocked in tests
        if getattr(self.localizer, "district_resolver", None) is None:
            if self.region_cfg is not None:
                self.localizer.district_resolver = OfflineRegionAdminResolver(self.region_cfg, self.localizer.poi_records)
            else:
                self.localizer.district_resolver = OfflineDistrictResolver(self.localizer.poi_records)
        self.district_resolver = self.localizer.district_resolver

        # Pre-seed local POI CLIP text cache from CatalogIndexBundle (0 extra compute)
        self._poi_text_cache: Dict[str, torch.Tensor] = {}
        idx_obj = getattr(self.service, "index", None)
        if idx_obj is not None and hasattr(idx_obj, "poi_ids") and hasattr(idx_obj, "text_matrix"):
            id_to_row = {str(pid): row_i for row_i, pid in enumerate(idx_obj.poi_ids)}
            t_mat = idx_obj.text_matrix.detach().cpu()
            for rec in self.localizer.poi_records:
                pid = str(rec["poi_id"])
                r_idx = id_to_row.get(pid)
                if r_idx is not None:
                    self._poi_text_cache[pid] = t_mat[r_idx]

    def _search_vpr_top_k(self, q_pca: np.ndarray, k: int = 20, chunk_size: int = 8192) -> Tuple[List[int], List[float]]:
        """Memory-bounded exact cosine Top-K over float16 reference gallery."""
        q_vec = np.asarray(q_pca, dtype=np.float32).reshape(-1)
        n = len(self.ref_feats_fp16)
        k_eff = min(int(k), n)
        if n == 0:
            return [], []

        best_vals: List[float] = []
        best_idxs: List[int] = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            block = np.asarray(self.ref_feats_fp16[start:end], dtype=np.float32)
            sims = block @ q_vec
            if len(sims) > k_eff:
                part = np.argpartition(sims, -k_eff)[-k_eff:]
                for pi in part:
                    best_vals.append(float(sims[pi]))
                    best_idxs.append(start + int(pi))
            else:
                for pi, sv in enumerate(sims):
                    best_vals.append(float(sv))
                    best_idxs.append(start + int(pi))

        order = np.argsort(best_vals)[::-1][:k_eff]
        return [best_idxs[i] for i in order], [best_vals[i] for i in order]

    def _apply_corridor_boost(
        self,
        top_idxs: Sequence[int],
        top_sims: Sequence[float],
        corridor_poi_ids: Set[str],
    ) -> Optional[Dict[str, Any]]:
        """If OCR read a street corridor, check if a strong MegaLoc cluster sits near POIs on that street."""
        if not corridor_poi_ids or not top_idxs:
            return None
        corr_coords = [
            (float(r["lat"]), float(r["lon"]))
            for r in self.localizer.poi_records
            if r["poi_id"] in corridor_poi_ids
        ]
        if not corr_coords:
            return None

        top1_s = float(top_sims[0])
        for rank_i, (ri, sim_i) in enumerate(zip(top_idxs[:12], top_sims[:12])):
            if sim_i < top1_s - 0.06:
                break
            la, lo = float(self.ref_coords[ri, 0]), float(self.ref_coords[ri, 1])
            min_d = min(haversine_distance((la, lo), cp) for cp in corr_coords)
            if min_d <= 0.45:
                return {
                    "matched_rank": rank_i + 1,
                    "lat": round(la, 6),
                    "lon": round(lo, 6),
                    "sim": round(float(sim_i), 4),
                    "dist_to_corridor_poi_km": round(float(min_d), 3),
                }
        return None

    def predict_pil(
        self,
        clean_rgb_image: Image.Image,
        top_k: int = 5,
        skip_ood_guard: bool = False,
        use_ocr: Optional[bool] = None,
        ocr_max_side: int = 640,
        use_megaloc: bool = True,
        precomputed_ocr_lines: Optional[List[Dict[str, Any]]] = None,
        precomputed_raw_8448: Optional[np.ndarray] = None,
        precomputed_clip_proj: Optional[torch.Tensor] = None,
        precomputed_catalog_max: Optional[Tuple[float, float]] = None,
        category_filter: Optional[str] = None,
        use_social_adapter: Optional[bool] = None,
    ) -> Dict[str, Any]:
        img_raw = strip_pil_metadata(clean_rgb_image)
        apply_social = self.use_social_adapter_default if use_social_adapter is None else bool(use_social_adapter)
        social_views = adapt_social_image(img_raw) if apply_social else {
            "full_image": img_raw,
            "scene_image": img_raw,
            "top_crop_image": img_raw,
            "cropped_ui_borders": False,
        }
        img = social_views["scene_image"]

        # ------------------------------------------------------------------
        # Tier 1a: OCR extraction on FULL image (preserves Facebook post captions/headers)
        # ------------------------------------------------------------------
        run_ocr = (
            (self.localizer.ocr_extractor is not None and self.localizer.ocr_matcher is not None)
            if use_ocr is None
            else (bool(use_ocr) and self.localizer.ocr_extractor is not None and self.localizer.ocr_matcher is not None)
        )
        ocr_lines: List[Dict[str, Any]] = []
        if run_ocr:
            if precomputed_ocr_lines is not None:
                ocr_lines = list(precomputed_ocr_lines)
            else:
                # V4-4: local-contrast (CLAHE) boost for neon / night / art signboards.
                # Only on social-adapter regions (Lam Dong); HCMC path is untouched.
                ocr_src = enhance_ocr_contrast(social_views["full_image"]) if apply_social else social_views["full_image"]
                ocr_lines = self.localizer.ocr_extractor.extract_lines_detailed(
                    ocr_src, max_side=ocr_max_side, min_conf=0.45
                )

        # ------------------------------------------------------------------
        # Tier 3 & Tier 0 signals: CLIP + GeoCLIP-HCMC + Places365 + Visual Anchors
        # ------------------------------------------------------------------
        if precomputed_clip_proj is not None:
            clip_proj = precomputed_clip_proj.to(self.service.device)
        else:
            pixel_clip = self.service.image_encoder.preprocess_image(img)
            with torch.inference_mode():
                clip_proj = self.service.image_encoder._extract_clip_projected(pixel_clip)

        z_clip_crop: Optional[torch.Tensor] = None
        if apply_social and social_views["top_crop_image"].size != img.size:
            pixel_crop = self.service.image_encoder.preprocess_image(social_views["top_crop_image"])
            with torch.inference_mode():
                crop_proj = self.service.image_encoder._extract_clip_projected(pixel_crop)
                z_clip_crop = F.normalize(crop_proj.float(), p=2, dim=-1)

        # V4-4 Multi-Crop Background Extraction (latency-budgeted): only tall
        # check-in portraits get <= 2 extra CLIP encodings; landscapes get none.
        z_clip_extra: List[torch.Tensor] = []
        if apply_social and precomputed_clip_proj is None:
            for _name, bg_img in build_background_crops(social_views, budget=2):
                pix_bg = self.service.image_encoder.preprocess_image(bg_img)
                with torch.inference_mode():
                    bg_proj = self.service.image_encoder._extract_clip_projected(pix_bg)
                    z_clip_extra.append(F.normalize(bg_proj.float(), p=2, dim=-1))

        with torch.inference_mode():
            z_clip = F.normalize(clip_proj.float(), p=2, dim=-1)
            z_geo_base = F.normalize(self.service.image_encoder.mlp(clip_proj).float(), p=2, dim=-1)
            z_geo_hcmc = F.normalize(self.localizer.hcmc_img_mlp(clip_proj).float(), p=2, dim=-1)

            if not skip_ood_guard and self.service.ood_guard is not None:
                if precomputed_catalog_max is not None:
                    cat_text_max, cat_geo_max = float(precomputed_catalog_max[0]), float(precomputed_catalog_max[1])
                else:
                    from src.retrieval.image_to_poi import compute_full_catalog_scores
                    text_t, geo_t = compute_full_catalog_scores(
                        z_clip=z_clip,
                        z_geo=z_geo_base,
                        text_matrix=self.service.index.text_matrix,
                        geo_matrix=self.service.index.geo_matrix,
                        chunk_size=self.service.chunk_size,
                    )
                    cat_text_max = float(text_t.max().item()) if len(text_t) else 0.0
                    cat_geo_max = float(geo_t.max().item()) if len(geo_t) else 0.0
            else:
                cat_text_max, cat_geo_max = 0.5, 0.5

        scene_tensor = preprocess_for_places365(img)
        scene_result = self.service.scene_classifier.predict_tensor(
            scene_tensor,
            top_k=3,
            mapped_indices=self.service.mapped_scene_indices,
        )
        scene_compat = None
        if scene_result["status"] == "AVAILABLE":
            scene_compat = self.service.scene_mapper.compute_compatibility(
                scene_result["probs"], self.service.scene_classifier.labels
            )

        # ------------------------------------------------------------------
        # Tier 2: MegaLoc VPR + PCA-1024 + Spatial 250m Multi-Sequence Consensus
        # ------------------------------------------------------------------
        vpr_consensus: Optional[Dict[str, Any]] = None
        vpr_top_hits: List[Dict[str, Any]] = []
        vpr_coords: List[Tuple[float, float]] = []
        vpr_seqs: List[int] = []
        top_idxs: List[int] = []
        top_sims: List[float] = []
        q_pca: Optional[np.ndarray] = None
        if use_megaloc:
            raw_8448 = precomputed_raw_8448 if precomputed_raw_8448 is not None else self.megaloc.encode_pil(img)
            q_pca = project_with_artifacts(raw_8448, self.pca_artifacts, as_fp16=False)[0]
            top_idxs, top_sims = self._search_vpr_top_k(q_pca, k=20)
            if top_idxs:
                vpr_coords = [(float(self.ref_coords[i, 0]), float(self.ref_coords[i, 1])) for i in top_idxs]
                vpr_seqs = [int(self.ref_seq_ids[i]) for i in top_idxs]
                vpr_consensus = compute_vpr_consensus(
                    top_coords=vpr_coords,
                    top_sims=top_sims,
                    top_seq_ids=vpr_seqs,
                    consensus_radius_km=self.consensus_radius_km,
                )
                for rank_i, (ri, sv) in enumerate(zip(top_idxs[:5], top_sims[:5]), start=1):
                    vpr_top_hits.append({
                        "rank": rank_i,
                        "lat": round(float(self.ref_coords[ri, 0]), 6),
                        "lon": round(float(self.ref_coords[ri, 1]), 6),
                        "sim": round(float(sv), 4),
                        "seq_id": int(self.ref_seq_ids[ri]),
                    })

        try:
            va_kwargs: Dict[str, Any] = {"z_clip_crop": z_clip_crop, "q_vpr_pca": q_pca}
            if z_clip_extra:
                va_kwargs["z_clip_extra_crops"] = z_clip_extra
            va_scores_by_poi, va_ranked = self.localizer._score_visual_anchors(z_clip, **va_kwargs)
        except TypeError:
            va_scores_by_poi, va_ranked = self.localizer._score_visual_anchors(z_clip)
        va_top1_sim = va_ranked[0][0] if va_ranked else 0.0
        va_top2_sim = va_ranked[1][0] if len(va_ranked) >= 2 else 0.0
        va_margin = va_top1_sim - va_top2_sim
        va_strong_global = (va_top1_sim >= 0.78 and va_margin >= 0.04) or (va_top1_sim >= 0.86 and va_margin >= 0.025)

        # Pre-check OCR before OOD guard
        ocr_pre_match = self.localizer.ocr_matcher.match_detailed(ocr_lines, ref_coords=None) if run_ocr else None
        ocr_unique_poi = (ocr_pre_match or {}).get("confirmed_poi") if (ocr_pre_match or {}).get("unique_location") else None
        ocr_strong_local = bool(ocr_unique_poi and float(ocr_unique_poi["ocr_score"]) >= 92.0)

        vpr_strong_override = bool(
            vpr_consensus is not None
            and vpr_consensus["distinct_sequences"] >= 2
            and vpr_consensus["cluster_radius_m"] <= int(round(self.consensus_radius_km * 1000.0))
            and vpr_consensus["top1_sim"] >= self.vpr_strict_threshold
        )
        # Empirically, max MegaLoc sim on 20 P6 OOD photos is 0.3556; an >=0.65 hit indicates a near-exact HCMC view
        vpr_exact_view_override = bool(
            vpr_consensus is not None and vpr_consensus["top1_sim"] >= 0.65
        )

        # ------------------------------------------------------------------
        # Tier 0: OOD Guard 2A Evaluation
        # ------------------------------------------------------------------
        ood_override_note = None
        if not skip_ood_guard and self.service.ood_guard is not None:
            ood_result = self.service.ood_guard.evaluate(
                z_clip=z_clip,
                z_geo=z_geo_base,
                cat_text_max=cat_text_max,
                cat_geo_max=cat_geo_max,
                scene_result=scene_result,
            )
            if ood_result.get("is_ood"):
                reasons_set = set(ood_result.get("reasons", []))
                can_override_geo = reasons_set == {"OOD_OUTSIDE_VIETNAM_GEO"} and (
                    ocr_strong_local or va_strong_global or vpr_strong_override or vpr_exact_view_override
                )
                can_override_exact_vpr = vpr_exact_view_override and reasons_set.issubset(
                    {"OOD_CLIP_NEGATIVE", "OOD_OUTSIDE_VIETNAM_GEO"}
                )
                can_override_exact_ocr = ocr_strong_local and reasons_set.issubset(
                    {"OOD_CLIP_NEGATIVE", "OOD_OUTSIDE_VIETNAM_GEO"}
                )
                scene_scores_map = {str(k).lower(): float(v) for k, v in ((scene_compat or {}).get("scores") or {}).items()}
                mapped_m = float((scene_result or {}).get("mapped_mass") or 0.0)
                can_override_cafe_hotel = (
                    reasons_set == {"OOD_CLIP_NEGATIVE"}
                    and mapped_m >= 0.40
                    and cat_text_max >= 0.24
                    and max(
                        scene_scores_map.get("cafe", 0.0),
                        scene_scores_map.get("hotel_or_resort", 0.0),
                        scene_scores_map.get("homestay", 0.0),
                    ) >= 0.50
                )
                if can_override_geo or can_override_exact_vpr or can_override_exact_ocr or can_override_cafe_hotel:
                    if ocr_strong_local:
                        ood_override_note = "HCMC_OCR_CONFIRMED"
                    elif vpr_strong_override or vpr_exact_view_override:
                        ood_override_note = "HCMC_VPR_CONFIRMED"
                    elif can_override_cafe_hotel:
                        ood_override_note = "HOSPITALITY_SCENE_CONFIRMED"
                    else:
                        ood_override_note = "HCMC_VISUAL_ANCHOR_CONFIRMED"
                else:
                    out_unk = {
                        "request_id": str(uuid.uuid4()),
                        "status": "UNKNOWN",
                        "scope": self.scope_v3,
                        "region_id": self.region_id,
                        "province": self.province_name,
                        "scene_categories": scene_result.get("top_scenes", []),
                        "warnings": sorted(reasons_set),
                        "ood_signals": ood_result.get("signals"),
                        "prediction": None,
                        "vpr_evidence": vpr_consensus,
                        "geoclip_evidence": None,
                        "ocr_evidence": (
                            {
                                "raw_lines": ocr_lines,
                                "clean_text": " ".join(x["text"] for x in ocr_lines),
                                "matched_poi": None,
                                "street_matches": [],
                            }
                            if run_ocr
                            else None
                        ),
                        "candidates": [],
                    }
                    return out_unk

        # ------------------------------------------------------------------
        # Tier 3: GeoCLIP-HCMC v2 Spatial Prediction & Cross-Check
        # ------------------------------------------------------------------
        with torch.inference_mode():
            sims_hcmc = (z_geo_hcmc @ self.localizer.gal_emb.T).squeeze(0)
            top10 = torch.topk(sims_hcmc, k=min(10, len(sims_hcmc)))
            g_coords = [(float(self.localizer.gps_coords[i, 0]), float(self.localizer.gps_coords[i, 1])) for i in top10.indices.tolist()]
            g_sims = [float(v) for v in top10.values.tolist()]

            base_pred = None
            if self.localizer.base_loc_gal_emb is not None:
                sims_base = (z_geo_base @ self.localizer.base_loc_gal_emb.T).squeeze(0)
                b_idx = int(sims_base.argmax().item())
                base_pred = {
                    "lat": round(float(self.localizer.gps_coords[b_idx, 0]), 6),
                    "lon": round(float(self.localizer.gps_coords[b_idx, 1]), 6),
                    "sim": round(float(sims_base[b_idx].item()), 4),
                    "map_url": f"https://www.google.com/maps?q={float(self.localizer.gps_coords[b_idx, 0]):.6f},{float(self.localizer.gps_coords[b_idx, 1]):.6f}",
                }

        gc_cent_lat, gc_cent_lon, gc_spread_km = compute_weighted_centroid_and_spread(g_coords[:5], g_sims[:5])
        gc_top1_lat, gc_top1_lon = g_coords[0]
        gc_top1_sim = g_sims[0]

        geoclip_evidence = {
            "top1_lat": round(gc_top1_lat, 6),
            "top1_lon": round(gc_top1_lon, 6),
            "centroid_lat": gc_cent_lat,
            "centroid_lon": gc_cent_lon,
            "top1_sim": round(gc_top1_sim, 4),
            "cluster_spread_km": round(gc_spread_km, 3),
            "map_url": f"https://www.google.com/maps?q={gc_top1_lat:.6f},{gc_top1_lon:.6f}",
        }

        # Pick strongest available spatial arbitrator for ambiguous multi-branch OCR names
        arb_coords: Tuple[float, float] = (gc_top1_lat, gc_top1_lon)
        if vpr_consensus is not None and vpr_consensus["top1_sim"] >= self.vpr_fallback_lead_threshold:
            arb_coords = (vpr_consensus["center_lat"], vpr_consensus["center_lon"])

        ocr_match = self.localizer.ocr_matcher.match_detailed(ocr_lines, ref_coords=arb_coords) if run_ocr else None
        ocr_confirmed_poi = (ocr_match or {}).get("confirmed_poi")
        ocr_poi_scores: Dict[str, float] = {}
        corridor_poi_ids: Set[str] = set()
        if ocr_match:
            for pm in ocr_match.get("poi_matches") or []:
                ocr_poi_scores[str(pm["poi_id"])] = float(pm["ocr_score"])
            corridor_poi_ids = set(ocr_match.get("corridor_poi_ids") or [])

        corridor_vpr_hit = self._apply_corridor_boost(top_idxs, top_sims, corridor_poi_ids) if corridor_poi_ids else None

        # ------------------------------------------------------------------
        # Tier 4 Unified Smart Arbiter Decision Fusion
        # ------------------------------------------------------------------
        warnings: List[str] = []
        if ood_override_note:
            warnings.append(ood_override_note)

        vpr_converged = bool(
            vpr_consensus is not None
            and vpr_consensus["cluster_count"] >= 2
            and vpr_consensus["distinct_sequences"] >= 2
            and vpr_consensus["cluster_radius_m"] <= int(round(self.consensus_radius_km * 1000.0))
            and vpr_consensus["top1_sim"] >= self.vpr_sim_threshold
        )

        # Agreement check between MegaLoc & GeoCLIP-HCMC
        vpr_geoclip_dist_km: Optional[float] = None
        if vpr_consensus is not None:
            vpr_geoclip_dist_km = round(
                haversine_distance((vpr_consensus["center_lat"], vpr_consensus["center_lon"]), (gc_top1_lat, gc_top1_lon)),
                3,
            )

        arbiter = select_primary_anchor(
            ocr_confirmed_poi=ocr_confirmed_poi,
            vpr_consensus=vpr_consensus,
            vpr_converged=vpr_converged,
            corridor_vpr_hit=corridor_vpr_hit,
            va_ranked=va_ranked,
            va_strong_global=va_strong_global,
            geoclip_evidence=geoclip_evidence,
            vpr_rescue_va_threshold=self.vpr_rescue_va_threshold,
            vpr_rescue_geoclip_threshold=self.vpr_rescue_geoclip_threshold,
            va_priority_min_sim=self.va_priority_min_sim,
            va_priority_min_margin=self.va_priority_min_margin,
            va_override_unconverged_vpr_max=self.va_override_unconverged_vpr_max,
        )
        status = arbiter["status"]
        decision_source = arbiter["decision_source"]
        snap_lat = float(arbiter["lat"])
        snap_lon = float(arbiter["lon"])
        if arbiter.get("warning"):
            warnings.append(str(arbiter["warning"]))
        if arbiter.get("extra_warning"):
            warnings.append(str(arbiter["extra_warning"]))
        if status == "SUGGESTIONS_ONLY":
            warnings.append("V3_UNCERTAIN_SUGGESTIONS_ONLY")

        # Only apply CLIP visual anchors within 0.5km of chosen snap point
        local_va_scores: Dict[str, float] = {}
        if not ocr_confirmed_poi:
            for rec in self.localizer.poi_records:
                pid = str(rec["poi_id"])
                if pid in va_scores_by_poi:
                    if haversine_distance((snap_lat, snap_lon), (float(rec["lat"]), float(rec["lon"]))) <= 0.5:
                        local_va_scores[pid] = va_scores_by_poi[pid]

        hypotheses = extract_spatial_hypotheses(
            top_coords=vpr_coords,
            top_sims=top_sims,
            top_seq_ids=vpr_seqs,
            geoclip_evidence=geoclip_evidence,
            min_sep_km=0.8,
            intra_radius_km=self.consensus_radius_km,
            max_vpr_clusters=4,
        )

        # Adaptive Multi-Cluster Top-K allocation across confidence & rescue regimes
        vpr_t1_sim = float(vpr_consensus["top1_sim"]) if vpr_consensus is not None else None
        if status in ("CONFIRMED_OCR_MATCH", "CONFIRMED_VPR_MATCH"):
            candidate_diversity_mode = "SINGLE_CONFIRMED_CENTER"
            quota_c1 = top_k
            alt_hyps: List[Dict[str, Any]] = []
        elif decision_source in ("VISUAL_ANCHOR_RESCUE", "GEOCLIP_REGIONAL_RESCUE"):
            candidate_diversity_mode = "MULTI_CLUSTER_DIVERSE"
            quota_c1 = min(2, top_k) if top_k >= 2 else top_k
            # Keep strongest VPR clusters (>= 0.8km from rescue point) + distant GeoCLIP if VA rescued
            alt_hyps = [
                h for h in hypotheses
                if haversine_distance((snap_lat, snap_lon), (float(h["lat"]), float(h["lon"]))) >= 0.8
            ]
        elif len(hypotheses) <= 1:
            candidate_diversity_mode = "SINGLE_CONFIRMED_CENTER"
            quota_c1 = top_k
            alt_hyps = []
        elif vpr_t1_sim is not None and vpr_t1_sim >= 0.45 and self.va_override_unconverged_vpr_max <= 0.0:
            candidate_diversity_mode = "HYBRID_DOMINANT_PLUS_ALT"
            quota_c1 = min(3, top_k)
            alt_hyps = [h for h in hypotheses[1:] if h["source"] == "MEGALOC" and float(h["top_sim"]) >= 0.18]
            gc_alts = [h for h in hypotheses[1:] if h["source"] == "GEOCLIP_REGIONAL"]
            alt_hyps.extend(gc_alts)
        else:
            candidate_diversity_mode = "MULTI_CLUSTER_DIVERSE"
            quota_c1 = min(2, top_k) if top_k >= 2 else top_k
            # Ensure GeoCLIP / strong VA alternative always gets representation before weaker tail clusters
            alt_hyps = []
            if self.va_override_unconverged_vpr_max > 0.0:
                if va_ranked and va_top1_sim >= 0.68:
                    va_r = va_ranked[0][1]
                    if haversine_distance((snap_lat, snap_lon), (float(va_r["lat"]), float(va_r["lon"]))) >= 0.8:
                        alt_hyps.append({
                            "hypothesis_id": "VA",
                            "source": "VISUAL_ANCHOR",
                            "lat": round(float(va_r["lat"]), 6),
                            "lon": round(float(va_r["lon"]), 6),
                            "top_sim": round(va_top1_sim, 4),
                        })
                gc_alts = [h for h in hypotheses[1:] if h["source"] == "GEOCLIP_REGIONAL"]
                vpr_alts = [h for h in hypotheses[1:] if h["source"] != "GEOCLIP_REGIONAL"]
                alt_hyps.extend(gc_alts)
                alt_hyps.extend(vpr_alts)
            else:
                alt_hyps = list(hypotheses[1:])

        c1_id = str(arbiter["c1_id"])
        c1_source = decision_source
        if decision_source == "VISUAL_ANCHOR_RESCUE":
            c1_sim = round(va_top1_sim, 4)
        elif decision_source == "GEOCLIP_REGIONAL_RESCUE":
            c1_sim = round(gc_top1_sim, 4)
        else:
            c1_sim = vpr_t1_sim if vpr_consensus is not None else round(gc_top1_sim, 4)

        primary_cands = snap_pois_around_point(
            pred_lat=snap_lat,
            pred_lon=snap_lon,
            z_clip=z_clip,
            poi_records=self.localizer.poi_records,
            poi_coords_rad=self.localizer.poi_coords_rad,
            clip_model=self.service.image_encoder.CLIP,
            tokenizer=self.localizer.tokenizer,
            prompt_cfg=self.localizer.prompt_cfg,
            scene_compat=scene_compat,
            top_k=quota_c1,
            visual_anchor_scores=local_va_scores,
            ocr_poi_scores=ocr_poi_scores,
            corridor_poi_ids=corridor_poi_ids,
            max_candidates=24,
            text_vec_cache=self._poi_text_cache,
            dedup_by_name=True,
            district_resolver=self.district_resolver,
            default_province=self.province_name,
            category_filter=category_filter,
        )

        candidates: List[Dict[str, Any]] = [
            _annotate_hypothesis(c, c1_id, c1_source, c1_sim, snap_lat, snap_lon, is_alt=False)
            for c in primary_cands
        ]
        seen_poi_ids: Set[str] = {str(c["poi_id"]) for c in candidates}
        seen_norm_names: Set[str] = {_normalize_name(c["name"]) for c in candidates if _normalize_name(c["name"])}

        for alt in alt_hyps:
            if len(candidates) >= top_k:
                break
            alt_va = local_va_scores if alt["hypothesis_id"] == "VA" else (
                {str(va_ranked[0][1]["poi_id"]): va_top1_sim} if (alt["hypothesis_id"] == "VA" and va_ranked) else va_scores_by_poi
            )
            alt_res = snap_pois_around_point(
                pred_lat=float(alt["lat"]),
                pred_lon=float(alt["lon"]),
                z_clip=z_clip,
                poi_records=self.localizer.poi_records,
                poi_coords_rad=self.localizer.poi_coords_rad,
                clip_model=self.service.image_encoder.CLIP,
                tokenizer=self.localizer.tokenizer,
                prompt_cfg=self.localizer.prompt_cfg,
                scene_compat=scene_compat,
                radii_km=(0.6, 1.2, 2.5),
                top_k=1,
                visual_anchor_scores=alt_va if alt["hypothesis_id"] == "VA" else {},
                ocr_poi_scores=ocr_poi_scores,
                corridor_poi_ids=corridor_poi_ids,
                max_candidates=12,
                text_vec_cache=self._poi_text_cache,
                exclude_poi_ids=seen_poi_ids,
                exclude_norm_names=seen_norm_names,
                dedup_by_name=True,
                district_resolver=self.district_resolver,
                default_province=self.province_name,
                category_filter=category_filter,
            )
            if alt_res:
                c_alt = _annotate_hypothesis(
                    alt_res[0],
                    alt["hypothesis_id"],
                    alt["source"],
                    alt["top_sim"],
                    alt["lat"],
                    alt["lon"],
                    is_alt=True,
                )
                candidates.append(c_alt)
                seen_poi_ids.add(str(c_alt["poi_id"]))
                nn_alt = _normalize_name(c_alt["name"])
                if nn_alt:
                    seen_norm_names.add(nn_alt)

        if len(candidates) < top_k:
            extra_c1 = snap_pois_around_point(
                pred_lat=snap_lat,
                pred_lon=snap_lon,
                z_clip=z_clip,
                poi_records=self.localizer.poi_records,
                poi_coords_rad=self.localizer.poi_coords_rad,
                clip_model=self.service.image_encoder.CLIP,
                tokenizer=self.localizer.tokenizer,
                prompt_cfg=self.localizer.prompt_cfg,
                scene_compat=scene_compat,
                top_k=(top_k - len(candidates)),
                visual_anchor_scores=local_va_scores,
                ocr_poi_scores=ocr_poi_scores,
                corridor_poi_ids=corridor_poi_ids,
                max_candidates=20,
                text_vec_cache=self._poi_text_cache,
                exclude_poi_ids=seen_poi_ids,
                exclude_norm_names=seen_norm_names,
                dedup_by_name=True,
                district_resolver=self.district_resolver,
                default_province=self.province_name,
                category_filter=category_filter,
            )
            for c_ex in extra_c1:
                candidates.append(_annotate_hypothesis(c_ex, c1_id, c1_source, c1_sim, snap_lat, snap_lon, is_alt=False))
                seen_poi_ids.add(str(c_ex["poi_id"]))
                nn_ex = _normalize_name(c_ex["name"])
                if nn_ex:
                    seen_norm_names.add(nn_ex)

        for r_idx, item in enumerate(candidates[:top_k], start=1):
            item["rank"] = r_idx
        candidates = candidates[:top_k]

        if decision_source == "VISUAL_ANCHOR_RESCUE":
            uncertainty = estimate_uncertainty_radius_m(status, cluster_spread_km=0.5 if status == "CONFIRMED_LOCAL_AREA" else 1.2)
        elif decision_source == "GEOCLIP_REGIONAL_RESCUE":
            uncertainty = estimate_uncertainty_radius_m(status, cluster_spread_km=gc_spread_km)
        else:
            uncertainty = estimate_uncertainty_radius_m(
                status=status,
                vpr_top1_sim=vpr_t1_sim,
                cluster_radius_m=(vpr_consensus["cluster_radius_m"] if vpr_consensus else None),
                cluster_spread_km=gc_spread_km,
            )

        # Build backward-friendly + V3-native prediction payload
        prediction = {
            "lat": round(snap_lat, 6),
            "lon": round(snap_lon, 6),
            "decision_source": decision_source,
            "vpr_geoclip_agreement_km": vpr_geoclip_dist_km,
            "map_url": f"https://www.google.com/maps?q={snap_lat:.6f},{snap_lon:.6f}",
        }

        vpr_payload = None
        if vpr_consensus is not None:
            vpr_payload = dict(vpr_consensus)
            vpr_payload["converged"] = vpr_converged
            vpr_payload["top5_hits"] = vpr_top_hits
            vpr_payload["corridor_assisted"] = corridor_vpr_hit
            vpr_payload["map_url"] = f"https://www.google.com/maps?q={vpr_consensus['center_lat']:.6f},{vpr_consensus['center_lon']:.6f}"

        out: Dict[str, Any] = {
            "request_id": str(uuid.uuid4()),
            "status": status,
            "scope": self.scope_v3,
            "region_id": self.region_id,
            "province": self.province_name,
            "candidate_diversity_mode": candidate_diversity_mode,
            "arbiter_decision": {
                "selected_branch": decision_source,
                "reason": arbiter["reason"],
                "vpr_top1_sim": arbiter["vpr_top1_sim"],
                "va_top1_sim": arbiter["va_top1_sim"],
                "gc_spread_km": arbiter["gc_spread_km"],
            },
            "uncertainty": uncertainty,
            "spatial_hypotheses": hypotheses,
            "scene_categories": scene_result.get("top_scenes", []),
            "warnings": sorted(set(warnings)),
            "prediction": prediction,
            "hcmc_prediction": {
                "top1_lat": prediction["lat"],
                "top1_lon": prediction["lon"],
                "top1_sim": vpr_consensus["top1_sim"] if vpr_consensus else round(gc_top1_sim, 4),
                "cluster_spread_km": round((vpr_consensus["cluster_radius_m"] / 1000.0), 3) if vpr_consensus else gc_spread_km,
                "map_url": prediction["map_url"],
            },
            "vpr_evidence": vpr_payload,
            "geoclip_evidence": geoclip_evidence,
            "base_prediction": base_pred,
            "ocr_evidence": (
                {
                    "raw_lines": ocr_lines,
                    "clean_text": " ".join(x["text"] for x in ocr_lines),
                    "matched_poi": ocr_confirmed_poi,
                    "ambiguous_multi_branch": bool((ocr_match or {}).get("ambiguous_multi_branch")),
                    "arbitrated_by_coords": bool((ocr_match or {}).get("arbitrated_by_coords")),
                    "street_matches": [
                        {
                            "street_display": s["street_display"],
                            "street_norm": s["street_norm"],
                            "poi_count": s["poi_count"],
                            "corridor_bbox": s["corridor_bbox"],
                        }
                        for s in ((ocr_match or {}).get("street_matches") or [])
                    ],
                }
                if run_ocr
                else None
            ),
            "candidates": candidates,
        }
        return out

    def predict_bytes(
        self,
        raw_bytes: bytes,
        top_k: int = 5,
        skip_ood_guard: bool = False,
        use_ocr: Optional[bool] = None,
        use_megaloc: bool = True,
        category_filter: Optional[str] = None,
        use_social_adapter: Optional[bool] = None,
    ) -> Dict[str, Any]:
        clean_img = decode_image_bytes(raw_bytes)
        return self.predict_pil(
            clean_img,
            top_k=top_k,
            skip_ood_guard=skip_ood_guard,
            use_ocr=use_ocr,
            use_megaloc=use_megaloc,
            category_filter=category_filter,
            use_social_adapter=use_social_adapter,
        )


RegionalV3Engine = HCMCV3Engine
