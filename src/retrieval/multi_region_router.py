# ==============================================================================
# MODULE: Multi-Region V3 Router (Stage LD-4)
# RESPONSIBILITY: Manage shared backbones (CLIP, Places365, Catalog V2, OOD 2A,
#                 EasyOCR, MegaLoc) across multiple Region Packs (HCMC, Lam Dong)
#                 with Explicit region selection and 1-pass Smart Auto-Routing.
# ==============================================================================

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.core.image_input import decode_image_bytes, strip_pil_metadata
from src.core.megaloc_encoder import MegaLocEncoder, project_with_artifacts
from src.core.ocr_extractor import SignboardOCRExtractor
from src.core.social_image_adapter import adapt_social_image
from src.retrieval.hcmc_v3_engine import compute_vpr_consensus
from src.retrieval.image_to_poi import compute_full_catalog_scores
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
from src.retrieval.region_config import (
    V5_ENGINE,
    list_configured_regions,
    load_region_config,
    region_engine_kind,
    resolve_region_paths,
)
from src.retrieval.regional_localizer import RegionalLocalizer
from src.retrieval.regional_v3_engine import RegionalV3Engine
from tools.build_hcmc_osm_pois import normalize_vn_text


DEFAULT_REGION_OCR_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "lamdong": (
        "lam dong", "da lat", "dalat", "bao loc", "baoloc", "lac duong",
        "duc trong", "don duong", "di linh", "lam ha", "bao lam", "da huoai",
        "dam rong", "cat tien", "da teh", "lam vien", "ho xuan huong",
        "tuyen lam", "langbiang", "datanla", "pongour", "cam ly", "prenn",
        "linh quy", "cau dat", "dambri", "dam bri", "tran hung dao da lat",
    ),
    "hcmc": (
        "ho chi minh", "tphcm", "tp hcm", "sai gon", "saigon", "thu duc",
        "binh thanh", "tan binh", "tan phu", "go vap", "phu nhuan", "binh tan",
        "nha be", "can gio", "cu chi", "hoc mon", "binh chanh", "thanh da",
        "cho thi nghe", "ben thanh", "landmark 81", "bitexco", "duc ba",
        "pho di bo nguyen hue", "le loi", "dong khoi",
    ),
}

# Auto-routing with a V5 region pack (Lâm Đồng): a HIGH-confidence V5 answer is returned at
# once; a MEDIUM one wins whenever the V3 packs only have a weak composite score.
AUTO_V5_ACCEPT_P = 0.6     # POI confidence for an immediate V5 answer
AUTO_V5_OVER_WEAK_P = 0.2  # POI confidence for V5 to beat a V3 pack chosen only by the weak composite
AUTO_V5_REGION_P = 0.5     # default region-probability gate (artifacts carry a threshold fitted on training data)
_V3_STRONG_REASONS = ("OCR_REGION_MATCH", "VISUAL_ANCHOR_REGION_MATCH", "VPR_CONVERGED_REGION_MATCH")


def _is_v5(eng: Any) -> bool:
    return getattr(eng, "engine_kind", "") == V5_ENGINE


def _v5_region_p(res: Dict[str, Any]) -> float:
    """Region probability of a V5 answer (falls back to the POI confidence for older artifacts)."""
    c = res.get("confidence") or {}
    return float(c["p_region"] if c.get("p_region") is not None else c.get("p_top1", 0.0))


def _v5_in_region(res: Dict[str, Any]) -> bool:
    c = res.get("confidence") or {}
    thr = c.get("region_threshold")
    return _v5_region_p(res) >= float(thr if thr is not None else AUTO_V5_REGION_P)


_HCMC_NUMERIC_DIST_RE = re.compile(r"\b(?:quan|q)\s*(?:1[0-2]|[1-9])\b")


def _in_bounds(lat: float, lon: float, bounds: Dict[str, Any]) -> bool:
    if not bounds:
        return False
    return (
        float(bounds["lat_min"]) <= float(lat) <= float(bounds["lat_max"])
        and float(bounds["lon_min"]) <= float(lon) <= float(bounds["lon_max"])
    )


def _score_ocr_for_region(
    region_id: str,
    ocr_norm_text: str,
    region_cfg: Optional[Dict[str, Any]],
) -> int:
    if not ocr_norm_text:
        return 0
    hits = 0
    kws: List[str] = list(DEFAULT_REGION_OCR_KEYWORDS.get(region_id, ()))
    if region_cfg:
        for a in region_cfg.get("province_aliases") or []:
            na = normalize_vn_text(a)
            if na and len(na) >= 4:
                kws.append(na)
        for u in region_cfg.get("admin_units") or []:
            for a in u.get("aliases") or []:
                na = normalize_vn_text(a)
                if na and len(na) >= 5:
                    kws.append(na)

    for kw in set(kws):
        if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", ocr_norm_text):
            hits += 2 if len(kw) >= 7 else 1

    if region_id == "hcmc" and _HCMC_NUMERIC_DIST_RE.search(ocr_norm_text):
        hits += 2
    return hits


class MultiRegionRouter:
    """
    Shared-backbone Multi-Region Router supporting explicit ('hcmc', 'lamdong', 'national')
    and single-pass 'auto' routing across loaded Region Packs.
    """

    def __init__(
        self,
        shared_service: Optional[VietnamPOIRetrievalService] = None,
        region_ids: Optional[Sequence[str]] = None,
        region_engines: Optional[Dict[str, RegionalV3Engine]] = None,
        ocr_extractor: Optional[SignboardOCRExtractor] = None,
        megaloc_encoder: Optional[MegaLocEncoder] = None,
        verify_checksums: bool = True,
        enable_ocr: bool = True,
    ):
        self.service = shared_service
        self.ocr_extractor = ocr_extractor
        self.megaloc_encoder = megaloc_encoder
        self.verify_checksums = verify_checksums
        self.enable_ocr = enable_ocr
        self.regions: Dict[str, RegionalV3Engine] = {}
        self.region_configs: Dict[str, Dict[str, Any]] = {}

        if region_engines is not None:
            for rid, eng in region_engines.items():
                rid_l = str(rid).lower()
                self.regions[rid_l] = eng
                cfg = getattr(eng, "region_cfg", None)
                if cfg is None and self.service is not None:
                    try:
                        cfg = load_region_config(rid_l, root_dir=self.service.root_dir)
                    except Exception:
                        cfg = None
                if cfg:
                    self.region_configs[rid_l] = cfg
                if self.service is None and hasattr(eng, "service"):
                    self.service = eng.service
                if self.megaloc_encoder is None and hasattr(eng, "megaloc"):
                    self.megaloc_encoder = eng.megaloc
                if self.ocr_extractor is None and getattr(eng, "localizer", None) is not None:
                    if getattr(eng.localizer, "ocr_extractor", None) is not None:
                        self.ocr_extractor = eng.localizer.ocr_extractor
            return

        if self.service is None:
            raise ValueError("Either shared_service or region_engines must be provided")

        root = self.service.root_dir
        target_ids = (
            list(region_ids)
            if region_ids is not None
            else [r["region_id"] for r in list_configured_regions(root) if r.get("ready", r["geoclip_ready"] and r["v3_ready"])]
        )
        if self.enable_ocr and self.ocr_extractor is None:
            self.ocr_extractor = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
        if self.megaloc_encoder is None:
            self.megaloc_encoder = MegaLocEncoder(
                root_dir=root,
                offline=self.service.offline,
                device=self.service.device,
            )

        for rid in target_ids:
            rid_l = str(rid).lower()
            try:
                cfg = load_region_config(rid_l, root_dir=root)
            except FileNotFoundError:
                continue
            v5_eng = None
            if region_engine_kind(cfg) == V5_ENGINE:
                from src.retrieval.poi_v5_engine import LamDongPOIV5Engine
                v5_eng = LamDongPOIV5Engine(root_dir=root, region_config=cfg, verify_checksums=self.verify_checksums,
                                            enable_ocr=self.enable_ocr, ocr_extractor=self.ocr_extractor)
                self.regions[rid_l] = v5_eng
                self.region_configs[rid_l] = cfg
                if cfg.get("v5_auto_routing_pack") != "v3":
                    continue
            rpaths = resolve_region_paths(root, cfg)
            af = rpaths.get("artifacts_filenames") or {}
            geo_man = os.path.join(rpaths["geoclip_weights_dir"], af.get("geoclip_manifest", "model_manifest.json"))
            v3_man = os.path.join(rpaths["v3_weights_dir"], af.get("v3_manifest", "megaloc_v3_manifest.json"))
            if not (os.path.exists(geo_man) and os.path.exists(v3_man)):
                continue

            loc = RegionalLocalizer(
                shared_service=self.service,
                region_config=cfg,
                verify_checksums=self.verify_checksums,
                load_base_for_compare=False,
                enable_ocr=self.enable_ocr,
                ocr_extractor=self.ocr_extractor,
            )
            eng = RegionalV3Engine(
                localizer=loc,
                region_config=cfg,
                megaloc_encoder=self.megaloc_encoder,
                verify_checksums=self.verify_checksums,
                enable_ocr=self.enable_ocr,
                ocr_extractor=self.ocr_extractor,
            )
            if v5_eng is not None:  # V3 pack kept only to score this region in auto mode
                v5_eng.routing_engine = eng
                continue
            self.regions[rid_l] = eng
            self.region_configs[rid_l] = cfg

    def available_regions(self) -> List[str]:
        return list(self.regions.keys())

    def has_region(self, region_id: str) -> bool:
        return str(region_id or "").lower() in self.regions

    def _compute_global_catalog_priors(
        self,
        z_clip: torch.Tensor,
        z_geo_base: torch.Tensor,
    ) -> Tuple[float, float, Dict[str, float], float, Optional[Dict[str, Any]]]:
        """Single Catalog V2 dot product returning (cat_text_max, cat_geo_max, box_priors, outside_score, top1_rec)."""
        idx = self.service.index
        text_t, geo_t = compute_full_catalog_scores(
            z_clip=z_clip,
            z_geo=z_geo_base,
            text_matrix=idx.text_matrix,
            geo_matrix=idx.geo_matrix,
            chunk_size=self.service.chunk_size,
        )
        cat_text_max = float(text_t.max().item()) if len(text_t) else 0.0
        cat_geo_max = float(geo_t.max().item()) if len(geo_t) else 0.0

        box_priors: Dict[str, float] = {rid: 0.0 for rid in self.regions}
        outside_score = 0.0
        top1_rec: Optional[Dict[str, Any]] = None

        if len(text_t) > 0:
            comb = 0.40 * text_t + 0.60 * geo_t
            top_n = min(12, len(comb))
            vals, idxs = torch.topk(comb, k=top_n)
            for rank_i, (val_t, poi_idx_t) in enumerate(zip(vals.tolist(), idxs.tolist())):
                rec = idx.records[int(poi_idx_t)]
                la, lo = float(rec["lat"]), float(rec["lon"])
                if rank_i == 0:
                    top1_rec = {
                        "name": rec.get("name"),
                        "province": rec.get("province"),
                        "lat": la,
                        "lon": lo,
                        "combined": float(val_t),
                        "text_sim": float(text_t[int(poi_idx_t)].item()),
                        "geo_sim": float(geo_t[int(poi_idx_t)].item()),
                    }
                w = max(0.0, float(val_t)) * (0.85 ** rank_i)
                matched_any = False
                for rid in self.regions:
                    b = (self.region_configs.get(rid) or {}).get("bounds") or {}
                    if _in_bounds(la, lo, b):
                        box_priors[rid] += w
                        matched_any = True
                if not matched_any:
                    outside_score += w

        norm_total = sum(box_priors.values()) + outside_score
        if norm_total > 0.0:
            for rid in box_priors:
                box_priors[rid] /= norm_total
            outside_score /= norm_total
        return cat_text_max, cat_geo_max, box_priors, outside_score, top1_rec

    def predict_pil(
        self,
        clean_rgb_image: Image.Image,
        region_id: str = "auto",
        top_k: int = 5,
        skip_ood_guard: bool = False,
        use_ocr: Optional[bool] = None,
        ocr_max_side: int = 640,
        use_megaloc: bool = True,
        national_variant: str = "B",
        category_filter: Optional[str] = None,
        use_social_adapter: Optional[bool] = None,
    ) -> Dict[str, Any]:
        req_region = str(region_id or "auto").strip().lower()
        img_raw = strip_pil_metadata(clean_rgb_image)

        # Explicit national fallback
        if req_region in ("national", "catalog_v2", "vietnam") or (req_region != "auto" and req_region not in self.regions):
            res = self.service.predict_pil(img_raw, top_k=top_k, variant=national_variant, include_diagnostics=False)
            res["routing"] = {
                "requested_region": req_region,
                "selected_region": "national",
                "routing_reason": "EXPLICIT_NATIONAL" if req_region != "auto" else "NO_REGION_PACK_LOADED",
                "fallback_national": True,
                "region_scores": {},
            }
            return res

        # Explicit single-region path (zero overhead, preserves HCMC behavior verbatim)
        if req_region != "auto":
            eng = self.regions[req_region]
            res = eng.predict_pil(
                img_raw,
                top_k=top_k,
                skip_ood_guard=skip_ood_guard,
                use_ocr=use_ocr,
                ocr_max_side=ocr_max_side,
                use_megaloc=use_megaloc,
                category_filter=category_filter,
                use_social_adapter=use_social_adapter,
            )
            res["routing"] = {
                "requested_region": req_region,
                "selected_region": req_region,
                "routing_reason": "EXPLICIT_REGION",
                "fallback_national": False,
                "region_scores": {req_region: {"selected": True}},
            }
            return res

        # Single-region registry edge case
        if len(self.regions) == 0:
            res = self.service.predict_pil(img_raw, top_k=top_k, variant=national_variant, include_diagnostics=False)
            res["routing"] = {
                "requested_region": "auto",
                "selected_region": "national",
                "routing_reason": "NO_REGION_PACK_LOADED",
                "fallback_national": True,
                "region_scores": {},
            }
            return res

        # ------------------------------------------------------------------
        # Auto-Routing Stage 1: Extract shared OCR + CLIP + Catalog + MegaLoc ONCE
        # ------------------------------------------------------------------
        sv = adapt_social_image(img_raw) if (use_social_adapter is not False) else {
            "full_image": img_raw,
            "scene_image": img_raw,
            "top_crop_image": img_raw,
            "cropped_ui_borders": False,
        }
        img = sv["scene_image"] if sv.get("cropped_ui_borders") else img_raw

        run_ocr = (self.enable_ocr if use_ocr is None else bool(use_ocr)) and (self.ocr_extractor is not None)
        ocr_lines: List[Dict[str, Any]] = []
        if run_ocr:
            ocr_lines = self.ocr_extractor.extract_lines_detailed(sv["full_image"], max_side=ocr_max_side, min_conf=0.45)
        ocr_norm_text = normalize_vn_text(" ".join(str(x.get("text") or "") for x in ocr_lines))

        # ------------------------------------------------------------------
        # Auto-Routing Stage 1b: V5 region packs answer first (calibrated %)
        # ------------------------------------------------------------------
        v5_engines = {rid: e for rid, e in self.regions.items() if _is_v5(e)}
        v3_engines = {rid: e for rid, e in self.regions.items() if not _is_v5(e)}
        # V5 packs that carry their old V3 pack take part in the V3 region scoring (answer still from V5)
        scoring_engines = dict(v3_engines)
        scoring_engines.update({rid: e.routing_engine for rid, e in v5_engines.items()
                                if getattr(e, "routing_engine", None) is not None})
        v5_best: Optional[Tuple[str, Dict[str, Any]]] = None
        for rid, eng in v5_engines.items():
            r5 = eng.predict_pil(img_raw, top_k=top_k, use_ocr=run_ocr, category_filter=category_filter,
                                 precomputed_ocr_lines=ocr_lines if run_ocr else None)
            if v5_best is None or _v5_region_p(r5) > _v5_region_p(v5_best[1]):
                v5_best = (rid, r5)
        if v5_best is not None:
            p_best = float(v5_best[1]["confidence"]["p_top1"])
            p_reg = _v5_region_p(v5_best[1])
            confident = p_best >= AUTO_V5_ACCEPT_P and _v5_in_region(v5_best[1])
            if not v3_engines or confident:
                res = v5_best[1]
                res["routing"] = {
                    "requested_region": "auto", "selected_region": v5_best[0],
                    "routing_reason": "V5_CONFIDENT_MATCH" if confident else "ONLY_V5_REGION_PACKS",
                    "fallback_national": False,
                    "region_scores": {v5_best[0]: {"v5_p_top1": round(p_best, 4), "v5_p_region": round(p_reg, 4)}},
                }
                return res

        pixel_clip = self.service.image_encoder.preprocess_image(img)
        with torch.inference_mode():
            clip_proj = self.service.image_encoder._extract_clip_projected(pixel_clip)
            z_clip = F.normalize(clip_proj.float(), p=2, dim=-1)
            z_geo_base = F.normalize(self.service.image_encoder.mlp(clip_proj).float(), p=2, dim=-1)
            cat_text_max, cat_geo_max, box_priors, outside_score, top1_global = self._compute_global_catalog_priors(
                z_clip=z_clip,
                z_geo_base=z_geo_base,
            )

        raw_8448: Optional[np.ndarray] = None
        if use_megaloc and self.megaloc_encoder is not None:
            raw_8448 = self.megaloc_encoder.encode_pil(img)

        # ------------------------------------------------------------------
        # Auto-Routing Stage 2: Score every loaded Region Pack in <20ms
        # ------------------------------------------------------------------
        region_signals: Dict[str, Dict[str, Any]] = {}
        for rid, eng in scoring_engines.items():
            ocr_kw_score = _score_ocr_for_region(rid, ocr_norm_text, self.region_configs.get(rid))
            ocr_poi_strong = False
            if run_ocr and getattr(eng.localizer, "ocr_matcher", None) is not None and ocr_lines:
                om = eng.localizer.ocr_matcher.match_detailed(ocr_lines, ref_coords=None)
                if (om or {}).get("unique_location") and (om or {}).get("confirmed_poi"):
                    sc = float(om["confirmed_poi"].get("ocr_score", 0.0))
                    if sc >= 92.0:
                        ocr_poi_strong = True
                        ocr_kw_score += 3

            _, va_ranked = eng.localizer._score_visual_anchors(z_clip)
            va_top1 = float(va_ranked[0][0]) if va_ranked else 0.0
            va_top2 = float(va_ranked[1][0]) if len(va_ranked) >= 2 else 0.0
            va_margin = va_top1 - va_top2
            va_strong = (va_top1 >= 0.78 and va_margin >= 0.04) or (va_top1 >= 0.86 and va_margin >= 0.025)

            vpr_sim = 0.0
            vpr_converged = False
            if raw_8448 is not None:
                q_pca = project_with_artifacts(raw_8448, eng.pca_artifacts, as_fp16=False)[0]
                t_idxs, t_sims = eng._search_vpr_top_k(q_pca, k=20)
                if t_idxs:
                    vpr_sim = float(t_sims[0])
                    vc = compute_vpr_consensus(
                        top_coords=[(float(eng.ref_coords[i, 0]), float(eng.ref_coords[i, 1])) for i in t_idxs],
                        top_sims=t_sims,
                        top_seq_ids=[int(eng.ref_seq_ids[i]) for i in t_idxs],
                        consensus_radius_km=eng.consensus_radius_km,
                    )
                    vpr_converged = bool(
                        vc["cluster_count"] >= 2
                        and vc["distinct_sequences"] >= 2
                        and vc["cluster_radius_m"] <= int(round(eng.consensus_radius_km * 1000.0))
                        and vc["top1_sim"] >= eng.vpr_sim_threshold
                    )

            with torch.inference_mode():
                z_geo_reg = F.normalize(eng.localizer.hcmc_img_mlp(clip_proj).float(), p=2, dim=-1)
                sims_reg = (z_geo_reg @ eng.localizer.gal_emb.T).squeeze(0)
                geo_top1_sim = float(sims_reg.max().item()) if len(sims_reg) else 0.0

            prior = float(box_priors.get(rid, 0.0))
            composite = (
                1.10 * vpr_sim
                + (0.20 if vpr_converged else 0.0)
                + 0.90 * max(0.0, va_top1 - 0.62)
                + 0.45 * max(0.0, geo_top1_sim)
                + 0.30 * prior
                + 0.25 * min(4, ocr_kw_score)
            )
            region_signals[rid] = {
                "ocr_score": ocr_kw_score,
                "ocr_poi_strong": ocr_poi_strong,
                "va_top1_sim": round(va_top1, 4),
                "va_strong": va_strong,
                "vpr_top1_sim": round(vpr_sim, 4),
                "vpr_converged": vpr_converged,
                "geoclip_top1_sim": round(geo_top1_sim, 4),
                "global_box_prior": round(prior, 4),
                "composite_score": round(composite, 4),
            }

        # ------------------------------------------------------------------
        # Auto-Routing Stage 3: Select winning branch cleanly
        # ------------------------------------------------------------------
        ranked_ocr = sorted(region_signals.items(), key=lambda kv: (kv[1]["ocr_score"], kv[1]["composite_score"]), reverse=True)
        ranked_va = sorted(region_signals.items(), key=lambda kv: (kv[1]["va_strong"], kv[1]["va_top1_sim"]), reverse=True)
        ranked_vpr = sorted(region_signals.items(), key=lambda kv: (kv[1]["vpr_converged"], kv[1]["vpr_top1_sim"]), reverse=True)
        ranked_comp = sorted(region_signals.items(), key=lambda kv: kv[1]["composite_score"], reverse=True)

        selected_region: str
        routing_reason: str
        fallback_national = False

        if len(ranked_ocr) >= 2 and ranked_ocr[0][1]["ocr_score"] > ranked_ocr[1][1]["ocr_score"] and ranked_ocr[0][1]["ocr_score"] >= 2:
            selected_region = ranked_ocr[0][0]
            routing_reason = "OCR_REGION_MATCH"
        elif ranked_ocr and len(ranked_ocr) == 1 and ranked_ocr[0][1]["ocr_score"] >= 2:
            selected_region = ranked_ocr[0][0]
            routing_reason = "OCR_REGION_MATCH"
        elif ranked_va[0][1]["va_strong"] and (
            len(ranked_va) == 1 or ranked_va[0][1]["va_top1_sim"] >= ranked_va[1][1]["va_top1_sim"] + 0.04
        ):
            selected_region = ranked_va[0][0]
            routing_reason = "VISUAL_ANCHOR_REGION_MATCH"
        elif ranked_vpr[0][1]["vpr_converged"] and (
            len(ranked_vpr) == 1 or not ranked_vpr[1][1]["vpr_converged"] or ranked_vpr[0][1]["vpr_top1_sim"] >= ranked_vpr[1][1]["vpr_top1_sim"] + 0.04
        ):
            selected_region = ranked_vpr[0][0]
            routing_reason = "VPR_CONVERGED_REGION_MATCH"
        elif (
            outside_score >= 0.70
            and top1_global is not None
            and float(top1_global.get("geo_sim", 0.0)) >= 0.28
            and float(top1_global.get("combined", 0.0)) >= 0.45
            and max(s["vpr_top1_sim"] for s in region_signals.values()) < 0.28
            and not any(s["va_strong"] for s in region_signals.values())
        ):
            selected_region = "national"
            routing_reason = "OUTSIDE_REGISTERED_REGIONS_NATIONAL_FALLBACK"
            fallback_national = True
        else:
            selected_region = ranked_comp[0][0]
            routing_reason = "COMPOSITE_REGION_SCORE"

        # The region chosen by the V3 scoring is a V5 pack -> answer with the V5 engine
        if not fallback_national and selected_region in v5_engines and v5_best is not None:
            res = v5_best[1] if v5_best[0] == selected_region else v5_engines[selected_region].predict_pil(
                img_raw, top_k=top_k, use_ocr=run_ocr, category_filter=category_filter,
                precomputed_ocr_lines=ocr_lines if run_ocr else None)
            res["routing"] = {
                "requested_region": "auto", "selected_region": selected_region,
                "routing_reason": f"{routing_reason}+V5_ANSWER", "fallback_national": False,
                "outside_regions_prior": round(outside_score, 4), "top1_global_catalog": top1_global,
                "region_scores": region_signals,
            }
            return res

        # Without a V3 routing pack, the V5 pack wins over a V3 pack chosen only by the weak composite
        # score when the photo looks like the V5 province and its POI confidence is at least MEDIUM
        if (v5_best is not None and v5_best[0] not in scoring_engines and routing_reason not in _V3_STRONG_REASONS
                and float(v5_best[1]["confidence"]["p_top1"]) >= AUTO_V5_OVER_WEAK_P and _v5_in_region(v5_best[1])):
            res = v5_best[1]
            region_signals[v5_best[0]] = {"v5_p_top1": round(float(res["confidence"]["p_top1"]), 4),
                                          "v5_p_region": round(_v5_region_p(res), 4)}
            res["routing"] = {
                "requested_region": "auto", "selected_region": v5_best[0],
                "routing_reason": "V5_REGION_OVER_WEAK_V3", "fallback_national": False,
                "outside_regions_prior": round(outside_score, 4), "top1_global_catalog": top1_global,
                "region_scores": region_signals,
            }
            return res
        if v5_best is not None:
            region_signals[v5_best[0]] = {"v5_p_top1": round(float(v5_best[1]["confidence"]["p_top1"]), 4),
                                          "v5_p_region": round(_v5_region_p(v5_best[1]), 4)}

        if fallback_national:
            res = self.service.predict_pil(img, top_k=top_k, variant=national_variant, include_diagnostics=False)
        else:
            win_eng = self.regions[selected_region]
            res = win_eng.predict_pil(
                img,
                top_k=top_k,
                skip_ood_guard=skip_ood_guard,
                use_ocr=use_ocr,
                ocr_max_side=ocr_max_side,
                use_megaloc=use_megaloc,
                precomputed_ocr_lines=ocr_lines if run_ocr else None,
                precomputed_raw_8448=raw_8448,
                precomputed_clip_proj=clip_proj,
                precomputed_catalog_max=(cat_text_max, cat_geo_max),
                category_filter=category_filter,
                use_social_adapter=use_social_adapter,
            )

        res["routing"] = {
            "requested_region": "auto",
            "selected_region": selected_region,
            "routing_reason": routing_reason,
            "fallback_national": fallback_national,
            "outside_regions_prior": round(outside_score, 4),
            "top1_global_catalog": top1_global,
            "region_scores": region_signals,
        }
        return res

    def predict_bytes(
        self,
        raw_bytes: bytes,
        region_id: str = "auto",
        top_k: int = 5,
        skip_ood_guard: bool = False,
        use_ocr: Optional[bool] = None,
        use_megaloc: bool = True,
        national_variant: str = "B",
        category_filter: Optional[str] = None,
        use_social_adapter: Optional[bool] = None,
    ) -> Dict[str, Any]:
        clean_img = decode_image_bytes(raw_bytes)
        return self.predict_pil(
            clean_img,
            region_id=region_id,
            top_k=top_k,
            skip_ood_guard=skip_ood_guard,
            use_ocr=use_ocr,
            use_megaloc=use_megaloc,
            national_variant=national_variant,
            category_filter=category_filter,
            use_social_adapter=use_social_adapter,
        )
