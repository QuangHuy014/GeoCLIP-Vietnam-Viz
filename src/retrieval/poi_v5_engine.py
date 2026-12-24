# ==============================================================================
# MODULE: Lam Dong V5 POI recognition engine (GĐ 5)
# RESPONSIBILITY: Production path for region "lamdong" (configs/regions/lamdong.json
#                 "engine": "poi_retrieval_v5"):
#   photo -> EXIF strip -> MegaLoc + team LoRA descriptor -> Top-10 POIs from the
#   gallery index (131 supported POIs) -> optional signboard OCR -> calibrated
#   re-ranker with a "not in my list" option -> Top-5 + % confidence + 3-tier label:
#       HIGH    p_top1 >= 0.6   "Khớp cao"
#       MEDIUM  p_top1 >= 0.2   "Gợi ý — hãy chọn đúng địa điểm"
#       LOW     otherwise       "Không chắc chắn — có thể địa điểm chưa có trong hệ thống"
#                               (the 5 suggestions are still returned)
#   The result dict follows the same contract as RegionalV3Engine so the router,
#   sanitize_public_response() and the API need no structural change.
# ==============================================================================

import hashlib
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from src.core.image_input import decode_image_bytes, strip_pil_metadata
from src.retrieval.address_formatter import OfflineRegionAdminResolver
from src.retrieval.poi_gallery_index import PoiGalleryIndex
from src.retrieval.poi_rerank import (
    NullSoftmaxScorer,
    add_ocr,
    cand_matrix,
    candidate_features,
    poi_similarity_stats,
    query_features,
    region_probability,
)

ENGINE_KIND = "poi_retrieval_v5"
TIER_TEXT = {
    "HIGH": ("Khớp cao", "Hình ảnh khớp cao với địa điểm bên dưới. Bạn có thể xác nhận địa điểm đúng."),
    "MEDIUM": ("Gợi ý", "Gợi ý các địa điểm phù hợp nhất — hãy chọn địa điểm đúng với ảnh của bạn."),
    "LOW": ("Không chắc chắn", "Không chắc chắn — có thể địa điểm chưa có trong hệ thống. Dưới đây là các gợi ý gần nhất."),
}
# expected error radius shown as "Bán kính lân cận (~N m)" by the public sanitizer
TIER_RADIUS_M = {"HIGH": 150, "MEDIUM": 600, "LOW": None}
CATEGORY_FILTER_GROUP = {"landmark": "landmark", "cafe": "cafe", "lodging": "lodging"}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def confidence_tier(p_top1: float, tiers: Optional[Dict[str, float]] = None) -> str:
    t = tiers or {"high": 0.6, "medium": 0.2}
    if p_top1 >= float(t["high"]):
        return "HIGH"
    if p_top1 >= float(t["medium"]):
        return "MEDIUM"
    return "LOW"


class LamDongPOIV5Engine:
    engine_kind = ENGINE_KIND

    def __init__(
        self,
        root_dir: str,
        region_config: Optional[Dict[str, Any]] = None,
        weights_dir: Optional[str] = None,
        verify_checksums: bool = True,
        enable_ocr: bool = True,
        ocr_extractor: Any = None,
        encode_fn: Optional[Callable[[Image.Image], np.ndarray]] = None,
        device: Optional[str] = None,
    ):
        self.root_dir = root_dir
        self.region_cfg = region_config or {"region_id": "lamdong", "province_name": "Tỉnh Lâm Đồng"}
        self.region_id = str(self.region_cfg.get("region_id") or "lamdong")
        self.weights_dir = weights_dir or os.path.join(root_dir, "weights", "lamdong_v5")
        self.enable_ocr = enable_ocr
        self.ocr_extractor = ocr_extractor
        # optional old RegionalV3Engine of the same province, used ONLY to score the region in auto mode
        self.routing_engine: Any = None

        with open(os.path.join(self.weights_dir, "v5_runtime_manifest.json"), "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.checksum_status = "NOT_VERIFIED"
        if verify_checksums:
            for fn, sha in self.manifest["artifacts_sha256"].items():
                if _sha256(os.path.join(self.weights_dir, fn)) != sha:
                    raise ValueError(f"V5 artifact checksum mismatch: {fn}")
            self.checksum_status = "VERIFIED"

        self.index = PoiGalleryIndex.load(self.weights_dir, self.manifest["backbone"], name="poi_gallery",
                                          verify=verify_checksums)
        self.poi_stats = poi_similarity_stats(self.index)
        with open(os.path.join(self.weights_dir, "poi_meta.json"), "r", encoding="utf-8") as f:
            self.pois: Dict[str, Dict[str, Any]] = {p["poi_id"]: p for p in json.load(f)["pois"]}
        with open(os.path.join(self.weights_dir, "poi_reranker.json"), "r", encoding="utf-8") as f:
            rr = json.load(f)
        self.scorer = NullSoftmaxScorer.from_dict(rr)
        self.cand_features: List[str] = list(rr["cand_features"])
        self.null_idx: List[int] = list(rr["null_feature_idx"])
        self.tiers: Dict[str, float] = dict(rr.get("confidence_tiers") or self.manifest.get("confidence_tiers") or {})
        self.top_k_candidates = int(rr.get("top_k", 10))
        self.region_model = rr.get("region_model")
        self.resolver = OfflineRegionAdminResolver(self.region_cfg, list(self.pois.values()))

        self._ocr_matcher = None
        if self.enable_ocr:
            from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
            self._ocr_matcher = OCRPOIMatcher(list(self.pois.values()))

        if encode_fn is None:
            os.environ.setdefault("V5_MEGALOC_LORA", os.path.join(self.weights_dir, "megaloc_lora_poi.pt"))
            from src.core.place_encoder import PlaceEncoder
            enc = PlaceEncoder(self.manifest["backbone"], device=device)
            encode_fn = lambda img: enc.embed([img])[0]  # noqa: E731
        self._encode = encode_fn

    # ------------------------------------------------------------------ helpers
    def _ocr_scores(self, img: Image.Image, use_ocr: Optional[bool], precomputed: Optional[Sequence[Dict[str, Any]]]):
        run = (self.enable_ocr if use_ocr is None else bool(use_ocr)) and self._ocr_matcher is not None
        if not run:
            return {}, []
        lines = list(precomputed) if precomputed is not None else (
            self.ocr_extractor.extract_lines_detailed(img, max_side=640, min_conf=0.45) if self.ocr_extractor else [])
        if not lines:
            return {}, []
        return {m["poi_id"]: m["ocr_score"] for m in self._ocr_matcher.match_pois(lines, top_k=20)}, lines

    def _candidate_record(self, poi_id: str, prob: float, rank: int) -> Dict[str, Any]:
        p = self.pois[poi_id]
        addr = self.resolver.format_fields(p)
        return {
            "rank": rank, "poi_id": poi_id, "name": p["name"], "category": p["category"],
            "category_label": p["category_label"], "group": p["group"],
            "address": addr["address"], "district": addr["district"], "province": addr["province"],
            "lat": p["lat"], "lon": p["lon"], "map_url": f"https://www.google.com/maps?q={p['lat']:.6f},{p['lon']:.6f}",
            "confidence": round(float(prob), 4), "confidence_pct": int(round(100.0 * float(prob))),
        }

    # --------------------------------------------------------------------- API
    def predict_pil(
        self,
        image: Image.Image,
        top_k: int = 5,
        use_ocr: Optional[bool] = None,
        category_filter: Optional[str] = None,
        precomputed_ocr_lines: Optional[Sequence[Dict[str, Any]]] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img = strip_pil_metadata(image).convert("RGB")
        q = np.asarray(self._encode(img), dtype=np.float32)
        cands = candidate_features(self.index, q, top_k=self.top_k_candidates, poi_stats=self.poi_stats)
        ocr_by_poi, lines = self._ocr_scores(img, use_ocr, precomputed_ocr_lines)
        add_ocr(cands, ocr_by_poi)
        qf = query_features(cands)
        probs, p_null = self.scorer.predict(cand_matrix(cands, self.cand_features), qf[self.null_idx])
        p_region = region_probability(self.region_model, qf)
        order = [int(i) for i in np.argsort(-probs)]
        group = CATEGORY_FILTER_GROUP.get(str(category_filter or "").lower())
        if group:
            order = [i for i in order if self.pois[cands[i]["poi_id"]]["group"] == group] or order
        top = order[: max(1, int(top_k))]
        p_top1 = float(probs[order[0]]) if order else 0.0
        tier = confidence_tier(p_top1, self.tiers)
        label, message = TIER_TEXT[tier]
        out_cands = [self._candidate_record(cands[i]["poi_id"], probs[i], r) for r, i in enumerate(top, 1)]
        first = out_cands[0] if out_cands else None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "scope": f"{self.region_id}_v5",
            "engine": ENGINE_KIND,
            "status": f"V5_{tier}",
            "status_message": message,
            "province": self.region_cfg.get("province_name", "Tỉnh Lâm Đồng"),
            "confidence": {"level": tier, "label": label, "p_top1": round(p_top1, 4), "p_not_in_list": round(p_null, 4),
                           "p_region": None if p_region is None else round(p_region, 4),
                           "region_threshold": (self.region_model or {}).get("threshold")},
            "uncertainty": {"expected_error_meters": TIER_RADIUS_M[tier]},
            "prediction": ({"lat": first["lat"], "lon": first["lon"], "poi_id": first["poi_id"],
                            "decision_source": "V5_POI_RETRIEVAL"} if first else {}),
            "candidates": out_cands,
            "category_filter": group or "all",
            # internal diagnostics (scrubbed by sanitize_public_response / FORBIDDEN_INTERNAL_KEYS)
            "v5_evidence": {"ocr_lines": len(lines), "ocr_poi_hits": sorted(ocr_by_poi, key=lambda k: -ocr_by_poi[k])[:3],
                            "retrieval_top1": cands[0]["poi_id"] if cands else None, "latency_ms": latency_ms},
        }

    def predict_bytes(self, raw_bytes: bytes, **kwargs: Any) -> Dict[str, Any]:
        return self.predict_pil(decode_image_bytes(raw_bytes), **kwargs)
