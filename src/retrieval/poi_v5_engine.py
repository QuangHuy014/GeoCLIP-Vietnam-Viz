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
#   Area hint (25/12/2026): when the signboard OCR reads the name of a known area
#   (configs/regions/<region>.json "area_hints" = commune level with a center +
#   radius, and optionally the "admin_units" districts), candidates inside that
#   area are moved first, POIs of the area that were not retrieved are added after
#   them (no %, the photo did not match them), and the result carries
#   "area_hint" (public: "Xã Xuân Trường, TP. Đà Lạt"). Without such text nothing changes.
#   OCR names written as one word (25/12/2026): signs say "LANGBIANG", OCR misreads
#   "Langeiang"; the shared OCRPOIMatcher needs every word of "Lang Biang" separately,
#   so the V5 engine also compares space-free forms (fuzzy ratio >= 85, >= 7 letters).
#   The result dict follows the same contract as RegionalV3Engine so the router,
#   sanitize_public_response() and the API need no structural change.
# ==============================================================================

import hashlib
import json
import math
import os
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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


def _norm(text: Any) -> str:
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", s).lower()).strip()


def _haversine_km(la1: float, lo1: float, la2: float, lo2: float) -> float:
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _usable_alias(a: str) -> bool:
    return len(a) >= 5 and any(len(t) >= 4 for t in a.split())


def build_area_hints(region_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Commune-level hints from "area_hints" (center + radius) first, then districts from
    "admin_units" when "area_hints_from_admin_units" is true (units in "area_hint_skip_units",
    e.g. the main city whose name is on most signs, are skipped). Aliases shorter than 5
    characters or without a word of 4+ letters ("d ran", "da sar") are ignored (too ambiguous in OCR text)."""
    out: List[Dict[str, Any]] = []
    for h in region_cfg.get("area_hints") or []:
        al = sorted({_norm(a) for a in [h.get("name", "")] + list(h.get("aliases") or [])} - {""}, key=len, reverse=True)
        out.append({"level": "commune", "name": h["name"],
                    "label": ", ".join(x for x in (h["name"], h.get("parent")) if x),
                    "aliases": [a for a in al if _usable_alias(a)], "lat": float(h["lat"]), "lon": float(h["lon"]),
                    "radius_km": float(h.get("radius_km", 5.0))})
    if region_cfg.get("area_hints_from_admin_units"):
        skip = set(region_cfg.get("area_hint_skip_units") or [])
        for u in region_cfg.get("admin_units") or []:
            if u.get("name") in skip:
                continue
            al = sorted({_norm(a) for a in [u.get("name", "")] + list(u.get("aliases") or [])} - {""}, key=len, reverse=True)
            out.append({"level": "district", "name": u["name"], "label": u["name"],
                        "aliases": [a for a in al if _usable_alias(a)], "district": u["name"],
                        "centroids": [tuple(map(float, c)) for c in u.get("centroids") or []]})
    return out


def match_area_hint(lines: Sequence[Dict[str, Any]], hints: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """First hint (commune before district) whose alias is written in the OCR text, longest alias wins."""
    text = " " + " ".join(_norm(l.get("text") if isinstance(l, dict) else l) for l in lines or []) + " "
    if not text.strip():
        return None
    best: Optional[Tuple[int, int, Dict[str, Any], str]] = None
    for order, h in enumerate(hints):
        rank = 0 if h["level"] == "commune" else 1
        for a in h["aliases"]:
            if f" {a} " in text:
                key = (rank, -len(a))
                if best is None or key < (best[0], best[1]):
                    best = (rank, -len(a), h, a)
                break
    return None if best is None else dict(best[2], matched_alias=best[3])


COMPACT_MIN_LEN = 7
COMPACT_MIN_RATIO = 85.0


def _compact(text: Any) -> str:
    return _norm(text).replace(" ", "")


# kind-of-place words in front of a Lâm Đồng name ("Núi Lang Biang" -> "lang biang")
_TYPE_PREFIXES_V5 = ("khu du lich", "nha tho", "thien vien", "cong vien", "quang truong", "khach san", "ca phe",
                     "nui", "thac", "ho", "doi", "deo", "chua", "dinh", "ga", "cho", "vuon", "lang", "cafe",
                     "coffee", "quan", "tiem", "homestay", "hotel", "resort", "vong xoay")


def _strip_type_prefix(name_norm: str) -> List[str]:
    """Every form left after removing leading kind-of-place words one at a time
    ("nui lang biang" -> ["lang biang", "biang"]; the caller drops forms that are too short)."""
    out, s, changed = [], name_norm, True
    while changed:
        changed = False
        for pref in _TYPE_PREFIXES_V5:
            if s.startswith(pref + " ") and len(s) - len(pref) - 1 >= 5:
                s, changed = s[len(pref) + 1:], True
                out.append(s)
                break
    return out


# kind-of-place / city words at the end ("MerPerle Dalat Hotel" -> "merperle"): signs often show only the name
_TYPE_SUFFIXES_V5 = ("coffee garden", "home cafe", "hotel", "resort", "homestay", "hostel", "cafe", "coffee",
                     "garden", "villas", "villa", "boutique", "da lat", "dalat", "farm")


def _strip_type_suffix(name_norm: str) -> List[str]:
    out, s, changed = [], name_norm, True
    while changed:
        changed = False
        for suf in _TYPE_SUFFIXES_V5:
            if s.endswith(" " + suf) and len(s) - len(suf) - 1 >= 5:
                s, changed = s[: -len(suf) - 1], True
                out.append(s)
                break
    return out


def build_compact_terms(pois: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """(space-free name / alias / name without its kind-of-place prefix, poi_id), >= 7 letters."""
    from src.retrieval.ocr_poi_matcher import extract_distinctive_stem

    out, seen = [], set()
    for p in pois:
        names = [p.get("name", "")] + list(p.get("aliases") or [])
        forms = set()
        for n in names:
            nn = _norm(n)
            if nn:
                forms.add(nn.replace(" ", ""))
                forms.add(extract_distinctive_stem(nn).replace(" ", ""))
                for f in [nn] + _strip_type_prefix(nn):
                    forms.update(x.replace(" ", "") for x in [f] + _strip_type_suffix(f))
        for f in forms:
            if len(f) >= COMPACT_MIN_LEN and (f, p["poi_id"]) not in seen:
                seen.add((f, p["poi_id"]))
                out.append((f, p["poi_id"]))
    return out


def compact_ocr_matches(lines: Sequence[Any], terms: Sequence[Tuple[str, str]]) -> Dict[str, float]:
    """poi_id -> score on the OCRPOIMatcher scale (~90-100) for OCR words that spell a POI name
    without spaces, allowing ~1 wrong letter ("Langeiang" ~ "langbiang")."""
    from rapidfuzz import fuzz

    out: Dict[str, float] = {}
    for l in lines or []:
        raw = l.get("text") if isinstance(l, dict) else l
        words = [_compact(w) for w in str(raw or "").split()]
        cands = {_compact(raw)} | {w for w in words if w}
        for c in cands:
            if len(c) < COMPACT_MIN_LEN:
                continue
            for term, pid in terms:
                if abs(len(term) - len(c)) > 2:
                    continue
                r = float(fuzz.ratio(term, c))
                if r >= COMPACT_MIN_RATIO:
                    out[pid] = max(out.get(pid, 0.0), round(90.0 + 10.0 * (r - COMPACT_MIN_RATIO) / (100.0 - COMPACT_MIN_RATIO), 2))
    return out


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
        self.area_hints = build_area_hints(self.region_cfg)
        self._poi_district = {pid: self.resolver.format_fields(p)["district"] for pid, p in self.pois.items()}

        self._ocr_matcher = None
        self.ocr_compact_fuzzy = bool(self.region_cfg.get("ocr_compact_fuzzy", True))
        self._compact_terms: List[Tuple[str, str]] = []
        if self.enable_ocr:
            from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
            self._ocr_matcher = OCRPOIMatcher(list(self.pois.values()))
            self._compact_terms = build_compact_terms(list(self.pois.values()))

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
        scores = {m["poi_id"]: m["ocr_score"] for m in self._ocr_matcher.match_pois(lines, top_k=20)}
        if self.ocr_compact_fuzzy:
            for pid, sc in compact_ocr_matches(lines, self._compact_terms).items():
                if sc > scores.get(pid, 0.0):
                    scores[pid] = sc
        return scores, lines

    def _in_area(self, poi_id: str, hint: Dict[str, Any]) -> bool:
        p = self.pois[poi_id]
        if hint["level"] == "commune":
            return _haversine_km(p["lat"], p["lon"], hint["lat"], hint["lon"]) <= hint["radius_km"]
        return self._poi_district.get(poi_id) == hint["district"]

    def _area_pois(self, hint: Dict[str, Any], group: Optional[str], exclude: set) -> List[str]:
        """Supported POIs of the hinted area that retrieval did not return, nearest / most known first."""
        ids = [pid for pid in self.pois if pid not in exclude and self._in_area(pid, hint)
               and (not group or self.pois[pid]["group"] == group)]
        if hint["level"] == "commune":
            return sorted(ids, key=lambda i: _haversine_km(self.pois[i]["lat"], self.pois[i]["lon"], hint["lat"], hint["lon"]))
        return sorted(ids, key=lambda i: (self.pois[i].get("fame_tier") != "famous", self.pois[i]["name"]))

    def _candidate_record(self, poi_id: str, prob: Optional[float], rank: int) -> Dict[str, Any]:
        p = self.pois[poi_id]
        addr = self.resolver.format_fields(p)
        if prob is None:  # added from the area hint: the photo itself did not match this POI
            conf = {"confidence": None, "confidence_pct": None, "from_area_hint": True}
        else:
            conf = {"confidence": round(float(prob), 4), "confidence_pct": int(round(100.0 * float(prob)))}
        return {
            "rank": rank, "poi_id": poi_id, "name": p["name"], "category": p["category"],
            "category_label": p["category_label"], "group": p["group"],
            "address": addr["address"], "district": addr["district"], "province": addr["province"],
            "lat": p["lat"], "lon": p["lon"], "map_url": f"https://www.google.com/maps?q={p['lat']:.6f},{p['lon']:.6f}",
            **conf,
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
        k = max(1, int(top_k))
        ranked: List[Tuple[str, Optional[float]]] = [(cands[i]["poi_id"], float(probs[i])) for i in order]
        hint = match_area_hint(lines, self.area_hints) if lines and self.area_hints else None
        hint_info: Optional[Dict[str, Any]] = None
        if hint:
            inside = [x for x in ranked if self._in_area(x[0], hint)]
            outside = [x for x in ranked if not self._in_area(x[0], hint)]
            extra = [(pid, None) for pid in self._area_pois(hint, group, {c["poi_id"] for c in cands})][: max(0, k - len(inside))]
            ranked = inside + extra + outside
            hint_info = {"label": hint["label"], "level": hint["level"], "matched_alias": hint["matched_alias"],
                         "retrieved_in_area": len(inside), "added_from_area": len(extra)}
        top = ranked[:k]
        p_top1 = float(top[0][1] or 0.0) if top else 0.0
        tier = confidence_tier(p_top1, self.tiers)
        label, message = TIER_TEXT[tier]
        if hint_info:
            message = f"Ảnh có chữ chỉ khu vực {hint_info['label']} — ưu tiên các địa điểm ở khu vực này. " + message
        out_cands = [self._candidate_record(pid, pr, r) for r, (pid, pr) in enumerate(top, 1)]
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
            "uncertainty": {"expected_error_meters": (
                # a commune named on a sign: "Khu vực phường/xã" (<= 1.5 km text), not the province-wide wording
                min(x for x in (TIER_RADIUS_M[tier], int(1000 * hint["radius_km"]), 1500) if x is not None)
                if hint and hint["level"] == "commune" else TIER_RADIUS_M[tier])},
            "prediction": ({"lat": first["lat"], "lon": first["lon"], "poi_id": first["poi_id"],
                            "decision_source": "V5_POI_RETRIEVAL"} if first else {}),
            "candidates": out_cands,
            "category_filter": group or "all",
            "area_hint": hint_info,
            # internal diagnostics (scrubbed by sanitize_public_response / FORBIDDEN_INTERNAL_KEYS)
            "v5_evidence": {"ocr_lines": len(lines), "ocr_poi_hits": sorted(ocr_by_poi, key=lambda k: -ocr_by_poi[k])[:3],
                            "retrieval_top1": cands[0]["poi_id"] if cands else None, "latency_ms": latency_ms},
        }

    def predict_bytes(self, raw_bytes: bytes, **kwargs: Any) -> Dict[str, Any]:
        return self.predict_pil(decode_image_bytes(raw_bytes), **kwargs)
