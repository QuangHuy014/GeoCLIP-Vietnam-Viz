# ==============================================================================
# MODULE: OCR-to-POI & Street Corridor Matcher (HCMC V3-1)
# RESPONSIBILITY: Match sanitized OCR signboard text to specific HCMC POIs and
#                 street corridors with stop-word guards and multi-branch arbitration
# ==============================================================================

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from rapidfuzz import fuzz, process

from src.gis.distance_metrics import haversine_distance
from tools.build_hcmc_osm_pois import normalize_vn_text


# Từ dừng chung KHÔNG BAO GIỜ được phép đứng một mình để khẳng định 1 POI
GENERIC_STOP_WORDS: Set[str] = {
    "cho", "cau", "cong vien", "chua", "dinh", "nha tho", "tu vien", "quang huong",
    "quan", "duong", "phuong", "xa", "huyen", "tp", "tphcm", "tp hcm", "hcm",
    "ho chi minh", "sai gon", "saigon", "viet nam", "vietnam", "kinh chao",
    "da lat", "dalat", "tp da lat", "thanh pho da lat", "lam dong", "tinh lam dong",
    "bao loc", "tp bao loc", "thanh pho bao loc", "lac duong", "duc trong", "don duong",
    "di linh", "lam ha", "bao lam", "da huoai", "da teh", "cat tien", "dam rong",
    "cafe", "ca phe", "coffee", "tra sua", "com tam", "pho", "bun", "quan an",
    "nha hang", "khach san", "hotel", "chung cu", "cu xa", "khu", "khu dan cu",
    "trung tam", "ben", "buu dien", "benh vien", "truong", "cong ty", "shop",
    "store", "mart", "media", "win", "vin", "club", "sound", "ban", "ho boi",
    "photography", "photo", "studio", "highlands", "highland", "highlands coffee", "highland coffee",
    "phuc long", "phuc long coffee tea", "tra sua phuc long",
    "starbucks", "the coffee house", "katinat", "cheese coffee", "the", "and",
}

GENERIC_SINGLE_TOKENS: Set[str] = {
    "cho", "cau", "chua", "dinh", "quan", "duong", "phuong", "xa", "huyen",
    "tp", "tphcm", "hcm", "cafe", "coffee", "pho", "bun", "hotel", "shop",
    "store", "mart", "media", "win", "vin", "club", "sound", "ban",
    "photography", "photo", "studio", "highlands", "highland", "starbucks", "katinat", "the", "and",
    "a", "an", "b", "c", "d", "e", "so", "lo", "block",
}

# Tiền tố loại hình bỏ đi khi trích xuất phần tên đặc trưng của POI
_TYPE_PREFIXES: Tuple[str, ...] = (
    "tu vien quang huong ",
    "tiem ca phe ",
    "quan ca phe ",
    "khu du lich ",
    "khu dan cu ",
    "khach san ",
    "cong vien ",
    "chung cu ",
    "nha tho ",
    "tu vien ",
    "nha nghi ",
    "homestay ",
    "ca phe ",
    "coffee ",
    "truong ",
    "resort ",
    "villa ",
    "cafe ",
    "chua ",
    "dinh ",
    "cu xa ",
    "cho ",
    "cau ",
    "ben ",
    "ho ",
)

# Tên đường chung hoặc từ hành chính cần loại khi trích xuất tên đường từ address
_ADMIN_SEG_RE = re.compile(
    r"^(?:phuong|p\s*\d+|quan|q\s*\d+|thanh pho|tp\b|thi xa|huyen|tinh|viet nam)",
    re.IGNORECASE,
)


def extract_distinctive_stem(name_norm: str) -> str:
    """Bỏ tiền tố loại hình ('cho', 'cau', 'cong vien', ...) để lấy phần tên riêng đặc trưng."""
    s = name_norm.strip()
    changed = True
    while changed:
        changed = False
        for pref in _TYPE_PREFIXES:
            if s.startswith(pref):
                rest = s[len(pref) :].strip()
                if len(rest) >= 4:
                    s = rest
                    changed = True
                    break
    return s


def _distinctive_tokens(text_norm: str) -> List[str]:
    return [t for t in text_norm.split() if len(t) >= 2 and t not in GENERIC_SINGLE_TOKENS]


def _extract_street_from_address(address: str) -> str:
    """Trích tên đường chuẩn hóa từ chuỗi địa chỉ OSM/Catalog V2 (nếu field street_norm trống)."""
    if not address:
        return ""
    # Tách theo dấu phẩy; phần đầu thường là "34, Đường số 20, Thành phố Thủ Đức" hoặc "195 Phan Xích Long, P2..."
    parts = [p.strip() for p in str(address).split(",") if p.strip()]
    for part in parts:
        p_norm = normalize_vn_text(part)
        if not p_norm or p_norm.isdigit():
            continue
        if _ADMIN_SEG_RE.match(p_norm):
            continue
        # Bỏ số nhà ở đầu (vd "195a phan xich long" -> "phan xich long", "272 quang trung" -> "quang trung")
        p_clean = re.sub(r"^\d+[a-z]?(?:\s+\d+)?\s+", "", p_norm).strip()
        if p_clean.startswith("duong "):
            p_clean_no_pref = p_clean[6:].strip()
            if len(p_clean_no_pref) >= 4 and not p_clean_no_pref.isdigit():
                return p_clean_no_pref
            if re.match(r"^(?:so\s+\d+|3\s*2|3\s*thang\s*2)$", p_clean_no_pref):
                return p_clean
        toks = p_clean.split()
        if len(toks) >= 2 and len(p_clean) >= 6 and p_clean not in GENERIC_STOP_WORDS:
            if not _ADMIN_SEG_RE.match(p_clean):
                return p_clean
    return ""


def _build_poi_search_terms(rec: Dict[str, Any]) -> List[Tuple[str, bool]]:
    """
    Trả về danh sách (cụm từ tìm kiếm chuẩn hóa, is_full_name_with_prefix) hợp lệ cho 1 POI.
    Loại bỏ các tên quá ngắn hoặc chỉ gồm stop-words để tránh khớp nhầm OCR.
    """
    name_norm = normalize_vn_text(rec.get("name_norm") or rec.get("name") or "")
    if not name_norm or name_norm in GENERIC_STOP_WORDS:
        return []

    terms: List[Tuple[str, bool]] = []
    seen: Set[str] = set()

    def _add(term: str, is_full: bool) -> None:
        t = term.strip()
        if not t or t in seen or t in GENERIC_STOP_WORDS:
            return
        dist_toks = _distinctive_tokens(t)
        no_sp = t.replace(" ", "")
        # Yêu cầu: >= 5 ký tự VÀ (>= 2 từ đặc trưng HOẶC 1 từ đặc trưng thật dài >= 7 ký tự)
        if len(no_sp) < 5:
            return
        if len(dist_toks) >= 2 or (len(dist_toks) == 1 and len(dist_toks[0]) >= 7):
            seen.add(t)
            terms.append((t, is_full))

    _add(name_norm, True)
    stem = extract_distinctive_stem(name_norm)
    if stem and stem != name_norm:
        _add(stem, False)

    for alias in rec.get("aliases") or ():
        an = normalize_vn_text(alias)
        if an and an not in GENERIC_STOP_WORDS:
            a_toks = _distinctive_tokens(an)
            if len(an.replace(" ", "")) >= 6 and len(a_toks) >= 1 and an not in seen:
                seen.add(an)
                terms.append((an, True))

    # Xử lý các biến thể phổ biến tự nhiên của một số cụm tên dài
    if "tu vien quang huong gia lam" in name_norm or "quang huong gia lam" in name_norm:
        _add("chua gia lam", True)
        _add("gia lam", False)
    if name_norm == "cau binh loi":
        _add("cong vien chan cau binh loi", True)
    if name_norm == "cau rach lang":
        _add("cau duong ray rach lang", True)

    return terms


def _token_coverage_ok(query_term: str, ocr_norm: str) -> bool:
    """
    Kiểm tra từng từ đặc trưng trong POI/đường đều thực sự hiện diện trên dòng OCR
    (chống lỗi partial_ratio hoặc token_set_ratio khớp nhầm 1 mảnh từ ghép).
    """
    term_toks = _distinctive_tokens(query_term)
    if not term_toks:
        term_toks = [t for t in query_term.split() if len(t) >= 2]
    ocr_toks = [t for t in ocr_norm.split() if len(t) >= 2]
    if not term_toks or not ocr_toks:
        return False

    matched_toks = 0
    for tt in term_toks:
        best_t = max(fuzz.ratio(tt, ot) for ot in ocr_toks)
        if best_t >= 80.0:
            matched_toks += 1

    if matched_toks == len(term_toks):
        return True

    # Chấp nhận trường hợp OCR dính liền 2 từ không dấu cách (vd "thinghe", "bangky")
    ocr_joined = ocr_norm.replace(" ", "")
    term_joined = query_term.replace(" ", "")
    if len(term_joined) >= 6 and fuzz.partial_ratio(term_joined, ocr_joined) >= 90.0:
        return True

    return False


# Cụm hành chính / khẩu hiệu cần gỡ khỏi dòng OCR trước khi đối chiếu để tránh rò rỉ từ ("minh", "nam"...)
_BOILERPLATE_PHRASES: Tuple[str, ...] = (
    "tp ho chi minh",
    "thanh pho ho chi minh",
    "ho chi minh",
    "tinh lam dong",
    "thanh pho da lat",
    "tp da lat",
    "lam dong",
    "dalat",
    "da lat",
    "han hanh don tiep",
    "kinh chao quy khach",
    "kinh chao",
)


def _strip_boilerplate_ocr(line_norm: str) -> str:
    s = f" {line_norm} "
    for bp in _BOILERPLATE_PHRASES:
        s = s.replace(f" {bp} ", " ")
    return re.sub(r"\s+", " ", s).strip()


def _score_term_against_single_line(term: str, is_full: bool, line: str) -> float:
    """
    Chấm điểm term đối với 1 dòng OCR chuẩn hóa.
    Bắt buộc đạt partial_ratio >= 88 AND token_set_ratio >= 85 AND tất cả từ đặc trưng khớp
    bên trong ĐÚNG vùng substring đã align (chống ghép chéo hai từ ở hai đầu câu).
    """
    term_nosp = term.replace(" ", "")
    if len(line.replace(" ", "")) < max(5, len(term_nosp) - 1):
        return 0.0
    align = fuzz.partial_ratio_alignment(term, line)
    if align is None or align.score < 88.0:
        return 0.0
    pr = float(align.score)
    start = max(0, int(align.dest_start) - 3)
    end = min(len(line), int(align.dest_end) + 3)
    sub_span = line[start:end].strip()
    ts = float(fuzz.token_set_ratio(term, sub_span))
    if ts < 85.0:
        return 0.0
    if not _token_coverage_ok(term, sub_span):
        return 0.0
    base = 0.55 * pr + 0.45 * ts
    if is_full:
        base += 4.0
    if term == line:
        base += 3.0
    return base


def _score_term_against_lines(term: str, is_full: bool, lines_norm: List[str]) -> float:
    best_score = 0.0
    for line in lines_norm:
        sc = _score_term_against_single_line(term, is_full, line)
        if sc > best_score:
            best_score = sc
    return best_score


class OCRPOIMatcher:
    """
    Bộ đối chiếu OCR -> Tên POI & Hành lang Đường phố tại TP.HCM.
    """

    def __init__(self, poi_records: List[Dict[str, Any]]):
        self.poi_records = list(poi_records or [])
        self._poi_terms: List[Tuple[int, str, bool]] = []
        self._term_to_poi_refs: Dict[str, List[Tuple[int, bool]]] = {}
        self._unique_poi_terms: List[str] = []
        self._street_to_indices: Dict[str, List[int]] = {}
        self._street_display: Dict[str, str] = {}
        self._street_keys: List[str] = []
        self._build_indices()

    def _build_indices(self) -> None:
        for idx, rec in enumerate(self.poi_records):
            for term, is_full in _build_poi_search_terms(rec):
                self._poi_terms.append((idx, term, is_full))
                self._term_to_poi_refs.setdefault(term, []).append((idx, is_full))

            st_raw = rec.get("street") or ""
            st_norm = normalize_vn_text(rec.get("street_norm") or st_raw)
            if st_norm.startswith("duong "):
                rest = st_norm[6:].strip()
                if len(rest) >= 4 and not rest.isdigit():
                    st_norm = rest
            if not st_norm:
                st_norm = _extract_street_from_address(rec.get("address") or "")

            if st_norm and st_norm not in GENERIC_STOP_WORDS:
                st_toks = _distinctive_tokens(st_norm)
                if len(st_norm.replace(" ", "")) >= 5 and (
                    len(st_toks) >= 2 or (len(st_toks) == 1 and len(st_toks[0]) >= 6) or "duong " in st_norm
                ):
                    self._street_to_indices.setdefault(st_norm, []).append(idx)
                    if st_norm not in self._street_display:
                        self._street_display[st_norm] = st_raw or st_norm

        self._unique_poi_terms = list(self._term_to_poi_refs.keys())
        self._street_keys = list(self._street_to_indices.keys())

    def _prepare_lines_norm(self, ocr_input: Union[str, Sequence[Union[str, Dict[str, Any]]]]) -> List[str]:
        raw_lines: List[str] = []
        if isinstance(ocr_input, str):
            raw_lines = [ocr_input]
        else:
            for it in ocr_input:
                if isinstance(it, dict):
                    raw_lines.append(str(it.get("text") or ""))
                else:
                    raw_lines.append(str(it or ""))

        lines_norm: List[str] = []
        for ln in raw_lines:
            n = _strip_boilerplate_ocr(normalize_vn_text(ln))
            if len(n.replace(" ", "")) >= 4 and n not in GENERIC_STOP_WORDS:
                lines_norm.append(n)

        if len(lines_norm) >= 2:
            joined = " ".join(lines_norm)
            if joined not in lines_norm:
                lines_norm.append(joined)
        return lines_norm

    def match_pois(
        self,
        ocr_input: Union[str, Sequence[Union[str, Dict[str, Any]]]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        lines_norm = self._prepare_lines_norm(ocr_input)
        if not lines_norm or not self._unique_poi_terms:
            return []

        best_by_idx: Dict[int, Tuple[float, str, bool]] = {}
        for line in lines_norm:
            cands = process.extract(
                line,
                self._unique_poi_terms,
                scorer=fuzz.partial_ratio,
                score_cutoff=88.0,
                limit=80,
            )
            for term, _, _ in cands:
                for idx, is_full in self._term_to_poi_refs.get(term, ()):
                    sc = _score_term_against_single_line(term, is_full, line)
                    if sc <= 0.0:
                        continue
                    prev = best_by_idx.get(idx)
                    if prev is None or sc > prev[0]:
                        best_by_idx[idx] = (sc, term, is_full)

        ranked = sorted(
            best_by_idx.items(),
            key=lambda kv: (-kv[1][0], -len(kv[1][1]), self.poi_records[kv[0]]["poi_id"]),
        )[:top_k]

        out: List[Dict[str, Any]] = []
        for idx, (sc, term, is_full) in ranked:
            rec = self.poi_records[idx]
            out.append(
                {
                    "poi_idx": idx,
                    "poi_id": str(rec["poi_id"]),
                    "name": str(rec["name"]),
                    "category": str(rec.get("category") or "unknown"),
                    "lat": float(rec["lat"]),
                    "lon": float(rec["lon"]),
                    "district": rec.get("district"),
                    "address": rec.get("address"),
                    "ocr_score": round(float(sc), 2),
                    "matched_term": term,
                    "match_type": "FULL_NAME_MATCH" if is_full else "DISTINCTIVE_STEM_MATCH",
                }
            )
        return out

    def match_streets(
        self,
        ocr_input: Union[str, Sequence[Union[str, Dict[str, Any]]]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        lines_norm = self._prepare_lines_norm(ocr_input)
        if not lines_norm or not self._street_keys:
            return []

        best_by_street: Dict[str, float] = {}
        for line in lines_norm:
            cands = process.extract(
                line,
                self._street_keys,
                scorer=fuzz.partial_ratio,
                score_cutoff=88.0,
                limit=40,
            )
            for st_norm, _, _ in cands:
                sc = _score_term_against_single_line(st_norm, False, line)
                # Đòi hỏi điểm khớp đường chặt (>= 90) để tránh trùng chữ cái ngẫu nhiên
                if sc >= 90.0 and sc > best_by_street.get(st_norm, 0.0):
                    best_by_street[st_norm] = sc

        hits: List[Tuple[float, str]] = [(sc, st) for st, sc in best_by_street.items()]

        hits.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))
        out: List[Dict[str, Any]] = []
        for sc, st_norm in hits[:top_k]:
            idxs = self._street_to_indices[st_norm]
            lats = [float(self.poi_records[i]["lat"]) for i in idxs]
            lons = [float(self.poi_records[i]["lon"]) for i in idxs]
            poi_ids = [str(self.poi_records[i]["poi_id"]) for i in idxs]
            out.append(
                {
                    "street_norm": st_norm,
                    "street_display": self._street_display.get(st_norm, st_norm),
                    "ocr_score": round(float(sc), 2),
                    "poi_count": len(idxs),
                    "corridor_bbox": {
                        "lat_min": round(min(lats), 6),
                        "lat_max": round(max(lats), 6),
                        "lon_min": round(min(lons), 6),
                        "lon_max": round(max(lons), 6),
                    },
                    "centroid": {
                        "lat": round(sum(lats) / len(lats), 6),
                        "lon": round(sum(lons) / len(lons), 6),
                    },
                    "poi_ids": poi_ids,
                }
            )
        return out

    def match_detailed(
        self,
        ocr_input: Union[str, Sequence[Union[str, Dict[str, Any]]]],
        ref_coords: Optional[Tuple[float, float]] = None,
        arbitration_max_km: float = 4.5,
    ) -> Dict[str, Any]:
        """
        Đối chiếu đầy đủ OCR -> POI + Hành lang đường phố + Phân giải đa chi nhánh (Spatial Arbitration).
        Nếu khớp >= 2 POI cách nhau > 1 km: không chọn bừa cái đầu tiên mà trả ứng viên để VPR/GeoCLIP
        quyết định theo khoảng cách (hoặc tự phân giải nếu đã truyền ref_coords).
        """
        poi_matches = self.match_pois(ocr_input, top_k=10)
        street_matches = self.match_streets(ocr_input, top_k=3)

        confirmed_poi: Optional[Dict[str, Any]] = None
        unique_location = False
        ambiguous_multi_branch = False
        arbitrated_by_coords = False
        ambiguous_candidates: List[Dict[str, Any]] = []

        if poi_matches:
            top_sc = poi_matches[0]["ocr_score"]
            near_top = [m for m in poi_matches if m["ocr_score"] >= top_sc - 3.5]
            p0 = (near_top[0]["lat"], near_top[0]["lon"])
            max_pair_km = 0.0
            for m in near_top[1:]:
                d = haversine_distance(p0, (m["lat"], m["lon"]))
                if d > max_pair_km:
                    max_pair_km = d

            if len(near_top) == 1 or max_pair_km <= 1.0:
                confirmed_poi = near_top[0]
                unique_location = True
            else:
                ambiguous_multi_branch = True
                ambiguous_candidates = near_top
                if ref_coords is not None:
                    with_dist = []
                    for m in near_top:
                        d_km = haversine_distance(ref_coords, (m["lat"], m["lon"]))
                        cand = dict(m)
                        cand["distance_to_ref_km"] = round(d_km, 3)
                        with_dist.append((d_km, cand))
                    with_dist.sort(key=lambda x: x[0])
                    ambiguous_candidates = [x[1] for x in with_dist]
                    d0, c0 = with_dist[0]
                    d1 = with_dist[1][0]
                    if d0 <= arbitration_max_km and (d1 - d0 >= 1.2 or d0 <= 0.5 * d1):
                        confirmed_poi = c0
                        arbitrated_by_coords = True

        corridor_poi_ids: Set[str] = set()
        for st in street_matches:
            corridor_poi_ids.update(st["poi_ids"])

        return {
            "confirmed_poi": confirmed_poi,
            "unique_location": unique_location,
            "ambiguous_multi_branch": ambiguous_multi_branch,
            "arbitrated_by_coords": arbitrated_by_coords,
            "poi_matches": poi_matches,
            "ambiguous_candidates": ambiguous_candidates,
            "street_matches": street_matches,
            "corridor_poi_ids": sorted(corridor_poi_ids),
        }
