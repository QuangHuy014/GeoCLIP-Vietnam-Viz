# ==============================================================================
# MODULE: Offline Vietnamese Address Normalizer & Regional Admin Resolver
# RESPONSIBILITY: Normalize HCMC / Lam Dong / regional district & address strings
#                 to clean Vietnamese and infer missing admin context 100% offline
#                 from local POIs without fabricating street names or house numbers.
# ==============================================================================

import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


_NUMERIC_DISTRICT_SET = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}

_NAMED_DISTRICT_ALIASES: Dict[str, str] = {
    "thu duc": "TP. Thủ Đức",
    "quan thu duc": "TP. Thủ Đức",
    "tp thu duc": "TP. Thủ Đức",
    "thanh pho thu duc": "TP. Thủ Đức",
    "thu duc city": "TP. Thủ Đức",
    "thu duc district": "TP. Thủ Đức",
    "binh thanh": "Quận Bình Thạnh",
    "quan binh thanh": "Quận Bình Thạnh",
    "binh thanh district": "Quận Bình Thạnh",
    "go vap": "Quận Gò Vấp",
    "quan go vap": "Quận Gò Vấp",
    "go vap district": "Quận Gò Vấp",
    "phu nhuan": "Quận Phú Nhuận",
    "quan phu nhuan": "Quận Phú Nhuận",
    "phu nhuan district": "Quận Phú Nhuận",
    "tan binh": "Quận Tân Bình",
    "quan tan binh": "Quận Tân Bình",
    "tan binh district": "Quận Tân Bình",
    "tan phu": "Quận Tân Phú",
    "quan tan phu": "Quận Tân Phú",
    "tan phu district": "Quận Tân Phú",
    "binh tan": "Quận Bình Tân",
    "quan binh tan": "Quận Bình Tân",
    "binh tan district": "Quận Bình Tân",
    "binh chanh": "Huyện Bình Chánh",
    "huyen binh chanh": "Huyện Bình Chánh",
    "binh chanh district": "Huyện Bình Chánh",
    "cu chi": "Huyện Củ Chi",
    "huyen cu chi": "Huyện Củ Chi",
    "cu chi district": "Huyện Củ Chi",
    "hoc mon": "Huyện Hóc Môn",
    "huyen hoc mon": "Huyện Hóc Môn",
    "hoc mon district": "Huyện Hóc Môn",
    "nha be": "Huyện Nhà Bè",
    "huyen nha be": "Huyện Nhà Bè",
    "nha be district": "Huyện Nhà Bè",
    "can gio": "Huyện Cần Giờ",
    "huyen can gio": "Huyện Cần Giờ",
    "can gio district": "Huyện Cần Giờ",
}

_PROVINCE_ALIASES_TO_VN: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(?:ho\s*chi\s*minh\s*city|tp\.?\s*ho\s*chi\s*minh|thanh\s*pho\s*ho\s*chi\s*minh|tp\.?\s*hcm|hcmc|saigon)\b", re.IGNORECASE), "TP. Hồ Chí Minh"),
    (re.compile(r"\bTP\.?\s*Hồ\s*Chí\s*Minh\b", re.IGNORECASE), "TP. Hồ Chí Minh"),
    (re.compile(r"\bThành\s*phố\s*Hồ\s*Chí\s*Minh\b", re.IGNORECASE), "TP. Hồ Chí Minh"),
)

# Representative reference centroids for all 24 historical/current HCMC districts & districts of Thu Duc
# used solely as low-priority fallback when no labeled local POIs exist within 1.8 km.
_HCMC_DISTRICT_CENTROIDS: Tuple[Tuple[str, float, float], ...] = (
    ("Quận 1", 10.7757, 106.7004),
    ("Quận 3", 10.7844, 106.6844),
    ("Quận 4", 10.7578, 106.7013),
    ("Quận 5", 10.7540, 106.6634),
    ("Quận 6", 10.7481, 106.6352),
    ("Quận 7", 10.7340, 106.7216),
    ("Quận 8", 10.7241, 106.6286),
    ("Quận 10", 10.7746, 106.6679),
    ("Quận 11", 10.7629, 106.6501),
    ("Quận 12", 10.8672, 106.6413),
    ("Quận Bình Thạnh", 10.8106, 106.7091),
    ("Quận Gò Vấp", 10.8387, 106.6653),
    ("Quận Phú Nhuận", 10.7992, 106.6803),
    ("Quận Tân Bình", 10.8015, 106.6526),
    ("Quận Tân Phú", 10.7900, 106.6282),
    ("Quận Bình Tân", 10.7652, 106.6038),
    ("TP. Thủ Đức", 10.8494, 106.7717),
    ("TP. Thủ Đức", 10.7872, 106.7498),
    ("TP. Thủ Đức", 10.8428, 106.8287),
    ("Huyện Bình Chánh", 10.7202, 106.5637),
    ("Huyện Bình Chánh", 10.8112, 106.5570),
    ("Huyện Hóc Môn", 10.8842, 106.5920),
    ("Huyện Củ Chi", 11.0066, 106.5132),
    ("Huyện Nhà Bè", 10.6952, 106.7049),
    ("Huyện Cần Giờ", 10.5082, 106.8635),
)

_ASCII_REGEX_SUBS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bDistrict\s+([1-9]|1[0-2])\b", re.IGNORECASE), r"Quận \1"),
    (re.compile(r"\b([1-9]|1[0-2])(?:st|nd|rd|th)?\s+District\b", re.IGNORECASE), r"Quận \1"),
    (re.compile(r"\bThu\s+Duc\s+(?:City|District)\b", re.IGNORECASE), "TP. Thủ Đức"),
    (re.compile(r"\bThủ\s+Đức\s+(?:City|District)\b", re.IGNORECASE), "TP. Thủ Đức"),
    (re.compile(r"\bBinh\s+Thanh\s+District\b", re.IGNORECASE), "Quận Bình Thạnh"),
    (re.compile(r"\bBình\s+Thạnh\s+District\b", re.IGNORECASE), "Quận Bình Thạnh"),
    (re.compile(r"\bGo\s+Vap\s+District\b", re.IGNORECASE), "Quận Gò Vấp"),
    (re.compile(r"\bGò\s+Vấp\s+District\b", re.IGNORECASE), "Quận Gò Vấp"),
    (re.compile(r"\bPhu\s+Nhuan\s+District\b", re.IGNORECASE), "Quận Phú Nhuận"),
    (re.compile(r"\bPhú\s+Nhuận\s+District\b", re.IGNORECASE), "Quận Phú Nhuận"),
    (re.compile(r"\bTan\s+Binh\s+District\b", re.IGNORECASE), "Quận Tân Bình"),
    (re.compile(r"\bTân\s+Bình\s+District\b", re.IGNORECASE), "Quận Tân Bình"),
    (re.compile(r"\bTan\s+Phu\s+District\b", re.IGNORECASE), "Quận Tân Phú"),
    (re.compile(r"\bTân\s+Phú\s+District\b", re.IGNORECASE), "Quận Tân Phú"),
    (re.compile(r"\bBinh\s+Tan\s+District\b", re.IGNORECASE), "Quận Bình Tân"),
    (re.compile(r"\bBình\s+Tân\s+District\b", re.IGNORECASE), "Quận Bình Tân"),
    (re.compile(r"\bBinh\s+Chanh\s+District\b", re.IGNORECASE), "Huyện Bình Chánh"),
    (re.compile(r"\bCu\s+Chi\s+District\b", re.IGNORECASE), "Huyện Củ Chi"),
    (re.compile(r"\bHoc\s+Mon\s+District\b", re.IGNORECASE), "Huyện Hóc Môn"),
    (re.compile(r"\bNha\s+Be\s+District\b", re.IGNORECASE), "Huyện Nhà Bè"),
    (re.compile(r"\bCan\s+Gio\s+District\b", re.IGNORECASE), "Huyện Cần Giờ"),
    (re.compile(r"\bWard\s+(\d+[A-Z]?)\b", re.IGNORECASE), r"Phường \1"),
    (re.compile(r"\bHo\s+Chi\s+Minh\s+City\b", re.IGNORECASE), "TP. Hồ Chí Minh"),
    (re.compile(r"\bThành\s+phố\s+Hồ\s+Chí\s+Minh\b", re.IGNORECASE), "TP. Hồ Chí Minh"),
    (re.compile(r"\bTP\.?\s*HCM\b", re.IGNORECASE), "TP. Hồ Chí Minh"),
)


def _fold_ascii(text: str) -> str:
    s = unicodedata.normalize("NFD", str(text or "").replace("đ", "d").replace("Đ", "D"))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip().lower()


def normalize_hcmc_district(raw: Optional[str]) -> Optional[str]:
    """Normalize any HCMC district string (English, bare number, or partial Vietnamese) into canonical Vietnamese."""
    if raw is None:
        return None
    s = re.sub(r"[,;]+", " ", str(raw).strip())
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None

    folded = _fold_ascii(s)
    if folded in _NUMERIC_DISTRICT_SET:
        return f"Quận {folded}"

    m = re.match(r"^(?:quan|q\.?|district)\s*([1-9]|1[0-2])$", folded)
    if m:
        return f"Quận {m.group(1)}"

    if folded in _NAMED_DISTRICT_ALIASES:
        return _NAMED_DISTRICT_ALIASES[folded]

    return s


def extract_district_from_address(address: Optional[str]) -> Optional[str]:
    """Try to extract canonical HCMC district from an address string."""
    if not address:
        return None
    parts = [p.strip() for p in str(address).split(",") if p.strip()]
    for part in parts:
        norm = normalize_hcmc_district(part)
        if norm and (
            norm.startswith("Quận ")
            or norm.startswith("Huyện ")
            or norm == "TP. Thủ Đức"
        ):
            return norm

    m = re.search(r"\b(?:District|Quận|Q\.?)\s*([1-9]|1[0-2])\b", str(address), re.IGNORECASE)
    if m:
        return f"Quận {m.group(1)}"
    folded = _fold_ascii(address)
    for k, v in _NAMED_DISTRICT_ALIASES.items():
        if re.search(r"\b" + re.escape(k) + r"\b", folded):
            return v
    return None


def normalize_province_name(raw: Optional[str], default: str = "TP. Hồ Chí Minh") -> str:
    s = str(raw or "").strip()
    if not s or s.lower() in {"null", "none", "unresolved"}:
        return default
    folded = _fold_ascii(s)
    if folded in {"ho chi minh", "ho chi minh city", "tp ho chi minh", "thanh pho ho chi minh", "tphcm", "hcmc", "sai gon", "saigon"}:
        return "TP. Hồ Chí Minh"
    if folded in {"lam dong", "tinh lam dong", "lam dong province"}:
        return "Tỉnh Lâm Đồng"
    return s


def normalize_address_text(
    raw_address: Optional[str],
    district_vn: Optional[str] = None,
    province_vn: str = "TP. Hồ Chí Minh",
) -> str:
    """Translate mixed English segments (District X, Ho Chi Minh City) into clean Vietnamese and remove duplicate parts."""
    text = str(raw_address or "").strip()
    if not text:
        return ""
    for pat, repl in _ASCII_REGEX_SUBS:
        text = pat.sub(repl, text)
    for pat, repl in _PROVINCE_ALIASES_TO_VN:
        text = pat.sub(repl, text)

    raw_parts = [re.sub(r"\s+", " ", p.strip()) for p in text.split(",") if p.strip()]
    clean_parts: List[str] = []
    seen_folded: set[str] = set()
    for p in raw_parts:
        d_norm = normalize_hcmc_district(p)
        p_out = d_norm if (d_norm and (d_norm.startswith("Quận ") or d_norm.startswith("Huyện ") or d_norm == "TP. Thủ Đức")) else p
        fk = _fold_ascii(p_out)
        if not fk or fk in seen_folded or fk in {"viet nam", "vietnam"}:
            continue
        seen_folded.add(fk)
        clean_parts.append(p_out)

    if district_vn:
        dfk = _fold_ascii(district_vn)
        if dfk not in seen_folded and not any(dfk in x or x in dfk for x in seen_folded):
            clean_parts.append(district_vn)
            seen_folded.add(dfk)

    pfk = _fold_ascii(province_vn)
    if pfk and pfk not in seen_folded:
        clean_parts.append(province_vn)

    return ", ".join(clean_parts)


def _haversine_vec_km(lat: float, lon: float, ref_coords_rad: np.ndarray) -> np.ndarray:
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    dlat = ref_coords_rad[:, 0] - lat1
    dlon = ref_coords_rad[:, 1] - lon1
    a = np.sin(dlat * 0.5) ** 2 + math.cos(lat1) * np.cos(ref_coords_rad[:, 0]) * np.sin(dlon * 0.5) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))


class OfflineDistrictResolver:
    """
    Fast 100% offline spatial district resolver built from local district-bearing POIs
    plus canonical HCMC district centroids.
    """

    def __init__(self, poi_records: Optional[Sequence[Dict[str, Any]]] = None):
        pts: List[Tuple[float, float]] = []
        labels: List[str] = []
        for rec in poi_records or ():
            d = normalize_hcmc_district(rec.get("district")) or extract_district_from_address(rec.get("address"))
            if not d:
                continue
            if not (d.startswith("Quận ") or d.startswith("Huyện ") or d == "TP. Thủ Đức"):
                continue
            try:
                la = float(rec["lat"])
                lo = float(rec["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            pts.append((la, lo))
            labels.append(d)

        self.poi_coords_rad = np.radians(np.asarray(pts, dtype=np.float64)) if pts else np.zeros((0, 2), dtype=np.float64)
        self.poi_districts = labels

        self.centroid_coords_rad = np.radians(
            np.asarray([[c[1], c[2]] for c in _HCMC_DISTRICT_CENTROIDS], dtype=np.float64)
        )
        self.centroid_districts = [c[0] for c in _HCMC_DISTRICT_CENTROIDS]

    def infer_district(self, lat: float, lon: float, radius_km: float = 1.8) -> Optional[str]:
        if len(self.poi_districts) > 0:
            dists = _haversine_vec_km(lat, lon, self.poi_coords_rad)
            near_idxs = np.where(dists <= radius_km)[0]
            if len(near_idxs) > 0:
                votes: Dict[str, float] = {}
                for idx in near_idxs:
                    lbl = self.poi_districts[int(idx)]
                    w = 1.0 / (float(dists[int(idx)]) + 0.05)
                    votes[lbl] = votes.get(lbl, 0.0) + w
                return max(votes.items(), key=lambda kv: kv[1])[0]

        c_dists = _haversine_vec_km(lat, lon, self.centroid_coords_rad)
        best_i = int(np.argmin(c_dists))
        if float(c_dists[best_i]) <= 12.0:
            return self.centroid_districts[best_i]
        return None


class OfflineRegionAdminResolver:
    """
    Generalized 100% offline administrative unit resolver parameterized by a
    RegionConfig dict (`configs/regions/<region_id>.json`). Handles TP. Hồ Chí Minh,
    Tỉnh Lâm Đồng, or any future province without external APIs.
    """

    def __init__(
        self,
        region_cfg: Dict[str, Any],
        poi_records: Optional[Sequence[Dict[str, Any]]] = None,
    ):
        self.region_cfg = dict(region_cfg)
        self.region_id = str(region_cfg.get("region_id") or "custom").lower()
        self.province_name = str(region_cfg.get("province_name") or "TP. Hồ Chí Minh")
        self.province_aliases = {_fold_ascii(a) for a in (region_cfg.get("province_aliases") or ())}
        self.province_aliases.add(_fold_ascii(self.province_name))

        admin_res = region_cfg.get("admin_resolution") or {}
        self.infer_radius_km = float(admin_res.get("infer_radius_km", 2.5))
        self.centroid_max_km = float(admin_res.get("centroid_max_km", 20.0))
        self.numeric_prefix = admin_res.get("numeric_district_prefix")

        self.alias_map: Dict[str, str] = {}
        self.canonical_names: List[str] = []
        centroid_pts: List[Tuple[float, float]] = []
        centroid_labels: List[str] = []

        for unit in region_cfg.get("admin_units") or ():
            cname = str(unit.get("name") or "").strip()
            if not cname:
                continue
            self.canonical_names.append(cname)
            self.alias_map[_fold_ascii(cname)] = cname
            for al in unit.get("aliases") or ():
                fk = _fold_ascii(str(al))
                if fk:
                    self.alias_map[fk] = cname
            for pt in unit.get("centroids") or ():
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    centroid_pts.append((float(pt[0]), float(pt[1])))
                    centroid_labels.append(cname)

        self.centroid_coords_rad = (
            np.radians(np.asarray(centroid_pts, dtype=np.float64))
            if centroid_pts
            else np.zeros((0, 2), dtype=np.float64)
        )
        self.centroid_labels = centroid_labels

        pts: List[Tuple[float, float]] = []
        labels: List[str] = []
        for rec in poi_records or ():
            d = self.normalize_admin_unit(rec.get("district")) or self.extract_admin_unit_from_address(rec.get("address"))
            if not d or d not in self.canonical_names:
                continue
            try:
                la, lo = float(rec["lat"]), float(rec["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            pts.append((la, lo))
            labels.append(d)

        self.poi_coords_rad = np.radians(np.asarray(pts, dtype=np.float64)) if pts else np.zeros((0, 2), dtype=np.float64)
        self.poi_labels = labels

    def normalize_admin_unit(self, raw: Optional[str]) -> Optional[str]:
        if raw is None:
            return None
        s = re.sub(r"[,;]+", " ", str(raw).strip())
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            return None
        folded = _fold_ascii(s)
        if self.numeric_prefix and folded in _NUMERIC_DISTRICT_SET:
            cand = f"{self.numeric_prefix}{folded}"
            return self.alias_map.get(_fold_ascii(cand), cand)
        if folded in self.alias_map:
            return self.alias_map[folded]
        if self.region_id == "hcmc":
            return normalize_hcmc_district(s)
        return s

    def extract_admin_unit_from_address(self, address: Optional[str]) -> Optional[str]:
        if not address:
            return None
        parts = [p.strip() for p in str(address).split(",") if p.strip()]
        for part in parts:
            norm = self.normalize_admin_unit(part)
            if norm and norm in self.canonical_names:
                return norm
        folded = _fold_ascii(address)
        for k, v in sorted(self.alias_map.items(), key=lambda kv: -len(kv[0])):
            if len(k) <= 2:
                continue
            if re.search(r"\b" + re.escape(k) + r"\b", folded):
                return v
        return None

    def normalize_province(self, raw: Optional[str]) -> str:
        s = str(raw or "").strip()
        if not s or s.lower() in {"null", "none", "unresolved", "việt nam", "viet nam", "vietnam"}:
            return self.province_name
        fk = _fold_ascii(s)
        if fk in self.province_aliases:
            return self.province_name
        return normalize_province_name(s, default=self.province_name)

    def infer_district(self, lat: float, lon: float, radius_km: Optional[float] = None) -> Optional[str]:
        r_km = self.infer_radius_km if radius_km is None else float(radius_km)
        if len(self.poi_labels) > 0:
            dists = _haversine_vec_km(lat, lon, self.poi_coords_rad)
            near_idxs = np.where(dists <= r_km)[0]
            if len(near_idxs) > 0:
                votes: Dict[str, float] = {}
                for idx in near_idxs:
                    lbl = self.poi_labels[int(idx)]
                    w = 1.0 / (float(dists[int(idx)]) + 0.05)
                    votes[lbl] = votes.get(lbl, 0.0) + w
                return max(votes.items(), key=lambda kv: kv[1])[0]

        if len(self.centroid_labels) > 0:
            c_dists = _haversine_vec_km(lat, lon, self.centroid_coords_rad)
            best_i = int(np.argmin(c_dists))
            if float(c_dists[best_i]) <= self.centroid_max_km:
                return self.centroid_labels[best_i]
        return None

    def normalize_address(
        self,
        raw_address: Optional[str],
        admin_unit_vn: Optional[str] = None,
        province_vn: Optional[str] = None,
    ) -> str:
        prov = province_vn or self.province_name
        text = str(raw_address or "").strip()
        if not text:
            return ""
        if self.region_id == "hcmc":
            return normalize_address_text(text, district_vn=admin_unit_vn, province_vn=prov)

        text = re.sub(r"\bWard\s+(\d+[A-Z]?)\b", r"Phường \1", text, flags=re.IGNORECASE)
        text = re.sub(r"\bLam\s+Dong\s+Province\b", prov, text, flags=re.IGNORECASE)
        text = re.sub(r"\bTỉnh\s+Lâm\s+Đồng\b", prov, text, flags=re.IGNORECASE)
        text = re.sub(r"\b(?:Da\s*Lat|Dalat)\s+City\b", "TP. Đà Lạt", text, flags=re.IGNORECASE)
        text = re.sub(r"\bBao\s*Loc\s+City\b", "TP. Bảo Lộc", text, flags=re.IGNORECASE)

        raw_parts = [re.sub(r"\s+", " ", p.strip()) for p in text.split(",") if p.strip()]
        clean_parts: List[str] = []
        seen_folded: set[str] = set()
        for p in raw_parts:
            d_norm = self.normalize_admin_unit(p)
            p_out = d_norm if (d_norm and d_norm in self.canonical_names) else p
            fk = _fold_ascii(p_out)
            if not fk or fk in seen_folded or fk in {"viet nam", "vietnam"}:
                continue
            seen_folded.add(fk)
            clean_parts.append(p_out)

        if admin_unit_vn:
            dfk = _fold_ascii(admin_unit_vn)
            if dfk not in seen_folded and not any(dfk in x or x in dfk for x in seen_folded):
                clean_parts.append(admin_unit_vn)
                seen_folded.add(dfk)

        pfk = _fold_ascii(prov)
        if pfk and pfk not in seen_folded:
            clean_parts.append(prov)
        return ", ".join(clean_parts)

    def format_fields(self, rec: Dict[str, Any]) -> Dict[str, str]:
        province_vn = self.normalize_province(rec.get("province"))
        raw_unit = self.normalize_admin_unit(rec.get("district"))
        raw_addr = rec.get("address")
        if not raw_unit or raw_unit not in self.canonical_names:
            ext = self.extract_admin_unit_from_address(raw_addr) or self.extract_admin_unit_from_address(rec.get("province"))
            if ext:
                raw_unit = ext

        inferred_used = False
        if not raw_unit:
            try:
                la = float(rec["lat"])
                lo = float(rec["lon"])
                raw_unit = self.infer_district(la, lo)
                inferred_used = raw_unit is not None
            except (KeyError, TypeError, ValueError):
                pass

        if raw_addr and str(raw_addr).strip():
            clean_addr = self.normalize_address(str(raw_addr), admin_unit_vn=raw_unit, province_vn=province_vn)
        elif rec.get("street_norm"):
            street_part = str(rec["street_norm"]).strip().title()
            parts = [street_part]
            if raw_unit:
                parts.append(raw_unit)
            parts.append(province_vn)
            clean_addr = ", ".join(parts)
        elif raw_unit:
            prefix = f"Khu vực {raw_unit}" if inferred_used else raw_unit
            clean_addr = f"{prefix}, {province_vn}"
        else:
            clean_addr = province_vn

        return {
            "address": clean_addr,
            "district": raw_unit or "",
            "province": province_vn,
        }


def format_poi_address_fields(
    rec: Dict[str, Any],
    resolver: Optional[Union[OfflineDistrictResolver, OfflineRegionAdminResolver]] = None,
    default_province: str = "TP. Hồ Chí Minh",
) -> Dict[str, str]:
    """
    Produce normalized, non-empty Vietnamese `address`, `district`, and `province` fields for a POI candidate.
    Never invents house numbers or street names missing from source data.
    """
    if isinstance(resolver, OfflineRegionAdminResolver):
        return resolver.format_fields(rec)

    province_vn = normalize_province_name(rec.get("province"), default=default_province)
    raw_district = normalize_hcmc_district(rec.get("district"))
    raw_addr = rec.get("address")
    if not raw_district:
        raw_district = extract_district_from_address(raw_addr)

    inferred_used = False
    if not raw_district and resolver is not None and province_vn == "TP. Hồ Chí Minh":
        try:
            la = float(rec["lat"])
            lo = float(rec["lon"])
            raw_district = resolver.infer_district(la, lo)
            inferred_used = raw_district is not None
        except (KeyError, TypeError, ValueError):
            pass

    if raw_addr and str(raw_addr).strip():
        clean_addr = normalize_address_text(str(raw_addr), district_vn=raw_district, province_vn=province_vn)
    elif rec.get("street_norm"):
        street_part = str(rec["street_norm"]).strip().title()
        parts = [street_part]
        if raw_district:
            parts.append(raw_district)
        parts.append(province_vn)
        clean_addr = ", ".join(parts)
    elif raw_district:
        prefix = f"Khu vực {raw_district}" if inferred_used else raw_district
        clean_addr = f"{prefix}, {province_vn}"
    else:
        clean_addr = province_vn

    return {
        "address": clean_addr,
        "district": raw_district or "",
        "province": province_vn,
    }
