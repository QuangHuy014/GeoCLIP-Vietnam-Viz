# ==============================================================================
# MODULE: POI Master Schema & Vietnamese Text/Brand Normalization
# RESPONSIBILITY: 5-level hierarchical schema (Region -> Province -> District -> Ward -> POI)
# ==============================================================================

import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


BRAND_PATTERNS: List[Tuple[str, str, List[str]]] = [
    ("PHE_LA", "Phê La", ["phe la", "phê la", "phela"]),
    ("HIGHLANDS", "Highlands Coffee", ["highlands coffee", "highlands", "highland coffee"]),
    ("PHUC_LONG", "Phúc Long Coffee & Tea", ["phuc long", "phúc long", "phuc long coffee"]),
    ("KATINAT", "Katinat Saigon Kafe", ["katinat"]),
    ("THE_COFFEE_HOUSE", "The Coffee House", ["the coffee house", "coffee house"]),
    ("STARBUCKS", "Starbucks", ["starbucks"]),
    ("TRUNG_NGUYEN", "Trung Nguyên Legend", ["trung nguyen", "trung nguyên"]),
    ("CHEESE_COFFEE", "Cheese Coffee", ["cheese coffee"]),
    ("CONG_CAPHE", "Cộng Cà Phê", ["cong ca phe", "cộng cà phê", "cong caphe"]),
    ("GONG_CHA", "Gong Cha", ["gong cha"]),
    ("KOI_THE", "KOI Thé", ["koi the", "koi thé"]),
]


def strip_accents(text: str) -> str:
    """Chuyển tiếng Việt có dấu sang không dấu viết thường."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", ascii_text).strip().lower()


def normalize_vi_text(text: str) -> str:
    """Chuẩn hóa tên địa điểm / địa chỉ tiếng Việt để index FTS5."""
    s = strip_accents(text)
    # Mở rộng viết tắt phổ biến trên bảng hiệu
    s = re.sub(r"\bcv\b\.?", "cong vien", s)
    s = re.sub(r"\bq\b\.?\s*(\d+)", r"quan \1", s)
    s = re.sub(r"\bp\b\.?\s*(\d+)", r"phuong \1", s)
    s = re.sub(r"\btp\b\.?\s*hcm", "tp ho chi minh", s)
    s = re.sub(r"[^a-z0-9\s/]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def detect_brand(name: str, extra_text: str = "") -> Tuple[str, str]:
    """Phát hiện chuỗi thương hiệu (Phê La, Highlands, Phúc Long...)."""
    combined = strip_accents(f"{name} {extra_text}")
    for code, display_name, patterns in BRAND_PATTERNS:
        for pat in patterns:
            if strip_accents(pat) in combined:
                return code, display_name
    return "NONE", ""


def infer_granularity(category: str, brand_code: str, name: str) -> Tuple[str, float]:
    """Phân loại độ chi tiết POI và bán kính không gian đặc trưng (mét)."""
    norm_cat = strip_accents(category)
    norm_name = strip_accents(name)
    if "cong vien" in norm_name or "park" in norm_cat:
        return "URBAN_PARK", 200.0
    if brand_code != "NONE":
        return "CHAIN_BRANCH", 35.0
    if any(k in norm_cat for k in ["danh lam", "di san", "ky quan", "thac", "vinh", "dao", "nui"]):
        return "MACRO_LANDMARK", 1000.0
    return "MICRO_STORE", 40.0


@dataclass
class POIRecord:
    poi_id: str
    region_code: str          # SOUTH | CENTRAL | NORTH
    province_code: str        # e.g. HCM
    province_name: str        # e.g. TP. Hồ Chí Minh
    district_code: str        # e.g. PHU_NHUAN | GO_VAP
    district_name: str        # e.g. Phú Nhuận | Gò Vấp
    ward_name: str
    name: str
    normalized_name: str
    aliases: str
    brand_code: str
    brand_name: str
    poi_granularity: str      # MICRO_STORE | CHAIN_BRANCH | URBAN_PARK | MACRO_LANDMARK
    category: str
    lat: float
    lon: float
    street_number: str
    street_name: str
    full_address: str
    spatial_radius_m: float
    coverage_tier: str        # TIER_1_VERIFIED_IMAGES | TIER_2_TEXT_OCR | TIER_3_GEO_ONLY
    ocr_keywords: str
    description: str

    def to_dict(self) -> Dict:
        return asdict(self)
