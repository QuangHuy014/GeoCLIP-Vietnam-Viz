# ==============================================================================
# MODULE: Public API schemas (the OpenAPI contract consumed by BE_Travel / FE)
# Every response model lists ONLY public fields; FastAPI's response_model drops
# anything else, which is the 3rd anti-leak layer after sanitize_public_response()
# and the recursive forbidden-key scrub.
# ==============================================================================

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PublicCandidate(BaseModel):
    rank: int = Field(..., ge=1, le=5, examples=[1])
    poi_id: str = Field(..., examples=["curated_tui_mo_to"])
    name: str = Field(..., examples=["Tiệm Cà Phê Túi Mơ To"])
    category_label: str = Field(..., examples=["Quán cà phê"])
    address: str = Field(..., examples=["Hẻm 31 Sào Nam, TP. Đà Lạt, Tỉnh Lâm Đồng"])
    district: str = Field(..., examples=["TP. Đà Lạt"])
    province: str = Field(..., examples=["Tỉnh Lâm Đồng"])
    lat: float = Field(..., examples=[11.946518])
    lon: float = Field(..., examples=[108.488504])
    map_url: str = Field(..., examples=["https://www.google.com/maps?q=11.946518,108.488504"])
    confidence_pct: Optional[int] = Field(None, ge=0, le=100, examples=[87],
                                          description="V5 (Lâm Đồng): calibrated probability (%) that this is the place")


class RecognizeResponse(BaseModel):
    request_id: str
    status_code: Literal["MATCHED", "SUGGESTIONS", "NOT_FOUND"]
    status_message: str
    estimated_radius_text: Optional[str] = None
    confidence_level: Optional[Literal["HIGH", "MEDIUM", "LOW"]] = Field(
        None, description="V5 (Lâm Đồng) 3-tier label: HIGH >= 60 %, MEDIUM >= 20 %, LOW otherwise (5 suggestions still returned)")
    confidence_label: Optional[str] = Field(None, examples=["Khớp cao"])
    area_hint: Optional[str] = Field(
        None, examples=["Xã Xuân Trường, TP. Đà Lạt"],
        description="V5 (Lâm Đồng): area whose name was read on a sign in the photo; candidates of that area come first")
    candidates: List[PublicCandidate]


class SelectRequest(BaseModel):
    request_id: str = Field(..., min_length=8, max_length=64, description="request_id returned by /places/recognize")
    rank: Optional[int] = Field(None, ge=1, le=5, description="Rank of the chosen candidate (1..5)")
    poi_id: Optional[str] = Field(None, max_length=128, description="Alternatively the poi_id of the chosen candidate")


class SelectedPlaceResponse(BaseModel):
    request_id: str
    selection_source: Literal["user_top5_pick"]
    selected_rank: int
    poi_id: str
    name: str
    category_label: str
    address: str
    district: str
    province: str
    lat: float
    lon: float
    map_url: str


class RegionHealth(BaseModel):
    region_id: str
    configured: bool
    artifacts_ready: bool
    loaded: bool
    checksum_status: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ready: bool
    default_region: str
    max_loaded_regions: int
    loaded_regions: List[str]
    regions: Dict[str, RegionHealth]
    rss_mb: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    inference_busy: bool
    queue_waiting: int
    verify_checksums: bool


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
