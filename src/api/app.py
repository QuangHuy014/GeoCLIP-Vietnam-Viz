# ==============================================================================
# MODULE: VivuPlan GeoCLIP-V3 Production API (FastAPI)
#
#   GET  /api/v1/health             region pack readiness, RSS memory, checksum state
#   POST /api/v1/places/recognize   multipart image -> sanitized public Top-K
#   POST /api/v1/places/select      confirm one of the returned Top-5 -> itinerary payload
#
# Anti-leak layers on every public body:
#   1) sanitize_public_response() / build_selected_place_payload() allowlists
#   2) scrub_forbidden_keys(): recursive removal of FORBIDDEN_INTERNAL_KEYS
#   3) FastAPI response_model: unknown fields are dropped by the schema
#
# Run (ONE worker only — every worker would load its own multi-GB models):
#   python -m src.api.server            (or)   uvicorn src.api.app:app --workers 1
# ==============================================================================

import hmac
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from src.api.region_manager import ApiError, RegionPackManager
from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    RecognizeResponse,
    SelectedPlaceResponse,
    SelectRequest,
)
from src.api.settings import VALID_CATEGORY_FILTERS, VALID_REGION_IDS, ApiSettings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logger = logging.getLogger("vivuplan.api")

API_PREFIX = "/api/v1"
_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Ảnh hỏng / sai định dạng"},
    401: {"model": ErrorResponse, "description": "Thiếu hoặc sai X-API-Key"},
    404: {"model": ErrorResponse, "description": "request_id hết hạn / không có ứng viên"},
    413: {"model": ErrorResponse, "description": "Ảnh vượt giới hạn dung lượng"},
    422: {"model": ErrorResponse, "description": "Tham số không hợp lệ"},
    503: {"model": ErrorResponse, "description": "Máy chủ bận / region pack chưa sẵn sàng"},
}


def scrub_forbidden_keys(obj: Any) -> Any:
    """Recursively drop every key listed in FORBIDDEN_INTERNAL_KEYS (defense in depth)."""
    from src.retrieval.public_response import FORBIDDEN_INTERNAL_KEYS

    if isinstance(obj, dict):
        return {k: scrub_forbidden_keys(v) for k, v in obj.items() if k not in FORBIDDEN_INTERNAL_KEYS}
    if isinstance(obj, list):
        return [scrub_forbidden_keys(v) for v in obj]
    return obj


def find_forbidden_keys(obj: Any, path: str = "$") -> List[str]:
    """Return JSON paths of forbidden keys (used by tests and the startup self-check)."""
    from src.retrieval.public_response import FORBIDDEN_INTERNAL_KEYS

    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_INTERNAL_KEYS:
                hits.append(f"{path}.{k}")
            hits.extend(find_forbidden_keys(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(find_forbidden_keys(v, f"{path}[{i}]"))
    return hits


def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ApiError(413, "IMAGE_TOO_LARGE", f"Ảnh vượt giới hạn {max_bytes // (1024 * 1024)} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(settings: Optional[ApiSettings] = None, manager: Optional[RegionPackManager] = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()
    manager = manager or RegionPackManager(settings)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if settings.preload_regions:  # pragma: no cover - exercised in real deployments
            manager.preload(list(settings.preload_regions))
        yield

    app = FastAPI(
        lifespan=_lifespan,
        title="VivuPlan GeoCLIP-V3 Place Recognition API",
        version="1.0.0",
        description=(
            "Nhận diện địa điểm du lịch Việt Nam từ ảnh (TP.HCM + Lâm Đồng + Toàn quốc). "
            "100% offline, self-hosted. Response chỉ chứa trường công khai."
        ),
    )
    app.state.settings = settings
    app.state.manager = manager

    @app.exception_handler(ApiError)
    async def _api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        # Never leak stack traces / internal diagnostics to clients
        logger.exception("Unhandled API error: %s", exc)
        return JSONResponse(status_code=500, content={"error": {"code": "INTERNAL_ERROR", "message": "Lỗi máy chủ nội bộ."}})

    @app.middleware("http")
    async def _api_key_guard(request: Request, call_next):
        key = settings.api_key
        if key and request.url.path.startswith(f"{API_PREFIX}/places"):
            got = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(got.encode("utf-8"), key.encode("utf-8")):
                return JSONResponse(status_code=401, content={"error": {"code": "UNAUTHORIZED", "message": "Thiếu hoặc sai X-API-Key."}})
        return await call_next(request)

    # ------------------------------------------------------------------ health
    @app.get(f"{API_PREFIX}/health", response_model=HealthResponse, tags=["system"])
    def health() -> Dict[str, Any]:
        return manager.health()

    # --------------------------------------------------------------- recognize
    @app.post(
        f"{API_PREFIX}/places/recognize",
        response_model=RecognizeResponse,
        # V5 confidence fields are additive: absent (not null) when the V3 path answered
        response_model_exclude_unset=True,
        responses=_ERROR_RESPONSES,
        tags=["places"],
    )
    def recognize(
        request: Request,
        file: UploadFile = File(..., description="Ảnh JPEG/PNG/WEBP"),
        region_id: Optional[str] = Form(None, description="auto | hcmc | lamdong | national"),
        category_filter: Optional[str] = Form(None, description="all | landmark | cafe | lodging"),
        top_k: Optional[int] = Form(None, description="1..5 (mặc định 5)"),
    ) -> Dict[str, Any]:
        from src.core.image_input import InvalidImageError, decode_image_bytes
        from src.retrieval.public_response import sanitize_public_response

        q = request.query_params
        rid = str(region_id or q.get("region_id") or settings.default_region).strip().lower()
        cf = str(category_filter or q.get("category_filter") or "all").strip().lower()
        tk_raw = top_k if top_k is not None else q.get("top_k", 5)
        try:
            tk = int(tk_raw)
        except (TypeError, ValueError):
            raise ApiError(422, "INVALID_TOP_K", "top_k phải là số nguyên 1..5.")
        if rid not in VALID_REGION_IDS:
            raise ApiError(422, "INVALID_REGION_ID", f"region_id phải thuộc {list(VALID_REGION_IDS)}.")
        if cf not in VALID_CATEGORY_FILTERS:
            raise ApiError(422, "INVALID_CATEGORY_FILTER", f"category_filter phải thuộc {list(VALID_CATEGORY_FILTERS)}.")
        if not 1 <= tk <= 5:
            raise ApiError(422, "INVALID_TOP_K", "top_k phải nằm trong 1..5.")

        raw_bytes = _read_upload_limited(file, settings.max_upload_bytes)
        try:
            # decode_image_bytes re-wraps raw pixels: EXIF/GPS/ICC metadata is gone
            clean_img = decode_image_bytes(raw_bytes, max_bytes=settings.max_upload_bytes)
        except InvalidImageError as exc:
            status = 413 if exc.code == "IMAGE_TOO_LARGE" else 400
            raise ApiError(status, exc.code, "Ảnh không hợp lệ hoặc bị hỏng. Hỗ trợ JPEG/PNG/WEBP.") from exc

        raw = manager.recognize(clean_img, region_id=rid, category_filter=cf, top_k=tk)
        public = sanitize_public_response(raw)
        public["candidates"] = list(public.get("candidates") or [])[:tk]
        public = scrub_forbidden_keys(public)
        manager.selections.put(public["request_id"], public["candidates"])
        return public

    # ------------------------------------------------------------------ select
    @app.post(
        f"{API_PREFIX}/places/select",
        response_model=SelectedPlaceResponse,
        responses=_ERROR_RESPONSES,
        tags=["places"],
    )
    def select(body: SelectRequest) -> Dict[str, Any]:
        from src.retrieval.public_response import build_selected_place_payload

        if body.rank is None and not body.poi_id:
            raise ApiError(422, "MISSING_SELECTION", "Cần truyền rank (1..5) hoặc poi_id.")
        cands = manager.selections.get(body.request_id)
        if cands is None:
            raise ApiError(404, "SELECTION_EXPIRED", "request_id không tồn tại hoặc đã hết hạn. Hãy nhận diện lại ảnh.")
        chosen = None
        for c in cands:
            if body.rank is not None and int(c.get("rank", 0)) == body.rank:
                chosen = c
                break
            if body.poi_id and str(c.get("poi_id")) == body.poi_id:
                chosen = c
                break
        if chosen is None:
            raise ApiError(404, "CANDIDATE_NOT_FOUND", "Không có ứng viên khớp rank/poi_id trong Top-5 của request này.")
        payload = build_selected_place_payload(chosen, request_id=body.request_id)
        return scrub_forbidden_keys(payload)

    return app


app = create_app()
