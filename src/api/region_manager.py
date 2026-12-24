# ==============================================================================
# MODULE: Region Pack Manager — Memory Guard (Anti-OOM) for the production API
# RESPONSIBILITY:
#   - Lazily load the shared CLIP/Places365/OOD backbone ONCE.
#   - Keep at most VIVUPLAN_MAX_LOADED_REGIONS region packs in RAM (LRU eviction
#     + gc) so a 16 GB laptop never hits Windows "paging file too small" (1455).
#   - Serialize ALL heavy work (model loading AND inference) behind ONE lock, with a
#     bounded wait queue: excess concurrent requests get a fast 503 instead of
#     piling up tensors in memory.
#   - Remember recognized Top-5 lists for a short TTL so /places/select can only
#     confirm a place the server actually returned (clients cannot inject places).
# ==============================================================================

import gc
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from src.api.settings import ApiSettings

ROUTABLE_REGIONS = ("hcmc", "lamdong")


class ApiError(Exception):
    """Error mapped to a clean JSON body {"error": {"code", "message"}}."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.status = status
        self.code = code
        self.message = message


class SelectionStore:
    """Thread-safe TTL + size-bounded store of public Top-5 candidates per request_id."""

    def __init__(self, ttl_s: int = 1800, max_entries: int = 2000, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._data: "OrderedDict[str, tuple]" = OrderedDict()

    def put(self, request_id: str, candidates: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._purge()
            self._data[request_id] = (self._clock(), [dict(c) for c in candidates])
            self._data.move_to_end(request_id)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def get(self, request_id: str) -> Optional[List[Dict[str, Any]]]:
        with self._lock:
            self._purge()
            item = self._data.get(request_id)
            return [dict(c) for c in item[1]] if item else None

    def _purge(self) -> None:
        now = self._clock()
        expired = [k for k, (ts, _) in self._data.items() if now - ts > self.ttl_s]
        for k in expired:
            self._data.pop(k, None)


# ------------------------------------------------------------------------------
# Default (real model) factories — imported lazily so `import src.api.app` and the
# unit tests never pull multi-GB weights into RAM.
# ------------------------------------------------------------------------------
def _default_service_factory(settings: ApiSettings) -> Any:
    from src.retrieval.poi_v2_service import VietnamPOIRetrievalService

    return VietnamPOIRetrievalService(
        root_dir=settings.root_dir,
        offline=True,
        verify_checksums=settings.verify_checksums,
        enable_ood_guard_2a=True,
    )


def _default_ocr_factory(settings: ApiSettings) -> Any:
    if not settings.enable_ocr:
        return None
    from src.core.ocr_extractor import SignboardOCRExtractor

    return SignboardOCRExtractor(backend="easyocr", lazy_init=True)


def _default_megaloc_factory(settings: ApiSettings, service: Any) -> Any:
    from src.core.megaloc_encoder import MegaLocEncoder

    return MegaLocEncoder(root_dir=settings.root_dir, offline=True, device=service.device)


def _default_engine_factory(region_id: str, settings: ApiSettings, service: Any, ocr: Any, megaloc: Any) -> Any:
    from src.retrieval.hcmc_localizer import RegionalLocalizer
    from src.retrieval.hcmc_v3_engine import RegionalV3Engine
    from src.retrieval.region_config import load_region_config

    cfg = load_region_config(region_id, root_dir=settings.root_dir)
    from src.retrieval.region_config import V5_ENGINE, region_engine_kind
    v5_eng = None
    if region_engine_kind(cfg) == V5_ENGINE:  # Lâm Đồng V5 POI retrieval (own LoRA encoder, shared OCR)
        from src.retrieval.poi_v5_engine import LamDongPOIV5Engine
        v5_eng = LamDongPOIV5Engine(root_dir=settings.root_dir, region_config=cfg,
                                    verify_checksums=settings.verify_checksums,
                                    enable_ocr=settings.enable_ocr, ocr_extractor=ocr)
        if cfg.get("v5_auto_routing_pack") != "v3":
            return v5_eng
    loc = RegionalLocalizer(
        shared_service=service,
        region_config=cfg,
        verify_checksums=settings.verify_checksums,
        load_base_for_compare=False,
        enable_ocr=settings.enable_ocr,
        ocr_extractor=ocr,
    )
    v3 = RegionalV3Engine(
        localizer=loc,
        region_config=cfg,
        megaloc_encoder=megaloc,
        verify_checksums=settings.verify_checksums,
        enable_ocr=settings.enable_ocr,
        ocr_extractor=ocr,
    )
    if v5_eng is not None:  # old V3 pack only scores the region in auto mode; V5 answers
        v5_eng.routing_engine = v3
        return v5_eng
    return v3


def _default_router_factory(service: Any, engines: Dict[str, Any], ocr: Any, megaloc: Any, enable_ocr: bool) -> Any:
    from src.retrieval.multi_region_router import MultiRegionRouter

    return MultiRegionRouter(
        shared_service=service,
        region_engines=dict(engines),
        ocr_extractor=ocr,
        megaloc_encoder=megaloc,
        enable_ocr=enable_ocr,
    )


def _default_region_catalog(settings: ApiSettings) -> List[Dict[str, Any]]:
    from src.retrieval.region_config import list_configured_regions

    return [
        {"region_id": r["region_id"], "ready": bool(r.get("ready", r["geoclip_ready"] and r["v3_ready"]))}
        for r in list_configured_regions(settings.root_dir)
    ]


def _default_memory_probe() -> Dict[str, float]:
    from src.retrieval.hcmc_v3_engine import get_process_memory_mb

    return get_process_memory_mb()


class RegionPackManager:
    def __init__(
        self,
        settings: ApiSettings,
        service_factory: Optional[Callable[[ApiSettings], Any]] = None,
        engine_factory: Optional[Callable[..., Any]] = None,
        router_factory: Optional[Callable[..., Any]] = None,
        ocr_factory: Optional[Callable[[ApiSettings], Any]] = None,
        megaloc_factory: Optional[Callable[[ApiSettings, Any], Any]] = None,
        region_catalog: Optional[Callable[[ApiSettings], List[Dict[str, Any]]]] = None,
        memory_probe: Optional[Callable[[], Dict[str, float]]] = None,
    ):
        self.settings = settings
        self._service_factory = service_factory or _default_service_factory
        self._engine_factory = engine_factory or _default_engine_factory
        self._router_factory = router_factory or _default_router_factory
        self._ocr_factory = ocr_factory or _default_ocr_factory
        self._megaloc_factory = megaloc_factory or _default_megaloc_factory
        self._region_catalog = region_catalog or _default_region_catalog
        self._memory_probe = memory_probe or _default_memory_probe

        self._heavy_lock = threading.Lock()        # ONE lock for loading + inference
        self._queue_lock = threading.Lock()
        self._waiting = 0
        self._service: Any = None
        self._ocr: Any = None
        self._megaloc: Any = None
        self._engines: "OrderedDict[str, Any]" = OrderedDict()
        self._checksum_status: Dict[str, str] = {}
        self.selections = SelectionStore(settings.selection_ttl_s, settings.selection_max_entries)

    # ---------------------------------------------------------------- catalog
    def catalog(self) -> Dict[str, bool]:
        try:
            return {str(r["region_id"]).lower(): bool(r["ready"]) for r in self._region_catalog(self.settings)}
        except Exception:
            return {}

    def loaded_regions(self) -> List[str]:
        return list(self._engines.keys())

    # ---------------------------------------------------------------- loading
    def _ensure_service_locked(self) -> None:
        if self._service is not None:
            return
        try:
            self._service = self._service_factory(self.settings)
            self._ocr = self._ocr_factory(self.settings)
            self._checksum_status["national"] = "VERIFIED" if self.settings.verify_checksums else "NOT_VERIFIED"
        except Exception as exc:
            self._checksum_status["national"] = f"FAILED: {type(exc).__name__}"
            raise ApiError(503, "BACKBONE_LOAD_FAILED", "Không nạp được mô hình nền. Kiểm tra trọng số/checksum.") from exc

    def _ensure_region_locked(self, region_id: str) -> None:
        self._ensure_service_locked()
        if region_id in self._engines:
            self._engines.move_to_end(region_id)
            return
        if not self.catalog().get(region_id, False):
            raise ApiError(503, "REGION_NOT_READY", f"Region pack '{region_id}' chưa sẵn sàng trên máy chủ.")
        # Memory Guard: evict least-recently-used packs BEFORE allocating a new one
        while len(self._engines) >= self.settings.max_loaded_regions:
            old_id, _old = self._engines.popitem(last=False)
            del _old
            self._checksum_status[old_id] = "UNLOADED_LRU"
            gc.collect()
        try:
            if self._megaloc is None:
                self._megaloc = self._megaloc_factory(self.settings, self._service)
            eng = self._engine_factory(region_id, self.settings, self._service, self._ocr, self._megaloc)
        except Exception as exc:
            self._checksum_status[region_id] = f"FAILED: {type(exc).__name__}"
            gc.collect()
            raise ApiError(503, "REGION_LOAD_FAILED", f"Không nạp được region pack '{region_id}'.") from exc
        self._engines[region_id] = eng
        self._checksum_status[region_id] = "VERIFIED" if self.settings.verify_checksums else "NOT_VERIFIED"

    def preload(self, region_ids: List[str]) -> None:
        with self._heavy_lock:
            for rid in region_ids:
                if rid == "national":
                    self._ensure_service_locked()
                elif rid in ROUTABLE_REGIONS:
                    self._ensure_region_locked(rid)

    # -------------------------------------------------------------- inference
    def _targets_for(self, region_id: str) -> List[str]:
        if region_id == "national":
            return []
        if region_id == "auto":
            ready = [r for r in ROUTABLE_REGIONS if self.catalog().get(r, False)]
            if len(ready) > self.settings.max_loaded_regions:
                raise ApiError(
                    422,
                    "AUTO_ROUTING_UNAVAILABLE",
                    "Chế độ 'auto' cần nạp đồng thời "
                    f"{len(ready)} vùng nhưng máy chủ giới hạn VIVUPLAN_MAX_LOADED_REGIONS="
                    f"{self.settings.max_loaded_regions}. Hãy truyền region_id cụ thể (hcmc|lamdong|national).",
                )
            return ready
        return [region_id]

    def recognize(
        self,
        image: Image.Image,
        region_id: str,
        category_filter: Optional[str],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        targets = self._targets_for(region_id)
        with self._queue_lock:
            if self._waiting >= self.settings.max_queue:
                raise ApiError(503, "SERVER_BUSY", "Máy chủ đang xử lý nhiều ảnh, vui lòng thử lại sau vài giây.")
            self._waiting += 1
        try:
            with self._heavy_lock:
                for rid in targets:
                    self._ensure_region_locked(rid)
                self._ensure_service_locked()
                engines = {rid: self._engines[rid] for rid in targets}
                router = self._router_factory(self._service, engines, self._ocr, self._megaloc, self.settings.enable_ocr)
                raw = router.predict_pil(
                    image,
                    region_id=region_id,
                    top_k=max(1, min(5, int(top_k))),
                    skip_ood_guard=False,
                    category_filter=None if category_filter in (None, "", "all") else category_filter,
                )
        finally:
            with self._queue_lock:
                self._waiting -= 1
        raw = dict(raw or {})
        raw.setdefault("request_id", str(uuid.uuid4()))
        return raw

    # ----------------------------------------------------------------- health
    def health(self) -> Dict[str, Any]:
        cat = self.catalog()
        regions: Dict[str, Dict[str, Any]] = {}
        for rid in ROUTABLE_REGIONS:
            regions[rid] = {
                "region_id": rid,
                "configured": rid in cat,
                "artifacts_ready": bool(cat.get(rid, False)),
                "loaded": rid in self._engines,
                "checksum_status": self._checksum_status.get(rid, "NOT_LOADED_YET"),
            }
        regions["national"] = {
            "region_id": "national",
            "configured": True,
            "artifacts_ready": True,
            "loaded": self._service is not None,
            "checksum_status": self._checksum_status.get("national", "NOT_LOADED_YET"),
        }
        try:
            mem = self._memory_probe() or {}
        except Exception:
            mem = {}
        failed = any(str(v.get("checksum_status", "")).startswith("FAILED") for v in regions.values())
        ready_any = any(v["artifacts_ready"] for k, v in regions.items() if k != "national")
        return {
            "status": "degraded" if failed or not ready_any else "ok",
            "ready": ready_any and not failed,
            "default_region": self.settings.default_region,
            "max_loaded_regions": self.settings.max_loaded_regions,
            "loaded_regions": self.loaded_regions(),
            "regions": regions,
            "rss_mb": mem.get("rss_mb"),
            "peak_rss_mb": mem.get("peak_rss_mb"),
            "inference_busy": self._heavy_lock.locked(),
            "queue_waiting": self._waiting,
            "verify_checksums": self.settings.verify_checksums,
        }
