# ==============================================================================
# MODULE: Production API settings (environment driven, 12-factor style)
# ==============================================================================

import os
from dataclasses import dataclass, field
from typing import Tuple

VALID_REGION_IDS: Tuple[str, ...] = ("auto", "hcmc", "lamdong", "national")
VALID_CATEGORY_FILTERS: Tuple[str, ...] = ("all", "landmark", "cafe", "lodging")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(str(os.environ.get(name, default)).strip())
    except ValueError:
        v = default
    return max(lo, min(hi, v))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_csv(name: str) -> Tuple[str, ...]:
    return tuple(x.strip().lower() for x in str(os.environ.get(name, "")).split(",") if x.strip())


@dataclass(frozen=True)
class ApiSettings:
    root_dir: str = ROOT_DIR
    default_region: str = "auto"
    max_loaded_regions: int = 2
    max_upload_bytes: int = 10 * 1024 * 1024
    max_queue: int = 8
    preload_regions: Tuple[str, ...] = field(default_factory=tuple)
    enable_ocr: bool = True
    verify_checksums: bool = True
    selection_ttl_s: int = 1800
    selection_max_entries: int = 2000
    api_key: str = ""

    @classmethod
    def from_env(cls) -> "ApiSettings":
        default_region = str(os.environ.get("VIVUPLAN_DEFAULT_REGION", "auto")).strip().lower()
        if default_region not in VALID_REGION_IDS:
            default_region = "auto"
        return cls(
            root_dir=os.environ.get("VIVUPLAN_ROOT_DIR", ROOT_DIR),
            default_region=default_region,
            max_loaded_regions=_env_int("VIVUPLAN_MAX_LOADED_REGIONS", 2, 1, 4),
            max_upload_bytes=_env_int("VIVUPLAN_MAX_UPLOAD_MB", 10, 1, 25) * 1024 * 1024,
            max_queue=_env_int("VIVUPLAN_MAX_QUEUE", 8, 1, 64),
            preload_regions=tuple(r for r in _env_csv("VIVUPLAN_PRELOAD_REGIONS") if r in VALID_REGION_IDS),
            enable_ocr=_env_bool("VIVUPLAN_ENABLE_OCR", True),
            verify_checksums=_env_bool("VIVUPLAN_VERIFY_CHECKSUMS", True),
            selection_ttl_s=_env_int("VIVUPLAN_SELECTION_TTL_S", 1800, 60, 86400),
            api_key=str(os.environ.get("VIVUPLAN_API_KEY", "")).strip(),
        )
