# ==============================================================================
# MODULE: Region Pack Configuration Loader (LD-0 Multi-Region Architecture)
# RESPONSIBILITY: Load and resolve region configs (HCMC, Lam Dong, future
#                 provinces) so Localizer / V3 Engine / Address Formatter stay
#                 parameterized without duplicating code.
# ==============================================================================

import json
import os
from typing import Any, Dict, List, Optional, Union


def get_region_config_path(root_dir: str, region_id: str) -> str:
    return os.path.join(root_dir, "configs", "regions", f"{str(region_id).strip().lower()}.json")


def load_region_config(
    region_config: Union[str, Dict[str, Any]],
    root_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load a region pack config from either:
      - a dict already parsed,
      - a file path to JSON, or
      - a region_id ('hcmc', 'lamdong') resolved under `<root_dir>/configs/regions/`.
    """
    if isinstance(region_config, dict):
        return dict(region_config)

    cand = str(region_config or "").strip()
    if not cand:
        raise ValueError("region_config cannot be empty")

    if os.path.exists(cand):
        path = cand
    elif root_dir and os.path.exists(get_region_config_path(root_dir, cand)):
        path = get_region_config_path(root_dir, cand)
    elif root_dir and os.path.exists(os.path.join(root_dir, cand)):
        path = os.path.join(root_dir, cand)
    else:
        raise FileNotFoundError(f"Region config not found for '{cand}' (root_dir={root_dir})")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_region_paths(root_dir: str, region_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve all relative data/weights paths in a region config against `root_dir`."""
    paths_cfg = region_cfg.get("paths") or {}
    out: Dict[str, Any] = {}
    for k, rel in paths_cfg.items():
        if not rel:
            out[k] = None
        elif os.path.isabs(rel):
            out[k] = rel
        else:
            out[k] = os.path.join(root_dir, rel)
    out["artifacts_filenames"] = dict(region_cfg.get("artifacts_filenames") or {})
    return out


V5_ENGINE = "poi_retrieval_v5"


def region_engine_kind(cfg: Dict[str, Any]) -> str:
    """'poi_retrieval_v5' (Lâm Đồng V5 POI retrieval) or 'v3' (RegionalV3Engine, default)."""
    return str((cfg or {}).get("engine") or "v3")


def v5_weights_dir(root_dir: str, cfg: Dict[str, Any]) -> str:
    rel = (cfg or {}).get("v5_weights_dir") or os.path.join("weights", f"{cfg.get('region_id', 'region')}_v5")
    return rel if os.path.isabs(rel) else os.path.join(root_dir, rel)


def list_configured_regions(root_dir: str) -> List[Dict[str, Any]]:
    """Return metadata & readiness status for every region pack in configs/regions/."""
    reg_dir = os.path.join(root_dir, "configs", "regions")
    if not os.path.isdir(reg_dir):
        return []
    out: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(reg_dir)):
        if not fname.endswith(".json"):
            continue
        cfg = load_region_config(os.path.join(reg_dir, fname))
        paths = resolve_region_paths(root_dir, cfg)
        af = paths["artifacts_filenames"]
        gc_dir = paths.get("geoclip_weights_dir") or ""
        v3_dir = paths.get("v3_weights_dir") or ""
        geoclip_ready = bool(gc_dir and os.path.exists(os.path.join(gc_dir, af.get("geoclip_manifest", "model_manifest.json"))))
        v3_ready = bool(v3_dir and os.path.exists(os.path.join(v3_dir, af.get("v3_manifest", "megaloc_v3_manifest.json"))))
        engine = region_engine_kind(cfg)
        v5_ready = bool(engine == V5_ENGINE and os.path.exists(os.path.join(v5_weights_dir(root_dir, cfg), "v5_runtime_manifest.json")))
        out.append({
            "region_id": cfg["region_id"],
            "region_name": cfg.get("region_name") or cfg["region_id"],
            "province_name": cfg.get("province_name") or "",
            "engine": engine,
            "geoclip_ready": geoclip_ready,
            "v3_ready": v3_ready,
            "v5_ready": v5_ready,
            "ready": v5_ready if engine == V5_ENGINE else bool(geoclip_ready and v3_ready),
            "config": cfg,
            "paths": paths,
        })
    return out
