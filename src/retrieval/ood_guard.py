# ==============================================================================
# MODULE: OOD Guard 2A (Multi-Signal Non-Place & Outside-Vietnam Detector)
# RESPONSIBILITY: Combine CLIP negative prompts, Places365 unmapped mass, Global GeoCLIP
# ==============================================================================

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoProcessor

from src.retrieval.poi_text_index import extract_projected_text_features


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class OODGuard2A:
    """
    Zero-cost offline OOD guard combining:
      1) CLIP negative non-place prompts vs Vietnam place anchors
      2) Places365 mapped_mass (unmapped scene detection)
      3) GeoCLIP Global 100K check (detects foreign landmarks far outside Vietnam)
    """

    def __init__(
        self,
        clip_model: Any,
        clip_model_name: str,
        catalog_dir: str,
        config_path: str,
        device: str = "cpu",
        offline: bool = True,
        verify_checksums: bool = True,
    ):
        self.device = device
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.thresholds = self.cfg["thresholds"]
        self.bounds = self.cfg["vietnam_bounds"]

        proc = AutoProcessor.from_pretrained(clip_model_name, local_files_only=offline)
        neg_prompts = self.cfg["negative_prompts"]
        pos_prompts = self.cfg["positive_anchor_prompts"]
        with torch.inference_mode():
            nt = proc.tokenizer(neg_prompts, padding=True, truncation=True, return_tensors="pt")
            self.neg_vecs = extract_projected_text_features(
                clip_model, nt["input_ids"].to(device), nt["attention_mask"].to(device)
            )
            pt = proc.tokenizer(pos_prompts, padding=True, truncation=True, return_tensors="pt")
            self.pos_vecs = extract_projected_text_features(
                clip_model, pt["input_ids"].to(device), pt["attention_mask"].to(device)
            )

        self.global_matrix: Optional[torch.Tensor] = None
        self.global_coords: Optional[np.ndarray] = None
        g_manifest_path = os.path.join(catalog_dir, "global_geo_manifest.json")
        g_ref_path = os.path.join(catalog_dir, "global_geo_ref.npy")
        g_coords_path = os.path.join(catalog_dir, "global_geo_coords.npy")
        if os.path.exists(g_manifest_path) and os.path.exists(g_ref_path) and os.path.exists(g_coords_path):
            with open(g_manifest_path, "r", encoding="utf-8") as f:
                gm = json.load(f)
            if verify_checksums:
                exp = gm.get("artifacts", {})
                if exp.get("global_geo_ref.npy") != _sha256_file(g_ref_path):
                    raise RuntimeError("global_geo_ref.npy SHA256 mismatch")
                if exp.get("global_geo_coords.npy") != _sha256_file(g_coords_path):
                    raise RuntimeError("global_geo_coords.npy SHA256 mismatch")
            ref_arr = np.load(g_ref_path, allow_pickle=False)
            coords_arr = np.load(g_coords_path, allow_pickle=False)
            self.global_matrix = torch.from_numpy(ref_arr).to(device)
            self.global_coords = coords_arr

    def evaluate(
        self,
        z_clip: torch.Tensor,
        z_geo: torch.Tensor,
        cat_text_max: float,
        cat_geo_max: float,
        scene_result: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        reasons: List[str] = []
        with torch.inference_mode():
            zc = z_clip.reshape(1, -1).to(self.device, dtype=torch.float32)
            neg_max = float((zc @ self.neg_vecs.T).max().item())
            pos_max = float((zc @ self.pos_vecs.T).max().item())

            out_vn_top5 = 0
            global_geo_max = None
            if self.global_matrix is not None and self.global_coords is not None:
                zg = z_geo.reshape(-1).to(self.device, dtype=torch.float32)
                g_scores = torch.matmul(self.global_matrix, zg)
                top5 = torch.topk(g_scores, k=min(5, len(g_scores)))
                global_geo_max = float(top5.values[0].item())
                lat_min, lat_max = float(self.bounds["lat_min"]), float(self.bounds["lat_max"])
                lon_min, lon_max = float(self.bounds["lon_min"]), float(self.bounds["lon_max"])
                for idx in top5.indices.tolist():
                    lat_v = float(self.global_coords[idx, 0])
                    lon_v = float(self.global_coords[idx, 1])
                    if not (lat_min <= lat_v <= lat_max and lon_min <= lon_v <= lon_max):
                        out_vn_top5 += 1

        mapped_mass = None
        scene_status = "UNAVAILABLE"
        if scene_result:
            scene_status = scene_result.get("status", "UNAVAILABLE")
            mapped_mass = scene_result.get("mapped_mass")

        th = self.thresholds
        # 1) CLIP Negative OOD check (non-place objects, food closeups, animals, screenshots)
        if neg_max >= float(th["clip_neg_hard_max"]):
            reasons.append("OOD_CLIP_NEGATIVE")
        elif (
            (neg_max - pos_max) >= float(th["clip_neg_margin_min"])
            and mapped_mass is not None
            and mapped_mass < float(th["clip_neg_margin_max_mapped_mass"])
        ):
            reasons.append("OOD_CLIP_NEGATIVE_LOW_SCENE")

        # 2) Places365 unmapped scene check
        if (
            scene_status != "UNAVAILABLE"
            and mapped_mass is not None
            and mapped_mass < float(th["unmapped_scene_max_mapped_mass"])
            and cat_text_max < float(th["unmapped_scene_max_cat_text"])
        ):
            reasons.append("OOD_UNMAPPED_SCENE")

        # 3) GeoCLIP Global 100K out-of-Vietnam check (foreign landmarks)
        if (
            global_geo_max is not None
            and out_vn_top5 >= int(th["foreign_geo_min_out_vn_top5"])
            and global_geo_max >= float(th["foreign_geo_min_global_max"])
            and (global_geo_max - cat_geo_max) >= float(th["foreign_geo_min_margin_over_vn"])
        ):
            reasons.append("OOD_OUTSIDE_VIETNAM_GEO")

        return {
            "is_ood": len(reasons) > 0,
            "reasons": reasons,
            "signals": {
                "neg_max": round(neg_max, 4),
                "pos_anchor_max": round(pos_max, 4),
                "mapped_mass": round(float(mapped_mass), 4) if mapped_mass is not None else None,
                "out_vn_top5": out_vn_top5,
                "global_geo_max": round(global_geo_max, 4) if global_geo_max is not None else None,
            },
        }
