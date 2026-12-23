# ==============================================================================
# MODULE: VietnamPOIRetrievalService V2 (P4-09)
# RESPONSIBILITY: Single-image, pixel-only, offline full-catalog POI retrieval (A0/T/A/B)
# ==============================================================================

import os
import uuid
from typing import Any, Dict, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image

from src.core.image_encoder import StandaloneImageEncoder
from src.core.image_input import (
    InvalidImageError,
    decode_image_bytes,
    preprocess_for_places365,
    strip_pil_metadata,
)
from src.core.scene_classifier import get_scene_classifier
from src.retrieval.abstention_policy import apply_abstention_policy
from src.retrieval.catalog_index import CatalogIndexBundle
from src.retrieval.image_to_poi import (
    compute_full_catalog_scores,
    extract_diagnostic_top_k,
)
from src.retrieval.ood_guard import OODGuard2A
from src.retrieval.scene_fusion import VALID_VARIANTS, fuse_and_rank, load_ranking_config
from src.retrieval.scene_mapping import SceneCategoryMapper


class VietnamPOIRetrievalService:
    """
    Zero-shot Image-to-POI retrieval over Catalog V2 (26,353 active POIs).
    Strictly pixel-only: no OCR, EXIF, district hint, filename, or image gallery.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        catalog_version: str = "v2_8a77f63ed007",
        variant: str = "B",
        offline: bool = True,
        device: Optional[str] = None,
        verify_checksums: bool = True,
        chunk_size: Optional[int] = None,
        enable_ood_guard_2a: bool = True,
    ):
        self.root_dir = root_dir or os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        self.catalog_version = catalog_version
        self.variant = variant.upper()
        if self.variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported variant: {variant!r}")
        self.offline = offline
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.chunk_size = chunk_size
        self.enable_ood_guard_2a = enable_ood_guard_2a

        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        catalog_dir = os.path.join(self.root_dir, "data", "poi_v2", catalog_version)
        self.index = CatalogIndexBundle(
            catalog_dir=catalog_dir,
            device=self.device,
            verify_checksums=verify_checksums,
        )

        mlp_weights = os.path.join(self.root_dir, "weights", "image_encoder_mlp_weights.pth")
        clip_model_name = self.index.manifest.get("clip_model_name", "openai/clip-vit-large-patch14")
        self.image_encoder = StandaloneImageEncoder(
            model_name=clip_model_name,
            mlp_weights_path=mlp_weights,
            device=self.device,
            offline=offline,
            require_pretrained_mlp=True,
        )
        self.image_encoder.eval()

        places_dir = os.path.join(self.root_dir, "weights", "places365")
        cfg_dir = os.path.join(self.root_dir, "configs", "places365")
        self.scene_classifier = get_scene_classifier(
            weights_path=os.path.join(places_dir, "resnet18_places365_state_dict.pt"),
            labels_path=os.path.join(places_dir, "categories_places365.txt"),
            manifest_path=os.path.join(places_dir, "model_manifest.json"),
            device=self.device,
        )
        self.scene_mapper = SceneCategoryMapper(
            map_path=os.path.join(cfg_dir, "scene_category_map.json"),
            labels=self.scene_classifier.labels,
            taxonomy_path=os.path.join(cfg_dir, "poi_taxonomy.json"),
        )
        self.mapped_scene_indices = self.scene_mapper.mapped_scene_indices(self.scene_classifier.labels)
        self.ranking_cfg = load_ranking_config(os.path.join(cfg_dir, "ranking_config.json"))
        self.ood_guard: Optional[OODGuard2A] = None
        ood_cfg_path = os.path.join(cfg_dir, "ood_guard_config.json")
        if enable_ood_guard_2a and os.path.exists(ood_cfg_path):
            self.ood_guard = OODGuard2A(
                clip_model=self.image_encoder.CLIP,
                clip_model_name=clip_model_name,
                catalog_dir=catalog_dir,
                config_path=ood_cfg_path,
                device=self.device,
                offline=offline,
                verify_checksums=verify_checksums,
            )

    def predict_pil(
        self,
        clean_rgb_image: Image.Image,
        top_k: int = 5,
        variant: Optional[str] = None,
        include_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        active_variant = (variant or self.variant).upper()
        if active_variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported variant: {active_variant!r}")

        img = strip_pil_metadata(clean_rgb_image)
        pixel_values = self.image_encoder.preprocess_image(img)

        with torch.inference_mode():
            z_clip, z_geo_raw = self.image_encoder.encode_dual(pixel_values)
            z_geo = F.normalize(z_geo_raw.float(), p=2, dim=-1)
            text_t, geo_t = compute_full_catalog_scores(
                z_clip=z_clip,
                z_geo=z_geo,
                text_matrix=self.index.text_matrix,
                geo_matrix=self.index.geo_matrix,
                chunk_size=self.chunk_size,
            )

        text_scores = text_t.detach().cpu().tolist()
        geo_scores = geo_t.detach().cpu().tolist()

        scene_result = None
        scene_compat = None
        scene_categories = []
        if active_variant == "B" or self.ood_guard is not None:
            scene_tensor = preprocess_for_places365(img)
            scene_result = self.scene_classifier.predict_tensor(
                scene_tensor,
                top_k=3,
                mapped_indices=self.mapped_scene_indices,
            )
            if scene_result["status"] == "AVAILABLE":
                if active_variant == "B":
                    scene_compat = self.scene_mapper.compute_compatibility(
                        scene_result["probs"], self.scene_classifier.labels
                    )
                scene_categories = scene_result["top_scenes"]
            elif scene_result["status"] == "UNCERTAIN":
                scene_compat = {"informative": False, "scores": {}}
                scene_categories = scene_result["top_scenes"]

        ood_result = None
        if self.ood_guard is not None:
            ood_result = self.ood_guard.evaluate(
                z_clip=z_clip,
                z_geo=z_geo,
                cat_text_max=float(text_t.max().item()) if len(text_t) else 0.0,
                cat_geo_max=float(geo_t.max().item()) if len(geo_t) else 0.0,
                scene_result=scene_result,
            )

        fusion_out = fuse_and_rank(
            records=self.index.records,
            poi_ids=self.index.poi_ids,
            geo_scores=geo_scores,
            text_scores=text_scores,
            variant=active_variant,
            scene_result=scene_result,
            scene_compat=scene_compat,
            rrf_k=int(self.ranking_cfg.get("rrf_k", 60)),
            w_geo=float(self.ranking_cfg.get("w_geo", 0.5)),
            w_text=float(self.ranking_cfg.get("w_text", 0.5)),
            alpha=float(self.ranking_cfg.get("places365_alpha", 0.15)),
            neutral_categories=set(self.ranking_cfg.get("neutral_categories", ["unknown", "other"])),
            top_n=100 if include_diagnostics else max(1, min(int(top_k), 5)),
        )

        decision = apply_abstention_policy(
            fusion_out=fusion_out,
            geo_scores=geo_scores,
            text_scores=text_scores,
            ranking_cfg=self.ranking_cfg,
            top_k=top_k,
            scene_categories=scene_categories,
            ood_guard_result=ood_result,
        )

        response = {
            "request_id": str(uuid.uuid4()),
            "status": decision["status"],
            "scope": "vietnam_poi_v2",
            "catalog_version": self.index.catalog_version,
            "catalog_count": self.index.catalog_count,
            "model_variant": active_variant,
            "alpha_effective": fusion_out["alpha_effective"],
            "scene_categories": decision["scene_categories"],
            "candidates": decision["candidates"],
            "expected_error_meters": decision["expected_error_meters"],
            "warnings": decision["warnings"],
        }
        if include_diagnostics:
            response["diagnostics"] = {
                "geo_top100": extract_diagnostic_top_k(geo_scores, self.index.poi_ids, k=100),
                "text_top100": extract_diagnostic_top_k(text_scores, self.index.poi_ids, k=100),
                "full_ranked_ids": [r["poi_id"] for r in fusion_out["ranked"]],
            }
        return response

    def predict_bytes(
        self,
        raw_bytes: bytes,
        top_k: int = 5,
        variant: Optional[str] = None,
        include_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        clean_img = decode_image_bytes(raw_bytes)
        return self.predict_pil(
            clean_img,
            top_k=top_k,
            variant=variant,
            include_diagnostics=include_diagnostics,
        )

    def predict(
        self,
        image_input: Union[bytes, str, Image.Image],
        top_k: int = 5,
        variant: Optional[str] = None,
        include_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        if isinstance(image_input, (bytes, bytearray)):
            return self.predict_bytes(
                bytes(image_input),
                top_k=top_k,
                variant=variant,
                include_diagnostics=include_diagnostics,
            )
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image not found: {image_input}")
            with open(image_input, "rb") as f:
                raw_bytes = f.read()
            return self.predict_bytes(
                raw_bytes,
                top_k=top_k,
                variant=variant,
                include_diagnostics=include_diagnostics,
            )
        if isinstance(image_input, Image.Image):
            return self.predict_pil(
                image_input,
                top_k=top_k,
                variant=variant,
                include_diagnostics=include_diagnostics,
            )
        raise InvalidImageError("UNSUPPORTED_INPUT", f"Unsupported image input type: {type(image_input).__name__}")
