# ==============================================================================
# MODULE: Places365 Scene-to-POI-Taxonomy Compatibility Mapper (P3-05)
# RESPONSIBILITY: Map 365 scene probabilities to soft POI category compatibility [0, 1]
# ==============================================================================

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


class SceneCategoryMapper:
    """
    Loads versioned scene_category_map.json and validates 365/365 coverage.
    Computes bounded category compatibility C_i = sum_s P(s|img) * M[s, category_i]
    without renormalizing over mapped classes only.
    """

    def __init__(
        self,
        map_path: Optional[str] = None,
        labels: Optional[Sequence[str]] = None,
        taxonomy_path: Optional[str] = None,
        min_mapped_mass: float = 0.08,
    ):
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.map_path = map_path or os.path.join(root_dir, "configs", "places365", "scene_category_map.json")
        self.taxonomy_path = taxonomy_path or os.path.join(root_dir, "configs", "places365", "poi_taxonomy.json")
        self.min_mapped_mass = min_mapped_mass

        with open(self.map_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.mapping_version: str = cfg["mapping_version"]
        self.scene_rules: Dict[str, Dict[str, Any]] = cfg["scenes"]

        with open(self.taxonomy_path, "r", encoding="utf-8") as f:
            tax = json.load(f)
        valid_cats = set()
        for grp_cats in tax["parent_groups"].values():
            valid_cats.update(grp_cats)
        self.valid_categories = valid_cats

        if labels is not None:
            self.validate_against_labels(labels)

    def validate_against_labels(self, labels: Sequence[str]) -> None:
        if len(labels) != 365:
            raise ValueError(f"Expected 365 labels, got {len(labels)}")
        missing = set(labels) - set(self.scene_rules.keys())
        extra = set(self.scene_rules.keys()) - set(labels)
        if missing or extra:
            raise ValueError(
                f"Scene map coverage mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}"
            )
        for scene_label, rule in self.scene_rules.items():
            if not isinstance(rule.get("mapped"), bool):
                raise ValueError(f"Missing boolean 'mapped' flag for scene {scene_label!r}")
            targets = rule.get("targets") or {}
            if not rule["mapped"] and targets:
                raise ValueError(f"Unmapped scene {scene_label!r} must have empty targets.")
            for cat, w in targets.items():
                if cat not in self.valid_categories:
                    raise ValueError(
                        f"Scene {scene_label!r} references unknown taxonomy category {cat!r}"
                    )
                if not (0.0 <= float(w) <= 1.0):
                    raise ValueError(
                        f"Weight out of [0, 1] for ({scene_label!r}, {cat!r}): {w}"
                    )

    def mapped_scene_indices(self, labels: Sequence[str]) -> List[int]:
        return [
            idx for idx, lbl in enumerate(labels)
            if self.scene_rules.get(lbl, {}).get("mapped", False)
        ]

    def compute_compatibility(
        self,
        probs: Optional[torch.Tensor],
        labels: Sequence[str],
    ) -> Dict[str, Any]:
        """
        Compute bounded soft compatibility scores per POI category.
        Returns informative=False when probs is None or mapped_mass < min_mapped_mass.
        """
        if probs is None:
            return {
                "informative": False,
                "mapped_mass": 0.0,
                "scores": {},
            }

        if probs.ndim != 1 or probs.shape[0] != len(labels):
            raise ValueError(
                f"Expected 1D probs tensor of length {len(labels)}, got {tuple(probs.shape)}"
            )

        probs_list = probs.detach().cpu().tolist()
        cat_scores: Dict[str, float] = {c: 0.0 for c in self.valid_categories}
        mapped_mass = 0.0

        for idx, lbl in enumerate(labels):
            p = float(probs_list[idx])
            rule = self.scene_rules[lbl]
            if not rule["mapped"]:
                continue
            mapped_mass += p
            for cat, w in rule.get("targets", {}).items():
                cat_scores[cat] += p * float(w)

        # Clamp numerically into [0.0, 1.0]; never renormalize by mapped_mass
        for cat in cat_scores:
            cat_scores[cat] = round(min(1.0, max(0.0, cat_scores[cat])), 6)

        informative = mapped_mass >= self.min_mapped_mass
        return {
            "informative": informative,
            "mapped_mass": round(mapped_mass, 6),
            "scores": cat_scores,
        }
