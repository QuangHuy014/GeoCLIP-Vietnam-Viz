# ==============================================================================
# MODULE: Stage 1 Pilot Benchmark & Quality Gate Checker
# RESPONSIBILITY: Evaluate Top-1/Top-5, Acc@50m/200m/1km/5km, Brand Acc, ECE & OOD
# ==============================================================================

from typing import Dict, List, Optional
import torch

from src.gis.distance_metrics import (
    compute_calibration_ece,
    compute_urban_accuracy_metrics,
)
from src.retrieval.hybrid_retriever import HybridPOIRetriever


QUALITY_GATE_1_TARGETS = {
    "top1_poi_acc_min": 75.0,
    "top5_poi_acc_min": 90.0,
    "acc_50m_min": 70.0,
    "acc_200m_min": 85.0,
    "brand_acc_min": 92.0,
    "ece_max": 5.0,
    "ood_rejection_min": 90.0,
}


def evaluate_pilot_cases(
    retriever: HybridPOIRetriever,
    cases: List[Dict],
) -> Dict:
    """
    Chạy benchmark trên tập Golden Eval Set cho Quận Pilot.
    Mỗi case gồm:
      - ocr_text (optional), image_embedding (optional), geo_embedding (optional), hint_district (optional)
      - is_ood: bool
      - expected_poi_id (nếu not is_ood), expected_lat, expected_lon, expected_brand (optional)
    """
    in_domain_targets = []
    in_domain_preds = []
    top1_hits = 0
    top5_hits = 0
    brand_total = 0
    brand_hits = 0
    confidences = []
    correctness = []
    ood_total = 0
    ood_rejected = 0

    for c in cases:
        res = retriever.retrieve(
            image_embedding=c.get("image_embedding"),
            ocr_text=c.get("ocr_text"),
            geo_embedding=c.get("geo_embedding"),
            hint_district=c.get("hint_district"),
            top_k=5,
        )
        preds = res["predictions"]
        top1 = preds[0] if preds else None

        if c.get("is_ood", False):
            ood_total += 1
            if res["match_mode"] == "LOW_CONFIDENCE_OOD" or res["calibrated_confidence_percent"] < 25.0:
                ood_rejected += 1
            continue

        gt_lat = float(c["expected_lat"])
        gt_lon = float(c["expected_lon"])
        in_domain_targets.append((gt_lat, gt_lon))
        if top1:
            in_domain_preds.append((float(top1["lat"]), float(top1["lon"])))
            is_hit = top1["poi_id"] == c.get("expected_poi_id")
            if is_hit:
                top1_hits += 1
            if any(p["poi_id"] == c.get("expected_poi_id") for p in preds):
                top5_hits += 1
            confidences.append(float(res["calibrated_confidence_percent"]))
            correctness.append(is_hit)
        else:
            in_domain_preds.append((0.0, 0.0))
            confidences.append(0.0)
            correctness.append(False)

        exp_brand = (c.get("expected_brand") or "NONE").upper()
        if exp_brand != "NONE":
            brand_total += 1
            if top1 and (top1.get("brand_code") or "NONE").upper() == exp_brand:
                brand_hits += 1

    n_in = len(in_domain_targets)
    urban_metrics = (
        compute_urban_accuracy_metrics(in_domain_targets, in_domain_preds)
        if n_in > 0
        else {}
    )
    ece = compute_calibration_ece(confidences, correctness) if confidences else 0.0

    summary = {
        "in_domain_cases": n_in,
        "ood_cases": ood_total,
        "top1_poi_acc": round((top1_hits / n_in) * 100.0, 2) if n_in else 0.0,
        "top5_poi_acc": round((top5_hits / n_in) * 100.0, 2) if n_in else 0.0,
        "brand_acc": round((brand_hits / brand_total) * 100.0, 2) if brand_total else 100.0,
        "ood_rejection_rate": round((ood_rejected / ood_total) * 100.0, 2) if ood_total else 100.0,
        "ece_percent": ece,
        "urban_metrics": urban_metrics,
    }
    summary["gate_1_passed"] = (
        summary["top1_poi_acc"] >= QUALITY_GATE_1_TARGETS["top1_poi_acc_min"]
        and summary["top5_poi_acc"] >= QUALITY_GATE_1_TARGETS["top5_poi_acc_min"]
        and urban_metrics.get("Acc@50m", 0.0) >= QUALITY_GATE_1_TARGETS["acc_50m_min"]
        and urban_metrics.get("Acc@200m", 0.0) >= QUALITY_GATE_1_TARGETS["acc_200m_min"]
        and summary["brand_acc"] >= QUALITY_GATE_1_TARGETS["brand_acc_min"]
        and summary["ece_percent"] <= QUALITY_GATE_1_TARGETS["ece_max"]
        and summary["ood_rejection_rate"] >= QUALITY_GATE_1_TARGETS["ood_rejection_min"]
    )
    return summary
