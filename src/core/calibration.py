# ==============================================================================
# MODULE: Confidence Calibration & Match Mode Classifier
# RESPONSIBILITY: Convert raw hybrid scores into calibrated accuracy (%) & OOD gate
# ==============================================================================

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class CalibrationParams:
    """Tham số Platt/Logistic Calibration cho thang % chính xác."""
    alpha: float = 8.5      # Trọng số cho điểm hợp nhất Top-1 (S1)
    beta: float = 4.0       # Trọng số cho margin giữa Top-1 và ứng viên khác cụm
    gamma: float = -4.2     # Độ lệch (bias)
    tau_ood: float = 0.28   # Ngưỡng từ chối OOD (ngoài vùng / ảnh không liên quan)
    brand_margin_min: float = 0.06  # Ngưỡng chênh lệch tối thiểu để chốt 1 chi nhánh chuỗi

    @classmethod
    def from_json(cls, path: str) -> "CalibrationParams":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            alpha=float(data.get("alpha", cls.alpha)),
            beta=float(data.get("beta", cls.beta)),
            gamma=float(data.get("gamma", cls.gamma)),
            tau_ood=float(data.get("tau_ood", cls.tau_ood)),
            brand_margin_min=float(data.get("brand_margin_min", cls.brand_margin_min)),
        )

    def to_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, ensure_ascii=False, indent=2)


class ConfidenceCalibrator:
    """Hiệu chuẩn điểm số hybrid thành % xác suất trung thực và phân loại chế độ khớp."""

    def __init__(self, params: Optional[CalibrationParams] = None):
        self.params = params or CalibrationParams()

    def calibrate_score(self, top1_score: float, margin: float) -> float:
        """
        Trả về % chính xác đã hiệu chuẩn (0.0 -> 99.5).
        Nếu dưới ngưỡng tau_ood, kìm xác suất dưới 24.9% để kích hoạt cảnh báo OOD.
        """
        if top1_score < self.params.tau_ood:
            # Map tuyến tính [0, tau_ood) -> [1.0, 24.5]%
            ratio = max(0.0, top1_score / max(self.params.tau_ood, 1e-6))
            return round(min(24.5, 1.0 + ratio * 23.5), 1)

        z = self.params.alpha * top1_score + self.params.beta * margin + self.params.gamma
        z = max(-20.0, min(20.0, z))
        prob = 1.0 / (1.0 + math.exp(-z))
        return round(min(99.5, max(25.0, prob * 100.0)), 1)

    def classify_match_mode(
        self,
        candidates: List[Dict],
        has_address_cue: bool = False,
    ) -> str:
        """
        Phân loại trạng thái nhận diện:
        - LOW_CONFIDENCE_OOD: Dưới ngưỡng OOD
        - BRAND_MULTI_BRANCH: Nhận diện đúng chuỗi (Phê La/Highlands/Phúc Long) nhưng nhiều chi nhánh ngang điểm
        - EXACT_POI: Khớp rõ 1 địa điểm cụ thể
        - AREA_ESTIMATE: Chỉ ước lượng được khu vực / cụm lân cận
        """
        if not candidates:
            return "LOW_CONFIDENCE_OOD"

        top1 = candidates[0]
        top1_score = float(top1.get("fused_score", 0.0))
        if top1_score < self.params.tau_ood:
            return "LOW_CONFIDENCE_OOD"

        brand = (top1.get("brand_code") or "NONE").upper()
        if brand != "NONE" and len(candidates) > 1 and not has_address_cue:
            same_brand_close = [
                c for c in candidates[1:]
                if (c.get("brand_code") or "NONE").upper() == brand
                and (top1_score - float(c.get("fused_score", 0.0))) < self.params.brand_margin_min
            ]
            if same_brand_close:
                return "BRAND_MULTI_BRANCH"

        if top1_score >= 0.45:
            return "EXACT_POI"
        return "AREA_ESTIMATE"
