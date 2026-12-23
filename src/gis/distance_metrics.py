# ==============================================================================
# MODULE: GIS Distance Error Metrics (Đo đạc sai số khoảng cách & Chỉ số Acc@K)
# TRÁCH NHIỆM: Tính khoảng cách địa lý Geodesic / Haversine (km) & Đánh giá Acc@K
# ==============================================================================

import math
import os
import sys
from typing import List, Tuple, Dict, Union
import torch
import pandas as pd

# Thêm đường dẫn thư mục gốc vào sys.path để import khi chạy trực tiếp file
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

try:
    from geopy.distance import geodesic
    HAS_GEOPY = True
except ImportError:
    HAS_GEOPY = False

# Bán kính trung bình của Trái Đất tính theo Kilômét
EARTH_RADIUS_KM = 6371.0088

def haversine_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """
    Tính khoảng cách vòng lớn (great circle distance) giữa 2 điểm trên mặt cầu Trái Đất
    bằng công thức Haversine.
    """
    lat1, lon1 = point1
    lat2, lon2 = point2

    # Kiểm tra giới hạn tọa độ hợp lệ
    if not (-90.0 <= lat1 <= 90.0 and -90.0 <= lat2 <= 90.0):
        raise ValueError(f"Vĩ độ vượt quá khoảng hợp lệ [-90, 90]: {lat1}, {lat2}")
    if not (-180.0 <= lon1 <= 180.0 and -180.0 <= lon2 <= 180.0):
        raise ValueError(f"Kinh độ vượt quá khoảng hợp lệ [-180, 180]: {lon1}, {lon2}")

    # Đổi độ sang Radian
    lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
    lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    # Áp dụng công thức Haversine
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

    return EARTH_RADIUS_KM * c

def calculate_geodesic_distance(
    point1: Tuple[float, float],
    point2: Tuple[float, float],
    method: str = "haversine",
) -> float:
    """
    Tính khoảng cách thực tế chính xác giữa 2 tọa độ GPS tính bằng km.
    """
    if method == "geodesic" and HAS_GEOPY:
        return geodesic(point1, point2).km
    return haversine_distance(point1, point2)

def calculate_batch_haversine_distance(
    targets: Union[torch.Tensor, List[Tuple[float, float]]],
    predictions: Union[torch.Tensor, List[Tuple[float, float]]],
) -> List[float]:
    """
    Tính khoảng cách sai số (km) cho một tập hợp/mảng gồm nhiều cặp tọa độ thực tế và dự đoán.
    """
    if isinstance(targets, torch.Tensor):
        targets = targets.tolist()
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.tolist()

    if len(targets) != len(predictions):
        raise ValueError(f"Lỗi lệch kích thước: len(targets)={len(targets)} khác len(predictions)={len(predictions)}")

    distances = []
    for p1, p2 in zip(targets, predictions):
        dist = calculate_geodesic_distance((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
        distances.append(dist)

    return distances

def compute_distance_accuracy_metrics(
    targets: List[Tuple[float, float]],
    predictions: List[Tuple[float, float]],
    thresholds_km: List[int] = [1, 25, 200, 750, 2500],
) -> Dict[str, float]:
    """
    Đánh giá tỷ lệ phần trăm chính xác theo các ngưỡng bán kính khoảng cách (Acc@1km, Acc@25km, Acc@200km...).
    """
    if not targets or not predictions:
        raise ValueError("Danh sách targets và predictions không được để trống.")
    if len(targets) != len(predictions):
        raise ValueError(f"Độ dài không khớp: {len(targets)} targets vs {len(predictions)} predictions.")

    distances = calculate_batch_haversine_distance(targets, predictions)
    total_count = len(distances)

    metrics = {}
    for threshold in thresholds_km:
        correct_count = sum(1 for d in distances if d <= threshold)
        acc_pct = (correct_count / total_count) * 100.0
        metrics[f"Acc@{threshold}km"] = round(acc_pct, 2)

    mean_err = round(sum(distances) / total_count, 2)
    metrics["mean_error_km"] = mean_err
    metrics["Mean_Error_km"] = mean_err

    sorted_dists = sorted(distances)
    mid = total_count // 2
    if total_count % 2 == 0:
        median_val = (sorted_dists[mid - 1] + sorted_dists[mid]) / 2.0
    else:
        median_val = sorted_dists[mid]
    
    med_err = round(median_val, 2)
    metrics["median_error_km"] = med_err
    metrics["Median_Error_km"] = med_err

    return metrics


URBAN_THRESHOLDS_KM = [0.05, 0.2, 1.0, 5.0, 25.0]


def _format_threshold_label(threshold_km: float) -> str:
    """Format threshold in meters when < 1km (e.g. Acc@50m, Acc@200m), else km."""
    if threshold_km < 1.0:
        meters = int(round(threshold_km * 1000))
        return f"Acc@{meters}m"
    if float(threshold_km).is_integer():
        return f"Acc@{int(threshold_km)}km"
    return f"Acc@{threshold_km}km"


def compute_urban_accuracy_metrics(
    targets: List[Tuple[float, float]],
    predictions: List[Tuple[float, float]],
    thresholds_km: List[float] = None,
) -> Dict[str, float]:
    """
    Đánh giá sai số cấp Micro-POI đô thị theo các ngưỡng:
    Acc@50m (cửa hàng), Acc@200m (công viên/khu phố), Acc@1km (phường), Acc@5km (quận), Acc@25km (thành phố).
    """
    if thresholds_km is None:
        thresholds_km = list(URBAN_THRESHOLDS_KM)
    if not targets or not predictions:
        raise ValueError("Danh sách targets và predictions không được để trống.")
    if len(targets) != len(predictions):
        raise ValueError(f"Độ dài không khớp: {len(targets)} targets vs {len(predictions)} predictions.")

    distances = calculate_batch_haversine_distance(targets, predictions)
    total_count = len(distances)

    metrics: Dict[str, float] = {}
    for threshold in thresholds_km:
        correct_count = sum(1 for d in distances if d <= threshold)
        label = _format_threshold_label(threshold)
        metrics[label] = round((correct_count / total_count) * 100.0, 2)

    mean_km = sum(distances) / total_count
    sorted_dists = sorted(distances)
    mid = total_count // 2
    median_km = (
        (sorted_dists[mid - 1] + sorted_dists[mid]) / 2.0
        if total_count % 2 == 0
        else sorted_dists[mid]
    )

    metrics["mean_error_km"] = round(mean_km, 4)
    metrics["mean_error_meters"] = round(mean_km * 1000.0, 1)
    metrics["median_error_km"] = round(median_km, 4)
    metrics["median_error_meters"] = round(median_km * 1000.0, 1)
    return metrics


def classify_accuracy_tier(distance_km: float) -> str:
    """Phân loại cấp độ sai số không gian cho UI/API."""
    if distance_km <= 0.05:
        return "ACC_50M"
    if distance_km <= 0.2:
        return "ACC_200M"
    if distance_km <= 1.0:
        return "ACC_1KM"
    if distance_km <= 5.0:
        return "ACC_5KM"
    if distance_km <= 25.0:
        return "ACC_25KM"
    return "OUT_OF_RANGE"


def estimate_expected_error_radius_km(
    predictions: List[Dict],
    default_radius_km: float = 0.05,
) -> Dict[str, object]:
    """
    Ước lượng bán kính sai số kỳ vọng (không cần Ground Truth) dựa trên độ phân tán
    không gian có trọng số của Top-K ứng viên quanh Top-1.
    """
    if not predictions:
        return {
            "expected_error_km": 25.0,
            "expected_error_meters": 25000.0,
            "formatted_error": "±25.0 km",
            "accuracy_tier": "OUT_OF_RANGE",
        }

    top1 = predictions[0]
    lat1 = float(top1["lat"])
    lon1 = float(top1["lon"])

    weights = []
    dists = []
    for p in predictions:
        w = max(0.0, float(p.get("calibrated_confidence_percent", p.get("prob_percent", 0.0))))
        d = haversine_distance((lat1, lon1), (float(p["lat"]), float(p["lon"])))
        weights.append(w)
        dists.append(d)

    total_w = sum(weights)
    if total_w <= 0.0:
        radius_km = default_radius_km
    else:
        weighted_disp = sum(w * d for w, d in zip(weights, dists)) / total_w
        # Kết hợp sai số nội tại của POI (ví dụ 35-50m cho cửa hàng, 150m cho công viên)
        poi_floor_km = float(top1.get("spatial_radius_m", default_radius_km * 1000.0)) / 1000.0
        radius_km = max(poi_floor_km, weighted_disp)

    radius_m = radius_km * 1000.0
    if radius_m < 1000.0:
        formatted = f"±{int(round(radius_m))} m"
    else:
        formatted = f"±{radius_km:.2f} km"

    return {
        "expected_error_km": round(radius_km, 4),
        "expected_error_meters": round(radius_m, 1),
        "formatted_error": formatted,
        "accuracy_tier": classify_accuracy_tier(radius_km),
    }


def compute_calibration_ece(
    confidences_percent: List[float],
    is_correct: List[bool],
    num_bins: int = 10,
) -> float:
    """
    Tính Expected Calibration Error (ECE %) để kiểm định độ trung thực của % tỷ lệ chính xác.
    """
    if not confidences_percent or len(confidences_percent) != len(is_correct):
        raise ValueError("confidences_percent và is_correct phải có cùng độ dài và không rỗng.")

    n = len(confidences_percent)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        in_bin = [
            i for i, c in enumerate(confidences_percent)
            if (low <= c / 100.0 < high) or (b == num_bins - 1 and c / 100.0 == 1.0)
        ]
        if not in_bin:
            continue
        avg_conf = sum(confidences_percent[i] / 100.0 for i in in_bin) / len(in_bin)
        avg_acc = sum(1.0 if is_correct[i] else 0.0 for i in in_bin) / len(in_bin)
        ece += (len(in_bin) / n) * abs(avg_acc - avg_conf)

    return round(ece * 100.0, 2)

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("======================================================================")
    print("       CHƯƠNG TRÌNH CHẠY THỬ MÔ-ĐUN ĐO ĐẠC KHOẢNG CÁCH SAI SỐ (GIS)    ")
    print("======================================================================\n")

    hanoi = (21.0285, 105.8542)
    tphcm = (10.7769, 106.7009)
    dist = calculate_geodesic_distance(hanoi, tphcm)
    print(f"Khoảng cách Hà Nội -> TP.HCM: {dist:.2f} km")
