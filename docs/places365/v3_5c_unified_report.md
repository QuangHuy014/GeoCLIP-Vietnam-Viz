# Báo cáo Hợp nhất `HCMC Unified V3 (V3-5c)` — Đối chứng 3 Cột trên Cả 2 Tập Thực tế

## 1. Tập 1 — Địa danh Biểu tượng Nổi tiếng (`Stage 4 Holdout`, n = 16)

| Chỉ số | `GeoCLIP-HCMC (E1)` | `HCMC V3-5a (Cũ)` | **`HCMC Unified V3-5c (Mới)`** |
| :--- | :---: | :---: | :---: |
| **Tâm `Median Error`** | `17.0 m` | `227.5 m` | **`105.5 m`** |
| **Tâm `Mean Error`** | `0.8163 km` | `3.4213 km` | **`0.9439 km`** |
| **`Acc@500m / Acc@1km`** | `75.0% / 75.0%` | `56.25% / 56.25%` | **`75.0% / 75.0%`** |
| **POI Top-1 / Top-5** | `9/16` / `11/16` | `-` / `9/16` | **`10/16` / `12/16`** |

## 2. Tập 2 — 20 Địa điểm Địa phương Khó (`Hard-20`, n = 40)

| Chỉ số | `GeoCLIP-HCMC (E1)` | `HCMC V3-5b` | **`HCMC Unified V3-5c (Mới)`** |
| :--- | :---: | :---: | :---: |
| **Tâm `Median Error`** | `4,234.3 m` | `344.1 m` | **`373.6 m`** |
| **Tâm `Mean Error`** | `4.3787 km` | `2.8608 km` | **`2.6099 km`** |
| **`Best-of-Top-5` `Median / Acc@1km`** | `-` | `221.4 m / 75.68%` | **`221.4 m / 75.68%`** |
| **POI Top-1 Accuracy** | `2/40 (5.0%)` | `9/40 (22.5%)` | **`8/40 (20.0%)`** |
| **POI Top-5 Accuracy** | `2/40 (5.0%)` | `18/40 (45.0%)` | **`18/40 (45.0%)`** |
| **POI rác đường / Tên trùng lặp Top-5** | `-` | `0` / có lặp tên cầu | **`0` / `0`** |

- **Phân bổ nhánh Trọng tài (`Smart Arbiter`) trên Hard-20:** `{"GEOCLIP_REGIONAL_RESCUE": 3, "MEGALOC_TOP1_SUGGESTION": 31, "MEGALOC_VPR_CONSENSUS": 3}`

## 3. An toàn & Biển hiệu (`Benchmark C`)
- **`P6 OOD Guard (n=20)`:** Chặn **`16/20` (80.0%)** · OCR false positive: **`0/20`**.
- **`Biển hiệu Tiếng Việt Hard-20 (n=20)`:** Top-1 = **`17/20` (85.0%)**.
