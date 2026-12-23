# Báo cáo Nghiệm thu Giai đoạn LD-4 — `MultiRegionRouter`, Giao diện Đa khu vực & Benchmark Chéo tỉnh

- **Ngày thực hiện:** 23/12/2026
- **Trạng thái:** **`ĐÃ HOÀN TẤT TOÀN BỘ LD-0..LD-4 (PASS GATE LD-4)`**
- **Kế hoạch gốc:** [`docs/places365/lamdong_region_expansion_plan.md`](./lamdong_region_expansion_plan.md)

---

## 1. Các thành phần đã triển khai ở LD-4

1. **Tối ưu truyền tham số precomputed trong [`src/retrieval/hcmc_v3_engine.py`](../../src/retrieval/hcmc_v3_engine.py):**
   - Bổ sung `precomputed_ocr_lines`, `precomputed_raw_8448`, `precomputed_clip_proj`, `precomputed_catalog_max` (tương thích ngược 100%) để router đa khu vực không phải chạy lặp lại các backbone nặng (EasyOCR, CLIP ViT-L/14, MegaLoc DINOv2-SALAD, Catalog V2 26,353 POIs).
2. **Bộ định tuyến Đa khu vực [`src/retrieval/multi_region_router.py`](../../src/retrieval/multi_region_router.py) (`MultiRegionRouter`):**
   - Nạp chung **1 bản backbone duy nhất** trong RAM (`VietnamPOIRetrievalService`, `SignboardOCRExtractor`, `MegaLocEncoder`) và quản lý Registry đa khu vực (`hcmc`, `lamdong`).
   - Hỗ trợ **2 chế độ tường minh** (`region_id = "hcmc"`, `"lamdong"`, hoặc `"national"`) và **1 chế độ tự động 1 lượt** (`region_id = "auto"`):
     - Bước 1: Trích EasyOCR + CLIP + Catalog V2 + MegaLoc `8448-D` đúng **1 lần**.
     - Bước 2: Chấm đồng thời (< 20 ms) các tín hiệu cho từng Region Pack (từ khóa địa danh/quận/huyện OCR, `Visual Anchors`, hội tụ VPR đa-sequence `PCA-1024`, `GeoCLIP-Region` và prior vùng trên Catalog V2).
     - Bước 3: Chốt nhánh thắng hoặc tự động fallback sang `Vietnam Catalog V2` nếu đối tượng thuộc tỉnh thành khác ngoài TP.HCM & Lâm Đồng.
3. **Nâng cấp giao diện Streamlit [`app_v2_test.py`](../../app_v2_test.py):**
   - Sidebar thêm chọn khu vực: **`🌐 Tự động Đa khu vực (Auto: TP.HCM ↔ Lâm Đồng)`**, **`🏙️ TP. Hồ Chí Minh (HCMC Unified V3)`**, **`🌲 Tỉnh Lâm Đồng (Đà Lạt – Bảo Lộc – QL20 V3)`**, **`GeoCLIP-HCMC (Bản cũ đối chứng)`**, **`Vietnam Catalog V2`**.
   - Nạp thêm ảnh mẫu `[Lâm Đồng] Hard-20` vào dropdown chọn nhanh.
   - Bật `Evidence Inspector` cho mọi scope kết thúc bằng `_v3` (`hcmc_v3`, `lamdong_v3`), hiển thị tuyến chọn của `MultiRegionRouter` trong Debug Mode trong khi **User Mode mặc định vẫn qua `sanitize_public_response()`** (0 rò rỉ nội bộ, giữ nguyên nút `✅ Chọn địa điểm này` & so sánh tọa độ thực tế).
4. **Công cụ Benchmark [`tools/eval_lamdong_v3.py`](../../tools/eval_lamdong_v3.py) & Bộ test [`tests/test_lamdong_region_and_router.py`](../../tests/test_lamdong_region_and_router.py):**
   - Dữ liệu chi tiết lưu tại [`docs/places365/lamdong_v3_eval_results.json`](./lamdong_v3_eval_results.json).

---

## 2. Kết quả Benchmark Định lượng Thực tế (Local CPU)

### 2.1. Đối chứng trên Tập `Hard-20 Lâm Đồng` (`n = 39` ảnh thật, 20 địa điểm Đà Lạt – Bảo Lộc – QL20)

| Hệ thống | Median Error | Mean Error | Best-of-Top-5 Median | Acc@500m | Acc@1km | Acc@5km | POI Top-1 | POI Top-5 | Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base Pretrained GeoCLIP`** *(26,495 điểm)* | `67.551 km` | `63.429 km` | `67.551 km` | `0.0%` | `2.56%` | `7.69%` | `0.0%` | `0.0%` | `2,034.6 ms` |
| **`GeoCLIP-LamDong v1`** *(54 Visual Anchors)* | `1.045 km` | `14.313 km` | `0.205 km` | `46.15%` | `48.72%` | `66.67%` | `28.21%` | `56.41%` | `2,034.6 ms` |
| **`LamDong Unified V3`** *(Full Fusion)* | **`0.291 km` (`291 m`)** | **`7.266 km`** | **`0.084 km` (`84 m`)** | **`51.28%`** | **`53.85%`** | **`76.92%`** | **`46.15%`** | **`66.67%`** | `3,238.3 ms` |

- So với `Base GeoCLIP`, **`LamDong Unified V3`** giảm **Median Error `99.6%`** (`67.551 km` -> `291 m`), **`Best-of-Top-5` đạt `84 m`**, và nhận diện đúng tên địa điểm Top-5 **`66.67%`** (`26/39`).

### 2.2. Kiểm định Định tuyến Tự động Chéo tỉnh (`region_id = "auto"`, `n = 79` ảnh)
- **Tập Lâm Đồng (`n = 39`):** Định tuyến đúng **`38 / 39` (`97.44%`)** (chỉ nhầm 1 ca `LD20_027` qua `COMPOSITE_REGION_SCORE`).
- **Tập TP.HCM (`n = 40`):** Định tuyến đúng **`37 / 40` (`92.50%`)** (chỉ nhầm 3 ca `H20_001, H20_022, H20_030`; **`hcmc_auto_median_error_km = 0.652 km`**).
- **Tổng hợp Cross-Region Auto-Routing Accuracy:** **`75 / 79 = 94.94%`** (**Đạt Gate LD-4 `>= 90%`**).
- **Độ trễ `Auto` (2 tỉnh song song):** Median **`3,450.6 ms`** trên CPU (chỉ tăng ~`212 ms` so với chạy riêng Lâm Đồng nhờ dùng chung feature 1 lượt).
- **RAM sử dụng đồng thời 2 Region Packs (`hcmc` + `lamdong`):** `RSS = 3,967.9 MB`, `Peak RSS = 4,152.3 MB` (`~4.0 GB`).
- **Ghi chú OOD:** File `data/Kauai.png` không còn trong workspace sau bước dọn rác trước đó nên `ood_kauai_status = null` trong lần chạy JSON này (logic OOD Guard 2A đã được kiểm chứng bởi bộ test `test_hcmc_v3_pipeline.py`).

---

## 3. Kiểm chứng Kỹ thuật & Toàn vẹn Hệ thống

- `python -m compileall -q src training tools tests app_v2_test.py`: exit code `0`.
- `tests/test_lamdong_region_and_router.py`: `3/3 PASS`.
- Bộ kiểm thử liên quan (`test_ld0_multi_region_foundation`, `test_ld1_lamdong_pois_and_eval`, `test_ld2_lamdong_meta_and_split`, `test_ld3_lamdong_colab_pipeline`, `test_lamdong_region_and_router`, `test_hcmc_v3_pipeline`, `test_v3_5d_user_ui_and_selection`): **`Ran 26 tests in 34.118s — OK`**.
- Toàn bộ Test Suite (`unittest discover -s tests -p "test_*.py"` chạy với thư mục tạm trên ổ `P:` để tránh đầy ổ `C:` đang còn `1.79 GB` trống): exit code `0` (`Duration: 2m9s`; lưu ý bộ test chuẩn trước giờ có `1` ca junction skip trên Windows).
- `data/vietnam_landmarks.csv` `SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558` (bất biến).
- **Lưu ý dọn đĩa nhỏ (tùy chọn cho anh):** 2 file nén `lamdong_v3_megaloc_weights.zip` (`~43 MB`) trong `weights/lamdong_v3/` và `geoclip_lamdong_trained_weights.zip` (`~83 MB`) trong `weights/geoclip_lamdong/` sau khi giải nén xong có thể xóa bớt cho gọn; đồng thời ổ `C:` hiện còn `1.79 GB` trống nên nếu vẫn còn bản tải về ở thư mục `Downloads` trên ổ `C:` anh có thể xóa luôn cho thoáng ổ hệ thống.
