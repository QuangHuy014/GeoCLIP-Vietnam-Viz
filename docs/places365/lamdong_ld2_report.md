# Báo cáo Nghiệm thu Giai đoạn LD-2: Crawl Metadata 3 Vùng Lâm Đồng, Chia tập Chống Rò rỉ & Đóng gói Colab Bundle

> **Trạng thái:** **`HOÀN THÀNH — PASS GATE LD-2 (135/135 TESTS CHẠY THẬT PASS)`**  
> **Ngày nghiệm thu:** 23/12/2026  
> **Kế hoạch gốc:** [lamdong_region_expansion_plan.md](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/docs/places365/lamdong_region_expansion_plan.md)

---

## 1. Kết quả Thu thập Metadata Thực địa (0 file `.jpg` trên laptop)

Script [collect_lamdong_meta.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/training/collect_lamdong_meta.py) quét theo lưới đa vùng thích ứng (`408` ô = `156` `dalat_core` + `132` `baoloc_core` + `120` `ql20_corridor`, tất cả diện tích ô `<= 0.009 deg²`):

| Nguồn dữ liệu | Số lượng thu thập thô | Sau cân bằng không gian | File đầu ra |
| :--- | :---: | :---: | :--- |
| **Mapillary v4** | `23,940` | **`18,702`** | `training/data_meta/lamdong_mapillary_meta.csv` |
| **KartaView v2 (GrabMaps)** | `1,576` | **`1,508`** | `training/data_meta/lamdong_kartaview_meta.csv` |
| **Wikimedia Commons Geosearch** | `844` pages | **`831`** | `training/data_meta/lamdong_wikimedia_meta.csv` |
| **POI-Centric Anchors (`80` điểm)** | - | **`1,163` (`54` Visual Anchors có URL)** | `lamdong_poi_centric_meta.csv` + `lamdong_anchor_urls.json` |

---

## 2. Kết quả Chia tập Chống Rò rỉ & Độ phủ 3 Vùng (`split_lamdong_dataset.py`)

Script [split_lamdong_dataset.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/training/split_lamdong_dataset.py) gộp 4 nguồn, loại bỏ **`1,524` dòng** trùng URL hoặc trùng `sequence_id` với `eval_manifest_lamdong_hard20.csv` & các holdout cũ, còn **`20,349` bản ghi sạch**:

- **Tập V3 MegaLoc (`85% Ref / 7.5% Val / 7.5% Test`):**
  - `lamdong_v3_train_meta.csv` (`Ref`): **`17,295`** (`769` sequences)
  - `lamdong_v3_val_meta.csv`: **`1,527`** (`63` sequences)
  - `lamdong_v3_test_meta.csv`: **`1,527`** (`64` sequences)
  - **`sequence_overlap_count = 0`**, **`record_uid_overlap_count = 0`**, **`leakage_clean = true`**
- **Tập GeoCLIP-LamDong (`80% Train / 10% Val / 10% Test`):**
  - `lamdong_train_meta.csv`: **`16,279`**, `lamdong_val_meta.csv`: **`2,035`**, `lamdong_test_meta.csv`: **`2,035`**
  - **`sequence_overlap_count = 0`**, **`record_uid_overlap_count = 0`**, **`leakage_clean = true`**
- **Phân bổ theo 3 vùng địa lý:**
  - `dalat_core`: **`10,554`** ảnh
  - `baoloc_core`: **`3,031`** ảnh
  - `ql20_corridor_and_outer`: **`7,095`** ảnh
  - Độ phủ Hard-20 Lâm Đồng trong `500 m`: **`19 / 20`** địa điểm có ảnh tham chiếu lân cận *(chỉ `Đèo D'Ran` không có điểm `< 500 m` do ảnh nằm trên cung đèo ngoài 500 m)*.
- **Kiểm tra tỷ lệ CDN URL sống (`cdn_probe_train`):** **`24 / 25` (`96.0%` >= ngưỡng Gate 95%)**.
- **Gói Colab Bundle:** [lamdong_v3_colab_bundle.zip](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/training/lamdong_v3_colab_bundle.zip) (`50.18 MB`, `27` file gồm metadata CSV, anchor URLs, region config, POI JSONL và base GeoCLIP weights, **`0` file `.jpg`**).

---

## 3. Kiểm chứng Tự động Hóa
- **Toàn bộ Test Suite (`unittest discover -s tests -p "test_*.py"`):** **`135` PASS, `1` SKIP có điều kiện (`test_colab_bundle_zip_imports_cleanly_in_isolation`), `0` lỗi (`92.654s`)**; sau đó sửa nốt cảnh báo đóng file (`ResourceWarning`) trong [test_ld2_lamdong_meta_and_split.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/tests/test_ld2_lamdong_meta_and_split.py) và xác nhận pass sạch.
- **Toàn vẹn dữ liệu gốc:** `data/vietnam_landmarks.csv` giữ nguyên `SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`.

---

## 4. Bước tiếp theo: Giai đoạn LD-3 (Chuẩn bị & Chạy 1 phiên Colab T4 ~30–45 phút)
1. Chuẩn bị script trích **MegaLoc `PCA-1024 (whiten=False)`**, huấn luyện **`GeoCLIP-LamDong v1`** (adaptive 3-zone GPS gallery), trích **`54` Visual Centroid Anchors**, đóng gói lại notebook hợp nhất **`training/lamdong_v3_all_in_one_colab.ipynb`**.
2. Anh upload lên Google Drive chạy **1 lần duy nhất** trên Colab T4 rồi giải nén vào `weights/lamdong_v3/` & `weights/geoclip_lamdong/`.
