# Kế hoạch Kỹ thuật Mở rộng Khu vực 2: Tỉnh Lâm Đồng (`LamDong Unified V3` + Kiến trúc Đa Khu Vực)

> **Trạng thái:** **`TOÀN BỘ LD-0..LD-4 ĐÃ HOÀN TẤT — HỆ THỐNG ĐA KHU VỰC (TP.HCM + LÂM ĐỒNG + TỰ ĐỘNG) ĐÃ NGHIỆM THU`** *(xem báo cáo `lamdong_ld0_report.md` -> `lamdong_ld4_report.md`)*  
> **Ngày lập kế hoạch:** 23/12/2026  
> **Phạm vi:** Mở rộng hệ thống định vị ảnh self-hosted từ 1 vùng (`TP. Hồ Chí Minh`) sang **kiến trúc Đa Khu Vực (`Region-Pack Architecture`)** và nạp trọn bộ khu vực **Tỉnh Lâm Đồng** (trọng tâm **TP. Đà Lạt – Lạc Dương – Tuyền Lâm – Cầu Đất**, **TP. Bảo Lộc – Đamb'ri**, và hành lang **QL20 – Đức Trọng – Đơn Dương – Di Linh**).  
> **Ràng buộc an toàn:**
> - **Không phá vỡ TP.HCM hiện có:** Giữ nguyên toàn bộ trọng số `weights/hcmc_v3/`, `weights/geoclip_hcmc/`, hiệu năng V3-5c/V3-5d và toàn bộ test suite hiện hành.
> - **Bất biến dữ liệu gốc:** Tuyệt đối không sửa `data/vietnam_landmarks.csv` (`SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`).
> - **100% Offline ở Runtime, 0 đồng API bên thứ 3, không lưu `.jpg` thô khổng lồ trên laptop.**

---

## 1. Khảo sát Dữ liệu Hiện có & Điểm Khác biệt Cốt lõi của Lâm Đồng so với TP.HCM

### 1.1. Kết quả Audit Dữ liệu Hiện có trong Repo cho Lâm Đồng
Chạy khảo sát trực tiếp trên `data/poi_v2/v2_8a77f63ed007/catalog.jsonl` và `data/hotosm_vnm_points_of_interest_points_geojson.geojson` (khung `lat ∈ [11.20, 12.35], lon ∈ [107.25, 108.75]`):
- **Catalog V2 hiện có `1,085` POI thuộc Lâm Đồng:**
  - Lõi TP. Đà Lạt (`11.82–12.06, 108.34–108.58`): **`798` POI**; Lõi TP. Bảo Lộc (`11.46–11.63, 107.72–107.90`): **`54` POI**.
  - **Thiếu địa chỉ nghiêm trọng:** Chỉ **`390 / 1,085` (`35.9%`)** có `address` và **`0 / 1,085` (`0%`)** có trường `district`.
  - **Lệch loại hình nặng:** Chiếm đa số là `restaurant` (`349`), `cafe` (`298`), `hotel_or_resort` (`210`), `homestay` (`60`), trong khi các địa danh công cộng/thiên nhiên đặc trưng còn rất ít (`landmark`: **2**, `market`: **7**, `viewpoint`: **30**, `attraction`: **47**, `park`: **0**).
- **HOTOSM GeoJSON có `1,993` POI đặt tên**, nhưng vẫn chủ yếu là nhà hàng/cà phê/khách sạn/nhà thuốc/trạm xăng (`attraction`: chỉ `36`).

### 1.2. 4 Khác biệt Kỹ thuật Bắt buộc Phải Điều chỉnh cho Lâm Đồng
1. **Địa hình rộng (~`9,783 km²`) & Phân cụm Đảo Du lịch (KHÔNG rải lưới vuông đều toàn tỉnh!):**
   - Khác với TP.HCM đô thị đặc kín, >75% diện tích Lâm Đồng là rừng thông, nông trại, núi đồi không có ảnh Mapillary.
   - **Giải pháp:** Dùng **Multi-Zone Adaptive BBox Grid** thay vì 1 hình chữ nhật lớn:
     - **Zone A (Lõi Đà Lạt – Lạc Dương – Tuyền Lâm – Cầu Đất – LangBiang):** `lat [11.80, 12.10], lon [108.30, 108.62]` → quét lưới mịn `0.01°`.
     - **Zone B (Lõi Bảo Lộc – Đamb'ri – Chùa Linh Quy Pháp Ấn):** `lat [11.42, 11.68], lon [107.68, 107.96]` → quét lưới mịn `0.012°`.
     - **Zone C (Hành lang du lịch QL20 – Đèo Prenn – Đức Trọng – Thác Pongour/Voi – Di Linh – Đơn Dương):** quét theo danh sách **POI-Centric / Hành lang tuyến đường** (bán kính `1.5–2.5 km` quanh từng điểm thắng cảnh & trục QL20/QL27).
2. **Nhóm Tag OSM Đặc thù Cao nguyên (Cần mở rộng bộ lọc OSM):**
   - Bổ sung vào bộ lọc OSM các tag vốn không dùng cho TP.HCM: `waterway=waterfall` (Thác Datanla, Prenn, Pongour, Đamb'ri, Voi), `natural=water / water=lake|reservoir` (Hồ Xuân Hương, Tuyền Lâm, Than Thở, Đan Kia, Đồng Nai), `natural=peak|hill|ridge` (LangBiang, Đồi Thiên Phúc Đức, Đa Phú, Robin), `railway=station` (Ga Đà Lạt, Trại Mát), `leisure=garden` / `tourism=theme_park` (Vườn Hoa TP, Thung lũng Tình Yêu, Làng Cù Lần), `mountain_pass=yes` (Đèo Prenn, Mimosa, Bảo Lộc, Tà Nung), `crop=tea` (Đồi chè Cầu Đất, Tâm Châu).
3. **Nguồn Ảnh Thực tế (Tăng mạnh Wikimedia + Visual Anchors bên cạnh Mapillary):**
   - Trong phố Đà Lạt/Bảo Lộc và QL20 có ảnh đường phố Mapillary/KartaView, nhưng **thác nước, đồi săn mây, chùa trên núi, dinh thự, đồi chè** lại giàu ảnh chất lượng cao trên **Wikimedia Commons**.
   - Nâng số lượng **Visual Centroid Anchors** lên **`60–80` địa danh biểu tượng Lâm Đồng** (so với `46` ở TP.HCM) để nhận diện cực chắc các điểm du lịch không có xe dashcam chạy vào tận bên trong.
4. **Rút kinh nghiệm từ Gate V3-4 TP.HCM (Tiết kiệm 100% công train LoRA):**
   - Ở TP.HCM đã chứng minh thực nghiệm `MegaLoc Zero-shot PCA-1024 (whiten=False)` đạt hiệu năng tương đương và tổng quát hơn LoRA (`REJECT_LORA_KEEP_ZEROSHOT`).
   - Do đó với Lâm Đồng: **KHÔNG huấn luyện LoRA cho MegaLoc** — rút ngắn mạnh thời gian chạy Colab T4 xuống chỉ **1 phiên duy nhất (~30–45 phút)**!

---

## 2. Thiết kế Kiến trúc Đa Khu Vực (`Region-Pack Architecture`)

Thay vì copy-paste thành `LamDongLocalizer` / `LamDongV3Engine` gây phình code, hệ thống được tổ chức theo mô hình **Shared Backbone + Lightweight Region Packs**:

```text
                      ┌─────────────────────────────────────────┐
                      │   SHARED MODELS (Nạp ĐÚNG 1 LẦN / RAM)  │
                      │ • CLIP ViT-L/14       • Places365 RN-18 │
                      │ • MegaLoc DINOv2-SALAD • EasyOCR VI     │
                      │ • OOD Guard 2A (Global Geo 100K)        │
                      └───────────────────┬─────────────────────┘
                                          │
                           ┌──────────────┴──────────────┐
                           ▼                             ▼
             ┌──────────────────────────┐   ┌──────────────────────────┐
             │  REGION PACK: hcmc       │   │  REGION PACK: lamdong    │
             │ • configs/regions/hcmc   │   │ • configs/regions/lamdong│
             │ • data/hcmc_v1/ (5.7k)   │   │ • data/lamdong_v1/ (~2k) │
             │ • weights/hcmc_v3/ (77MB)│   │ • weights/lamdong_v3/    │
             │ • weights/geoclip_hcmc/  │   │   (~30-50 MB fp16)       │
             │   (61 MB + 46 Anchors)   │   │ • weights/geoclip_lamdong│
             │                          │   │   (~45 MB + 60-80 Anchors)│
             └──────────────────────────┘   └──────────────────────────┘
```

- **Chi phí RAM tăng thêm cho cả Tỉnh Lâm Đồng:** chỉ **`~80–100 MB`** (vì 4 mô hình nặng ~2 GB được dùng chung 100%, không nhân đôi!).
- **Khả năng mở rộng tương lai:** Khi thêm Đà Nẵng, Hà Nội, Phú Quốc... chỉ cần thêm 1 file `configs/regions/<tinh>.json` + nạp gói dữ liệu/weights `<tinh>` mà **không phải viết lại code engine**.

---

## 3. Lộ trình Triển khai Chi tiết Theo 5 Giai đoạn (LD-0 → LD-4)

### Giai đoạn LD-0: Tái cấu trúc Đa Khu Vực & Nâng cấp Địa chỉ Offline (`Local — 0 GPU`)
- **Mục tiêu:** Chuyển hóa kiến trúc từ gắn cứng `hcmc` sang hỗ trợ nhiều `region_id` (đồng thời giữ 100% tương thích ngược với `HCMCLocalizer`, `HCMCV3Engine` và toàn bộ test cũ).
- **Công việc cụ thể:**
  1. Tạo **`configs/regions/hcmc.json`** và **`configs/regions/lamdong.json`**:
     - `lamdong.json` khai báo đầy đủ `region_id: "lamdong"`, `province_name: "Tỉnh Lâm Đồng"`, 3 vùng quét (`dalat_core`, `baoloc_core`, `corridor_landmarks`), **12 đơn vị hành chính Lâm Đồng** kèm tâm tọa độ & alias (`TP. Đà Lạt`, `TP. Bảo Lộc`, `Huyện Lạc Dương`, `Huyện Đức Trọng`, `Huyện Đơn Dương`, `Huyện Di Linh`, `Huyện Lâm Hà`, `Huyện Bảo Lâm`, `Huyện Đạ Huoai`, `Huyện Đạ Tẻh`, `Huyện Cát Tiên`, `Huyện Đam Rông`) + ánh xạ `Phường 1..12 TP. Đà Lạt` / `Ward 1..12, Da Lat`.
  2. Nâng cấp **`src/retrieval/address_formatter.py`**:
     - Bổ sung **`OfflineRegionAdminResolver(region_cfg, poi_records)`** đọc bảng đơn vị hành chính & alias từ `configs/regions/<region_id>.json`.
     - Chuẩn hóa `"Da Lat City"` / `"Dalat"` → `"TP. Đà Lạt"`, `"Bao Loc City"` → `"TP. Bảo Lộc"`, `"Lam Dong Province"` → `"Tỉnh Lâm Đồng"`, nội suy offline `"Khu vực TP. Đà Lạt, Tỉnh Lâm Đồng"` / `"Khu vực Huyện Đức Trọng, Tỉnh Lâm Đồng"` (giữ nguyên `OfflineDistrictResolver` cho HCMC).
  3. Tổng quát hóa **`src/retrieval/regional_localizer.py`** & **`src/retrieval/regional_v3_engine.py`** (hoặc tham số hóa `region_config_path` ngay trong `HCMCLocalizer`/`HCMCV3Engine` và export lớp tổng quát `RegionalLocalizer`, `RegionalV3Engine` để tránh trùng lặp code).
  4. Cập nhật **`src/retrieval/public_response.py`** đọc đúng `default_province` từ `region_id` (`"Tỉnh Lâm Đồng"` thay vì mặc định `"TP. Hồ Chí Minh"`).
- **Gate LD-0:** Toàn bộ test cũ (`126 PASS / 1 SKIP`) giữ nguyên không hồi quy + unit test mới cho `lamdong.json` & `OfflineRegionAdminResolver` (chuẩn hóa địa chỉ Đà Lạt/Bảo Lộc/12 huyện, `0` chuỗi tiếng Anh thô).

---

### Giai đoạn LD-1: Xây dựng Bộ POI Đặc thù Lâm Đồng, Danh sách Visual Anchors & Tập Test Độc lập (`Local — 0 GPU`)
- **Mục tiêu:** Tạo bộ POI Lâm Đồng giàu danh thắng tự nhiên & di tích (khắc phục việc Catalog V2 thiếu thác/hồ/đồi/đèo) và bộ ảnh đánh giá độc lập chống rò rỉ dữ liệu.
- **Công việc cụ thể:**
  1. Nâng cấp `tools/build_hcmc_osm_pois.py` (hoặc tách helper dùng chung `tools/build_region_osm_pois.py --region lamdong`):
     - Bổ sung nhóm tag cao nguyên (`waterfall`, `lake/reservoir`, `peak/hill`, `mountain_pass`, `railway=station`, `garden/theme_park`, `tea/farmland`, `viewpoint`).
     - Chạy Overpass API cho 3 vùng Lâm Đồng → sinh `data/lamdong_v1/lamdong_osm_pois.jsonl` + `lamdong_osm_manifest.json` (kỳ vọng `~1,200–2,000` POI công cộng/thiên nhiên sạch).
     - Trích tập con Catalog V2 Lâm Đồng → `data/lamdong_v1/lamdong_catalog_v2_subset.jsonl` (`1,085` POI), gộp khử trùng `40 m` & lọc nhiễu ngắn (`is_valid_landmark_poi` mở rộng keyword giữ thác/hồ/đồi/đèo/dinh/ga/vườn hoa).
  2. Xây dựng **`configs/places365/lamdong_anchor_pois.json`** (`60–80` danh thắng biểu tượng Lâm Đồng: Quảng trường Lâm Viên, Hồ Xuân Hương, Ga Đà Lạt, Chợ Đà Lạt, Nhà thờ Con Gà, Nhà thờ Domaine de Marie, Thiền viện Trúc Lâm, Hồ Tuyền Lâm, Thác Datanla, Thác Prenn, Thác Pongour, Thác Voi, Thác Đamb'ri, Chùa Linh Phước, Chùa Linh Quy Pháp Ấn, Đồi chè Cầu Đất, Đỉnh LangBiang, Thung lũng Tình Yêu, Dinh I/II/III, Crazy House, Trường CĐ Sư phạm Đà Lạt, Vườn Hoa TP, Đồi Thiên Phúc Đức, Đồi Đa Phú, Làng Cù Lần, Đèo Prenn, Đèo Bảo Lộc...).
  3. Tạo bộ kiểm thử độc lập **`eval_manifest_lamdong_hard20.csv`** (`20` địa điểm khó/đặc thù Lâm Đồng × `2` ảnh thực tế có tọa độ GT = `40` ảnh + `15–20` ảnh biển hiệu tiếng Việt tại Đà Lạt/Bảo Lộc) và kiểm tra chống rò rỉ `dHash`/`pHash`.
- **Gate LD-1:** Bộ POI gộp Lâm Đồng đạt `>= 2,000` POI sạch (`100%` có địa chỉ Tiếng Việt sau `address_formatter`, `0` nhiễu đường/hẻm/tên ngắn rác), phủ đầy đủ `60+` danh thắng trọng điểm, bộ `eval_manifest_lamdong_hard20.csv` có `0` ảnh trùng lặp.

---

### Giai đoạn LD-2: Thu thập Metadata Ảnh Đường phố & Danh thắng Lâm Đồng + Chia tập Chống Rò rỉ (`Local — 0 GPU`)
- **Mục tiêu:** Thu thập `~15,000–28,000` URL ảnh có tọa độ GPS tại Lâm Đồng (chỉ lưu CSV metadata nhẹ, **0 lưu file ảnh `.jpg`** trên máy tính) và chia tập Train/Val/Test không rò rỉ.
- **Công việc cụ thể:**
  1. Tham số hóa các script trong `training/` (`--config configs/regions/lamdong.json --out-prefix lamdong`):
     - `training/collect_hcmc_mapillary_meta.py` → hỗ trợ **Multi-Zone BBox** (quét mịn Zone A Đà Lạt + Zone B Bảo Lộc + trục QL20/POI-Centric, bỏ qua vùng rừng hoang không có đường).
     - `training/collect_hcmc_kartaview_meta.py` → bổ trợ tuyến đường đèo & ngoại ô Đà Lạt/Bảo Lộc/Đức Trọng.
     - `training/collect_hcmc_wikimedia_meta.py` + `training/collect_hcmc_poi_centric.py` → tăng chỉ tiêu Wikimedia lên **`3,000–5,000` ảnh** (giàu ảnh thác, hồ, đồi chè, chùa núi, ga tàu, dinh thự) và lấy `6–8` ảnh đa góc nhìn cho mỗi điểm trong `60–80` Visual Anchors.
  2. Chạy `training/split_hcmc_dataset.py` (chế độ `--region lamdong`):
     - Lọc bỏ mọi ảnh trùng/gần bộ test `eval_manifest_lamdong_hard20.csv` (chặn `sequence_id` và bán kính/URL).
     - Chia nhóm theo `sequence_id` / cụm không gian (`sequence_overlap_count == 0`):
       - Tập V3 MegaLoc: `85% ref / 7.5% val / 7.5% test` (mục tiêu `15,000–25,000` ảnh `ref`).
       - Tập GeoCLIP-LamDong: `80% train / 10% val / 10% test`.
  3. Đóng gói **`training/lamdong_v3_colab_bundle.zip`** (chỉ chứa script + metadata CSV + config + `data/lamdong_v1/`, khoảng `~10–15 MB`).
- **Gate LD-2:** `leakage_clean == true` (`sequence_overlap_count == 0`, `record_uid_overlap_count == 0`), tỷ lệ URL sống khi probe ngẫu nhiên `>= 95%`, phủ đầy đủ Zone A (Đà Lạt), Zone B (Bảo Lộc) và các điểm thắng cảnh Zone C.

---

### Giai đoạn LD-3: Trích xuất `MegaLoc PCA-1024` & Huấn luyện `GeoCLIP-LamDong` trên Google Colab T4 (`1 phiên GPU ~30–45 phút`)
- **Mục tiêu:** Sinh đủ 2 bộ trọng số nhẹ cho Lâm Đồng chỉ trong **1 Notebook Colab T4 duy nhất** (không tốn thời gian chạy LoRA do đã kết luận từ Gate V3-4 ở TP.HCM).
- **Công việc cụ thể:**
  1. Tạo notebook hợp nhất **`training/lamdong_v3_all_in_one_colab.ipynb`**:
     - **Bước A — MegaLoc VPR Zero-Shot (`PCA-1024, whiten=False`):**
       - Stream `ref/val/test` URLs qua RAM (tự checkpoint vào Google Drive mỗi `2,000` ảnh chống ngắt kết nối).
       - Fit `PCA-1024 (whiten=False)`, nén `float16`, đánh giá `E3 Locked Street Test Lâm Đồng` (`Median`, `Acc@50m/200m/500m/1km`, `Oracle Ref Coverage`).
       - Xuất `weights/lamdong_v3/` (`megaloc_ref_pca1024_fp16.npy`, `coords`, `seq_ids`, `pca_*.npy`, `megaloc_v3_manifest.json` kèm SHA-256).
     - **Bước B — GeoCLIP-LamDong v1 + Visual Centroid Anchors:**
       - Trích CLIP `ViT-L/14` `768-D` qua RAM, huấn luyện `TrainableImageEncoderMLP` + `HCMCGeoLocationEncoder` (`sigmas = [1, 16, 256, 2048, 8192]`, `35–40 epochs`).
       - Sinh **Adaptive GPS Gallery** (`~15,000–25,000` điểm tập trung quanh 3 vùng du lịch + toàn bộ tọa độ POI Lâm Đồng, không lãng phí điểm ở rừng sâu).
       - Trích **`60–80` Visual Centroid Anchors** (`lamdong_visual_anchors.npy` ~`0.6–0.8 MB`, `0` file `.jpg`).
       - Đối chứng `Base GeoCLIP` vs `GeoCLIP-LamDong` trên Locked Test Lâm Đồng và xuất `weights/geoclip_lamdong/`.
  2. Tải 2 gói nén nhẹ về máy local và giải nén vào `weights/lamdong_v3/` và `weights/geoclip_lamdong/` (sau khi giải nén xóa luôn 2 file `.zip` cho sạch).
- **Gate LD-3:**
  - Checksum SHA-256 toàn bộ artifact khớp `100%`.
  - `GeoCLIP-LamDong` giảm Median Error trên Locked Test Lâm Đồng ít nhất **`>= 40%`** so với GeoCLIP gốc.
  - `MegaLoc PCA-1024` đạt `Acc@200m` / `Acc@500m` vượt trội GeoCLIP trên ảnh đường phố Lâm Đồng và tổng dung lượng runtime 2 thư mục `weights/lamdong_*` **<= 120 MB**.

---

### Giai đoạn LD-4: Bộ Định tuyến Đa Khu Vực (`MultiRegionRouter`), Giao diện & Nghiệm thu Bảo vệ Hội đồng (`Local`)
- **Mục tiêu:** Cho phép hệ thống phục vụ đồng thời **TP. Hồ Chí Minh + Tỉnh Lâm Đồng** (chọn tay hoặc tự động nhận diện vùng) với đầy đủ bảo mật payload và kiểm định định lượng.
- **Công việc cụ thể:**
  1. Tạo **`src/retrieval/multi_region_router.py`** (`MultiRegionRouter`):
     - Quản lý registry các Region Pack sẵn sàng (`hcmc`, `lamdong`) chia sẻ chung 1 bộ backbone (CLIP, Places365, MegaLoc, EasyOCR, OOD Guard 2A).
     - Hỗ trợ 2 chế độ gọi:
       - **`region_id = "hcmc"` hoặc `"lamdong"`:** Chạy thẳng Region Pack tương ứng (nhanh nhất, zero nhầm lẫn chéo tỉnh).
       - **`region_id = "auto"` (Tự động định tuyến):**
         1. Chạy `OOD Guard 2A` & `EasyOCR` trước (1 lần duy nhất): nếu OCR đọc rõ tên tỉnh/thành phố/địa danh đặc trưng (`"Đà Lạt"`, `"Bảo Lộc"`, `"Lâm Đồng"`, `"Quảng trường Lâm Viên"` → định tuyến `lamdong`; `"Quận 1..12"`, `"Thủ Đức"`, `"TP.HCM"`, `"Sài Gòn"` → định tuyến `hcmc`).
         2. Nếu không có OCR vùng: chiếu vector `MegaLoc` (`PCA-1024`) song song lên index `hcmc` và `lamdong` (chỉ tốn `< 15 ms` CPU) + đối chiếu tín hiệu `GeoCLIP Global / Catalog V2`: chọn vùng có hội tụ VPR (`distinct_sequences >= 2` / `top1_sim`) hoặc mật độ địa lý mạnh hơn rõ ràng; nếu không rơi vào 2 tỉnh trên thì tự động fallback sang `Vietnam Catalog V2 (Toàn quốc 26,353 POIs)`.
  2. Cập nhật **`app_v2_test.py`**:
     - Thêm lựa chọn khu vực ở Sidebar: **`Tự động (TP.HCM + Lâm Đồng)`**, **`TP. Hồ Chí Minh`**, **`Tỉnh Lâm Đồng`**, **`Toàn quốc (Catalog V2)`**.
     - Tự động nạp thêm ảnh mẫu `Hard-20 Lâm Đồng` vào dropdown chọn nhanh; giữ nguyên hoàn toàn giao diện người dùng sạch (`sanitize_public_response()`), nút **`✅ Chọn địa điểm này`**, **So sánh tọa độ thực tế**, và công tắc `Debug`.
  3. Chạy đánh giá đối chứng (`tools/eval_lamdong_v3.py`):
     - **Tập 1 — `Hard-20 Lâm Đồng` (`n = 40`):** Đối chứng `GeoCLIP Gốc` vs `GeoCLIP-LamDong` vs `LamDong Unified V3` (`Median Error`, `Best-of-Top-5`, `POI Top-1/Top-5`, `0` rác đường/tên trùng).
     - **Tập 2 — Biển hiệu Đà Lạt/Bảo Lộc (`n = 15–20`) & OOD Guard (`n = 20`):** Xác nhận OCR không nhận nhầm, OOD Guard không hồi quy.
     - **Tập 3 — Kiểm định Chéo Tỉnh (`Cross-Region Routing Accuracy`):** Test `40` ảnh TP.HCM + `40` ảnh Lâm Đồng ở chế độ `Auto` để đo tỷ lệ định tuyến đúng tỉnh (mục tiêu **`>= 90%`**) và đảm bảo **0% hồi quy trên TP.HCM**.
  4. Viết unit test `tests/test_lamdong_region_and_router.py` và cập nhật tài liệu bảo vệ hội đồng (`docs/places365/hcmc_v3_technical_defense_guide.md` mở rộng thành báo cáo Đa khu vực TP.HCM + Lâm Đồng).

---

## 4. Ước tính Thời gian & Tài nguyên

| Giai đoạn | Môi trường | Thời gian ước tính | Đầu ra chính |
| :--- | :--- | :---: | :--- |
| **LD-0** (Kiến trúc Đa khu vực & Address Formatter) | Local CPU | ~1 phiên triển khai | `configs/regions/*.json`, `RegionalLocalizer/V3Engine`, `OfflineRegionAdminResolver`, unit tests |
| **LD-1** (OSM Lâm Đồng + Visual Anchors + Eval Hard-20) | Local + Overpass/Wikimedia | ~1 phiên triển khai | `data/lamdong_v1/*`, `lamdong_anchor_pois.json`, `eval_manifest_lamdong_hard20.csv` |
| **LD-2** (Crawl Metadata Mapillary/KartaView/Wikimedia + Split) | Local (cần `MAPILLARY_TOKEN` trong `.env`) | ~15–30 phút crawl | `training/data_meta/lamdong_*`, `lamdong_v3_colab_bundle.zip` |
| **LD-3** (Trích MegaLoc `PCA-1024` + Train `GeoCLIP-LamDong`) | Google Colab Free T4 GPU | ~30–45 phút chạy GPU | `weights/lamdong_v3/` (`~40 MB`), `weights/geoclip_lamdong/` (`~50 MB`) |
| **LD-4** (`MultiRegionRouter` + UI + Benchmark Chéo tỉnh + Docs) | Local CPU | ~1 phiên triển khai | `multi_region_router.py`, `app_v2_test.py` đa vùng, báo cáo nghiệm thu & test suite |

---

## 5. Điểm Cần Anh Xác nhận Trước Khi Bắt đầu LD-0
1. **Phạm vi địa lý Lâm Đồng:** Anh muốn phủ **cả 3 vùng (Đà Lạt–Lạc Dương + Bảo Lộc–Đamb'ri + hành lang QL20/Đức Trọng/Di Linh)** như trong plan, hay chỉ tập trung trước lõi **TP. Đà Lạt – Lạc Dương – Tuyền Lâm – Cầu Đất** cho nhanh hơn?
2. **Chế độ chọn khu vực khi lên Web/Demo:** Anh muốn mặc định **Tự động nhận diện vùng (`Auto: TP.HCM ↔ Lâm Đồng`)** hay để người dùng **chọn trước khu vực (`TP.HCM` / `Lâm Đồng`)** (hoặc hỗ trợ cả 2 như mục LD-4)?
3. **Token Mapillary:** `.env` hiện tại đã còn hạn `MAPILLARY_TOKEN` để dùng cho bước LD-2 chưa? *(Khi tới LD-2 em sẽ kiểm tra tự động trước khi chạy).*

Sau khi anh duyệt plan này (và chốt 2 ý trên), em sẽ bắt đầu triển khai **Giai đoạn LD-0** trước tiên!
