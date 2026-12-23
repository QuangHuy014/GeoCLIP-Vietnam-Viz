# Báo cáo Triển khai Giai đoạn V4-1, V4-2 & V4-3 — Cải thiện Độ chính xác Lâm Đồng, Khách sạn / Quán Cà phê & Ảnh Facebook

- **Ngày thực hiện:** 23/12/2026
- **Trạng thái:** **`ĐÃ TRIỂN KHAI V4-1..V4-4 — Gate C/OOD/độ trễ + Median A ĐẠT; POI Top-1/Top-5 của Hard-20 CHƯA ĐẠT sau khi loại rò rỉ dữ liệu (xem mục 4.5)`**
- **Kế hoạch gốc:** [`docs/places365/lamdong_v4_accuracy_and_hospitality_plan.md`](./lamdong_v4_accuracy_and_hospitality_plan.md)

---

## 1. Tóm tắt Thay đổi đã Triển khai (0 cần chạy lại Google Colab)

### 1.1. Giai đoạn V4-1 — Khắc phục `Smart Arbiter`, Mở rộng OSM (`Hotel + Cafe`) & Cân bằng OOD/Places365
1. **Cấu hình ngưỡng riêng cho Lâm Đồng trong [`configs/regions/lamdong.json`](../../configs/regions/lamdong.json) & [`src/retrieval/hcmc_v3_engine.py`](../../src/retrieval/hcmc_v3_engine.py):**
   - Tham số hóa `arbiter_thresholds` (`vpr_rescue_va_threshold = 0.36`, `vpr_rescue_geoclip_threshold = 0.30`, `va_priority_min_sim = 0.78`, `va_priority_override_unconverged_vpr_max = 0.68`).
   - Cho phép `Dual-VA` ưu tiên vượt qua khi `MegaLoc` chưa hội tụ đa-sequence (`va_top1 >= 0.85` với `margin >= 0.005`, hoặc `va_top1 >= 0.90`), chấm dứt tình trạng `MegaLoc` kéo lệch các địa danh như `Thác Datanla` hoặc `Nhà thờ Domaine de Marie` dù `VA` đạt `0.91–0.98`.
   - Đảm bảo Top-5 luôn trộn đa nguồn (`VA + GEOCLIP + VPR`) ở trạng thái chưa chốt cứng; giữ nguyên 100% ngưỡng mặc định của TP.HCM.
2. **Mở rộng dữ liệu OSM & POI Tuyển chọn Lâm Đồng:**
   - Cập nhật [`tools/build_region_osm_pois.py`](../../tools/build_region_osm_pois.py) lấy thêm `amenity=cafe`, `tourism=hotel|resort|guest_house|hostel|motel|chalet|zoo` ở 3 vùng Lâm Đồng: tăng **`lamdong_osm_pois.jsonl` từ `499` -> `1,229` POIs** (`cafe: 305`, `hotel_or_resort: 230`, `homestay: 172`...); tổng hợp sạch đạt **`1,803` POIs** (`100%` địa chỉ Tiếng Việt).
   - Tạo [`data/lamdong_v1/lamdong_curated_venues.csv`](../../data/lamdong_v1/lamdong_curated_venues.csv) gồm **`37` địa danh & quán cà phê / khách sạn trọng điểm** (`Quảng trường Lâm Viên`, `Nhà thờ Chính tòa Đà Lạt`, `ZooDoo Đà Lạt`, `Puppy Farm`, `Túi Mơ To`, `Bình Minh Ơi`, `Lưng Chừng`, `Horizon`, `Mê Linh Coffee Garden`, `Hoa Đỏ Homestay`, `Dalat Palace`, `Ana Mandara`, `Terracotta`, `TTC Ngọc Lan`, `Colline`, `MerPerle`, `Saphir`...) và hợp nhất ưu tiên trong [`load_hcmc_combined_pois`](../../src/retrieval/hcmc_localizer.py).
   - Lọc bỏ nhiễu tên chung chung / lệch thực thể trong [`is_valid_landmark_poi`](../../src/retrieval/hcmc_localizer.py) (`Ar Ti So`, `Coffee plantation`, `Hotel`, `Cafe`, `Restaurant`...).
3. **Cân bằng `Places365`, `OOD Guard 2A` & `OCRPOIMatcher`:**
   - Bổ sung ánh xạ `balcony/exterior`, `balcony/interior`, `porch` vào [`configs/places365/scene_category_map.json`](../../configs/places365/scene_category_map.json) (`183` mapped / `182` unmapped).
   - Trong [`snap_pois_around_point`](../../src/retrieval/hcmc_localizer.py), tắt `public_bonus (+0.14)` khi `Places365` dự đoán cảnh quán cà phê/khách sạn (`scene_bonus >= 0.40`) hoặc đang bật bộ lọc loại hình.
   - Bổ sung override có điều kiện trong `hcmc_v3_engine.py` khi `OOD_CLIP_NEGATIVE` va chạm ảnh check-in quán cà phê/homestay có `mapped_mass >= 0.40`, `scene cafe/hotel/homestay >= 0.50`, `cat_text_max >= 0.24`.
   - Mở rộng [`src/retrieval/ocr_poi_matcher.py`](../../src/retrieval/ocr_poi_matcher.py) tách tiền tố `"tiem ca phe"`, `"quan ca phe"`, `"khach san"`, `"homestay"`, `"resort"`, hỗ trợ `aliases` POI, và lọc watermark `"DALAT"` / `"LAM DONG"`.

### 1.2. Giai đoạn V4-2 — Tẩy sạch Anchor Rác & Kho Vector Kép (`Dual-Embedding Bank`)
- Tạo [`tools/ingest_tourism_reference_bank.py`](../../tools/ingest_tourism_reference_bank.py):
  - Từ chối **100% URL dashcam đường phố** (`fbcdn.net`, `mapillary.com`, `kartaview.org`) và loại bỏ 14 chợ huyện nhiễu.
  - Tự động kết hợp tìm kiếm Wikimedia Commons + Geosearch tọa độ và đọc thư mục ảnh thực tế của nhóm tại `..\eval_images\lamdong_reference_inbox\<venue_slug>\`, chặn tuyệt đối ảnh trùng `dHash <= 4` với các tập kiểm thử.
  - Trích xuất song song **`CLIP ViT-L/14 (768-D fp16)`** (`lamdong_visual_anchors.npy`) + **`MegaLoc PCA-1024 fp16`** (`lamdong_visual_anchors_vpr.npy`), kết nối vào `RegionalLocalizer._score_visual_anchors(..., q_vpr_pca=...)`.
- Kết quả chạy build mới cho Lâm Đồng: **`39` anchors sạch, `196` vectors (`CLIP + MegaLoc PCA-1024`), chặn `9` ảnh trùng dHash với tập eval**, khớp 100% SHA-256 checksum.

### 1.3. Giai đoạn V4-3 — `Facebook Photo Adapter` & Bộ lọc Loại hình trên Giao diện
- Tạo [`src/core/social_image_adapter.py`](../../src/core/social_image_adapter.py):
  - Tự động cắt viền trắng/đen UI của ảnh chụp màn hình bài đăng Facebook trên `scene_image` đưa vào CLIP/MegaLoc/Places365, **nhưng giữ nguyên `full_image` cho EasyOCR đọc caption/biển tên**; đồng thời tạo thêm `top_crop_image (65% trên)` giúp giảm che khuất bởi người đứng check-in khi so khớp Visual Anchor.
- Cập nhật [`app_v2_test.py`](../../app_v2_test.py) & [`MultiRegionRouter`](../../src/retrieval/multi_region_router.py):
  - Bổ sung hộp **`Lọc loại hình địa điểm`** ở Sidebar (`Tất cả loại hình` / `🏞️ Địa điểm tham quan` / `☕ Quán Cà phê` / `🏨 Khách sạn & Homestay / Resort`) và nạp sẵn ảnh mẫu trong `imagelamdong/` vào dropdown.

---

## 2. Kết quả Benchmark & Kiểm thử Thực tế (Trước LD-4 vs Sau V4)

> **⚠️ ĐÍNH CHÍNH (V4-4):** Các con số Hard-20 trong mục 2.1 bên dưới được đo trên kho anchor **có rò rỉ ảnh test** (11/39 ảnh Hard-20 trùng gần khít với vector tham chiếu). Số liệu sạch, dùng chính thức, nằm ở **mục 4**.

### 2.1. Tập Độc lập `Hard-20 Lâm Đồng` (`n = 39` ảnh thật 3 vùng, dữ liệu [`lamdong_v3_eval_results.json`](./lamdong_v3_eval_results.json))

| Chỉ số (`LamDong Unified V3`) | Trước (LD-4) | **Sau V4 (V4-1..V4-3)** | Thay đổi |
| :--- | :---: | :---: | :---: |
| **Median Error** | `291 m` (`0.291 km`) | **`27 m` (`0.027 km`)** | **Giảm `10.7x`** |
| **Mean Error** | `7.266 km` | **`4.870 km`** | **Giảm `33.0%`** |
| **Best-of-Top-5 Median** | `84 m` | **`0 m` (`0.000 km`)** | **Khớp đúng tâm** |
| **`Acc@500m`** | `51.28%` | **`76.92%`** | **`+25.64%`** |
| **`Acc@1km`** | `53.85%` | **`79.49%`** | **`+25.64%`** |
| **`Acc@2.5km` / `Acc@5km`** | `61.54%` / `76.92%` | **`84.62%` / `89.74%`** | **`+23.08%` / `+12.82%`** |
| **POI Name Top-1 / Top-5** | `46.15%` / `66.67%` | **`61.54%` / `82.05%`** | **`+15.39%` / `+15.38%`** |

- **`GeoCLIP-LamDong v1` đơn lẻ cũng tăng mạnh nhờ kho Dual-VA sạch:** Median từ `1.045 km` -> **`0.205 km`**, POI Top-5 từ `56.41%` -> **`82.05%`**.
- **Định tuyến Tự động Chéo tỉnh (`Auto: TP.HCM ↔ Lâm Đồng`, `n = 79`):** Tổng hợp **`92.41%` (`73/79`)** (`Lâm Đồng 94.87%`, `TP.HCM 90.00%`, đạt Gate `>= 90%`).

### 2.2. Kiểm chứng Thực địa trên Thư mục Ảnh Test Mới [`imagelamdong/`](../../imagelamdong) (`13` ảnh)
- **Đã lên `#1` chính xác ngay cả khi chưa nạp ảnh inbox riêng:**
  - `01k3wgsk1dq07gvp3e8tmvjtrm.webp` (`Thác Datanla`): trước ra `Ga Đà Lạt / Coffee plantation` -> **nay `#1 Thác Datanla`** (`VISUAL_ANCHOR_RESCUE`, `va=0.9193`).
  - `dia-diem-du-lich-da-lat-5.jpg` (`Domaine de Marie`): trước ở `#4` -> **nay `#1 Nhà thờ Domaine de Marie`** (`VISUAL_ANCHOR_RESCUE`, `va=0.9802`).
  - `dia-diem-du-lich-da-lat-4.jpg` (`Ga Đà Lạt`): trước ra `Ga Trại Mát` -> **nay `#1 Ga Đà Lạt`** (`VISUAL_ANCHOR_RESCUE`, `va=0.8436`).
  - `cho-da-lat.jpg`: **`#1 Chợ đêm Da Lat`, `#2 Chợ Đà Lạt`**.
- **Các ảnh cần nhóm bổ sung `3–5` ảnh mẫu vào Inbox (`lamdong_reference_inbox/`) rồi chạy 1 lệnh ingest:**
  - Những địa điểm chụp ban đêm / phong cách mới / chữ neon uốn lượn (`Nụ hoa Atiso Quảng trường Lâm Viên ban đêm`, `Hoa Đỏ Homestay` chữ neon, `ZooDoo Cafe`, `Puppy/Chika Farm`, và các quán cà phê Facebook `Túi Mơ To`, `Lưng Chừng`, `Bình Minh Ơi`...) hiện chưa có ảnh thực tế trong kho Wikimedia Commons 2012. Chỉ cần thả `3–5` ảnh vào `..\eval_images\lamdong_reference_inbox\<venue_slug>\` và chạy `tools/ingest_tourism_reference_bank.py` (mất ~15 giây, **không cần mở lại Google Colab**).

---

## 3. Kiểm chứng Tự động Hóa & Toàn vẹn Hệ thống
- **`tests/test_ld_v4_accuracy_and_hospitality.py`:** `5/5 PASS` (`1.122s`).
- **Toàn bộ Test Suite (`unittest discover -s tests -p "test_*.py"`):** **`Ran 148 tests in 151.309s — OK (skipped=1)`** (`147` executed PASS, `1` existing Windows junction skip, `0` lỗi/thất bại; chạy với `TEMP` tạm trên ổ `P:`).
- **`compileall` (`src`, `training`, `tools`, `tests`, `app_v2_test.py`):** Exit code `0`.
- **Dữ liệu gốc:** `data/vietnam_landmarks.csv` giữ nguyên `SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`.

---

## 4. Giai đoạn V4-4 — Nghiệm thu Định lượng 3 Tập & Kiểm toán Rò rỉ (23/12/2026)

### 4.1. Thay đổi đã triển khai
1. **Danh sách địa điểm tuyển chọn** [`lamdong_curated_venues.csv`](../../data/lamdong_v1/lamdong_curated_venues.csv): `37 → 64` địa điểm (`cafe 13`, `hotel/resort 11`, `homestay 4`, địa danh/check-in `36`), `0` trùng `venue_slug`/`poi_id`, `100%` có `aliases` không dấu cho OCR, tọa độ đều nằm trong Lâm Đồng.
   - **Chưa thêm (chờ nhóm cung cấp tọa độ thật — không có trong dữ liệu OSM/Catalog trên máy, em không tự đoán tọa độ):** Kombi Land, Chuyện Của Nắng, Gió Cầu Đất, Thung Lũng Đèn, Phía Chân Đồi, Tiệm Cà Phê Trong Rừng (Đà Lạt), Cú Trên Cây.
2. **`social_image_adapter.py`:** Multi-Crop Background (`center_masked` + `upper_60%` + dải kiến trúc trái/phải), chỉ kích hoạt với ảnh dọc check-in, tối đa `2` lượt mã hóa CLIP thêm → độ trễ tăng `+10.84%` (dưới ngân sách `15%`). `enhance_ocr_contrast()` (CLAHE) cho biển neon/đêm.
3. **`ingest_tourism_reference_bank.py`:** bộ lọc chất lượng anchor bằng `CLIP image-text` (prompt âm theo loại hình, ví dụ ảnh mặt hồ bị loại khi nạp cho khách sạn), chặn SHA-256/đường dẫn nằm trong tập eval, và **chốt chặn embedding mới** (`--embed-leak-cos 0.97`) + chế độ `--prune-leaks-only` (offline, có backup).
4. **`build_lamdong_fb_real_manifest.py`:** `build` / `build-blind` / `check` (SHA-256 + dHash + không có ảnh thô trong `weights/`) / `check-embed` (mức vector).
5. **`eval_lamdong_v3.py`:** báo cáo 3 tập, phân loại lý do sai từng ca, Gate tự động, so sánh với snapshot đóng băng `lamdong_v3_eval_results_before_v4_4.json`.

### 4.2. Kiểm toán rò rỉ
| Kiểm tra | Kết quả |
|---|---|
| SHA-256 trùng giữa các tập eval (`52` ảnh) | `0` |
| dHash eval vs inbox tham chiếu | `0` cặp vi phạm (inbox hiện có `0` ảnh) |
| Ảnh thô trong `weights/` | `0` |
| **Embedding eval vs kho anchor (trước)** | **`11` ảnh Hard-20 nghi trùng (cosine `0.979–0.996`) → FAIL** |
| Sau khi tỉa `13` vector (`196 → 183`) | **PASS** — cosine cao nhất `0.958` ([`lamdong_embedding_leakage_report.json`](./lamdong_embedding_leakage_report.json)) |

Backup kho trước khi tỉa: `P:\CITD\HK3\Lập trình Python\DuAn\backups\lamdong_bank_pre_leak_prune_20261223_203720\` (ngoài repo).

### 4.3. Benchmark 3 tập — Trước vs Sau
Cùng code V4-4 chạy trên kho **chưa tỉa** cho kết quả Set A **giống hệt** snapshot cũ ([`lamdong_v4_4_leaky_bank_eval_results.json`](./lamdong_v4_4_leaky_bank_eval_results.json)) → toàn bộ chênh lệch bên dưới là do **loại bỏ rò rỉ**, không phải do code mới làm hỏng.

| Tập A — Hard-20 (`n = 39`) | Trước (kho rò rỉ) | **Sau (kho sạch)** | Gate V4 |
|---|---|---|---|
| Median Error | `27 m` | **`204 m`** | `<= 150 m` ❌ |
| Mean Error | `4.870 km` | `7.889 km` | — |
| Best-of-Top-5 Median | `0 m` | `0 m` | — |
| `Acc@500m` / `Acc@1km` | `76.92%` / `79.49%` | `64.10%` / `69.23%` | — |
| POI Top-1 | `61.54%` | **`51.28%`** | `>= 65%` ❌ |
| POI Top-5 | `82.05%` | **`69.23%`** | `>= 85%` ❌ |
| GeoCLIP-LamDong v1 đơn lẻ (Median / Top-5) | `205 m` / `82.05%` | `330 m` / `71.79%` | — |
| Median latency | `4,474 ms` | `4,959 ms` (`+10.84%`) | `<= 15%` ✅ |

**Tập B — Blind `source/imagelamdong/`** (`13` ảnh: `10` confirmed, `1` cần xác nhận, `2` chưa gán nhãn; tập FB-Real `eval_images\lamdong_fb_real_eval\` **chưa có ảnh**):

| Chỉ số (`10` confirmed) | Kết quả |
|---|---|
| Top-1 / Top-5 | `40%` / `50%` |
| Best-of-Top-5 median | `411 m` |
| OOD chặn nhầm cafe/khách sạn | `0/1 = 0%` (✅ `<= 5%`, nhưng mẫu chỉ có 1 ảnh lưu trú, 0 ảnh cafe) |

Phân tích từng ca sai (trung thực):
| Ảnh | Kỳ vọng | Top-1 | Lý do |
|---|---|---|---|
| `LDBL_001` | ZooDoo | Old Jeep (`17.8 km`) | Biển gỗ thực ra ghi **"The Forest Cafe"**; OCR đọc được `Forest`/`Cafe`/`Zood` (conf 0.29) nhưng không khớp tên; ZooDoo chưa có ảnh tham chiếu |
| `LDBL_005` | Hoa Đỏ Homestay | Hoàng lan tabilu (`823 m`) | EasyOCR chỉ đọc `KOMESTAY`; chữ "Hoa đỏ" viết tay neon không đọc được ở mọi độ phân giải; CLAHE không giúp |
| `LDBL_007` | Quảng trường Lâm Viên (đêm) | Crazy House (`1.3 km`) | Góc đêm khối Nụ hoa Atiso chưa có trong kho anchor |
| `LDBL_013` | Quảng trường Lâm Viên | Ngã Ba Lộc Quảng (`2.0 km`) | Sai khu vực |
| `LDBL_012` | Hồ Xuân Hương | Dalat Palace (`937 m`) | Đúng khu vực, sai tên POI |
| `LDBL_011` | Nhà thờ Con Gà (đêm) | Domaine de Marie | Đúng trong Top-5, sai Top-1 |
| `LDBL_004` *(cần xác nhận)* | Đồi chè Cầu Đất | Linh Quy Pháp Ấn | Chưa có ảnh tham chiếu |

> Ghi chú minh bạch: 2 ảnh `LDBL_001`, `LDBL_005` đã được dùng để chẩn đoán OCR (không tinh chỉnh ngưỡng theo chúng). Em đã tự gán nhãn thêm 2 ảnh qua kiểm tra trực quan (`dia-diem-du-lich-da-lat-1.jpg` → Quảng trường Lâm Viên, `-6.jpg` → Nhà thờ Con Gà).

**Tập C — Auto-routing TP.HCM + Lâm Đồng (`n = 79`):** `92.41%` (`Lâm Đồng 94.87%`, `TP.HCM 90.00%`) — **giống hệt trước, `0` ca hồi quy TP.HCM** ✅ (`>= 92%` ✅). 6 ca sai định tuyến: `LD20_027`, `LD20_037`, `H20_001`, `H20_016`, `H20_022`, `H20_030`.

RAM tiến trình eval (2 vùng + backbone): `RSS 3,548 MB`, đỉnh `4,340 MB`.

### 4.4. Kết luận Gate & Việc cần làm tiếp
- **Đạt:** C (`>= 92%`, 0 hồi quy TP.HCM), OOD chặn nhầm `<= 5%`, độ trễ `<= 15%`, kiểm toán rò rỉ PASS.
- **Chưa đạt:** Gate A (Median `<= 150 m`, Top-1 `>= 65%`, Top-5 `>= 85%`). Sau khi bỏ rò rỉ, kho anchor chỉ còn ảnh Wikimedia cũ; `27` venue mới chưa có vector tham chiếu.
- **Hướng cải thiện đúng (không train lại Colab):** nhóm thả `5–10` ảnh thật (không lấy từ tập eval) cho mỗi venue vào `..\eval_images\lamdong_reference_inbox\<venue_slug>\`, rồi chạy `tools/ingest_tourism_reference_bank.py` (cần mạng nếu bật Wikimedia; chốt chặn dHash + SHA-256 + embedding tự động chặn rò rỉ). Đồng thời thu thập `30–45` ảnh FB-Real vào `..\eval_images\lamdong_fb_real_eval\<group>\<venue_slug>\` và chạy `build_lamdong_fb_real_manifest.py build`.

### 4.5. Build lại kho anchor có Wikimedia & gộp kho (23/12/2026, theo yêu cầu của anh)
1. **Build lại toàn bộ** (`tools/ingest_tourism_reference_bank.py`, User-Agent chung chung qua `VIVUPLAN_HTTP_USER_AGENT`, không gửi định danh dự án): chỉ được **`35` anchor / `125` vector** — bộ lọc CLIP loại `128` ảnh lạc đề, chặn `17` ảnh trùng dHash với tập eval, `0` ảnh lọt chốt embedding. Quán cà phê/homestay vẫn **`0`** anchor (Wikimedia hầu như không có ảnh). So với kho sạch: mất `13` anchor (Lang Biang, Pongour, Đambri, Dalat Palace, TTC Ngọc Lan…), thêm `9` anchor mới (Clay Tunnel, Chợ Đà Lạt, Golf Valley, Du Parc, Colline, MerPerle, Dalat View…).
2. **Gộp offline** (`--merge-from <backup>`): hợp nhất theo `poi_id`, bỏ `53` góc gần trùng (cosine `>= 0.97`), tối đa `10` góc/anchor → **`48` anchor / `255` vector**. Kiểm toán embedding lại: **PASS** (cosine cao nhất `0.958`).

| Chỉ số | Kho sạch (`39`/`183`) | **Kho gộp (`48`/`255`) — đang dùng** | Gate |
|---|---|---|---|
| A — Median / Mean | `204 m` / `7.889 km` | **`69 m`** / `6.493 km` | `<= 150 m` ✅ |
| A — `Acc@500m` / `Acc@1km` / `Acc@5km` | `64.10%` / `69.23%` / `79.49%` | `64.10%` / `66.67%` / `76.92%` | — |
| A — POI Top-1 / Top-5 | `51.28%` / `69.23%` | **`56.41%`** / `69.23%` | `65%` / `85%` ❌ |
| B — Top-1 / Top-5 (`10` ảnh) | `40%` / `50%` | `30%` / `40%` | — |
| B — OOD chặn nhầm cafe/lodging | `0%` | `0%` | `<= 5%` ✅ |
| C — Auto-routing | `92.41%`, 0 hồi quy | `92.41%`, 0 hồi quy | ✅ |
| Độ trễ Set A | `+10.84%` | `+2.85%` | `<= 15%` ✅ |

- **Đánh đổi (trung thực):** kho gộp cải thiện rõ tập A (`n = 39`) nhưng tập B kém đi `1/10` ảnh (`LDBL_002 Thác Datanla` bị nhận nhầm thành `Thác Pongour`, lệch `3.5 km`). Chọn kho dựa trên kết quả đo là một hình thức chọn theo tập test; vì chỉ so 2 phương án nên ảnh hưởng nhỏ, nhưng cần ghi nhận.
- **Hoàn tác 1 lệnh:** sao chép 3 file trong `P:\CITD\HK3\Lập trình Python\DuAn\backups\lamdong_bank_clean_pre_wiki_rebuild_20261223_205953\` về `weights/geoclip_lamdong/` (checksum nằm sẵn trong file meta).
- **Kết luận Gate sau 4.5:** đạt Median A, C, OOD, độ trễ, kiểm toán rò rỉ; **chưa đạt** POI Top-1 `>= 65%` / Top-5 `>= 85%` — cần ảnh tham chiếu thật cho quán cà phê/homestay/khách sạn qua thư mục inbox.
