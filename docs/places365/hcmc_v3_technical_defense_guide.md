# Tài liệu Kỹ thuật & Luồng Xử lý Toàn trình — `VivuPlan HCMC Unified V3 (V3-5d)` (Tài liệu Bảo vệ Hội đồng)

> **Hệ thống:** Định vị Địa điểm Du lịch từ Hình ảnh tại TP. Hồ Chí Minh (Self-hosted, 100% Offline, 0 đồng chi phí API bên thứ 3)  
> **Repo lõi AI:** `p:\CITD\HK3\Lập trình Python\DuAn\source`  
> **Ngày cập nhật:** 23/12/2026  

---

## 1. Mục tiêu Bài toán & Giá trị Kiến trúc

### 1.1. Hạn chế của Mô hình Pretrained Gốc và LLM Đa năng
1. **GeoCLIP Pretrained Gốc (MP-16 toàn cầu):** Khi kiểm thử độc lập trên tập đường phố TP. Hồ Chí Minh (`test = 1,125` ảnh), GeoCLIP gốc đạt **Median Error = `9.61 km`**, **`Acc@500m = 2.84%`**, **`Acc@1km = 5.69%`** và thường dự đoán sai sang nước ngoài đối với các cảnh đường phố, cầu nhỏ hoặc chợ địa phương Việt Nam.
2. **Phụ thuộc Cloud LLM / API trả phí:** Gửi ảnh trực tiếp lên API bên thứ 3 phát sinh chi phí vận hành theo lượt gọi, phụ thuộc mạng, lộ ảnh người dùng, và các LLM phổ thông thường không trả về tọa độ GPS chuẩn xác hay `poi_id` khớp cơ sở dữ liệu địa phương của VivuPlan (`BE_Travel`).

### 1.2. Đóng góp Cốt lõi của `HCMC Unified V3`
- **Hợp nhất đa phương thức (Multi-Modal Fusion):** Kết hợp **EasyOCR tiếng Việt** + **MegaLoc VPR (`DINOv2-SALAD + PCA-1024`)** + **GeoCLIP-HCMC v2 (`MLP + Grid 31,014 + 46 Visual Anchors`)** + **Places365 Scene Context** dưới sự điều phối của trọng tài **`Smart Arbiter` 5 tầng**.
- **An toàn OOD & Chống đoán bừa:** Chặn ảnh ngoài phạm vi (đồ ăn, thú cưng, đồ vật, địa danh nước ngoài) tại cổng **`OOD Guard 2A`**.
- **Gợi ý Đa cụm & Địa chỉ Tiếng Việt Sạch:** Tách giả thuyết không gian đa vùng (`C1..C4 + GEOCLIP`), lọc nhiễu tên đường/hẻm và tên ngắn rác, chuẩn hóa & suy luận Quận/Huyện Tiếng Việt 100% offline.
- **Sẵn sàng Production & Bảo mật (`V3-5d`):** Lớp `sanitize_public_response()` loại bỏ toàn bộ điểm số, `reason_codes` và tín hiệu nội bộ trước khi trả ra giao diện người dùng cuối hoặc API Backend/Frontend.

---

## 2. Sơ đồ Workflow Toàn trình (Dùng cho Slide Bảo vệ)

### 2.1. Hình ảnh Sơ đồ Hệ thống Tổng thể
![Sơ đồ luồng xử lý VivuPlan HCMC Unified V3](./hcmc_v3_workflow_defense.jpg)

### 2.2. Sơ đồ Luồng Quyết định Chi tiết (`Mermaid Flowchart`)

```mermaid
flowchart TD
    IN["1. Ảnh đầu vào (Upload / Mẫu)"] --> PRE["Xóa EXIF/GPS & Tiền xử lý Tensor<br/>(strip_pil_metadata, RGB, CLIP 224x224, Places365)"]

    PRE --> E_OCR["Tầng 1: EasyOCR Tiếng Việt<br/>Đọc biển hiệu & hành lang đường"]
    PRE --> E_VPR["Tầng 2: MegaLoc (DINOv2+SALAD -> PCA-1024)<br/>Top-20 trên 37,697 ảnh đường phố TP.HCM"]
    PRE --> E_GEO["Tầng 3: CLIP ViT-L/14 + GeoCLIP-HCMC v2<br/>31,014 điểm lưới TP.HCM + 46 Visual Anchors"]
    PRE --> E_SCENE["Tầng Ngữ cảnh: Places365 ResNet-50<br/>Phân loại loại hình cảnh quan"]

    E_OCR & E_VPR & E_GEO & E_SCENE --> OOD{"3. Cổng OOD Guard 2A<br/>(CLIP Neg + Unmapped Scene + Global Geo 100K)"}

    OOD -- "Vi phạm OOD & không đủ ngưỡng Override" --> UNK["Trả về: NOT_FOUND / UNKNOWN<br/>(Không gợi ý bừa địa điểm)"]
    OOD -- "Hợp lệ VN hoặc Override mạnh<br/>(OCR>=92 / VPR multi-seq>=0.38 / VPR>=0.65 / VA>=0.78)" --> ARB

    subgraph ARB["4. Trọng tài Smart Arbiter (5 Tầng Ưu tiên)"]
        T1["Tầng 1: OCR khớp POI đặc trưng -> CONFIRMED_OCR_MATCH"]
        T2["Tầng 2: MegaLoc >=2 sequence hội tụ <=250m & sim>=0.30 -> CONFIRMED_VPR_MATCH"]
        T3["Tầng 3: OCR hành lang đường + cụm VPR gần <=450m -> SUGGESTIONS_ONLY"]
        T4["Tầng 4: VPR yếu (<0.20 / <0.185) -> Visual Anchor Rescue / GeoCLIP Rescue"]
        T5["Tầng 5: VPR >=0.185 dẫn đầu -> MEGALOC_TOP1_SUGGESTION + Đa cụm C1..C4"]
        T1 --> T2 --> T3 --> T4 --> T5
    end

    ARB --> SNAP["5. POI Snapper & Lọc nhiễu (5,709 POI sạch)<br/>Geo + CLIP Text + Places365 Scene Gate (-0.24 Mismatch Penalty) + OCR/VA"]
    SNAP --> ADDR["6. Offline Address Formatter<br/>Chuẩn hóa 'District 1' -> 'Quận 1' + Suy luận Quận/Huyện từ tọa độ"]
    ADDR --> SAN["7. Lớp Bảo mật sanitize_public_response()<br/>Whitelist trường công khai, xóa Score & reason_codes"]
    SAN --> UI["8. Giao diện Người dùng & Bản đồ Folium<br/>Thẻ Top-5 sạch + So sánh tọa độ thực tế + Nút 'Chọn địa điểm này'"]
    UI -- "Người dùng bấm Chọn" --> PAYLOAD["selected_place_payload<br/>(JSON sạch sẵn sàng gửi BE_Travel / FE)"]
```

### 2.3. Chuỗi Tương tác Người dùng & Tối ưu Bộ nhớ (`Sequence Diagram`)

```mermaid
sequenceDiagram
    actor User as Người dùng / Hội đồng
    participant UI as Giao diện (app_v2_test.py)
    participant Engine as HCMCV3Engine
    participant Sanitizer as public_response.py
    participant Map as map_builder.py

    User->>UI: Tải ảnh lên (+ tùy chọn nhập lat, lon thực tế)
    UI->>Engine: predict_bytes(raw_bytes)
    Engine->>Engine: Strip EXIF -> OCR + MegaLoc PCA-1024 + GeoCLIP-HCMC + Places365
    Engine->>Engine: OOD Guard 2A -> Smart Arbiter 5 tầng -> POI Snapper & Địa chỉ Offline
    Engine-->>UI: raw_result (chứa đủ thông số kỹ thuật nội bộ)
    UI->>UI: Lưu raw_result vào Session Cache theo sha256 ảnh
    UI->>Sanitizer: sanitize_public_response(raw_result)
    Sanitizer-->>UI: public_result (chỉ giữ trường sạch cho User/BE)
    UI->>Map: create_hcmc_v3_map(debug_mode=False, ground_truth=...)
    UI-->>User: Hiển thị Top-5 + Địa chỉ Tiếng Việt + Bản đồ + So sánh khoảng cách
    User->>UI: Bấm "✅ Chọn địa điểm này" (trên thẻ #k)
    Note over UI: Đọc lại từ Session Cache (<50ms, KHÔNG chạy lại model AI)
    UI->>Sanitizer: build_selected_place_payload(candidate)
    UI->>Map: Highlight ghim #k sang xanh lá đậm (✓ ĐỊA ĐIỂM ĐÃ CHỌN)
    UI-->>User: Hiển thị Khung Xác nhận + JSON sạch selected_place_payload
```

---

## 3. Phân tích Kỹ thuật Chi tiết Từng Thành phần

### Giai đoạn 1 — Tiền xử lý Ảnh & Bảo mật Dữ liệu (`src/core/image_input.py`)
- **Hàm chính:** `decode_image_bytes()`, `strip_pil_metadata()`, `preprocess_for_places365()`.
- **Cơ chế:** Kiểm tra định dạng/kích thước ảnh chống lỗi giải mã và Decompression Bomb; xóa toàn bộ thẻ EXIF/GPS gốc (`strip_pil_metadata`) để mô hình chỉ suy luận hoàn toàn từ nội dung điểm ảnh (`anti-leakage`) và bảo vệ quyền riêng tư ảnh người dùng trước khi đưa qua nhánh CLIP (`224x224`) và Places365 (`224x224` chuẩn ImageNet mean/std).

### Giai đoạn 2 — Trích xuất Đặc trưng Đa phương thức Song song
1. **Nhánh Nhận diện Biển hiệu (`src/core/ocr_extractor.py`, `src/retrieval/ocr_poi_matcher.py`):**
   - Dùng `SignboardOCRExtractor` (`EasyOCR`, `min_conf = 0.45`) đọc chữ tiếng Việt có dấu trên biển hiệu cửa hàng, tên cầu, cổng chợ, bảng tên đường.
   - `OCRPOIMatcher` áp dụng danh sách chặn **`GENERIC_STOP_WORDS`** & **`GENERIC_SINGLE_TOKENS`** (loại các từ chung chung như `"cho"`, `"cau"`, `"quan"`, `"cafe"`, `"highlands"`, `"phuc long"`, `"studio"`...) nhằm tránh khớp nhầm chuỗi thương hiệu nhiều chi nhánh.
   - Hỗ trợ 2 mức: **khớp POI đặc trưng** (`ocr_score >= 85.0`) và **khớp hành lang tuyến đường** (`street_matches` từ `street_norm` và địa chỉ).
2. **Nhánh Đối sánh Đường phố VPR (`src/core/megaloc_encoder.py`, `weights/hcmc_v3/`):**
   - Sử dụng `gmberton/MegaLoc` (`DINOv2-ViT-B/14 + SALAD`), trích xuất vector `8448-D` L2-normalized và chiếu qua **`PCA-1024` (`whiten=False`, giữ `55.57%` phương sai)**.
   - Lưu chỉ mục tham chiếu **`37,697` ảnh đường phố TP.HCM** ở dạng `float16` (`megaloc_ref_pca512_fp16.npy`), chỉ chiếm **~77 MB RAM** và truy vấn chia khối (`chunk_size = 8,192`) không gây tràn RAM.
   - **Quyết định thực nghiệm Gate V3-4 (`LoRA vs Zero-shot`):** Khi huấn luyện Fine-tune LoRA trên Google Colab T4 (`n_test = 3,327`), `Acc@200m` đạt `37.96%` (bằng Zero-shot `37.96%`, `delta = 0.0%`), nên hệ thống chọn **`REJECT_LORA_KEEP_ZEROSHOT`** theo kỷ luật thực nghiệm để giữ ổn định biểu diễn gốc của MegaLoc.
   - **Hội tụ đa chuỗi (`compute_vpr_consensus`):** Trong bán kính `250 m`, hệ thống đếm số `distinct_sequences` độc lập để tránh việc nhiều khung hình dashcam lặp lại của 1 chuyến xe gây tự tin giả.
3. **Nhánh Định vị Vùng TP.HCM & Neo Thị giác (`src/retrieval/hcmc_localizer.py`, `weights/geoclip_hcmc/`):**
   - Fine-tune `TrainableImageEncoderMLP` (`768 -> 512-D`) + `HCMCGeoLocationEncoder` với multi-scale RFF `sigmas = [1, 16, 256, 2048, 8192]` trên lưới **`31,014` tọa độ** tại TP.HCM (`8,992` train / `1,125` val / `1,125` test, `40 epochs`).
   - Kết hợp **46 Visual Centroid Anchors (`270` vector đa góc nhìn `768-D float16`)** để bảo toàn độ chính xác cao ở các địa danh biểu tượng lớn (Nhà thờ Đức Bà, Bưu điện Trung tâm, Công viên Gia Định, ...).
4. **Nhánh Ngữ cảnh Cảnh quan (`Places365 ResNet-50`):**
   - Cho biết ảnh thuộc bối cảnh nào (`park`, `bridge/landmark`, `market`, `religious`, `cafe`, `restaurant`, ...) và tổng khối lượng xác suất thuộc danh mục du lịch (`mapped_mass`).

### Giai đoạn 3 — Cổng An toàn `OOD Guard 2A` (`src/retrieval/ood_guard.py`)
Kiểm tra 3 nhóm ngưỡng hiệu chuẩn trên `eval_manifest_dev.csv (N = 58)` trong `configs/places365/ood_guard_config.json`:
1. **CLIP Negative Non-Place:** `neg_max >= 0.19` (`OOD_CLIP_NEGATIVE`) hoặc `(neg_max - pos_max) >= 0.08` khi `mapped_mass < 0.25` (`OOD_CLIP_NEGATIVE_LOW_SCENE`).
2. **Unmapped Scene:** `mapped_mass < 0.22` và `cat_text_max < 0.24` (`OOD_UNMAPPED_SCENE`).
3. **Nước ngoài (`Global 100K`):** Top-5 dự đoán toàn cầu nằm ngoài khung tọa độ Việt Nam (`lat ∈ [7.5, 24.0]`, `lon ∈ [101.5, 113.0]`) với `global_geo_max >= 0.44` và hơn Việt Nam `>= 0.11` (`OOD_OUTSIDE_VIETNAM_GEO`).
- **Quy tắc Override an toàn (`hcmc_v3_engine.py`):** Chỉ cho phép vượt cảnh báo khi có bằng chứng TP.HCM rất mạnh: `ocr_score >= 92.0` (tên POI duy nhất), `vpr_top1_sim >= 0.38` kèm `distinct_sequences >= 2` trong `250 m`, `vpr_top1_sim >= 0.65`, hoặc `va_top1_sim >= 0.78` với biên độ `>= 0.04`.

### Giai đoạn 4 — Trọng tài Hợp nhất 5 Tầng (`select_primary_anchor`) & Rải Đa cụm (`extract_spatial_hypotheses`)
Thứ tự ưu tiên từ cao xuống thấp:
1. **`CONFIRMED_OCR_MATCH` (`OCR_MATCH`):** OCR khớp biển tên POI đặc trưng (hoặc được phân giải chi nhánh gần tọa độ VPR/GeoCLIP nhất).
2. **`CONFIRMED_VPR_MATCH` (`MEGALOC_VPR_CONSENSUS`):** MegaLoc hội tụ `>= 2` ảnh từ `>= 2` sequence khác nhau trong `250 m` và `top1_sim >= 0.30`.
3. **`SUGGESTIONS_ONLY` (`VPR_CORRIDOR_ASSISTED`):** OCR đọc được tên đường + có hit MegaLoc nằm trong `<= 450 m` quanh hành lang đường đó.
4. **`VISUAL_ANCHOR_RESCUE` (`vpr_sim < 0.20`) / `GEOCLIP_REGIONAL_RESCUE` (`vpr_sim < 0.185`):** Khi ảnh thuộc công viên/góc nhìn thoáng mà MegaLoc yếu, tự động nhường quyền dẫn đường lại cho GeoCLIP-HCMC để không mất độ chính xác trên các địa danh biểu tượng.
5. **`MEGALOC_TOP1_SUGGESTION` (`vpr_sim >= 0.185`):** Giữ MegaLoc làm cụm chính `C1` và tách các cụm độc lập `C2..C4` (cách nhau `>= 0.8 km` bằng greedy NMS) + cụm `GEOCLIP` (nếu cách `>= 1.0 km`) vào danh sách Top-5 ở chế độ `HYBRID_DOMINANT_PLUS_ALT` hoặc `MULTI_CLUSTER_DIVERSE`.

### Giai đoạn 5 — Truy hồi POI Sạch, Phạt Lệch Cảnh & Địa chỉ Offline (`hcmc_localizer.py`, `address_formatter.py`)
1. **Lọc dữ liệu POI (`5,709` điểm hợp lệ sau lọc từ `2,573` OSM + `3,795` Catalog V2):**
   - Khử trùng theo tên chuẩn hóa trong bán kính `40 m`.
   - `is_valid_landmark_poi` lọc bỏ `338+` đoạn đường/hẻm gắn nhầm nhãn cầu (`Hẻm...`, `Đường số...`, `Nhánh...`) và loại bỏ các bản ghi nhiễu ngắn `<= 3` ký tự (`fpt`, `Cầu`, `Voi`, `157`) ở cả 2 nguồn dữ liệu.
2. **Hàm chấm điểm POI quanh mỗi tâm cụm (`snap_pois_around_point`):**
   $$\text{Score} = 0.36 \cdot e^{-d_{\text{km}}} + 0.22 \cdot \text{CLIP}_{\text{cal}} + 0.34 \cdot \text{SceneBonus} + \text{PublicBonus} + \text{VA\_Boost} + \text{OCR\_Boost} + \text{CorridorBoost} - \text{ScenePenalty}$$
   - Trong đó `ScenePenalty = 0.24` kích hoạt khi `Places365` tự tin cao (`>= 0.45`) nhưng POI lại trái hẳn bối cảnh (`scene_bonus < 0.12`, không có OCR/VA bảo kê) — giúp ảnh công viên không bị trôi sang quán cà phê hay chung cư bên cạnh.
   - `dedup_by_name = True` đảm bảo không lặp cùng 1 tên POI (như nhiều nhịp cầu) trong Top-5.
3. **Chuẩn hóa & Suy luận Địa chỉ Tiếng Việt 100% Offline (`address_formatter.py`):**
   - Chuyển đổi mọi biến thể `"District 1"` → `"Quận 1"`, `"Thu Duc City"` → `"TP. Thủ Đức"`, `"Binh Thanh District"` → `"Quận Bình Thạnh"`, `"11"` → `"Quận 11"`, `"Ho Chi Minh City"` → `"TP. Hồ Chí Minh"`.
   - Với **62.2% POI OSM thiếu `address` gốc**, `OfflineDistrictResolver` suy luận Quận/Huyện đáng tin cậy nhất từ các POI có nhãn địa giới lân cận (`<= 1.8 km`, trọng số khoảng cách $1/(d+0.05)$) kết hợp bảng tâm 24 đơn vị hành chính TP.HCM, hiển thị trung thực dạng **`Khu vực Quận Bình Thạnh, TP. Hồ Chí Minh`** — tuyệt đối **không gọi API ngoài** và **không bịa số nhà**.

### Giai đoạn 6 — Lớp Bảo mật Công khai & Giao diện Tương tác (`public_response.py`, `map_builder.py`, `app_v2_test.py`)
- **`sanitize_public_response()`:** Áp dụng whitelist nghiêm ngặt (`PUBLIC_ROOT_KEYS`, `PUBLIC_CANDIDATE_KEYS`), loại bỏ triệt để toàn bộ trường nội bộ thuộc `FORBIDDEN_INTERNAL_KEYS` (`reason_codes`, `combined_score`, `ranking_score`, `text_sim`, `visual_anchor_sim`, `hypothesis_id`, `hypothesis_sim`, `scene_match_level`, `arbiter_decision`, `vpr_evidence`, `geoclip_evidence`, `ocr_evidence`, `ood_signals`, `warnings`).
- **Giao diện người dùng (`debug_mode = False` mặc định):**
  - Hiển thị thẻ Top-5 sạch với Tên, Loại hình, **Địa chỉ Tiếng Việt**, nút **`✅ Chọn địa điểm này`**, nút **`📍 Mở Google Maps`**.
  - Cho phép người dùng bật **`📍 So Sánh Với Tọa Độ Thực Tế`** (`lat, lon`) để đối chiếu khoảng cách thực tế tới gợi ý #1, địa điểm đã chọn và toàn bộ Top-5 ngay trên thẻ và bản đồ Folium mà không làm lộ logic chấm điểm.
  - Bấm chọn bất kỳ thẻ nào dùng lại kết quả trong `st.session_state["v35d_pred_cache"]` (**không re-inference mô hình AI**), highlight ghim xanh lá đậm (`darkgreen`) trên bản đồ Folium và xuất sẵn `selected_place_payload`.

---

## 4. Đặc tả Chi tiết Kết quả Đầu ra (Output Specification)

### 4.1. Đầu ra Công khai cho Người dùng & API Production (`sanitize_public_response`)
Dạng JSON chuẩn dùng cho Frontend hiển thị và Backend (`BE_Travel`) tiêu thụ:

```json
{
  "request_id": "8c1e74f2-9d0a-4a56-9a3f-71c5f9b41e02",
  "status_code": "SUGGESTIONS",
  "status_message": "Gợi ý các địa điểm phù hợp nhất — hãy chọn địa điểm đúng với ảnh của bạn.",
  "estimated_radius_text": "Bán kính lân cận (~400 m)",
  "candidates": [
    {
      "rank": 1,
      "poi_id": "hcmc_osm_...",
      "name": "Công viên 23 tháng 9",
      "category_label": "Công viên",
      "address": "Quận 1, TP. Hồ Chí Minh",
      "district": "Quận 1",
      "province": "TP. Hồ Chí Minh",
      "lat": 10.769123,
      "lon": 106.693456,
      "map_url": "https://www.google.com/maps?q=10.769123,106.693456"
    }
  ]
}
```
*Quy ước 3 trạng thái công khai `status_code`:*
- **`MATCHED`:** Ánh xạ từ `CONFIRMED_OCR_MATCH`, `CONFIRMED_VPR_MATCH`, `CONFIRMED_LOCAL_AREA`.
- **`SUGGESTIONS`:** Ánh xạ từ `SUGGESTIONS_ONLY`.
- **`NOT_FOUND`:** Ánh xạ từ `UNKNOWN` (OOD Guard chặn hoặc không có ứng viên) với `candidates = []`.

### 4.2. Đầu ra Khi Người dùng Chọn Địa Điểm (`selected_place_payload`)
Được tạo bởi `build_selected_place_payload()` ngay khi người dùng bấm **`✅ Chọn địa điểm này`**, sẵn sàng gửi về BE lưu lịch trình/gợi ý:

```json
{
  "request_id": "8c1e74f2-9d0a-4a56-9a3f-71c5f9b41e02",
  "selection_source": "user_top5_pick",
  "selected_rank": 1,
  "poi_id": "hcmc_osm_...",
  "name": "Công viên 23 tháng 9",
  "category_label": "Công viên",
  "address": "Quận 1, TP. Hồ Chí Minh",
  "district": "Quận 1",
  "province": "TP. Hồ Chí Minh",
  "lat": 10.769123,
  "lon": 106.693456,
  "map_url": "https://www.google.com/maps?q=10.769123,106.693456"
}
```

### 4.3. Đầu ra Kỹ thuật Nội bộ (`Raw Debug JSON` — Chỉ mở khi bật toggle `Debug`)
Dùng nội bộ cho nghiên cứu và đánh giá sai số: chứa `status` chi tiết (`CONFIRMED_OCR_MATCH` / `CONFIRMED_VPR_MATCH` / `CONFIRMED_LOCAL_AREA` / `SUGGESTIONS_ONLY` / `UNKNOWN`), `arbiter_decision` (`selected_branch`, `reason`, `vpr_top1_sim`, `va_top1_sim`, `gc_spread_km`), `uncertainty` (`expected_error_meters`, `error_tier_label`), `vpr_evidence`, `geoclip_evidence`, `ocr_evidence`, `spatial_hypotheses`, `scene_categories`, `warnings`, và các điểm thành phần trên từng `candidate` (`combined_score`, `text_sim`, `scene_compat`, `scene_match_level`, `reason_codes`, `hypothesis_id`, `hypothesis_sim`).

---

## 5. Tổng hợp Kết quả Thực nghiệm & Kiểm chứng (Số liệu Bảo vệ Hội đồng)

### 5.1. Hiệu quả Huấn luyện Cục bộ TP.HCM (`GeoCLIP-HCMC v2`, Test `n = 1,125`)
| Chỉ số trên Locked Test TP.HCM (`n = 1,125`) | `GeoCLIP Gốc (Pretrained)` | `GeoCLIP-HCMC v2 (Fine-tuned)` | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Mean Error (km)** | `10.10 km` | **`5.82 km`** | Giảm `42.4%` |
| **Median Error (km)** | `9.61 km` | **`4.62 km`** | Giảm `51.9%` |
| **`Acc@500m`** | `2.84%` | **`30.22%`** | **Gấp `10.6x`** |
| **`Acc@1km`** | `5.69%` | **`31.82%`** | **Gấp `5.6x`** |
| **`Acc@5km`** | `29.24%` | **`52.09%`** | `+22.85` điểm % |

### 5.2. Định chuẩn MegaLoc VPR & Nén Chỉ mục (`Locked Street Test`, `n = 3,327`)
- **Độ phủ tham chiếu lý tưởng (`37,697` ảnh Ref, 0 trùng chuỗi với Val/Test):** `<= 200 m`: **`91.19%`**, `<= 500 m`: **`98.62%`**, `<= 1 km`: **`99.91%`**.
- **So sánh chiều nén trên `n = 3,327`:**
  - Full `8448-D` Top-1: Median = `2,453.1 m`, `Acc@200m = 39.50%`, `Acc@500m = 42.50%`.
  - `PCA-512` Top-1: Median = `3,693.0 m`, `Acc@200m = 36.13%` (tụt `3.37%`).
  - **`PCA-1024 (whiten=False)` Top-1 (bản chọn chính thức):** Median = **`3,033.2 m`**, `Acc@50m = 29.79%`, `Acc@200m = 37.96%`, `Acc@500m = 40.58%`, `Acc@1km = 42.62%`, `Acc@5km = 59.66%`.

### 5.3. Đối chứng Hệ thống Hợp nhất trên 2 Tập Ảnh Thực tế (`V3-5c`)
| Tập đánh giá | Chỉ số | `GeoCLIP-HCMC` | **`HCMC Unified V3-5c`** | Ý nghĩa |
| :--- | :--- | :---: | :---: | :--- |
| **`Stage 4 Holdout` (`n = 16`, Địa danh nổi tiếng)** | **Median / Mean Error** | `17.0 m / 0.8163 km` | `105.5 m / 0.9439 km` | Giữ vững định vị chuẩn tâm |
| | **`Acc@500m / Acc@1km`** | `75.0% / 75.0%` | **`75.0% / 75.0%`** | Không suy giảm biểu tượng lớn |
| | **POI Top-1 / Top-5** | `9/16` / `11/16` | **`10/16` / `12/16`** | Cải thiện nhận diện POI |
| **`Hard-20` (`n = 40`, Địa điểm khó/chợ/cầu)** | **Median / Mean Error** | `4,234.3 m / 4.3787 km` | **`373.6 m / 2.6099 km`** | **Giảm Median Error `11.3x`** |
| | **`Best-of-Top-5` Median / `Acc@1km`** | `-` | **`221.4 m / 75.68%`** | Nhờ rải đa cụm `C1..C4` |
| | **POI Top-1 / Top-5 Hit** | `2/40 (5.0%)` / `2/40 (5.0%)` | **`8/40 (20.0%)` / `18/40 (45.0%)`** | **Top-5 Hit tăng gấp `9x`** |
| | **POI rác đường / Trùng tên Top-5** | Nhiều rác / có trùng | **`0` / `0`** | Sạch hoàn toàn gợi ý |
| **An toàn & Biển hiệu** | **`P6 OOD Guard` (`n = 20`)** | `-` | **`16/20 (80.0%)`**, OCR FP `0/20` | Chặn đồ vật/nước ngoài an toàn |
| | **Biển hiệu Tiếng Việt (`n = 20`)** | `-` | **Top-1 = `17/20 (85.0%)`** | Nhận diện bảng hiệu chuẩn xác |

### 5.4. Kiểm chứng Tự động Hóa & Bảo mật (`V3-5d`)
- **Toàn bộ Test Suite hệ thống:** **`127 / 127` unit & integration tests PASS (`80.574s`)**.
- **Test bổ sung sau hoàn thiện So sánh Tọa độ Thực tế ở UI Người dùng:** **`10 / 10` tests PASS (`3.191s`)** trong `test_v3_5d_user_ui_and_selection.py` + `test_hcmc_v3_pipeline.py`.
- **Kiểm tra dữ liệu gốc:** `data/vietnam_landmarks.csv` bất biến (`SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`).
- **Xác minh Anti-Leakage:** `100%` trong `> 5,500` POI TP.HCM hợp lệ sinh được địa chỉ Tiếng Việt không rỗng, `0` chuỗi `"District X"` / `"Ho Chi Minh City"`, `0` khóa thuộc `FORBIDDEN_INTERNAL_KEYS` lọt ra payload công khai.

---

## 6. Bộ Câu hỏi Phản biện Hội đồng & Hướng Trả lời Gợi ý (Q&A)

1. **Hỏi: Vì sao nhóm tự xây dựng pipeline multi-stage thay vì chỉ gọi API GPT-4o / Gemini hoặc Google Vision?**  
   *Trả lời:* Chi phí API của mô hình lớn tăng tuyến tính theo lượt quét, phụ thuộc cloud và không đảm bảo trả ra đúng `poi_id`/tọa độ địa phương khớp database VivuPlan đối với những cầu nhỏ, chợ truyền thống hay công viên khu vực. Kiến trúc self-hosted chạy 100% offline (`PCA-1024 float16 ~77 MB`, 0 đồng API) vừa bảo mật dữ liệu ảnh (xóa EXIF trước xử lý) vừa cải thiện độ chính xác địa phương từ Median `9.61 km` (GeoCLIP gốc) xuống `373.6 m` trên tập Hard-20 (và `221.4 m` ở Best-of-Top-5).

2. **Hỏi: Tại sao huấn luyện LoRA cho MegaLoc xong nhưng lại quyết định không dùng (`REJECT_LORA_KEEP_ZEROSHOT`)?**  
   *Trả lời:* Trên bộ Locked Street Test độc lập (`n = 3,327`), mô hình LoRA đạt `Acc@200m = 37.96%`, không vượt được Zero-shot (`37.96%`, `delta = 0.0%`). Thay vì cố dùng trọng số fine-tune chỉ vì đã train, nhóm đặt cổng kiểm định định lượng (`Gate V3-4`) để giữ nguyên Zero-shot vốn tổng quát hơn và kết hợp `Smart Arbiter` cùng `GeoCLIP-HCMC` — nhờ đó mới giữ được chất lượng cả hai nhóm ảnh đường phố lẫn ảnh công viên/biểu tượng.

3. **Hỏi: Làm sao hệ thống xử lý khi người dùng tải ảnh không phải địa điểm (ly cà phê, thú cưng) hoặc cảnh ở nước ngoài?**  
   *Trả lời:* Ảnh đi qua **`OOD Guard 2A`** kết hợp 3 nguồn tín hiệu (`CLIP negative prompts`, `Places365 mapped_mass`, và đối chiếu toàn cầu `GeoCLIP Global 100K`). Trên 20 ảnh OOD thử nghiệm (`P6`), hệ thống chặn đúng `80.0%` (`16/20`) và có cơ chế `Strict Override` để không chặn nhầm các ảnh đường phố/biển hiệu thực sự tại TP.HCM.

4. **Hỏi: Dữ liệu OSM thiếu tới 62.2% địa chỉ (`address = None`) thì hệ thống làm thế nào để hiển thị địa chỉ mà không gọi Google Geocoding?**  
   *Trả lời:* Nhóm xây `OfflineDistrictResolver` (`src/retrieval/address_formatter.py`) dùng chính các POI đã có nhãn địa giới trong bán kính `<= 1.8 km` (bỏ phiếu có trọng số khoảng cách) kết hợp bảng tâm 24 đơn vị hành chính TP.HCM để suy luận ra mức Quận/Huyện (`Khu vực Quận Bình Thạnh, TP. Hồ Chí Minh`), đồng thời chuẩn hóa `"District X"` → `"Quận X"`. Cách này **tuyệt đối trung thực, 0 đồng API và không tự bịa số nhà**.

5. **Hỏi: Khi đưa hệ thống lên Web Production (`BE_Travel` + Frontend), làm sao tránh lộ thuật toán chấm điểm và dữ liệu nội bộ?**  
   *Trả lời:* Toàn bộ đầu ra đi qua bộ lọc trắng `sanitize_public_response()` (`src/retrieval/public_response.py`) chỉ trả các trường hiển thị tối thiểu (`name`, `category_label`, `address`, `lat`, `lon`, `map_url`), xóa 100% `reason_codes`, `combined_score`, `VA/C1` và các vector bằng chứng; đồng thời hỗ trợ người dùng chọn chính xác 1 địa điểm từ Top-5 (`selected_place_payload`) gửi thẳng về Backend tạo lịch trình.

---

## 7. Mở rộng Kiến trúc Đa khu vực (`TP.HCM + Tỉnh Lâm Đồng — LD-0..LD-4`)

Để chứng minh khả năng nhân rộng theo từng tỉnh thành mà **không cần sửa code lõi thuật toán hay trùng lặp backbone**, hệ thống được tham số hóa thành **Region Pack (`configs/regions/<region_id>.json`)** điều phối qua `MultiRegionRouter` (`src/retrieval/multi_region_router.py`):

1. **Tổng quan 2 Region Packs đang hoạt động đồng thời trên RAM (`RSS ~ 3.97 GB`):**
   - **`hcmc` (TP. Hồ Chí Minh):** `31,014` điểm lưới GeoCLIP-HCMC + `37,697` ảnh MegaLoc `PCA-1024` + `46` Visual Anchors + `5,532+` POIs.
   - **`lamdong` (Tỉnh Lâm Đồng):** **Adaptive 3-Zone GPS Gallery (`26,495` điểm** tập trung ở Đà Lạt, Bảo Lộc và hành lang QL20, tránh lãng phí lưới ở rừng sâu) + `15,341` ảnh MegaLoc `PCA-1024` + `54` Visual Anchors (`228` vectors) + `1,487` POIs Lâm Đồng + `OfflineRegionAdminResolver` suy luận 12 TP/Huyện Lâm Đồng.
2. **Hiệu quả thực chứng trên tập khó `Hard-20 Lâm Đồng` (`n = 39` ảnh thật):**
   - **`Base Pretrained GeoCLIP`:** Median = `67.551 km`, `Acc@1km = 2.56%`, `POI Top-5 = 0.0%`.
   - **`GeoCLIP-LamDong v1`:** Median = `1.045 km` (giảm `98.5%`), `Best-of-Top-5 = 205 m`, `Acc@1km = 48.72%`, `POI Top-5 = 56.41%`.
   - **`LamDong Unified V3`:** Median = **`0.291 km` (`291 m`)** (giảm **`99.6%`**), `Best-of-Top-5 = 84 m`, `Acc@500m = 51.28%`, `Acc@5km = 76.92%`, `POI Top-1 / Top-5 = 46.15% / 66.67%`.
3. **Kiểm định Định tuyến Tự động Chéo tỉnh (`Auto: TP.HCM ↔ Lâm Đồng`, `n = 79`):**
   - Tỷ lệ định tuyến đúng tỉnh ở chế độ `Auto`: **Lâm Đồng `38/39 (97.44%)`**, **TP.HCM `37/40 (92.50%)`**, **Tổng hợp `75/79 = 94.94%`** với độ trễ trung vị `3,450.6 ms` CPU (~`+212 ms` so với chạy riêng 1 tỉnh nhờ dùng chung OCR + CLIP + MegaLoc trong 1 lượt).

---

## 8. Nghiệm thu Cuối `V4-4` & Production API (23/12/2026)

### 8.1. Kiểm toán Rò rỉ Dữ liệu — Đính chính số liệu Lâm Đồng
- Kiểm toán mức embedding (`tools/build_lamdong_fb_real_manifest.py check-embed`) phát hiện **11/39 ảnh Hard-20 Lâm Đồng** có vector Visual Anchor gần trùng ảnh (CLIP cosine `0.979–0.996`; hai ảnh khác nhau của cùng địa danh thường chỉ `0.80–0.93`). Nguyên nhân: cả tập Hard-20 lẫn kho anchor đều lấy từ Wikimedia, và bộ chặn `dHash <= 4` không bắt được cùng một ảnh ở độ phân giải/khung cắt khác.
- Đã loại **13 vector** (`196 → 183`, giữ đủ `39` anchor), bổ sung chốt chặn embedding (`cosine >= 0.97`) vào `tools/ingest_tourism_reference_bank.py`. Kiểm toán lại: **PASS** (cosine cao nhất `0.958`).
- **Hệ quả:** các con số V4-1..V4-3 trước đó (Median `27 m`, Top-1 `61.54%`, Top-5 `82.05%`) **bị thổi phồng bởi rò rỉ**. Số liệu sạch dùng để bảo vệ là bảng 8.2.

### 8.2. Benchmark 3 Tập trên kho anchor sạch (`docs/places365/lamdong_v3_eval_results.json`)

| Tập | Chỉ số | Kết quả | Gate |
|---|---|---|---|
| A — Hard-20 Lâm Đồng (`n = 39`) | Median / Mean | `204 m` / `7.889 km` | `<= 150 m` — **chưa đạt** |
| A | `Acc@500m` / `Acc@1km` / `Acc@5km` | `64.10%` / `69.23%` / `79.49%` | — |
| A | POI Top-1 / Top-5 / Best-of-Top-5 median | `51.28%` / `69.23%` / `0 m` | `65%` / `85%` — **chưa đạt** |
| B — Blind `imagelamdong/` (`10` ảnh confirmed) | Top-1 / Top-5 / Best-of-Top-5 median | `40%` / `50%` / `411 m` | — |
| B | OOD chặn nhầm cafe/khách sạn | `0/1 = 0%` | `<= 5%` — đạt (mẫu rất nhỏ) |
| C — Auto-routing (`n = 79`) | Tổng / Lâm Đồng / TP.HCM | `92.41%` / `94.87%` / `90.00%` | `>= 92%` — đạt, **0 hồi quy TP.HCM** |
| Độ trễ | Median Set A (CPU) | `4,959 ms` (`+10.84%`) | `<= 15%` — đạt |

### 8.2b. Sau khi build lại Wikimedia & gộp kho anchor (`48` anchor / `255` vector, kiểm toán rò rỉ PASS)
- Tập A: Median **`69 m`** (đạt Gate `<= 150 m`), POI Top-1 / Top-5 **`56.41%` / `69.23%`** (chưa đạt `65%` / `85%`), độ trễ `+2.85%`.
- Tập B (`10` ảnh): Top-1 / Top-5 `30%` / `40%` (kém kho sạch `1/10` ảnh — Datanla nhầm Pongour). Tập C: `92.41%`, 0 hồi quy TP.HCM.
- Chi tiết & cách hoàn tác: [`lamdong_v4_report.md` mục 4.5](./lamdong_v4_report.md).

### 8.3. Production API (`src/api/`)
- `GET /api/v1/health`, `POST /api/v1/places/recognize`, `POST /api/v1/places/select` — 3 lớp chống rò rỉ (allowlist → scrub đệ quy `FORBIDDEN_INTERNAL_KEYS` → `response_model`), 1 lock suy luận + hàng đợi giới hạn + LRU region pack (`VIVUPLAN_MAX_LOADED_REGIONS`), xóa EXIF/GPS trước khi suy luận.
- Hướng dẫn tích hợp `BE_Travel`: [`production_api_and_be_integration_guide.md`](./production_api_and_be_integration_guide.md).

### 8.4. Câu hỏi phản biện gợi ý
- **"Vì sao số liệu Lâm Đồng giảm so với báo cáo V4-3?"** → Nhóm tự kiểm toán và phát hiện rò rỉ ảnh giữa tập test và kho tham chiếu; số liệu mới là số liệu sạch, có công cụ kiểm toán tái lập được và chốt chặn tự động để không tái phạm.
