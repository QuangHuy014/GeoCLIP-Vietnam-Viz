# Báo cáo V5 — Nhận diện Địa điểm Lâm Đồng từ Ảnh (VivuPlan)

- **Ngày:** 24/12/2026 · **Nhánh:** `image` · **Phạm vi:** tỉnh Lâm Đồng (TP.HCM giữ engine V3)
- **Kế hoạch & số liệu chi tiết từng giai đoạn:** [`lamdong_v5_poi_retrieval_plan.md`](./lamdong_v5_poi_retrieval_plan.md)
- **Hướng dẫn tích hợp API cho BE:** [`production_api_and_be_integration_guide.md`](./production_api_and_be_integration_guide.md) (mục 5.2b)

---

## 1. Tóm tắt

Người dùng gửi một bức ảnh lấy trên mạng hoặc do người khác chụp ở Lâm Đồng. Hệ thống trả **5 địa điểm (POI) có khả năng nhất**, mỗi địa điểm có **% tin cậy đã hiệu chỉnh**, địa chỉ tiếng Việt, tọa độ và `poi_id` khớp CSDL VivuPlan.

Bản cũ (V3/V4) đoán tọa độ GPS rồi lấy POI ở gần nên thường **đúng khu nhưng sai tên**. V5 đổi hẳn cách làm: **so ảnh với kho ảnh mẫu của từng POI**, dùng model nhóm tự fine-tune (MegaLoc + LoRA) và một bộ chấm điểm học được, có lựa chọn "không có trong danh sách".

| Chỉ số trên T1 (228 ảnh internet chưa từng có trong kho) | V4-4 (cũ) | **V5** | Chỉ tiêu |
|---|---|---|---|
| Top-5 (địa điểm đúng nằm trong 5 gợi ý) | 34,65% | **89,91%** | ≥ 90% (thiếu 1 ảnh) |
| Top-1 | 18,86% | **71,05%** | ≥ 70% ✅ |
| Top-5 nhóm địa điểm ít nổi tiếng (`long_tail`) | 24,22% | **85,94%** | ≥ 85% ✅ |
| Top-5 quán cà phê | 4,17% | **100%** (24 ảnh) | — |
| Sai số hiệu chỉnh % tin cậy (ECE) | — | **0,067** | ≤ 0,08 ✅ |
| Độ trễ CPU laptop (chỉ Lâm Đồng) | 3,0 s | **0,48 s** (1–1,8 s khi bật OCR) | ≤ 6 s ✅ |
| TP.HCM | — | **0 hồi quy** | 0 ✅ |

Trên tập VAL (388 ảnh khác nguồn, khó hơn) model nhóm train đạt Top-1 **64,4%** / Top-5 **83,3%**, so với 59,0% / 79,1% của MegaLoc gốc.

---

## 2. Bài toán và vì sao đổi hướng

| Vấn đề của V3/V4 | Bằng chứng |
|---|---|
| Đoán GPS rồi "hút" POI lân cận → đúng khu, sai tên | Ảnh Chợ Đà Lạt ra TTC Ngọc Lan, ảnh Hồ Xuân Hương ra Dalat Palace |
| Train trên ảnh dashcam đường phố, không phải ảnh du lịch | MegaLoc-LĐ `Acc@1km = 8,8%`; GeoCLIP-LĐ `Acc@1km = 24,6%` |
| Kho ảnh mẫu quá mỏng | 48 POI / 255 ảnh (~5 ảnh/POI) |
| Nhánh dự phòng GeoCLIP sinh "5 kết quả đều sai" | `GEOCLIP_REGIONAL_RESCUE` quyết định 129/228 ảnh T1 |

**Cách nhìn mới:** đây là bài toán **nhận diện địa điểm trong một danh sách đóng** (instance retrieval) chứ không phải hồi quy tọa độ. Nếu một địa điểm có đủ ảnh mẫu, ảnh mới của nó sẽ giống các ảnh mẫu hơn ảnh của nơi khác.

---

## 3. Kiến trúc V5 (đang chạy trong API/UI)

```mermaid
flowchart TD
    IN["Ảnh người dùng<br/>(Google / internet / ảnh người khác chụp)"] --> PRE["Xóa EXIF, chuẩn hóa RGB<br/>image_input.py"]
    PRE --> ENC["MegaLoc + LoRA do nhóm fine-tune<br/>descriptor 8448-D · place_encoder.py"]
    ENC --> KNN["Tra kho ảnh POI: 3.552 ảnh · 131 POI<br/>kNN-50 bỏ phiếu theo POI → Top-10<br/>poi_gallery_index.py"]
    PRE --> OCR["EasyOCR biển hiệu → khớp tên POI<br/>ocr_poi_matcher.py (tùy chọn)"]
    KNN --> FEAT["Đặc trưng mỗi ứng viên: tỷ lệ phiếu, độ giống max / trung bình-3,<br/>khoảng cách tới #1, hạng, độ giống chuẩn hóa theo POI, điểm OCR"]
    OCR --> FEAT
    FEAT --> RR["Bộ chấm điểm softmax có lựa chọn 'không có trong danh sách'<br/>NullSoftmaxScorer · poi_rerank.py<br/>→ thứ hạng mới + % tin cậy + P(ngoài danh sách)"]
    RR --> TIER{"% tin cậy Top-1"}
    TIER -- "≥ 60%" --> H["🟢 HIGH — Khớp cao"]
    TIER -- "20–60%" --> M["🟡 MEDIUM — Gợi ý, hãy chọn đúng địa điểm"]
    TIER -- "< 20%" --> L["🟠 LOW — Không chắc chắn<br/>(vẫn trả 5 gợi ý)"]
    H & M & L --> SAN["sanitize_public_response()<br/>Top-5 + confidence_pct + địa chỉ tiếng Việt + poi_id"]
    SAN --> API["FastAPI /api/v1/places/recognize<br/>Streamlit app_v2_test.py"]
```

Mỗi file trọng số khi nạp đều được kiểm tra SHA-256 (`weights/lamdong_v5/v5_runtime_manifest.json`). Runtime chạy **hoàn toàn offline**.

### Chế độ `auto` (tự đoán ảnh thuộc vùng nào)

```mermaid
flowchart LR
    IMG["Ảnh"] --> V5["V5 Lâm Đồng"]
    V5 -->|"% Top-1 ≥ 0,6 và<br/>P(vùng Lâm Đồng) ≥ ngưỡng"| ANS5["Trả lời ngay bằng V5"]
    V5 -->|"chưa đủ tự tin"| SCORE["Chấm vùng bằng gói V3<br/>(TP.HCM V3 + gói V3 Lâm Đồng cũ)"]
    SCORE -->|"chọn Lâm Đồng"| ANS5b["Câu trả lời vẫn do V5"]
    SCORE -->|"chọn TP.HCM"| ANSH["HCMCV3Engine (không đổi)"]
```

Gói V3 Lâm Đồng cũ được giữ lại **chỉ để chấm vùng**. Lần đầu nối V5 làm bộ định tuyến, tỷ lệ đúng vùng TP.HCM tụt từ 90% xuống 65%, vì % tin cậy của V5 chưa từng thấy ảnh ngoài Lâm Đồng. Cách làm cuối cùng trên Set C: **92,41% đúng vùng** (Lâm Đồng 94,87%, TP.HCM 90%), không ảnh TP.HCM nào bị tụt so với trước.

---

## 4. Dữ liệu

### 4.1. Danh sách POI chủ

`data/lamdong_v1/lamdong_poi_master.csv` có **242 POI**, hợp nhất từ:

- 64 venue nhóm đã chọn;
- 35 anchor (đã bỏ 17 chợ huyện gây nhiễu);
- 137 POI long-tail từ OSM (viewpoint, landmark, religious, cafe, homestay).

POI được gắn `fame_tier` là `famous` hoặc `long_tail`. Có 96 lần gộp bản trùng, ghi trong `lamdong_v5_poi_master_report.json`.

### 4.2. Gom kho ảnh tự động

Công cụ `tools/collect_poi_reference_images.py` tìm ảnh theo tên và tọa độ POI. Nó có cache, giới hạn tốc độ gọi và tôn trọng `Retry-After`.

| Nguồn | Lượt gọi | Ảnh giữ lại |
|---|---|---|
| Openverse (gồm ảnh Flickr CC + Wikimedia) | 1.009 | 637 |
| Wikimedia Commons (tuần tự 1 lượt/s) | — | 389 |
| SerpApi Google Images (gói free, chỉ cho POI còn thiếu ảnh) | 230 / 250 | 3.353 |

```mermaid
flowchart LR
    A["6.888 ứng viên"] --> B["− 1.051 lỗi tải / giải mã"]
    B --> C["− 522 chỉ khớp tọa độ, không ghi tên"]
    C --> D["− 408 lạc đề (cổng CLIP ảnh-chữ)"]
    D --> E["− 333 trùng giữa 2 POI không phân định được"]
    E --> F["− 161 trùng ảnh (SHA / dHash)"]
    F --> G["− 34 lạc cụm"]
    G --> H["4.379 ảnh sạch"]
```

**Luật khớp tên** dùng để quyết định ảnh có đúng là của POI hay không:

- Tên từ 2 từ trở lên phải xuất hiện liền mạch.
- Tên chỉ có 1 từ phải đi kèm địa danh Lâm Đồng. Từ dài ≤ 4 chữ cái thì phải khớp nguyên cụm.
- Chùa và nhà thờ bắt buộc có địa danh Lâm Đồng.
- Loại tiêu đề nhắc tỉnh hoặc nước khác, hoặc nhắc một loại công trình khác (sân bay, đường, trường…).

**Bản quyền:**

- 3.353 ảnh lấy từ web chỉ dùng cho nghiên cứu nội bộ. Repo chỉ lưu URL, nguồn, giấy phép, SHA-256, dHash và embedding, **không lưu ảnh gốc**.
- 1.026 ảnh có giấy phép CC hoặc Public Domain, trong đó 341 ảnh có điều khoản phi thương mại (NC).

### 4.3. POI được hỗ trợ và tách tập

POI `long_tail` có **< 10 ảnh sạch** được xem là "chưa hỗ trợ" (tự tính lại mỗi lần chạy `report`). Kết quả: **132 POI được hỗ trợ**, 121 trong số đó có ≥ 15 ảnh.

| Tập | Số ảnh | Dùng để |
|---|---|---|
| Gallery (kho tra cứu + train LoRA) | 3.552 ảnh / 131 POI | Train, tra cứu |
| VAL (tách theo tác giả/nguồn) | 388 | Chọn checkpoint, train bộ chấm điểm |
| **T1** (ảnh internet chưa từng ở trong kho, nhóm xác nhận 228/228 nhãn) | 228 (100 famous / 128 long_tail) | **Chỉ chấm 1 lần — số chính thức** |
| T4 (ảnh POI chưa hỗ trợ) | 211 (nửa dùng train, 109 dùng test) | Đo khả năng nhận ra ảnh ngoài danh sách |
| Ảnh ngoài Lâm Đồng | 141 train + 40 test (hcmc_hard20) | Lựa chọn "không có trong danh sách" và mô hình vùng |

**Chống rò rỉ giữa kho và T1:** hai ảnh phải khác URL và khác tác giả/nguồn, dHash cách nhau > 4, và cosine CLIP < 0,97. Đã có 8 ảnh bị đưa về gallery vì quá giống.

---

## 5. Chọn model nền và fine-tune

### 5.1. So sánh model nền (zero-shot, chưa fine-tune)

| Model (cách gộp điểm chọn trên VAL) | VAL Top-1 | VAL Top-5 | T1 Top-5 | AUROC trong/ngoài danh sách |
|---|---|---|---|---|
| **MegaLoc** (`max`) | **59,0** | **79,1** | 84,7 | **0,82** |
| SigLIP 2 so400m | 55,7 | 78,1 | 86,8 | 0,59 |
| DINOv2-L | 56,7 | 76,3 | 85,5 | 0,73 |
| CLIP ViT-L/14 | 49,5 | 72,4 | 83,3 | 0,71 |

Trên T1 các model chỉ chênh nhau khoảng ±4 điểm. Với n = 228 thì 1 ảnh là 0,44 điểm, nên mức chênh này chưa đủ để kết luận. VAL tách bạch hơn, và ở đó **MegaLoc tốt nhất cả về Top-1 lẫn khả năng nhận ra ảnh lạ** → chọn MegaLoc làm nền.

### 5.2. Fine-tune MegaLoc + LoRA (Colab T4, 45 phút)

| Thiết lập | Giá trị |
|---|---|
| LoRA | r = 16, gắn vào qkv/proj của 4 block DINOv2 cuối + đầu SALAD, tổng **1,77 M tham số train (0,77%)** |
| Loss / batch | Multi-Similarity; P × K = 16 POI × 4 ảnh |
| Tối ưu | AdamW (LoRA 2e-4, head 2e-5) + cosine, AMP; dừng sớm sau 4 epoch không cải thiện; checkpoint tốt nhất ở epoch 11 theo VAL |
| Tăng cường | Mô phỏng ảnh internet: crop, lật, màu, xám, xoay, blur, chèn chữ/watermark, viền letterbox, nén JPEG |
| Trọng số | `weights/lamdong_v5/megaloc_lora_poi.pt` (7,1 MB). LoRA được gộp vào trọng số nên tốc độ CPU bằng MegaLoc gốc |

| | MegaLoc gốc | **MegaLoc + LoRA** | Δ |
|---|---|---|---|
| T1 Top-1 | 65,79 | 70,18 | +4,39 |
| T1 Top-5 | 84,65 | **89,04** | +4,39 |
| T1 long_tail Top-5 | 78,12 | 84,38 | +6,26 |
| T1 famous Top-5 | 93,0 | 95,0 | +2,0 |
| VAL Top-1 / Top-5 | 59,02 / 79,12 | 64,43 / 83,25 | +5,4 / +4,1 |

Kiểm định McNemar chính xác cho Top-5:

- T1: LoRA sửa đúng 13 ảnh, làm sai 3 ảnh, **p = 0,021**.
- VAL: sửa 24, làm sai 8, **p = 0,007**.

→ Cải thiện có ý nghĩa thống kê. Gate 3 đặt ra mức +5 điểm, thực tế đạt +4,39 (thiếu khoảng 1–2 ảnh). Nhóm vẫn chọn dùng LoRA vì nó tốt hơn model gốc ở mọi chỉ số, trên cả hai tập.

---

## 6. Bộ chấm điểm, % tin cậy và ảnh ngoài danh sách

**Mô hình:** `NullSoftmaxScorer` là hồi quy logistic đa lớp trên K = 10 ứng viên, cộng thêm một lớp "không có trong danh sách":

$$z_i = w^\top x_i,\qquad z_{\text{null}} = v^\top u + b,\qquad p = \operatorname{softmax}([z_1..z_K, z_{\text{null}}]/T)$$

Một mô hình cho ra cùng lúc ba thứ: thứ hạng mới, **% tin cậy hiển thị cho người dùng**, và xác suất ảnh nằm ngoài danh sách.

**Huấn luyện:**

- Train trên VAL, nửa T4 (chia theo POI) và ảnh ngoài vùng.
- Nhiệt độ T được hiệu chỉnh bằng 5-fold out-of-fold, nhóm theo POI.
- T1 chỉ chấm một lần.

**Thử các đặc trưng hình học và OCR:**

- Đối chiếu hình học SIFT + RANSAC chỉ thêm 0~0,9 điểm Top-5, vì đa số POI là cảnh thiên nhiên và ảnh web chụp khác góc nhiều. Do đó runtime không dùng, không cài LightGlue, và không phải lưu ~100–250 MB đặc trưng cục bộ.
- OCR chỉ đọc được tên POI ở 21/616 ảnh, nhưng vẫn giữ lại vì có ích cho quán cà phê và khách sạn có biển hiệu.

| T1 (n = 228) | Không học (chỉ bỏ phiếu) | **Bộ chấm điểm runtime** (`retrieval+poi_z+ocr`) |
|---|---|---|
| Top-1 | 70,18 | **71,05** |
| Top-5 | 89,04 | **89,91** |
| famous Top-1 / Top-5 | — | 82,0 / 95,0 |
| long_tail Top-1 / Top-5 | — / 84,38 | 62,5 / **85,94** |
| landmark / cafe / lưu trú Top-5 | — | 89,2 / 100 / 85,7 |
| ECE % tin cậy Top-1 | 0,076 | **0,067** |
| AUROC trong vs ngoài danh sách | 0,81 | 0,85 |

**% tin cậy khớp thực tế (T1):**

| % tin cậy hệ thống báo | Tỷ lệ đúng thật |
|---|---|
| ~90% | 95% |
| ~71% | 72% |
| ~49% | 63% |
| ~28% | 25% |
| ~13% | 20% |

**Nhãn 3 mức thay cho chặn cứng.** Ảnh T4 là POI Lâm Đồng khác, cảnh rất giống ảnh hợp lệ, nên không thể chặn chúng mà không chặn nhầm nhiều ảnh đúng:

| Ngưỡng % Top-1 | T1 bị gắn "không chắc" | T4 bị gắn "không chắc" | T1 còn lại: Top-5 / Top-1 |
|---|---|---|---|
| 0,10 | 2,2% | 10,1% | 91,0 / 71,7 |
| **0,20** (ranh giới LOW) | **11,0%** | **49,5%** | 92,6 / 76,4 |
| 0,30 | 19,3% | 70,6% | 95,7 / 82,1 |
| 0,40 | 23,2% | 83,5% | 96,6 / 84,6 |

Kết quả hiển thị theo 3 mức: **HIGH ≥ 0,6** "Khớp cao", **MEDIUM ≥ 0,2** "Gợi ý", và **LOW** "Không chắc chắn — có thể địa điểm chưa có trong hệ thống". Ở mức LOW hệ thống vẫn hiện 5 gợi ý, để người dùng tự chọn.

---

## 7. Tích hợp và vận hành

| Hạng mục | Kết quả |
|---|---|
| Engine | `src/retrieval/poi_v5_engine.py` `LamDongPOIV5Engine` (`predict_pil` / `predict_bytes`, cùng định dạng kết quả với `RegionalV3Engine`) |
| Cấu hình | `configs/regions/lamdong.json`: `"engine": "poi_retrieval_v5"`, `"v5_auto_routing_pack": "v3"` |
| Contract API | **Chỉ thêm** các trường tùy chọn `confidence_level`, `confidence_label`, `candidates[].confidence_pct`; `status_code` giữ nguyên tập giá trị (HIGH → `MATCHED`, MEDIUM/LOW → `SUGGESTIONS`); response TP.HCM giữ y hệt; trường nội bộ bị lọc |
| Artifact | `weights/lamdong_v5/`: kho 3.552 × 8448-D fp16 (60 MB, giữ bản đầy đủ vì PCA làm mất ~1 điểm Top-5), `poi_meta.json`, `poi_reranker.json`, manifest SHA-256 |
| Độ trễ / RAM | V5 riêng: 0,48 s/ảnh (tắt OCR), 1–1,8 s (bật OCR), nạp 11 s, RAM ~1,9 GB. Chế độ auto: trung vị ~3,9 s, RSS ~4,9 GB |
| Kiểm thử | 247 test PASS trước GĐ 6; 265 test PASS sau GĐ 6 (thêm test so sánh ChatGPT, gợi ý khu vực, thêm POI). Có test contract, chống lộ trường nội bộ, engine V5 và router |
| Cập nhật 25/12/2026 | Thêm POI **Vòng xoay Trại Mát (Bông Atiso)** từ một ảnh người dùng bị sai (10 ảnh mẫu đã xem tay) → runtime 3.562 ảnh / 132 POI; thêm **gợi ý khu vực** khi OCR đọc được tên phường/huyện (trường API `area_hint`). T1 đo lại không đổi (71,05 / 89,91). Ảnh của người dùng đó: Top-1 đúng nhưng % thấp (8%, LOW) vì POI mới còn ít ảnh, chưa có ảnh đêm thật |

---

## 8. Đối chiếu chỉ tiêu nghiệm thu

| Chỉ tiêu (T1 trừ khi ghi khác) | Mục tiêu | Đạt | |
|---|---|---|---|
| Top-5 | ≥ 90% | 89,91% | ⚠️ thiếu 1 ảnh |
| Top-1 | ≥ 70% | 71,05% | ✅ |
| Top-5 long_tail | ≥ 85% | 85,94% | ✅ |
| ECE | ≤ 0,08 | 0,067 | ✅ |
| Độ trễ CPU | ≤ 6 s | 0,48–1,8 s | ✅ |
| TP.HCM | 0 hồi quy | 0 | ✅ |
| T4: nhận ra ảnh ngoài danh sách | ≥ 80% | ~50% bị gắn LOW (ở mức chặn nhầm 11%) | ❌ → thay bằng nhãn 3 mức |
| T2: Top-1 ảnh đã có trong kho | ≥ 95% | chưa dựng tập T2 | — |

---

## 9. So sánh với ChatGPT (GĐ 6.1)

**Mục đích:** chứng minh hệ thống của nhóm có giá trị khi người dùng đã có sẵn ChatGPT, nhất là với **địa điểm ít nổi tiếng**.

**Cách làm** (chi tiết trong [`lamdong_v5_chatgpt_protocol.md`](./lamdong_v5_chatgpt_protocol.md)):

- **Ảnh:** 80 ảnh T1, gồm 40 famous và 40 long_tail; long_tail chia 25 landmark / 8 lưu trú / 7 cafe theo tỷ lệ. Mỗi POI 1 ảnh, chọn ngẫu nhiên với seed cố định, không nhìn kết quả của bên nào.
- **Làm sạch:** xóa EXIF/GPS và đổi tên file thành mã trung tính.
- **Cách hỏi:** mỗi ảnh một cuộc trò chuyện mới. Câu hỏi cố định có nói trước "ở Lâm Đồng" (V5 cũng chỉ tìm trong Lâm Đồng) và yêu cầu ChatGPT xếp hạng 5 khả năng. Hỏi thêm biến thể không gợi ý tỉnh trên 40 ảnh.
- **Chấm:** tự động khớp tên với danh sách POI chủ (tên + tên khác, bỏ dấu). Ca không rõ do người xem lại. Dùng kiểm định McNemar trên từng cặp ảnh.
- **V5** được chạy trên chính các file đã làm sạch, bằng engine thật có OCR.
- **Công cụ:** `tools/eval_chatgpt_comparison.py` (`prepare` / `v5` / `score`).

**V5 trên đúng 80 ảnh này** (engine thật, có OCR, chạy trên file đã làm sạch, CPU laptop trung vị 1,6 s/ảnh):

| | n | V5 Top-1 | V5 Top-5 |
|---|---|---|---|
| Tất cả | 80 | 72,5% | 87,5% |
| famous | 40 | 82,5% | 95,0% |
| long_tail | 40 | 62,5% | 80,0% |

Nhãn tin cậy: 56 ảnh HIGH, 13 MEDIUM, 11 LOW. Kết quả từng ảnh lưu ở `lamdong_v5_chatgpt_compare_v5.json`.

**Phần ChatGPT: chờ nhóm chạy.**

<!-- CHATGPT_RESULTS_START -->
*Chưa có câu trả lời ChatGPT. Sau khi nhóm điền `..\eval_images\chatgpt_compare\chatgpt_answers.csv`, chạy `tools\eval_chatgpt_comparison.py score` và dán bảng in ra vào đây.*
<!-- CHATGPT_RESULTS_END -->

---

## 10. Giới hạn (nêu thẳng khi bảo vệ)

1. **Danh sách đóng:** chỉ nhận diện được 131 POI có đủ ảnh mẫu. POI chưa có trong kho thì luôn sai tên. Hệ thống chỉ gắn được nhãn LOW cho khoảng một nửa số ảnh loại này.
2. **T1 dễ hơn VAL:** ảnh T1 và phần lớn ảnh kho cùng đến từ Google Images (khác ảnh nhưng cùng kiểu nguồn). Điều này khớp với nghiệp vụ "ảnh lấy trên Google", nhưng VAL (Top-5 83,3%) là ước lượng thận trọng hơn cho ảnh do người dùng tự chụp.
3. **Cỡ mẫu:** với n = 228 thì 1 ảnh tương ứng 0,44 điểm. Các chênh lệch dưới ~3 điểm chưa có ý nghĩa thống kê.
4. **Bản quyền ảnh web:** 3.353 ảnh chỉ dùng cho nghiên cứu. Nếu thương mại hóa phải lọc lại chỉ giữ giấy phép `by`, `by-sa`, `cc0`, hoặc tự chụp bổ sung.
5. **Chưa làm:** tập T2; luật "4 gợi ý sau ưu tiên cùng khu vực"; nhóm chưa duyệt `lamdong_poi_master.csv` (7 POI còn thiếu tọa độ).

---

## 11. Tái lập

```powershell
# Toàn bộ test
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
# Giao diện (offline)
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; .\.venv\Scripts\python.exe -m streamlit run app_v2_test.py
# API
.\.venv\Scripts\python.exe -m src.api.server --port 8008
# Đóng gói lại artifact runtime sau khi đổi model
.\.venv\Scripts\python.exe tools\build_poi_v5_runtime.py
# So sánh ChatGPT
.\.venv\Scripts\python.exe tools\eval_chatgpt_comparison.py score
```

| Giai đoạn | Lệnh / file chính | Kết quả lưu ở |
|---|---|---|
| GĐ 1 Gom ảnh | `tools/collect_poi_reference_images.py search/download/clean/split/report` (`--max-serpapi 0` mặc định = chỉ dùng cache) | `data/lamdong_v1/poi_gallery_manifest.jsonl`, `lamdong_v5_coverage_report.json` |
| GĐ 2 Benchmark | `tools/bench_poi_retrieval.py run/merge`, notebook `training/lamdong_v5_backbone_bench_colab.ipynb` | `lamdong_v5_backbone_bench.json` |
| GĐ 3 LoRA | `training/train_poi_retrieval.py`, notebook `training/lamdong_v5_megaloc_lora_colab.ipynb` | `weights/lamdong_v5/megaloc_lora_poi.pt` |
| GĐ 4 Chấm điểm | `tools/cache_query_ocr.py`, `tools/eval_poi_rerank.py features/fit` | `lamdong_v5_rerank_report.json`, `weights/lamdong_v5/poi_reranker.json` |
| GĐ 5 Tích hợp | `tools/build_poi_v5_runtime.py` | `weights/lamdong_v5/`, `lamdong_v5_auto_routing_setc.json` |
| GĐ 6 ChatGPT | `tools/eval_chatgpt_comparison.py prepare/v5/score` | `lamdong_v5_chatgpt_comparison.json` |

Dữ liệu nằm ngoài repo:

- `..\poi_gallery_cache\`: ảnh, embedding, cache API.
- `..\eval_images\`: ảnh test và bộ ảnh so sánh ChatGPT.
- `..\colab_bundles\`: gói gửi lên Colab.

---

## 12. Sơ đồ cho slide

**(a) Top-5 trên T1 qua từng bước**

```mermaid
xychart-beta
    title "Top-5 trên T1 (228 ảnh internet chưa thấy)"
    x-axis ["V4-4 cũ", "MegaLoc zero-shot", "+ LoRA nhóm train", "+ Bộ chấm điểm"]
    y-axis "Top-5 (%)" 0 --> 100
    bar [34.65, 84.65, 89.04, 89.91]
```

**(b) Top-5 theo độ nổi tiếng: V4-4 → V5**

```mermaid
xychart-beta
    title "Top-5 theo nhóm địa điểm (T1)"
    x-axis ["famous V4-4", "famous V5", "long_tail V4-4", "long_tail V5", "cafe V4-4", "cafe V5"]
    y-axis "Top-5 (%)" 0 --> 100
    bar [48.0, 95.0, 24.22, 85.94, 4.17, 100]
```

**(c) Một câu ngắn cho slide:** *"Đổi từ 'đoán tọa độ' sang 'nhận diện trong kho ảnh mẫu theo POI' + model nhóm tự fine-tune: Top-5 từ 35% lên 90%, địa điểm ít nổi tiếng từ 24% lên 86%, % tin cậy khớp thực tế (ECE 0,07)."*
