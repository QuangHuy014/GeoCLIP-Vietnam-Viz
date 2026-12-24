# Kế hoạch V5 — Nhận diện Địa điểm Lâm Đồng bằng Kho ảnh POI & Model Nhóm Tự Train

- **Ngày lập:** 24/12/2026
- **Trạng thái:** `GĐ 0–5 XONG; GĐ 6: báo cáo + README + kế hoạch TP.HCM xong, bộ test ChatGPT sẵn sàng — chờ nhóm chạy ChatGPT`
- **Phạm vi:** Chỉ Lâm Đồng. TP.HCM giữ nguyên `HCMCV3Engine` (0 hồi quy) cho tới Giai đoạn 6.
- **Bỏ:** toàn bộ hướng FB-Real (ảnh chụp màn hình Facebook / check-in).
- **Kế thừa từ:** [`lamdong_v4_report.md`](./lamdong_v4_report.md) (số liệu sạch V4-4 là baseline).

---

## 1. Bài toán nghiệp vụ & Lý do đổi hướng

**Nghiệp vụ:** Người dùng gửi một bức ảnh (lấy trên Google / internet, hoặc ảnh người khác chụp tại Lâm Đồng) → hệ thống trả **5 địa điểm**, trong đó **phải có địa điểm đúng** (ưu tiên đúng ở hạng #1), kèm `% tin cậy`, tọa độ, địa chỉ tiếng Việt và `poi_id` khớp CSDL VivuPlan.

**Vì sao V3/V4 không đạt (số liệu V4-4, kho sạch):**

| Vấn đề | Bằng chứng |
|---|---|
| Đoán GPS rồi “hút” POI lân cận → đúng khu, sai tên | `RIGHT_AREA_WRONG_POI_NAME` (Chợ Đà Lạt → TTC Ngọc Lan, Hồ Xuân Hương → Dalat Palace) |
| Dữ liệu train là ảnh dashcam đường phố, không phải ảnh du lịch | MegaLoc-LĐ test `Acc@1km = 8.8%`, median `16 km`; GeoCLIP-LĐ test `Acc@1km = 24.6%`, val dừng cải thiện từ epoch ~5 |
| Nhánh dự phòng `GEOCLIP_REGIONAL_RESCUE` sinh “5 kết quả đều sai” | Top-5 đúng **3/15 ca** (20%); nhánh Visual Anchor đúng 13/16 |
| Kho ảnh mẫu quá mỏng | Chỉ **48 POI / 255 vector (~5 ảnh/POI)** trên ~1.800 POI |
| Ngưỡng chỉnh tay quá nhiều, tập test quá nhỏ | Arbiter 5 tầng chỉnh trên 39 ảnh; rò rỉ từng thổi Top-5 từ 69% lên 82% |

**Hướng mới:** bài toán là **nhận diện địa điểm trong danh sách đóng** (instance retrieval), không phải hồi quy GPS.

---

## 2. Kiến trúc đích (V5)

```mermaid
flowchart TD
    IN["Ảnh đầu vào (Google / internet / ảnh người khác chụp)"] --> PRE["Xóa EXIF + cắt viền/watermark nhẹ<br/>(image_input.py, giữ lại phần chung của social_image_adapter nếu ablation có lợi)"]
    PRE --> ENC["Place Encoder do nhóm fine-tune (Colab)<br/>nền chọn bằng benchmark: CLIP ViT-L/14 · MegaLoc · DINOv2 · SigLIP 2"]
    ENC --> KNN["Tra Kho ảnh POI (150–250 POI × 15–60 ảnh)<br/>gộp điểm theo POI → Top-20"]
    KNN --> RR["Re-rank hình học Top-20<br/>(LightGlue + ALIKED/SuperPoint, đếm inlier)"]
    PRE --> OCR["EasyOCR + OCRPOIMatcher (giữ)"]
    PRE --> SC["Places365 loại cảnh (giữ)"]
    RR & OCR & SC --> FUS["Bộ chấm điểm học trên tập val<br/>(Logistic / LightGBM, ít tham số)"]
    FUS --> CAL["Hiệu chỉnh % tin cậy (isotonic/Platt)"]
    CAL --> GATE{"Đủ tin cậy?"}
    GATE -- Có --> TOP5["Top-5 POI đa dạng + % tin cậy + địa chỉ"]
    GATE -- Không --> NF["NOT_FOUND / chỉ báo khu vực (GeoCLIP + RFF làm gợi ý vùng)"]
    TOP5 & NF --> SAN["sanitize_public_response() → API / UI (không đổi contract)"]
```

**Điểm nối:** engine mới cài đặt đúng interface `predict_pil()` / `predict_bytes()` và trả `raw_result` cùng định dạng mà `sanitize_public_response()` đang đọc (`status_code`, `candidates[].poi_id/name/lat/lon/...`) → `src/api/`, BE_Travel, `app_v2_test.py` gần như không phải sửa. Lâm Đồng chọn engine qua `configs/regions/lamdong.json` (`"engine": "poi_retrieval_v5"`).

---

## 3. Nguyên tắc xuyên suốt

1. **TP.HCM 0 hồi quy:** không sửa hành vi `HCMCV3Engine`; mọi thay đổi code chung phải giữ test HCMC PASS.
2. **Runtime 100% offline** (`HF_HUB_OFFLINE=1`). Chỉ cần mạng khi gom ảnh (GĐ 1) và tải backbone mới (GĐ 2) một lần.
3. **Không lưu/phát tán ảnh gốc trong repo:** repo chỉ giữ manifest (URL, nguồn, giấy phép, tác giả, SHA-256, dHash) + embedding. Ảnh tải về để mã hóa nằm ở cache ngoài repo: `P:\CITD\HK3\Lập trình Python\DuAn\poi_gallery_cache\`.
4. **Chống rò rỉ bắt buộc** giữa kho ảnh và tập test: khác URL, khác tác giả/nguồn, dHash > 4, cosine embedding < 0.97 (tái dùng bộ kiểm tra V4-4).
5. **Mỗi giai đoạn có Gate đo được**; không chỉnh tham số trên tập test — chỉ trên tập val.
6. **Mỗi giai đoạn 1 commit**, artifact cũ backup ngoài repo; có tag `v4-4-baseline` để quay lại.

---

## 4. Bộ dữ liệu đánh giá mới

| Tập | Nội dung | Cỡ dự kiến | Dùng để |
|---|---|---|---|
| **T1 — Internet chưa thấy** | Ảnh internet của POI trong danh sách, **không có trong kho** (khác URL/tác giả, qua kiểm tra rò rỉ) | 200–300 ảnh (1–2 ảnh/POI) | **Chỉ tiêu chính** |
| **T2 — Internet đã có trong kho** | Ảnh tìm Google mà trùng/gần trùng ảnh trong kho | 50–100 | Báo riêng (mô phỏng người dùng lấy ảnh top Google) |
| **T3 — Hard-20 cũ** | `eval_manifest_lamdong_hard20.csv` (39 ảnh Wikimedia) | 39 | So sánh liên tục với V3/V4 (sau khi loại ảnh trùng kho) |
| **T4 — Ngoài danh sách (OOD)** | Ảnh nơi khác (HCMC, Hà Nội, nước ngoài) + POI Lâm Đồng ngoài danh sách | ~50 | Đo tỷ lệ từ chối đúng |
| **T5 — Hồi quy HCMC** | Các tập HCMC hiện có | như cũ | Gate 0 hồi quy |
| **VAL** | Tách từ kho theo tác giả/nguồn (không trùng T1) | ~10% kho | Chỉnh fusion, calibration, ngưỡng |

Mỗi ảnh test có `fame_tier` của POI: `famous` (địa danh nổi tiếng) / `long_tail` (cafe, homestay, thác nhỏ, chùa địa phương…) để so sánh với ChatGPT.

---

## 5. Chỉ tiêu nghiệm thu cuối (đo trên T1 trừ khi ghi khác)

| Chỉ số | Gate |
|---|---|
| Top-5 POI (có địa điểm đúng trong 5) | **≥ 90%** |
| Top-1 POI | **≥ 70%** |
| Top-5 riêng nhóm `long_tail` | ≥ 85% |
| Top-1 trên T2 (ảnh đã có trong kho) | ≥ 95% |
| T4: từ chối đúng ảnh ngoài danh sách | ≥ 80% |
| T1: từ chối nhầm ảnh hợp lệ | ≤ 5% |
| Sai số hiệu chỉnh % tin cậy (ECE) | ≤ 0.08 |
| Độ trễ median (GPU RTX 3050) / (CPU) | ≤ 2 s / ≤ 6 s |
| TP.HCM | 0 hồi quy |

> Đây là chỉ tiêu mục tiêu, không phải cam kết; yếu tố quyết định là số ảnh mẫu mỗi POI.

---

## 6. Các Giai đoạn

### GĐ 0 — Baseline, dọn dẹp & chốt danh sách POI (1–2 ngày)

| # | Việc | File / Sản phẩm | Ai |
|---|---|---|---|
| 0.1 | Commit trạng thái hiện tại + tag `v4-4-baseline` (cần anh duyệt commit) | git | Claude |
| 0.2 | Gỡ FB-Real: xóa `tools/build_lamdong_fb_real_manifest.py`, phần FB trong `tools/eval_lamdong_v3.py`, `tools/ingest_tourism_reference_bank.py`, `tests/test_ld_v4_4_fb_real_and_bank.py` (giữ phần test bank/leak còn dùng) | code | Claude |
| 0.3 | Dựng danh sách POI chủ: hợp nhất `lamdong_curated_venues.csv` (64) + `lamdong_anchor_pois.json` (80, bỏ chợ huyện nhiễu) + bổ sung long-tail từ OSM (`viewpoint/landmark/religious/cafe/homestay`) | `tools/build_lamdong_poi_master.py` → `data/lamdong_v1/lamdong_poi_master.csv` (`poi_id, name, aliases, category, lat, lon, district, fame_tier, source`) | Claude |
| 0.4 | Duyệt danh sách: đánh dấu `fame_tier`, bổ sung tọa độ 7 venue còn thiếu (Kombi Land, Chuyện Của Nắng, Gió Cầu Đất, Thung Lũng Đèn, Phía Chân Đồi, Tiệm Cà Phê Trong Rừng, Cú Trên Cây) | CSV đã duyệt | **Nhóm** |
| 0.5 | Cài PyTorch bản CUDA cho RTX 3050 trong `.venv` (hiện là `torch 2.13.0+cpu`), kiểm tra VRAM & fp16 (cần anh duyệt) | `.venv` | Claude |

**Gate 0:** danh sách POI 150–250 điểm được nhóm duyệt; test suite hiện tại vẫn PASS sau khi gỡ FB-Real; `torch.cuda.is_available() == True` (hoặc ghi nhận chạy CPU).

**Kết quả GĐ 0 (24/12/2026):**

| Hạng mục | Kết quả |
|---|---|
| 0.1 Baseline | Commit `4cb58b8` + tag `v4-4-baseline`; test trước thay đổi: `187` PASS (1 skip). `training/data_meta/hcmc_mapillary_v3_raw.csv` (228 MB, vượt giới hạn GitHub) đưa vào `.gitignore` |
| 0.2 Gỡ FB-Real | `tools/build_lamdong_fb_real_manifest.py` → `tools/eval_leakage_audit.py` (giữ bộ kiểm tra rò rỉ dùng chung, bỏ lệnh/thư mục FB-Real, thêm thư mục test V5); `eval_lamdong_v3.py` bỏ tập FB-Real (khóa báo cáo mới `blind_lamdong`, vẫn đọc được snapshot cũ); `ingest_tourism_reference_bank.py` chặn rò rỉ với tập blind + tập test V5 thay cho FB-Real; test đổi tên `tests/test_ld_v4_4_bank_and_leakage.py`. `social_image_adapter` giữ nguyên (HCMC đang dùng) — quyết định ở GĐ 2 |
| 0.3 POI chủ | `tools/build_lamdong_poi_master.py` → `data/lamdong_v1/lamdong_poi_master.csv`: **243 POI** = 64 curated + 35 anchor + 7 chờ tọa độ + 137 long-tail OSM (ứng viên, GĐ 1 sẽ loại POI không đủ ảnh); đề xuất `58 famous / 185 long_tail`; bỏ 17 chợ huyện; 96 lần gộp trùng ghi tại `docs/places365/lamdong_v5_poi_master_report.json`; test `tests/test_ld_v5_0_poi_master.py` (12) |
| 0.4 Nhóm duyệt | **Chờ nhóm**: sửa `fame_tier`, xóa POI không muốn hỗ trợ, điền tọa độ 7 dòng `needs_coordinates`, đổi `review_status` → `approved` |
| 0.5 PyTorch CUDA | **Chốt: giữ CPU local, việc nặng chạy Colab GPU** (anh duyệt 24/12/2026). Lý do: wheel `torch 2.13.0+cu130` nặng 1,9 GB khi tải, cài xong lớn hơn nhiều; ổ P: còn ~3,3 GB → không cài an toàn được. Tạm chạy CPU local, việc nặng (GĐ 2 benchmark lớn, GĐ 3 train) chạy trên Colab GPU |
| Test sau GĐ 0 | `199` PASS (1 skip), 0 lỗi |

### GĐ 1 — Gom kho ảnh tự động + bổ sung tay (3–5 ngày, chạy song song với nhóm)

| # | Việc | File / Sản phẩm | Ai |
|---|---|---|---|
| 1.1 | Tool gom ảnh theo tên + tọa độ POI, mỗi nguồn là 1 adapter, có cache + throttle + tôn trọng `Retry-After`: **(A)** Openverse (đã gồm ảnh Flickr CC + Wikimedia, không cần Flickr Pro), **(A)** Wikimedia Commons geosearch/search (tái dùng `search_wikimedia_commons_urls`, gọi tuần tự), **(B — đã chốt)** SerpApi Google Images (`engine=google_images`) chỉ cho POI còn < 15 ảnh sau tầng A, ưu tiên cafe/homestay/khách sạn; ngân sách gói free 250 lượt/tháng, tool có bộ đếm quota + cache truy vấn để không tốn lượt lặp lại, chạy `--dry-run` liệt kê truy vấn trước khi tiêu lượt | `tools/collect_poi_reference_images.py` → `data/lamdong_v1/poi_gallery_manifest.jsonl` | Claude |
| 1.2 | Đăng ký ứng dụng Openverse miễn phí (OAuth `client_id/secret` → `.env`: `OPENVERSE_CLIENT_ID`, `OPENVERSE_CLIENT_SECRET`); chọn User-Agent có URL/email liên hệ của nhóm cho Wikimedia (`WIKIMEDIA_USER_AGENT`); tạo tài khoản SerpApi gói free và dán key vào `.env` (`SERPAPI_API_KEY`) | `.env` | **Anh** |
| 1.3 | Tự làm sạch: lọc trùng SHA/dHash, cổng CLIP image-text (tái dùng), loại ảnh lạc cụm (cosine tới tâm POI thấp), ảnh quá nhỏ | trong 1.1 | Claude |
| 1.4 | Tách tập: VAL theo tác giả/nguồn; T1/T2 theo kiểm tra rò rỉ | `docs/places365/eval_manifest_lamdong_v5_{t1,t2,t4}.csv` | Claude |
| 1.5 | Báo cáo độ phủ: liệt kê POI < 15 ảnh kho → checklist cho nhóm | `tools/report_poi_coverage.py` | Claude |
| 1.6 | Bổ sung tay: với POI thiếu, lưu ảnh Google vào `..\eval_images\lamdong_reference_inbox\<venue_slug>\` (~2–3 phút/POI) và 1–2 ảnh/POI vào `..\eval_images\lamdong_v5_test_inbox\<venue_slug>\` cho T1; xác nhận nhãn | ảnh + nhãn | **Nhóm** |
| 1.7 | Đo lại hệ thống V4-4 hiện tại trên T1/T2/T4 làm baseline | `docs/places365/lamdong_v5_baseline_results.json` | Claude |

**Gate 1:** ≥ 80% POI có ≥ 15 ảnh kho; T1 ≥ 200 ảnh với 100% nhãn được nhóm xác nhận; kiểm tra rò rỉ PASS; có số baseline V4-4 trên T1.

**Kết quả GĐ 1 phần tự động (24/12/2026):**

| Hạng mục | Kết quả |
|---|---|
| Tool | `tools/collect_poi_reference_images.py` (`search` / `download` / `clean` / `split` / `report`), test `tests/test_ld_v5_1_gallery_collector.py` (19). Ảnh gốc + embedding CLIP nằm ngoài repo: `..\poi_gallery_cache\` (~0,7 GB); repo chỉ giữ `data/lamdong_v1/poi_gallery_manifest.jsonl` |
| Gọi API | Openverse 1.009 lượt (hạn mức 10.000/ngày), Wikimedia tuần tự 1 lượt/giây, **SerpApi 230 lượt** (200 theo kế hoạch + 30 ngoài ý muốn khi dựng lại manifest — đã sửa: `--max-serpapi` giờ chỉ đếm lượt MỚI, mặc định 0 = chỉ phát lại cache). Còn 20/250 lượt tháng này |
| Ứng viên → giữ | 6.888 ứng viên → **4.379 ảnh sạch** (SerpApi 3.353, Openverse 637, Wikimedia 389). Loại: 522 ảnh chỉ khớp tọa độ không ghi tên, 408 lạc đề (CLIP), 333 trùng giữa các POI không phân định được, 161 trùng ảnh, 1.051 lỗi tải/giải mã, 34 ảnh lạc cụm |
| Luật khớp tên | Tên ≥ 2 từ phải liền mạch; tên 1 từ cần địa danh Lâm Đồng (từ ≤ 4 chữ cái cần nguyên cụm); chùa/nhà thờ bắt buộc có địa danh Lâm Đồng; loại tiêu đề nhắc tỉnh/nước khác hoặc loại công trình khác (sân bay, đường, trường…); ảnh trùng giữa 2 POI giao cho POI khớp cụ thể hơn |
| Độ phủ | **POI lõi: 85/98 (87%) đạt ≥ 15 ảnh**; toàn bộ 235 POI có tọa độ: 121 (51%). Phân bố: 0 ảnh: 60 · 1–4: 20 · 5–9: 26 · 10–14: 8 · 15–29: 49 · 30+: 72. Danh sách POI thiếu: `docs/places365/lamdong_v5_short_poi_checklist.csv` (114 dòng) |
| Tách tập | gallery 3.763 · VAL 388 (theo nguồn/tác giả) · **T1 ứng viên 228** (1–2 ảnh/POI, 100 famous / 128 long_tail, 213 từ web) — kiểm tra rò rỉ dHash + CLIP cosine ≥ 0,97 đã đưa 8 ảnh về gallery. Ảnh T1 ở `..\eval_images\lamdong_v5_test_inbox\`, manifest `docs/places365/eval_manifest_lamdong_v5_t1.csv` (`label_confidence = needs_confirmation`) |
| Bản quyền | 3.353 ảnh web (`unknown_copyright_research_only`) chỉ dùng nội bộ nghiên cứu; 1.026 ảnh CC/Public domain, trong đó 341 có điều khoản NC |
| POI được hỗ trợ | **Anh duyệt 24/12/2026: POI `long_tail` có < 10 ảnh sạch = "chưa hỗ trợ"** (tự tính lại mỗi lần `report`, POI đủ ảnh sau này tự được hỗ trợ). Kết quả: **132 POI được hỗ trợ** (121 đạt ≥ 15 ảnh, 11 `supported_needs_photos`), 103 `unsupported_few_photos`. Danh sách: `data/lamdong_v1/lamdong_v5_supported_pois.csv`. Ảnh test của POI chưa hỗ trợ sẽ dùng làm tập T4 (phải trả "chưa nhận diện được") |
| Gate 1 | **ĐẠT**: (1) 121/132 = 91,7% POI được hỗ trợ có ≥ 15 ảnh; (2) nhóm xác nhận 228/228 nhãn T1 (`confirmed`, 0 `wrong_label`); (3) kiểm tra rò rỉ PASS; (4) baseline V4-4 trên T1 bên dưới |
| Baseline V4-4 trên T1 | `tools/eval_lamdong_v5_baseline.py` → `docs/places365/lamdong_v5_baseline_v44_t1.json` (router lamdong, OOD + OCR bật): **Top-1 18,86% · Top-5 34,65% · cả 5 sai 65,35%**; famous Top-5 48%, long_tail 24,22%, **cafe Top-5 4,17%**, lưu trú 42,86%; lý do sai chủ yếu `VENUE_HAS_NO_REFERENCE_PHOTOS_IN_BANK` (111), nhánh quyết định nhiều nhất `GEOCLIP_REGIONAL_RESCUE` (129/228); độ trễ trung vị 3,0 s, RAM ~3,9 GB |

### GĐ 2 — Benchmark backbone & Kho tra cứu theo POI (2–3 ngày) — **mốc quyết định**

| # | Việc | File / Sản phẩm |
|---|---|---|
| 2.1 | Wrapper encoder thống nhất: CLIP ViT-L/14 & MegaLoc (đã có cache), DINOv2 ViT-B/L, SigLIP 2 (tải 1 lần); tùy chọn TTA đa crop | `src/core/place_encoder.py` |
| 2.2 | Kho tra cứu: build/load `npy fp16` + meta + SHA-256 manifest, cosine kNN, gộp điểm theo POI (max / trung bình top-3), Top-K | `src/retrieval/poi_gallery_index.py` |
| 2.3 | Benchmark Top-1/5/20 theo backbone × loại hình × `fame_tier` × độ trễ; ablation cắt viền on/off | `tools/bench_poi_retrieval.py` → `docs/places365/lamdong_v5_backbone_bench.json` |

**Gate 2:** backbone tốt nhất (chưa fine-tune) đạt Top-5 ≥ 75% và Recall@20 ≥ 90% trên T1. **Nếu không đạt → quay lại GĐ 1 bổ sung dữ liệu**, không thêm model.

**Kết quả GĐ 2 (24/12/2026)** — `tools/bench_poi_retrieval.py`, `src/core/place_encoder.py`, `src/retrieval/poi_gallery_index.py`, test `tests/test_ld_v5_2_retrieval_bench.py` (8); kết quả `docs/places365/lamdong_v5_backbone_bench.json`. Kho tra cứu: 3.552 ảnh / 131 POI được hỗ trợ có ảnh gallery; T1 = 228, VAL = 388, T4 (ảnh POI chưa hỗ trợ) = 211. Recall@k = POI đúng nằm trong k POI đầu; cách gộp điểm chọn trên VAL.

| Hệ thống (T1, n = 228) | Top-1 | Top-5 | Top-20 | famous Top-5 | long_tail Top-5 | cafe Top-5 | lưu trú Top-5 | AUROC mở (T1 vs T4) | ms/ảnh (CPU) |
|---|---|---|---|---|---|---|---|---|---|
| V4-4 (baseline) | 18,86 | 34,65 | — | 48,0 | 24,22 | 4,17 | 42,86 | — | 3.042 (cả pipeline) |
| CLIP ViT-L/14 zero-shot, `mean3` | 63,16 | 83,33 | 91,67 | 95,0 | 74,22 | 79,17 | 82,14 | 0,71 | ~900 |
| MegaLoc zero-shot, `max` | 65,79 | 84,65 | 92,11 | 93,0 | 78,12 | 83,33 | 78,57 | **0,82** | 473 |
| Ghép MegaLoc ⊕ CLIP (w = 0,5–0,7), `mean3` — thử sơ bộ | **71,5–71,9** | **86,8–87,7** | 93,9 | 96–97 | 79,7–80,5 | — | — | 0,81–0,82 | ~1.370 |

- **Gate 2 ĐẠT** ngay với model chưa fine-tune (Top-5 ≥ 75%, Recall@20 ≥ 90%). VAL (ảnh cùng nguồn Openverse/Wikimedia cũ hơn) khó hơn T1: MegaLoc VAL Top-1 59%, Top-5 79%.
- Điểm yếu còn lại: nhóm `long_tail` (Top-5 ~78–80%) và khả năng từ chối ảnh ngoài danh sách (giữ 95% ảnh hợp lệ thì mới chặn được ~22% ảnh T4 với CLIP) → mục tiêu của GĐ 3 (fine-tune) và GĐ 4 (re-rank + từ chối).
- **Colab (24/12/2026, T4):** `training/lamdong_v5_backbone_bench_colab.ipynb` đã chạy xong, gộp bằng `bench_poi_retrieval.py merge`.

| Model nền (zero-shot, gộp chọn trên VAL) | VAL Top-1 | VAL Top-5 | T1 Top-1 | T1 Top-5 | T1 Top-20 | long_tail Top-5 | AUROC | ms/ảnh |
|---|---|---|---|---|---|---|---|---|
| **MegaLoc** (`max`) | **59,0** | **79,1** | 65,8 | 84,7 | 92,1 | 78,1 | **0,82** | 473 (CPU) |
| SigLIP 2 so400m (`knn_vote`) | 55,7 | 78,1 | 62,7 | 86,8 | 93,0 | 79,7 | 0,59 | 58 (T4) |
| DINOv2-L + TTA (`mean3`) | 55,7 | 76,8 | 68,9 | 84,7 | 93,0 | 76,6 | 0,73 | 33 (T4) |
| DINOv2-L (`mean3`) | 56,7 | 76,3 | 68,4 | 85,5 | 92,5 | 77,3 | 0,73 | 16 (T4) |
| SigLIP 2 base (`mean3`) | 52,8 | 76,0 | 65,4 | 84,7 | 93,4 | 75,8 | 0,69 | 8 (T4) |
| DINOv2-B (`mean3`) | 54,9 | 75,8 | 68,4 | 85,5 | 93,4 | 77,3 | 0,72 | 10 (T4) |
| CLIP ViT-L/14 (`mean3`) | 49,5 | 72,4 | 63,2 | 83,3 | 91,7 | 74,2 | 0,71 | ~900 (CPU) |
| *Ghép MegaLoc ⊕ SigLIP 2 so400m ⊕ CLIP (0,5/0,25/0,25, `mean3`)* | *65,0* | *82,2* | *71,5* | *86,4* | *94,3* | *78,9* | *0,82* | — |
| *Ghép MegaLoc ⊕ SigLIP 2 base (0,5/0,5, `mean3`)* | *62,9* | *80,7* | *72,8* | *86,4* | *93,0* | *78,9* | *0,80* | — |

- Trên T1 các model chênh nhau trong khoảng ±4 điểm — với n = 228 (1 ảnh = 0,44 điểm) chưa đủ khẳng định model nào hơn. VAL (n = 388, ảnh Openverse/Wikimedia khác nguồn với ảnh web) tách bạch hơn và là ước lượng thận trọng hơn: **MegaLoc tốt nhất cả về Top-1 lẫn khả năng từ chối ảnh lạ.**
- T1 dễ hơn VAL vì ảnh T1 và phần lớn gallery cùng đến từ kết quả Google Images (khác ảnh, cùng kiểu nguồn) — đúng với nghiệp vụ "ảnh trên Google", nhưng khi bảo vệ cần nêu cả số VAL.
- Ghép mô tả giúp thêm ~+3 điểm VAL Top-5 / +6 điểm VAL Top-1 — chi tiết `fusion_preview` trong `docs/places365/lamdong_v5_backbone_bench.json`.
- **Đề xuất cho GĐ 3 (chờ anh duyệt):** fine-tune **MegaLoc** bằng LoRA trên Colab (tái dùng `src/core/megaloc_lora.py` / `training/train_v3_lora_vpr.py` sẵn có), giữ **SigLIP 2 base** zero-shot làm mô tả thứ hai để ghép ở GĐ 4 (nhẹ, gần bằng so400m khi ghép).

### GĐ 3 — Fine-tune Place Encoder trên Colab (3–4 ngày)

| # | Việc | File / Sản phẩm |
|---|---|---|
| 3.1 | Script train metric learning: backbone đã chọn, mở băng vài block cuối hoặc LoRA + projection head; loss Sub-center ArcFace hoặc SupCon; mỗi POI = 1 lớp | `training/train_poi_retrieval.py` |
| 3.2 | Tăng cường mô phỏng ảnh internet: RandomResizedCrop, màu, blur, nén JPEG, phối cảnh, chèn chữ/watermark, viền letterbox | trong 3.1 |
| 3.2b | (Tùy chọn) Tiền huấn luyện trên một subset Google Landmarks Dataset v2 trước khi fine-tune POI Lâm Đồng, giúp model khái quát tốt hơn khi mỗi POI có ít ảnh | trong 3.1 |
| 3.3 | Notebook Colab + bundle (tái dùng cách đóng gói `training/package_v3_colab_bundle.py`) | `training/lamdong_v5_poi_retrieval_colab.ipynb` |
| 3.4 | Xuất trọng số head `.pth` + kho đã mã hóa lại + manifest SHA-256; giữ kiểm tra checksum khi nạp | `weights/lamdong_v5/` |

Ai: Claude viết script/notebook; **nhóm chạy trên Colab GPU** và tải artifact về.

**Gate 3:** model fine-tune hơn model gốc **≥ +5 điểm %** Top-5 trên T1 và không giảm ở nhóm `famous`. Nếu không đạt → dùng model gốc, vẫn báo cáo kết quả thử nghiệm.

**Chuẩn bị GĐ 3 (24/12/2026)** — anh duyệt nền: **MegaLoc + LoRA**, SigLIP 2 base zero-shot để ghép ở GĐ 4.

| Hạng mục | Nội dung |
|---|---|
| Script | `training/train_poi_retrieval.py`: LoRA r = 16 vào qkv/proj 4 block DINOv2 cuối + đầu SALAD (1,77 M tham số train, 0,77%), Multi-Similarity loss, batch P × K = 16 POI × 4 ảnh, AdamW (LoRA 2e-4, head 2e-5) + cosine, AMP, chọn checkpoint theo VAL Recall@5 → @1, dừng sớm sau 4 epoch không cải thiện |
| Dữ liệu | Train **chỉ** trên gallery (3.552 ảnh / 131 POI); VAL (388 ảnh, khác tác giả/nguồn) để chọn checkpoint; **T1 chỉ chấm 1 lần** bằng `bench_poi_retrieval.py run --backbone megaloc_lora` |
| Tăng cường | crop ngẫu nhiên, lật, màu, xám, xoay nhẹ, blur, chèn chữ/watermark, viền letterbox, nén JPEG lại |
| Encoder | backbone mới `megaloc_lora` trong `src/core/place_encoder.py` (đường dẫn checkpoint qua `V5_MEGALOC_LORA`); sửa lỗi `PlaceEncoder` / `ClipScorer` tắt gradient toàn tiến trình |
| Colab | notebook `training/lamdong_v5_megaloc_lora_colab.ipynb` + bundle code `..\colab_bundles\lamdong_v5_train_code.zip` (6,3 MB; ảnh dùng lại `lamdong_v5_bench.zip` đã có trên Drive); kết quả `lamdong_v5_train_results.zip` → `bench_poi_retrieval.py merge` (chép cả `weights/lamdong_v5/`) |
| Kiểm tra | chạy thử CPU (4 POI) từ chính bundle ở chế độ cô lập `python -I`: train, chấm VAL, lưu, nạp lại checkpoint qua encoder đều chạy; test `tests/test_ld_v5_3_lora_training.py` (5); toàn bộ 233 test PASS |

**Kết quả GĐ 3 (Colab T4, 45 phút, 15 epoch, checkpoint tốt nhất = epoch 11 theo VAL)** — `weights/lamdong_v5/megaloc_lora_poi.pt` (7,1 MB, SHA-256 `647c7fd5…bc9863`) + lịch sử `megaloc_lora_poi.json`.

| T1 (n = 228) / VAL (n = 388) | MegaLoc gốc (`max`) | **MegaLoc + LoRA** (`knn_vote`, chọn trên VAL) | Δ |
|---|---|---|---|
| T1 Top-1 | 65,79 | 70,18 | +4,39 |
| **T1 Top-5** | 84,65 | **89,04** | **+4,39** |
| T1 Top-20 | 92,11 | 93,42 | +1,31 |
| T1 famous Top-5 | 93,0 | 95,0 | +2,0 (không giảm ✅) |
| T1 long_tail Top-5 | 78,12 | 84,38 | +6,26 |
| T1 cafe / lưu trú Top-5 | 83,3 / 78,6 | 100 / 85,7 | |
| VAL Top-1 / Top-5 | 59,02 / 79,12 | 64,43 / 83,25 | +5,4 / +4,1 |
| AUROC mở (điểm `max`) | 0,82 | 0,84 | +0,02 |
| ms/ảnh | 473 (CPU) | 19,5 (T4) — CPU như MegaLoc gốc vì LoRA được gộp vào trọng số | |

- **Kiểm định cặp (McNemar chính xác) Top-5:** T1 sửa đúng 13 / làm sai 3 ảnh (p = 0,021); VAL sửa 24 / làm sai 8 (p = 0,007) → cải thiện **có ý nghĩa thống kê** trên cả hai tập.
- **Gate 3 (≥ +5 điểm T1 Top-5): CHƯA ĐẠT ngưỡng** — +4,39 (thiếu ~1–2 ảnh); điều kiện "không giảm ở famous" ĐẠT. Đề xuất: vẫn dùng LoRA làm nền cho GĐ 4 vì tốt hơn model gốc ở mọi chỉ số và trên cả tập VAL độc lập (chờ anh duyệt).
- Ghép thêm SigLIP 2 vào LoRA chỉ +~1 điểm VAL Top-5 (`fusion_preview_lora` trong `lamdong_v5_backbone_bench.json`) → quyết định ở GĐ 4 cùng với re-rank.
- Từ chối ảnh ngoài danh sách vẫn yếu (giữ 95% ảnh hợp lệ thì chỉ chặn ~24–32% ảnh T4) → trọng tâm GĐ 4.

### GĐ 4 — Re-rank, Hợp nhất tín hiệu, % tin cậy, Từ chối ngoài danh sách (3–4 ngày)

| # | Việc | File / Sản phẩm |
|---|---|---|
| 4.1 | Re-rank hình học Top-20 POI × 2 ảnh mẫu tốt nhất (LightGlue + ALIKED; SuperPoint chỉ dùng nếu chấp nhận giấy phép phi thương mại), ảnh 512–640 px, fp16 GPU | `src/retrieval/geometric_reranker.py` |
| 4.2 | Bộ chấm điểm: đặc trưng `sim top-1, margin, log(inlier), điểm OCR (tái dùng ocr_poi_matcher), độ hợp cảnh (tái dùng scene_mapping), bộ lọc loại hình`; Logistic Regression / LightGBM ranker train trên VAL | `src/retrieval/poi_score_fusion.py` |
| 4.3 | Hiệu chỉnh % tin cậy (isotonic/Platt trên VAL), vẽ reliability diagram, đo ECE; thay tham số trong `calibration.py` | `src/core/calibration.py`, `configs/regions/lamdong.json` |
| 4.4 | Từ chối ngoài danh sách: ngưỡng chọn trên VAL + T4 → `NOT_FOUND` hoặc chỉ báo khu vực (GeoCLIP + RFF làm gợi ý vùng) | trong engine |
| 4.5 | Luật đa dạng Top-5: không trùng POI/chi nhánh; 4 vị trí còn lại ưu tiên cùng khu vực hoặc cùng loại cảnh | trong engine |

**Gate 4:** đạt các chỉ tiêu ở mục 5 trên T1/T2/T4 (trừ độ trễ & HCMC đo ở GĐ 5).

**Kết quả GĐ 4 (24/12/2026)** — `src/retrieval/poi_rerank.py`, `tools/eval_poi_rerank.py`, `tools/cache_query_ocr.py`, test `tests/test_ld_v5_4_rerank.py` (7); báo cáo `docs/places365/lamdong_v5_rerank_report.json`, model `weights/lamdong_v5/poi_reranker.json`.

- **Thiết kế:** Top-10 POI từ MegaLoc+LoRA → đặc trưng (vote share, s_max, mean3, khoảng cách tới #1, hạng, **độ tương đồng chuẩn hóa theo POI**, SIFT+RANSAC inliers, OCR khớp tên) → **một mô hình softmax có lựa chọn "không thuộc danh sách"** cho ra cùng lúc thứ hạng mới, % tin cậy và quyết định từ chối. Train trên VAL + nửa T4 (theo POI), nhiệt độ hiệu chỉnh bằng 5-fold out-of-fold (nhóm theo POI), ngưỡng chọn ở phía train; T1 + nửa T4 còn lại chỉ chấm 1 lần.
- **Thay đổi so với plan:** dùng **SIFT + RANSAC (OpenCV)** thay LightGlue để đo trước trên CPU, không cần tải trọng số. Kết quả: hình học gần như **không giúp** (+0~0,9 điểm Top-5, Top-1 không tăng) vì đa số POI là cảnh thiên nhiên và ảnh web khác góc nhiều → **không lưu đặc trưng cục bộ (~100–250 MB) và không cài LightGlue**. OCR chỉ đọc được tên POI ở 21/616 ảnh (17 đúng) → đóng góp nhỏ, giữ lại vì có ích cho cafe/khách sạn có biển hiệu.

| T1 (n = 228) + T4-test (n = 109) | Không học (vote) | **Bộ chấm điểm học (chọn: `all`)** | Chỉ tiêu cuối |
|---|---|---|---|
| Top-1 | 70,18 | 70,18 | ≥ 70 ✅ |
| Top-5 | 89,04 | **89,91** (205/228) | ≥ 90 — thiếu 1 ảnh |
| famous / long_tail Top-5 | 95,0 / 84,38 | 95,0 / **85,94** | long_tail ≥ 85 ✅ |
| cafe / lưu trú Top-5 | 100 / 85,7 | 100 / 85,7 | |
| ECE (% tin cậy Top-1) | 0,076 | **0,061** | ≤ 0,08 ✅ |
| AUROC trong vs ngoài danh sách | 0,81 | 0,84 | |
| Chặn ảnh ngoài danh sách khi chặn nhầm ≤ 5% | 10% | ~12% | ≥ 80% ❌ |

- **% tin cậy đã khớp thực tế** (T1): nhóm báo 0,90 → đúng 95%; 0,71 → 72%; 0,49 → 63%; 0,28 → 25%; 0,13 → 20%.
- **Từ chối ảnh ngoài danh sách là giới hạn thật:** ảnh T4 là POI Lâm Đồng khác (cùng phong cảnh) nên rất giống ảnh hợp lệ. Đường đánh đổi theo ngưỡng % tin cậy Top-1:

| Ngưỡng | T1 bị gắn "không chắc" | T4 bị gắn "không chắc" | T1 còn lại: Top-5 / Top-1 |
|---|---|---|---|
| 0,10 | 2,2% | 10,1% | 91,0 / 71,7 |
| 0,20 | 11,0% | 49,5% | 92,6 / 76,4 |
| 0,30 | 19,3% | 70,6% | 95,7 / 82,1 |
| 0,40 | 23,2% | 83,5% | 96,6 / 84,6 |

- **Đề xuất (chờ anh chọn):** không chặn cứng mà **gắn nhãn 3 mức** — ≥ 0,6 "Khớp cao"; 0,2–0,6 "Gợi ý, hãy chọn đúng địa điểm"; < 0,2 "Không chắc chắn — có thể địa điểm chưa có trong hệ thống" (vẫn hiện 5 gợi ý). Ngưỡng 0,2 gắn cảnh báo cho ~50% ảnh ngoài danh sách nhưng chỉ ~11% ảnh hợp lệ.
- **Chưa làm:** luật đa dạng Top-5 (4.5) — 5 kết quả đã là 5 POI khác nhau; chưa ưu tiên "cùng khu vực" cho 4 vị trí sau. T2 (ảnh đã có trong kho) chưa dựng.

### GĐ 5 — Tích hợp API/UI & Gỡ module cũ khỏi Lâm Đồng (2–3 ngày)

| # | Việc | File |
|---|---|---|
| 5.1 | Engine mới `LamDongPOIRecognitionEngine` (`predict_pil/predict_bytes`, cùng định dạng `raw_result`) | `src/retrieval/poi_recognition_engine.py` |
| 5.2 | Chọn engine theo vùng trong `RegionPackManager` / `MultiRegionRouter`; HCMC giữ `HCMCV3Engine` | `src/api/region_manager.py`, `src/retrieval/multi_region_router.py`, `configs/regions/lamdong.json` |
| 5.3 | Gỡ khỏi runtime Lâm Đồng: `GEOCLIP_REGIONAL_RESCUE`, `arbiter_thresholds`, `snap_pois_around_point` làm nguồn Top-5, kho MegaLoc street-view `weights/lamdong_v3/` (backup ra ngoài repo) | config + code |
| 5.4 | Cập nhật UI (bộ lọc loại hình, bản đồ, hiển thị % tin cậy) | `app_v2_test.py`, `src/viz/map_builder.py` |
| 5.5 | Test mới: kho tra cứu, fusion, contract engine, anti-leak keys; gỡ test V3/V4 Lâm Đồng lỗi thời; toàn bộ suite PASS | `tests/test_ld_v5_*.py` |

**Gate 5:** toàn bộ test PASS; test API contract & anti-leak PASS; HCMC 0 hồi quy; độ trễ đạt mục 5; RAM không vượt mức hiện tại.

**Kết quả GĐ 5 (24/12/2026)** — anh chọn **gắn nhãn 3 mức** (không chặn cứng).

| Hạng mục | Kết quả |
|---|---|
| Engine | `src/retrieval/poi_v5_engine.py` `LamDongPOIV5Engine`: MegaLoc + LoRA → Top-10 POI → OCR (tùy chọn) → bộ chấm điểm runtime `retrieval+poi_z+ocr` (không cần ảnh kho) → Top-5 + `confidence_pct` + nhãn `HIGH ≥ 0,6 / MEDIUM ≥ 0,2 / LOW` (LOW vẫn trả 5 gợi ý). Kiểm tra SHA-256 mọi artifact khi nạp |
| Artifact | `tools/build_poi_v5_runtime.py` → `weights/lamdong_v5/` (kho 3.552 vector × 8448-D fp16 = 60 MB — PCA làm mất ~1 điểm Top-5 nên giữ bản đầy đủ; `poi_meta.json` 131 POI + nhãn loại hình tiếng Việt + địa chỉ; `v5_runtime_manifest.json`) |
| Cấu hình | `configs/regions/lamdong.json`: `"engine": "poi_retrieval_v5"`, `"v5_auto_routing_pack": "v3"`; `region_config.list_configured_regions()` có `engine` / `v5_ready` / `ready` |
| API | `region_manager` dựng engine theo cấu hình; contract **chỉ thêm** `confidence_level`, `confidence_label`, `candidates[].confidence_pct` (tùy chọn); `status_code` giữ nguyên tập giá trị; response TP.HCM giữ y hệt (`response_model_exclude_unset`); trường nội bộ `v5_evidence`, `p_not_in_list`, `p_region`, `region_threshold` bị lọc. Tài liệu BE: mục 5.2b `production_api_and_be_integration_guide.md` |
| Router `auto` | Lần đầu nối V5 làm định tuyến tụt (TP.HCM 90 → 65%) vì % tin cậy V5 chưa từng thấy ảnh ngoài Lâm Đồng → train thêm 141 ảnh ngoài vùng vào lựa chọn "không có trong danh sách" + bộ phân loại vùng (ngưỡng chọn trên train) → còn thiếu tín hiệu vùng Lâm Đồng (LĐ 74%) → **giải pháp cuối: gói V3 Lâm Đồng cũ chỉ dùng để chấm vùng, câu trả lời Lâm Đồng luôn do V5; V5 tự tin (≥ 0,6 + đúng vùng) trả ngay**. Set C: **92,41% (LĐ 94,87%, TP.HCM 90%), 0 hồi quy TP.HCM** — bằng baseline (`docs/places365/lamdong_v5_auto_routing_setc.json`) |
| Bộ chấm điểm sau khi thêm ảnh ngoài vùng | T1 Top-1 71,05 · Top-5 89,91 · ECE 0,067; ảnh hcmc_hard20: trung vị % tin cậy 0,11, không ảnh nào ≥ 0,6 |
| UI | `app_v2_test.py`: Lâm Đồng dùng V5 (cả chế độ 1 vùng và auto), nhãn 🟢/🟡/🟠, `% tin cậy` trên thẻ, debug hiển thị P(Top-1), P(không có trong danh sách) |
| Độ trễ / RAM (CPU laptop) | V5 riêng: 0,48 s (tắt OCR), 1–1,8 s (bật OCR), nạp 11 s, RAM ~1,9 GB; auto (V5 + TP.HCM V3 + gói định tuyến LĐ) median ~3,9 s, RSS ~4,9 GB (đỉnh 5,2 GB); API thật: `/recognize` lamdong & auto trả `MATCHED / HIGH`, `/health` 3 vùng `VERIFIED` |
| Test | `tests/test_ld_v5_5_engine.py` (7) + cập nhật contract test; **247 test PASS** |
| Chưa làm / khác plan | Không gỡ gói V3 Lâm Đồng khỏi runtime (giữ để định tuyến); chưa đo Streamlit bằng trình duyệt; T2 chưa dựng; luật "4 gợi ý sau cùng khu vực" chưa làm |

### GĐ 6 — So sánh ChatGPT, Báo cáo & Nhân rộng TP.HCM (2–3 ngày + tùy chọn)

| # | Việc | Ai |
|---|---|---|
| 6.1 | Lấy 60–100 ảnh từ T1 (50% `famous` / 50% `long_tail`); hỏi ChatGPT “Ảnh này chụp ở địa điểm cụ thể nào?”; chấm khớp tên; so với Top-1/Top-5 của model nhóm | **Nhóm** chạy ChatGPT, Claude chấm & lập bảng |
| 6.2 | Báo cáo `docs/places365/lamdong_v5_report.md` + sơ đồ cho slide bảo vệ; cập nhật `README.md` (đang mô tả bản v1) | Claude |
| 6.3 | Lập kế hoạch áp dụng cùng pipeline cho TP.HCM | Claude |

**Kết quả GĐ 6 (24/12/2026):**

| Hạng mục | Kết quả |
|---|---|
| 6.1 Bộ test ChatGPT | `tools/eval_chatgpt_comparison.py` (`prepare` / `v5` / `score`), test `tests/test_ld_v5_6_chatgpt_compare.py` (9). 80 ảnh T1: 40 famous / 40 long_tail (long_tail: 25 landmark / 8 lưu trú / 7 cafe), 1 ảnh/POI, seed 2026. Ảnh đã xóa EXIF và đổi tên thành `Q001…Q080`, nằm ở `..\eval_images\chatgpt_compare\` cùng `chatgpt_answers.csv`, `prompts.txt`, `HUONG_DAN.md`. Đáp án: `docs/places365/lamdong_v5_chatgpt_compare_manifest.csv`. Hướng dẫn: `lamdong_v5_chatgpt_protocol.md` |
| V5 trên 80 ảnh đó | Engine thật + OCR, chạy trên file đã làm sạch: **Top-1 72,5% · Top-5 87,5%** (famous 82,5 / 95,0; long_tail 62,5 / 80,0); 56 HIGH / 13 MEDIUM / 11 LOW; trung vị 1,6 s/ảnh → `lamdong_v5_chatgpt_compare_v5.json` |
| 6.1 Phần ChatGPT | **Chờ nhóm** hỏi ChatGPT (80 câu A + 40 câu B), điền `chatgpt_answers.csv`, rồi chạy `score` và xem lại các dòng `needs_review` |
| 6.2 Báo cáo | `docs/places365/lamdong_v5_report.md` (kiến trúc, dữ liệu, model, bộ chấm điểm, tích hợp, gate, giới hạn, sơ đồ slide); `README.md` viết lại theo hệ thống hiện tại |
| 6.3 TP.HCM | `docs/places365/hcmc_v5_plan.md` (đề xuất H0–H5, gate bật V5, chờ duyệt) |

---

## 7. Phân công tổng hợp

| Claude (em) | Nhóm / Anh |
|---|---|
| Toàn bộ code tool, engine, train script, notebook, test, eval, báo cáo | Duyệt commit / cài CUDA (GĐ 0) |
| Gom ảnh tự động, làm sạch, tách tập, kiểm tra rò rỉ | Duyệt danh sách POI + `fame_tier`, bổ sung tọa độ thiếu |
| Benchmark, chọn backbone, chỉnh fusion/calibration trên VAL | Đăng ký app Openverse, chọn User-Agent Wikimedia, tạo key SerpApi (gói free) |
| | Bổ sung ảnh inbox cho POI thiếu + ảnh test, xác nhận nhãn |
| | Chạy notebook trên Colab GPU, tải artifact về |
| | Chạy ChatGPT cho bảng so sánh |

**Ước lượng tổng:** ~16–24 ngày làm việc; phần chậm nhất là GĐ 1 (phụ thuộc thời gian nhóm bổ sung ảnh).

---

## 8. Rủi ro & Phương án

| Rủi ro | Phương án |
|---|---|
| POI long-tail có quá ít ảnh trên mạng | Bổ sung tay qua inbox; nếu vẫn < 10 ảnh → để ngoài danh sách (trả “chưa hỗ trợ”) |
| Flickr API chỉ cấp key cho Pro | Lấy ảnh Flickr CC gián tiếp qua Openverse |
| Openverse ẩn danh chỉ 10 lượt tìm/ngày (đã gặp 429 khi thử) | Đăng ký app miễn phí; tool cache kết quả, chạy dần nhiều ngày nếu hạn mức vẫn thấp |
| Wikimedia trả 429 với User-Agent chung chung | UA có thông tin liên hệ, gọi tuần tự, backoff theo `Retry-After` |
| Nhiều ảnh CC là `NC` (phi thương mại) | Đủ cho đồ án; nếu VivuPlan thương mại hóa → lọc `by/by-sa/cc0` |
| Ảnh từ SerpApi (Google Images) thuộc bản quyền chủ ảnh | Chỉ dùng nội bộ nghiên cứu, chỉ lưu embedding + URL, ghi rõ trong báo cáo |
| Hết 250 lượt SerpApi/tháng | Chỉ gọi cho POI thiếu ảnh, 1 truy vấn/POI trước (tên + "Đà Lạt"), lượt 2 chỉ khi vẫn thiếu; dời phần còn lại sang tháng sau hoặc bổ sung tay qua inbox |
| Ảnh Google Images trùng ảnh người dùng sẽ thử | Kiểm tra rò rỉ với T1; ảnh trùng chuyển sang T2 (báo riêng) |
| RTX 3050 VRAM thấp / không cài được CUDA | fp16, batch nhỏ; chạy CPU với re-rank Top-10 |
| Ảnh nội thất cafe giống nhau | Dựa OCR + re-rank; báo số liệu riêng theo loại hình |
| Overfit khi chỉnh trên VAL nhỏ | Bộ chấm điểm ít tham số, kiểm tra chéo theo tác giả |
| Giấy phép: trọng số SuperPoint phi thương mại | Mặc định ALIKED/DISK |
| Ảnh Google trùng ảnh kho làm số liệu “đẹp giả” | Báo riêng T1 (chưa thấy) và T2 (đã có trong kho) |

**Quay lui:** tag `v4-4-baseline`; mỗi giai đoạn 1 commit; artifact cũ backup tại `P:\CITD\HK3\Lập trình Python\DuAn\backups\`.

---

## 9. Điểm cần anh duyệt khi thực hiện

1. GĐ 0.1 — commit + tag baseline (repo đang có rất nhiều file chưa track).
2. GĐ 0.5 — cài PyTorch CUDA vào `.venv`.
3. GĐ 0.4 — danh sách POI chủ.
4. GĐ 2 — quyết định sau Gate 2 (đi tiếp fine-tune hay quay lại bổ sung dữ liệu).
