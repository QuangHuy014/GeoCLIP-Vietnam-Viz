# Kế hoạch áp dụng V5 (nhận diện bằng kho ảnh POI) cho TP.HCM — GĐ 6.3

- **Ngày lập:** 24/12/2026 · **Trạng thái:** `ĐỀ XUẤT — chờ duyệt, chưa sửa code TP.HCM`
- **Nguyên tắc số 1:** `HCMCV3Engine` vẫn là engine chạy thật của TP.HCM cho tới khi V5-HCM vượt Gate cuối. Mọi bước dưới đây chạy **song song** và có thể bật/tắt bằng `configs/regions/hcmc.json`.
- **Kế thừa:** toàn bộ pipeline Lâm Đồng V5 ([`lamdong_v5_report.md`](./lamdong_v5_report.md)).

---

## 1. Vì sao TP.HCM cũng nên chuyển sang V5

TP.HCM V3 đang gặp đúng lỗi mà Lâm Đồng V4 từng gặp: **đúng khu nhưng sai tên**. Số liệu V3-5c:

| Tập | Chỉ số | TP.HCM V3 hiện tại |
|---|---|---|
| Hard-20 (40 ảnh chợ / cầu / địa điểm khó) | Sai số trung vị | **374 m** (tốt: GeoCLIP gốc là 4,2 km) |
| | **POI Top-1 / Top-5** | **20% / 45%** |
| Stage 4 Holdout (16 địa danh nổi tiếng) | POI Top-1 / Top-5 | 10/16 / 12/16 |

V3 định vị khá tốt, nhưng **cứ 2 ảnh thì hơn 1 ảnh không có tên POI đúng trong 5 gợi ý**. Với Lâm Đồng, chuyển từ "đoán vị trí rồi lấy POI gần" sang "nhận diện trong kho ảnh POI" đưa Top-5 từ 34,7% lên 89,9%. TP.HCM có thể kỳ vọng một bước nhảy tương tự, **với điều kiện gom đủ ảnh cho từng POI**.

## 2. Khác biệt của TP.HCM cần tính trước

| Khác biệt | Hệ quả | Cách xử lý |
|---|---|---|
| Nhiều POI hơn hẳn: 2.573 POI OSM (landmark 856, tôn giáo 788, kiến trúc 536, công viên 183, chợ 177) + catalog 3.795 (nhà hàng 1.685, cafe 1.201, khách sạn 459) | Không thể gom ảnh cho tất cả | **Danh sách đóng ~250–350 POI có ảnh trên mạng** (90 anchor + POI nổi tiếng + cafe/khách sạn được nhắc nhiều). Ngoài danh sách → nhãn LOW, đồng thời V3 cho gợi ý khu vực |
| Chuỗi cửa hàng (Highlands, Phúc Long, The Coffee House…) | Các chi nhánh trông giống hệt nhau, ảnh không phân biệt được | Không đưa chi nhánh chuỗi vào danh sách, hoặc gộp thành POI "thương hiệu" và để OCR + V3 chỉ khu vực |
| Ảnh đường phố / nhà phố giống nhau | Nhiều ảnh người dùng không chứa POI nào | Giữ V3 (MegaLoc street-view + GeoCLIP) làm **gợi ý khu vực** khi V5 ở mức LOW |
| Biển hiệu nhiều hơn Lâm Đồng | OCR có ích hơn | Giữ đặc trưng OCR trong bộ chấm điểm (`retrieval+poi_z+ocr`) |
| Wikimedia / Openverse phủ TP.HCM tốt hơn | Ít phụ thuộc SerpApi hơn | SerpApi chỉ cho cafe / khách sạn còn thiếu ảnh |

## 3. Việc cần tổng quát hóa trong code (hiện đang gắn cứng Lâm Đồng)

| File | Đang gắn cứng | Sửa thành |
|---|---|---|
| `tools/collect_poi_reference_images.py` | `MASTER_CSV`, `MANIFEST_JSONL`, `CACHE_DIR`, `LOCATION_TOKENS` (đà lạt…), `OTHER_PLACE_TOKENS` (đang **loại** "hồ chí minh", "sài gòn", "thủ đức") | Tham số `--region`; đọc token địa danh và token "tỉnh khác" từ `configs/regions/<region>.json` |
| `tools/build_lamdong_poi_master.py` | Nguồn Lâm Đồng, `fame_tier`, bỏ chợ huyện | `tools/build_region_poi_master.py --region hcmc`; luật bỏ chuỗi cửa hàng |
| `tools/bench_poi_retrieval.py`, `tools/eval_poi_rerank.py`, `tools/build_poi_v5_runtime.py` | `data/lamdong_v1`, `weights/lamdong_v5`, `region_id = "lamdong"` | Đường dẫn lấy từ region config |
| `src/api/region_manager.py`, `src/retrieval/multi_region_router.py` | Dựng `LamDongPOIV5Engine` **không truyền `weights_dir`** (mặc định `weights/lamdong_v5`) | Truyền `weights_dir = v5_weights_dir(root, cfg)`; đổi tên lớp thành `RegionPOIV5Engine` (giữ alias cũ) |
| Router `auto` | Đã hỗ trợ nhiều gói V5 (chọn theo `p_region`) | Thêm luật: cả hai vùng đều V5 → so `p_region` đã hiệu chỉnh; không vùng nào tự tin → quay về chấm vùng bằng V3 như hiện tại |

Engine, bộ chấm điểm, contract API và UI **không cần đổi cấu trúc**: các trường `confidence_level` / `confidence_pct` đã có, và TP.HCM sẽ tự có chúng khi chuyển sang V5.

## 4. Các giai đoạn

| GĐ | Việc | Sản phẩm | Ai | Gate |
|---|---|---|---|---|
| **H0** (1–2 ngày) | Tổng quát hóa các tool ở mục 3 (test Lâm Đồng phải giữ nguyên số liệu); dựng danh sách POI chủ TP.HCM ~300–400 ứng viên, gắn `fame_tier` | `data/hcmc_v1/hcmc_poi_master.csv` | Claude; **nhóm duyệt danh sách** | Toàn bộ test PASS; số Lâm Đồng không đổi |
| **H1** (3–5 ngày) | Gom ảnh: Openverse + Wikimedia trước; SerpApi **tháng 1/2027** (~200 lượt, gọi `--dry-run` trước, chỉ cho POI < 15 ảnh); làm sạch; tách gallery / VAL / T1-HCM; kiểm tra rò rỉ với **toàn bộ** tập test TP.HCM hiện có (hard20, stage4, p6) | manifest kho ảnh, `eval_manifest_hcmc_v5_t1.csv` | Claude; **nhóm xác nhận nhãn T1** + bổ sung ảnh inbox | ≥ 80% POI được hỗ trợ có ≥ 15 ảnh; T1-HCM ≥ 200 ảnh đã xác nhận |
| **H2** (1 ngày) | Đo V3 hiện tại trên T1-HCM (baseline). Benchmark zero-shot: MegaLoc gốc và **LoRA Lâm Đồng dùng thẳng** (đo khả năng chuyển vùng) | `hcmc_v5_bench.json` | Claude (CPU) / Colab | Top-5 zero-shot ≥ 75% (nếu không đạt → quay lại H1) |
| **H3** (1 ngày Colab) | Train LoRA: **một LoRA chung cho cả hai vùng** (gallery LĐ + HCM) và so với LoRA riêng | `weights/shared_v5/` hoặc `weights/hcmc_v5/` | **Nhóm chạy Colab** | Hơn zero-shot có ý nghĩa thống kê (McNemar trên VAL + T1); Lâm Đồng không giảm |
| **H4** (1–2 ngày) | Bộ chấm điểm + hiệu chỉnh nhiệt độ + mô hình vùng cho TP.HCM; ngưỡng 3 mức chọn trên train | `poi_reranker.json` (HCM) | Claude | ECE ≤ 0,08 |
| **H5** (1–2 ngày) | Tích hợp sau cờ `"engine": "poi_retrieval_v5"` trong `hcmc.json`; mức LOW kèm gợi ý khu vực từ V3; đo lại toàn bộ tập cũ + Set C auto | config + test | Claude | Gate cuối ở mục 5 |

**Ước lượng:** ~9–14 ngày làm việc. Chậm nhất là H1, vì phụ thuộc thời gian nhóm xác nhận nhãn và hạn mức SerpApi.

## 5. Gate cuối để bật V5 cho TP.HCM

| Chỉ số | Mục tiêu |
|---|---|
| T1-HCM Top-5 / Top-1 | ≥ 85% / ≥ 65% **và** hơn V3 trên cùng tập có ý nghĩa thống kê |
| Hard-20 POI Top-5 (chỉ tính POI thuộc danh sách) | ≥ V3 hiện tại (45%) |
| Stage 4 Holdout POI Top-5 | ≥ 12/16 (không tụt) |
| Set C auto | ≥ 92,4% đúng vùng, 0 hồi quy Lâm Đồng |
| ECE | ≤ 0,08 |
| RAM chế độ auto | ≤ mức hiện tại (~4,9 GB). Nếu dùng LoRA chung thì chỉ nạp 1 encoder cho cả hai vùng, và có thể bỏ gói V3 Lâm Đồng khỏi định tuyến |
| Độ trễ CPU | ≤ 6 s |

Nếu không đạt Gate: giữ V3. Kho ảnh vẫn được dùng làm **nhánh phụ**, đưa POI khớp ảnh tốt nhất vào Top-5 của V3.

## 6. Rủi ro

| Rủi ro | Phương án |
|---|---|
| Ảnh người dùng TP.HCM thường là đường phố không có POI | Mức LOW + gợi ý khu vực V3; báo số liệu riêng cho ảnh "có POI" và "không có POI" |
| Hết SerpApi (250 lượt/tháng) | Ưu tiên nguồn miễn phí; chia 2 tháng; bổ sung tay qua inbox |
| Danh sách đóng quá nhỏ so với nhu cầu | Báo rõ phạm vi "N POI được hỗ trợ"; POI tự được hỗ trợ khi đủ ảnh (luật < 10 ảnh như Lâm Đồng) |
| LoRA chung làm Lâm Đồng tụt | So với LoRA riêng; chỉ dùng chung khi Lâm Đồng không tụt (McNemar) |
| Rò rỉ giữa kho và tập test cũ của TP.HCM | Kiểm tra rò rỉ dHash + cosine với mọi tập test trước khi train |

## 7. Cần anh / nhóm quyết định

1. Duyệt hướng: một danh sách đóng ~300 POI cho TP.HCM, với V3 giữ làm gợi ý khu vực.
2. Dùng ~200 lượt SerpApi của **tháng 1/2027** cho TP.HCM.
3. Chọn LoRA chung hai vùng (tiết kiệm RAM) hay LoRA riêng (nếu chung làm tụt Lâm Đồng).
