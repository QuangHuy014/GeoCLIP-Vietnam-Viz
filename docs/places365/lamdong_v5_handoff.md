# Bàn giao ngữ cảnh — Lâm Đồng V5 (để tiếp tục ở phiên chat mới)

- **Ngày:** 24/12/2026 · **Nhánh:** `image` (chưa push) · **Repo:** `P:\CITD\HK3\Lập trình Python\DuAn\source`
- **Plan đầy đủ + số liệu từng giai đoạn:** [`lamdong_v5_poi_retrieval_plan.md`](./lamdong_v5_poi_retrieval_plan.md) (đọc file này trước)

## 1. Bài toán & hướng đã duyệt

- Đồ án IE221 (UIT) VivuPlan: người dùng gửi ảnh (Google / internet / ảnh người khác chụp ở Lâm Đồng) → trả **Top-5 POI, phải có ít nhất 1 cái đúng**, kèm % tin cậy, địa chỉ tiếng Việt, `poi_id`. Lập luận bảo vệ: phải hơn ChatGPT ở địa điểm **ít nổi tiếng** (long-tail).
- V3/V4 cũ thất bại vì đoán GPS rồi lấy POI lân cận, train trên ảnh dashcam, kho ảnh mẫu chỉ 48 POI → T1 Top-5 chỉ **34,65%**.
- V5 (đã duyệt): **nhận diện bằng kho ảnh theo POI + model nhóm tự train** (MegaLoc + LoRA), xếp hạng lại học được có lựa chọn "không có trong danh sách", **nhãn 3 mức** (không chặn cứng).
- TP.HCM giữ nguyên `HCMCV3Engine` (0 hồi quy) tới GĐ 6.

## 2. Quyết định của anh (không hỏi lại)

- Bỏ hẳn FB-Real. Nguồn ảnh: Openverse (thay Flickr vì Flickr API cần Pro), Wikimedia, SerpApi (gói free). Không cần Mapillary.
- Máy local giữ **PyTorch CPU** (ổ P: còn ~2 GB, laptop RTX 3050 4 GB) → việc nặng chạy **Colab T4**.
- POI `long_tail` có < 10 ảnh sạch = "chưa hỗ trợ" (tự tính lại mỗi lần `report`).
- Dùng LoRA dù Gate 3 thiếu 0,6 điểm (+4,39 thay vì +5; McNemar p = 0,021 T1 / 0,007 VAL).
- Hiển thị: **gắn nhãn 3 mức** — `HIGH ≥ 0,6` Khớp cao · `MEDIUM ≥ 0,2` Gợi ý · `LOW` Không chắc chắn (vẫn trả 5 gợi ý).
- `.env` (tên biến do anh đặt): `OPENVERSE_CLIENT_ID`, `OPENVERSE_CLIENT_SECRET`, `WIKIMEDIA_USER_AGENT`, `SERPAPI_API_KEY`.
- **SerpApi tháng 12/2026: đã dùng 230/250 lượt (còn 20)** — luôn chạy collector với `--max-serpapi 0` (mặc định, chỉ phát lại cache) trừ khi anh duyệt gọi mới.

## 3. Đã xong (commit trên nhánh `image`)

| GĐ | Commit | Kết quả chính |
|---|---|---|
| 0 | `4cb58b8` (tag `v4-4-baseline`), `6547544`, `5174c23` | Baseline; gỡ FB-Real (`tools/eval_leakage_audit.py`); danh sách POI chủ `data/lamdong_v1/lamdong_poi_master.csv` (242 POI) |
| 1 | `0bdb8f3`, `e4959ce`, `2c1ee69` | `tools/collect_poi_reference_images.py`: 4.379 ảnh sạch; 132 POI được hỗ trợ (`lamdong_v5_supported_pois.csv`); T1 = 228 ảnh nhóm xác nhận (`eval_manifest_lamdong_v5_t1.csv`) |
| 2 | `914fc44`, `6a74e42`, `175e474` | Baseline V4-4 trên T1: Top-5 34,65%. Model nền zero-shot Top-5 83–88%; MegaLoc tốt nhất trên VAL + từ chối ảnh lạ |
| 3 | `3ebaa1d`, `e2361c0` | MegaLoc + LoRA (`training/train_poi_retrieval.py`, `weights/lamdong_v5/megaloc_lora_poi.pt`): T1 Top-5 **89,04%**, Top-1 70,2%, long_tail 84,4% |
| 4 | `db84cc6` | `src/retrieval/poi_rerank.py` (NullSoftmaxScorer): T1 Top-1 71,05%, Top-5 **89,91%**, long_tail 85,94%, ECE 0,06. SIFT hình học & OCR gần như không giúp → không dùng LightGlue |
| 5 | `5da585f`, `12468f8` | `src/retrieval/poi_v5_engine.py` trong API + UI; contract thêm `confidence_level`, `confidence_label`, `candidates[].confidence_pct` (TP.HCM không đổi); auto routing **92,41%, 0 hồi quy TP.HCM** (gói V3 Lâm Đồng cũ chỉ dùng để chấm vùng); 247 test PASS; UI đã thử trên trình duyệt |

## 4. Chạy / kiểm tra nhanh

- Giao diện (phải dùng `.venv`, Python chung của máy thiếu torchvision):
  `$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; .\.venv\Scripts\python.exe -m streamlit run app_v2_test.py`
- API: `.\.venv\Scripts\python.exe -m src.api.server --port 8008`
- Toàn bộ test: `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` (247 PASS, 1 skip)
- Đóng gói lại artifact runtime sau khi đổi model: `tools/build_poi_v5_runtime.py`
- Dữ liệu ngoài repo: `..\poi_gallery_cache\` (ảnh, embedding, cache API), `..\eval_images\`, `..\colab_bundles\`

## 5. Việc còn lại (GĐ 6 + phần chưa làm)

1. **So sánh với ChatGPT** (mục 6.1 plan): lấy 60–100 ảnh T1 (50% famous / 50% long_tail), nhóm hỏi ChatGPT "Ảnh này chụp ở địa điểm cụ thể nào?", Claude chấm khớp tên và lập bảng so với Top-1/Top-5 của V5.
2. **Báo cáo** `docs/places365/lamdong_v5_report.md` + sơ đồ cho slide; **cập nhật `README.md`** (đang mô tả bản v1).
3. **Kế hoạch áp dụng V5 cho TP.HCM** (mục 6.3).
4. Còn treo nhỏ: tập T2 (ảnh đã có trong kho) chưa dựng; luật "4 gợi ý sau cùng khu vực" chưa làm; nhóm chưa duyệt `lamdong_poi_master.csv` (236 dòng `pending`, 7 dòng `needs_coordinates`); chưa push nhánh `image`.

## 6. Lưu ý kỹ thuật

- Con số chính thức dùng để bảo vệ: T1 (228 ảnh internet chưa từng ở trong kho) + VAL (388 ảnh khác nguồn). T1 dễ hơn VAL vì cùng kiểu nguồn Google Images — nêu cả hai.
- Từ chối ảnh ngoài danh sách là giới hạn thật (ảnh POI Lâm Đồng khác rất giống); ngưỡng 0,2 cảnh báo ~50% ảnh ngoài danh sách, ~11% ảnh hợp lệ.
- RAM: V5 riêng ~1,9 GB; chế độ auto (V5 + TP.HCM V3 + gói định tuyến LĐ) ~4,9 GB.
