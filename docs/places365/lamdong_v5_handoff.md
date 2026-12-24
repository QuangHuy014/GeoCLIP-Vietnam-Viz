# Bàn giao ngữ cảnh — Lâm Đồng V5 (để tiếp tục ở phiên chat mới)

- **Ngày:** 24/12/2026 · **Nhánh:** `image` (đã push tới `90e2d46`; phần GĐ 6 chưa commit/push) · **Repo:** `P:\CITD\HK3\Lập trình Python\DuAn\source`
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

## 5. GĐ 6 (24/12/2026) và việc còn lại

**Đã làm (chưa commit):**
- `tools/eval_chatgpt_comparison.py` + `tests/test_ld_v5_6_chatgpt_compare.py` (9 test). Bộ 80 ảnh đã làm sạch (xóa EXIF, tên `Q001…`) ở `..\eval_images\chatgpt_compare\`, kèm `chatgpt_answers.csv`, `prompts.txt`, `HUONG_DAN.md`. Đáp án: `docs/places365/lamdong_v5_chatgpt_compare_manifest.csv`; hướng dẫn: `lamdong_v5_chatgpt_protocol.md`.
- V5 trên đúng 80 ảnh đó: Top-1 72,5% · Top-5 87,5% (famous 82,5/95; long_tail 62,5/80) → `lamdong_v5_chatgpt_compare_v5.json`.
- Báo cáo `docs/places365/lamdong_v5_report.md`; `README.md` viết lại; kế hoạch TP.HCM `docs/places365/hcmc_v5_plan.md` (chờ duyệt).

**25/12/2026: ảnh người dùng "XUÂN TRƯỜNG ĐÀ LẠT" (vòng xoay ban đêm) bị sai.** Hai nguyên nhân: EasyOCR không đọc được chữ phát sáng, và nơi này chưa có trong danh sách POI. Địa điểm thật là **Vòng xoay Trại Mát (biểu tượng bông Atiso)**, thuộc Phường Xuân Trường - Đà Lạt (phường mới sau sáp nhập). Đã làm (chưa commit):
- **Gợi ý khu vực từ OCR:** `src/retrieval/poi_v5_engine.py` đọc `configs/regions/lamdong.json`:
  - `area_hints`: Phường Xuân Trường - Đà Lạt (lấy tâm phường theo OSM relation 17012710, bán kính 10 km; tên khác: xuan truong, trai mat, cau dat…).
  - Các huyện lấy từ `admin_units` (bỏ TP. Đà Lạt).
  - Kết quả: POI trong khu vực được xếp lên trước; POI của khu vực chưa khớp ảnh được thêm vào nhưng không có %; API có thêm trường `area_hint` (string, tùy chọn).
  - Test: `tests/test_ld_v5_7_area_hint_and_new_poi.py`.
- **POI mới `curated_vong_xoay_trai_mat`** "Vòng xoay Trại Mát (Bông Atiso)":
  - Tọa độ lấy từ OSM way 473771561 "Bùng binh Trại Mát" (11.946736, 108.491355).
  - Ảnh mẫu: dùng 1 lượt SerpApi (tháng 12/2026 còn 19 lượt). Trong 38 ứng viên chỉ tải được 15 ảnh, và cả 15 đều không phải vòng xoay nên đã loại (`manual_review_not_this_place`). Ảnh đúng được lấy lại từ cache của chính lượt đó (ảnh gốc, hoặc thumbnail Google khi Facebook chặn tải), xem bằng mắt rồi giữ **10 ảnh**: 2 ảnh phối cảnh (render) ngày/đêm, 1 ảnh bông Atiso ở công trường. Các ảnh này nằm ở `..\eval_images\lamdong_reference_inbox\vong_xoay_trai_mat\` (nguồn từng ảnh ghi trong `_sources.csv`), được nạp bằng `ingest-inbox`.
  - Ảnh Atiso kính của Quảng trường Lâm Viên đã bị loại khỏi kho để không làm nhầm hai địa điểm.
  - Trạng thái: `supported_needs_photos` (10 < 15 ảnh). Số POI được hỗ trợ: 133.
- **Runtime dựng lại:** 3.562 ảnh / 132 POI. Bản cũ sao lưu ở `..\backups\weights_lamdong_v5_before_trai_mat_20261225\`.
  - Đo lại: T1 vẫn **71,05 / 89,91**; VAL 65,98 / 83,76 (không đổi so với trước khi thêm POI).
  - Ảnh của anh: **Top-1 = Vòng xoay Trại Mát**, nhưng chỉ 8% → nhãn LOW. Cần thêm ảnh thật (nhất là ban đêm) để tăng %.
- **Bộ gom ảnh có thêm chế độ theo từng POI:** `--poi-ids`, `ingest-inbox` (đọc `_sources.csv`), `assign-gallery`. Chế độ này không chia lại tập và không đánh số lại T1.
- **Không** đưa chính ảnh người dùng vào kho: giữ ảnh đó để kiểm tra.
- **Máy:** khi chạy nhiều app Streamlit cùng lúc, máy hết bộ nhớ và CLIP crash khi nạp (đó là lý do 3 file test segfault). Đã tắt 3 app Streamlit (theo yêu cầu của anh) rồi chạy lại.

**25/12/2026 (tiếp): kiểm tra 33 ảnh `imagelamdong/`.** Kết quả từng ảnh ở `docs/places365/imagelamdong_v5_check_20261225.csv`; còn 17 ảnh chưa có nhãn, chờ anh điền. Đã sửa (chưa commit):
- **OCR khớp tên viết liền, gần đúng** (`compact_ocr_matches` trong `poi_v5_engine.py`, chỉ áp dụng cho V5, không đụng `OCRPOIMatcher` dùng chung với TP.HCM):
  - Khớp được "LANGBIANG" và "Langeiang" ≈ Núi Lang Biang. Cách làm: bỏ chữ chỉ loại hình ở đầu/cuối tên (núi, thác, hồ… / hotel, cafe, đà lạt…), cần ≥ 7 chữ cái, `fuzz.ratio` ≥ 85.
  - Đo lại: T1 không đổi; VAL có 4 ảnh thay đổi và cả 4 đều đúng; T4 không có ảnh nào bị khớp nhầm.
- **POI mới `curated_cap_treo_da_lat`** "Cáp treo Đà Lạt (Đồi Robin)":
  - Tọa độ lấy từ OSM node 357447237; xếp loại famous.
  - Ảnh từ Openverse + Wikimedia (miễn phí): giữ 24 ảnh có thấy cabin/cáp/trụ/nhà ga. Loại 35 ảnh chỉ là cảnh nhìn từ cáp treo (`manual_review_view_not_poi`), vì những ảnh đó sẽ làm nhầm với mọi ảnh rừng thông và với máng trượt Datanla.
- **Runtime:** 3.586 ảnh / 133 POI; danh sách hỗ trợ 134 POI. Bản sao lưu ở `..\backups\weights_lamdong_v5_before_cap_treo_20261225\`.
- **Kết quả trên 33 ảnh:** Lang Biang từ sai → **#1 71% HIGH**; Cáp treo từ sai → **#1 84% HIGH**.
- **Chưa sửa:**
  - Ảnh đêm Nhà thờ Con Gà bị nhận nhầm là Ga Đa Thọ 61% HIGH. Kho thiếu ảnh đêm; cần thêm ảnh đêm cho các địa danh lớn.
  - Hoa Đỏ Homestay mới có 5 ảnh (cần ≥ 10).

**Còn lại:**
1. **Nhóm hỏi ChatGPT** theo `HUONG_DAN.md` (80 câu A + 40 câu B, mỗi ảnh một chat mới), điền `chatgpt_answers.csv` → `.\.venv\Scripts\python.exe tools\eval_chatgpt_comparison.py score` → xem lại dòng `needs_review` trong `docs/places365/lamdong_v5_chatgpt_review.csv` (điền `override_rank`) → chạy lại `score` → dán bảng vào mục 9 của báo cáo (giữa `CHATGPT_RESULTS_START/END`).
2. Duyệt kế hoạch TP.HCM (3 quyết định ở mục 7 của `hcmc_v5_plan.md`; SerpApi tháng 1/2027).
3. Còn treo nhỏ: tập T2 chưa dựng; luật "4 gợi ý sau cùng khu vực" chưa làm; nhóm chưa duyệt `lamdong_poi_master.csv` (7 dòng `needs_coordinates`).

## 6. Lưu ý kỹ thuật

- Con số chính thức dùng để bảo vệ: T1 (228 ảnh internet chưa từng ở trong kho) + VAL (388 ảnh khác nguồn). T1 dễ hơn VAL vì cùng kiểu nguồn Google Images — nêu cả hai.
- Từ chối ảnh ngoài danh sách là giới hạn thật (ảnh POI Lâm Đồng khác rất giống); ngưỡng 0,2 cảnh báo ~50% ảnh ngoài danh sách, ~11% ảnh hợp lệ.
- RAM: V5 riêng ~1,9 GB; chế độ auto (V5 + TP.HCM V3 + gói định tuyến LĐ) ~4,9 GB.
