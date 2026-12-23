# Kế hoạch Dọn dẹp & Tinh gọn Source Code (`p:\CITD\HK3\Lập trình Python\DuAn\source`)

> **Trạng thái:** **`ĐÃ TRIỂN KHAI (NHÓM 1 + 2 + 3) — GIỮ app.py & NHÓM 4`** — Xem báo cáo tại `docs/places365/repo_cleanup_report.md`.  
> **Ngày lập kế hoạch:** 23/12/2026  
> **Mục tiêu:** Loại bỏ các file rác trung gian (`.zip` trọng số đã giải nén, `dist/`, `runs/`, log cũ, các file plan từng giai đoạn đã xong, script demo cũ không còn dùng) để repo gọn gàng, nhẹ dung lượng (~**`906 MB` – `1,142 MB`**), dễ bảo vệ hội đồng và dễ tích hợp BE/FE — **tuyệt đối không chạm vào bất kỳ thành phần chức năng lõi hoặc test nào**.

---

## 1. Vùng Cấm Đụng — Tuyệt đối Giữ Nguyên (Đã kiểm tra bằng AST & Grep)

Mọi file/thư mục sau đều có tham chiếu trực tiếp ở runtime hoặc test (`127/127` tests) nên **tuyệt đối không xóa**:

1. **Ứng dụng chính & toàn bộ lõi `src/`:**
   - `app_v2_test.py`
   - Toàn bộ `src/core/*`, `src/gis/*`, `src/retrieval/*`, `src/viz/*`, `src/evaluation/*` *(lưu ý: `src/__init__.py` và `src/core/__init__.py` export `GeoCLIPService`, `LocationEncoder`, `CosineMatcher`, `pipeline.py`, nên giữ nguyên `src/` đảm bảo 0 lỗi import)*.
2. **File `tools/` đang được import lúc runtime:**
   - **`tools/build_hcmc_osm_pois.py`** *(đang được `src/retrieval/ocr_poi_matcher.py` import trực tiếp: `from tools.build_hcmc_osm_pois import normalize_vn_text`)* — **TUYỆT ĐỐI GIỮ**.
   - Các script kiểm thử/xây dựng đang được `tests/` tham chiếu (`data_pipeline/*`, `tools/*` lõi, `training/*.py` & `training/*.ipynb`).
3. **Trọng số runtime (chỉ giữ file đã giải nén, xóa file `.zip`):**
   - `weights/*.pth`, `weights/geoclip_hcmc/*.pth|*.npy|*.json`, `weights/hcmc_v3/*.npy|*.json`, `weights/places365/*.pt|*.txt|*.json`.
4. **Dữ liệu & cấu hình runtime:**
   - `data/poi_v2/v2_8a77f63ed007/*`, `data/hcmc_v1/*`, `data/vietnam_landmarks.csv` (`SHA256` bất biến), `data/vietnam_landmarks_iconic.csv`, `data/coordinates_100K.csv`, `data/images.jpg`, `data/sample_images/Kauai.png`, `data/pilot_pn_gv/*` *(dùng cho `test_pilot_pn_gv.py`)*.
   - Toàn bộ `configs/places365/*`.
5. **Bộ tài liệu bảo vệ hội đồng & manifest cần cho UI/Test:**
   - `docs/places365/hcmc_v3_technical_defense_guide.md` + `docs/places365/hcmc_v3_workflow_defense.jpg` + `docs/places365/diagrams/*`
   - `docs/places365/v3_5c_unified_report.md` + `docs/places365/v3_5d_user_ui_and_selection_report.md`
   - `docs/places365/eval_manifest_hcmc_hard20.csv` *(được `app_v2_test.py` và `tests/` đọc trực tiếp)*, `eval_manifest_dev.csv`, `eval_manifest_test.csv`, `eval_manifest_p6_holdout.csv`.
6. **Kiểm thử & cấu hình dự án:**
   - Toàn bộ `tests/` (`25` file test), `.env`, `.env.example`, `.gitignore`, `requirements.txt`, `README.md`, `DOCS_LIBRARY_USAGE.md`, `setup.py`, `MANIFEST.in`, `ai/Han/*` *(tài liệu khai báo của thành viên nhóm)*.

---

## 2. Danh sách Đề xuất Xóa Theo 4 Nhóm Rủi ro Thấp → Tùy chọn

### Nhóm 1 — Rác Build, File `.zip` Trùng lặp & Output Chạy thử (`897.91 MB`, 0 rủi ro)
Các file nén đã giải nén xong, thư mục build wheel cũ, log benchmark cũ nặng hàng trăm MB và file SQLite cache mồ côi (`0` tham chiếu trong toàn bộ mã nguồn):

| Đường dẫn | Dung lượng | Lý do xóa an toàn |
| :--- | :---: | :--- |
| `weights/geoclip_hcmc/geoclip_hcmc_trained_weights.zip` | `115.26 MB` | File nén v1 cũ; trọng số v2 đã giải nén sẵn trong thư mục |
| `weights/geoclip_hcmc/geoclip_hcmc_v2_trained_weights.zip` | `115.25 MB` | File nén v2 đã giải nén đầy đủ ra `.pth/.npy/.json` |
| `weights/hcmc_v3/hcmc_v3_megaloc_weights.zip` | `95.70 MB` | File nén V3 đã giải nén đầy đủ ra `.npy/.json` |
| `training/geoclip_hcmc_colab_bundle.zip` | `40.54 MB` | Gói zip tạm đóng để upload lên Google Colab |
| `training/hcmc_v3_megaloc_colab_bundle.zip` | `15.33 MB` | Gói zip tạm đóng để upload lên Google Colab |
| `runs/` *(gồm `runs/places365/p5_full_eval/test_predictions.jsonl` 386 MB...)* | `409.48 MB` | Kết quả log chạy thử P3/P5 cũ, không dùng ở runtime hay test |
| `dist/` (`geoclip_vietnam-1.0.0.tar.gz`, `.whl`) | `42.12 MB` | Artifact đóng gói build cũ |
| `geoclip_vietnam-1.0.0/` & `geoclip_vietnam.egg-info/` | `36.74 MB` | Thư mục giải nén/metadata build trùng lặp |
| `data/cache/poi_vn_full/poi_vietnam_full.sqlite` | `27.49 MB` | Cache SQLite cũ, `0` tham chiếu trong toàn bộ mã nguồn |

---

### Nhóm 2 — Plan Từng Giai đoạn, Log Cũ & Báo cáo Trung gian (`8.28 MB`, ~75 file)
Dọn sạch các plan tạm và log từng phase đã hoàn tất, chỉ giữ lại **tài liệu bảo vệ hội đồng tổng hợp**, ảnh sơ đồ, báo cáo cuối `V3-5c`/`V3-5d` và 4 file `eval_manifest_*.csv`:

- **Thư mục log/phase cũ trong `docs/`:**
  - `docs/phase_2d_2e_2f/`, `docs/poi_v4/`, `docs/poi_vn_full/`, `docs/stage_2/`, `docs/stage_2b/`, `docs/stage_2c/`, `docs/stage_2d/`
  - `docs/places365-integration-plan.md`, `docs/vietnam_prediction_map.html`, `docs/workflow_task_1_2_cosine_matcher.png`, `docs/workflow_task_1_3.png`
- **Các file Plan từng giai đoạn trong `docs/places365/`:**
  - `geoclip_hcmc_finetune_plan.md`, `hcmc_v3_vpr_ocr_lora_plan.md`, `p5_eval_dataset_plan.md`
  - `v3_5_multi_cluster_diversity_plan.md`, `v3_5c_unified_arbiter_plan.md`, `v3_5d_user_ui_and_selection_plan.md`
- **Các báo cáo/log/audit trung gian P2v–P6 & V3-0..V3-5b trong `docs/places365/`:**
  - `p2v_*`, `p3_*`, `p4_*`, `p5_*`, `p6_*`, `pytest_baseline.txt`, `rollback_smoke.txt`, `workflow_p2v.png`
  - `hcmc_colab_v2_guide.md`, `hcmc_stage1_report.md`, `hcmc_stage2_3_guide.md`, `hcmc_stage4_report.md`, `hcmc_stage4_eval.json`, `hcmc_v3_ablation_report.md`, `hcmc_v3_ablation.json`
  - `v3_0_env_check.md`, `v3_1_ocr_ablation.*`, `v3_2_data_report.md`, `v3_3_and_v3_4_report.md`, `v3_3_megaloc_guide.md`, `v3_5b_improvement*`
  - `row_audit.csv` (2.55 MB), `source_match_report.csv` (2.52 MB), `category_audit.csv`, `dedup_review.csv`, `prompt_audit.csv`, `smoke_manifest.csv`, `performance_profile.csv`, `ablation_report.md`, `artifact_integrity_report.md`, `latency_memory_report.md`, `release_decision.md`, `baseline_*.json`, `active_row_stats.json`, `admin_resolution_report.json`, `description_audit.json`, `raw_catalog_audit.json`, `release_*manifest.json`
- **File ghi chú cũ ở thư mục gốc:**
  - `PLAN_TEAM.md`, `Readme.txt` *(đã có `README.md` chính)*

---

### Nhóm 3 — Script Demo / Test Cũ Ở Thư mục Gốc Không Còn Dùng (`0.02 MB`, 0 rủi ro)
Đã kiểm tra `0` tham chiếu từ `app_v2_test.py`, `src/` hay `tests/`:
- `demo_cli.py` (CLI cũ trước khi có V2/V3)
- `test_demo.py` (script test thủ công cũ)
- `test_vietnam_full.py` (script test thủ công cũ)
- `pilot_test_ui.py` (UI pilot cũ quận Phú Nhuận / Gò Vấp, đã thay hoàn toàn bằng `app_v2_test.py`)
- *(Ghi chú: Giữ `app.py` nếu anh vẫn muốn giữ demo GeoCLIP v1 gốc để so sánh; nếu anh không dùng `app.py` nữa thì báo em thêm vào danh sách xóa).*

---

### Nhóm 4 (Tùy chọn — Hỏi ý kiến anh trước khi xóa) — File Crawl Thô Nặng trong `training/data_meta/` (`235.79 MB`)
- `training/data_meta/hcmc_mapillary_v3_raw.csv` (`217.33 MB`)
- `training/data_meta/hcmc_mapillary_raw.csv` (`13.67 MB`)
- `training/data_meta/hcmc_kartaview_v3_raw.csv` (`4.78 MB`)
- **Lưu ý:** Các file split đã làm sạch (`hcmc_v3_train/val/test_meta.csv`, `hcmc_train/val/test_meta.csv`) **vẫn được giữ lại** để sau này vẫn train lại trên Colab được nếu cần; chỉ xóa 3 file `*_raw.csv` thô chưa lọc cực nặng này.

---

## 3. Quy trình Thực thi & Kiểm chứng An toàn (Sau khi anh duyệt)
1. Xóa đúng các nhóm anh đã duyệt (không đụng bất kỳ file nào ngoài danh sách).
2. Chạy **`py_compile`** trên `app_v2_test.py` và toàn bộ `src/`.
3. Chạy lại toàn bộ **`unittest discover -s tests -p "test_*.py"`** — bắt buộc **`127 / 127` tests PASS (`EXIT:0`)**.
4. Kiểm tra lại `SHA256` của `data/vietnam_landmarks.csv` vẫn giữ nguyên `59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`.
5. Cập nhật báo cáo dọn dẹp (`docs/places365/repo_cleanup_report.md`) ghi rõ dung lượng giải phóng và xác nhận test pass.
