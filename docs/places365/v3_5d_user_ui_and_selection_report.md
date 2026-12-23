# Báo cáo Nghiệm thu V3-5d: Giao diện Người dùng Sạch (`Địa chỉ` Tiếng Việt), Chống Lộ Logic Nội bộ & Tính năng Chọn Địa Điểm trong Top-5

> **Trạng thái:** **`HOÀN THÀNH — PASS 4/4 GATES (127/127 UNIT TESTS OK)`**  
> **Ngày nghiệm thu:** 23/12/2026  
> **Kế hoạch gốc:** [v3_5d_user_ui_and_selection_plan.md](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/docs/places365/v3_5d_user_ui_and_selection_plan.md)

---

## 1. Phạm vi Đã Triển khai (Hướng A — Trọn bộ Lõi AI + Giao diện Demo Streamlit)

1. **Chuẩn hóa & Làm giàu `Địa chỉ:` Tiếng Việt 100% Offline (0 đồng API):**
   - Tạo [address_formatter.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/src/retrieval/address_formatter.py) gồm `normalize_hcmc_district`, `normalize_address_text`, `OfflineDistrictResolver`, và `format_poi_address_fields`.
   - Chuẩn hóa biến thể tiếng Anh / viết tắt (`District 1` → `Quận 1`, `Thu Duc City` → `TP. Thủ Đức`, `Binh Thanh District` → `Quận Bình Thạnh`, số trần `11` → `Quận 11`, `Ho Chi Minh City` → `TP. Hồ Chí Minh`).
   - Nội suy Quận/Huyện 100% offline từ hệ tọa độ các POI có nhãn địa giới cục bộ kết hợp bảng tâm 24 đơn vị hành chính TP.HCM cho các bản ghi OSM thiếu `address`/`district` (hiển thị minh bạch dạng `Khu vực Quận Bình Thạnh, TP. Hồ Chí Minh` — tuyệt đối không bịa số nhà).
   - Cập nhật `is_valid_landmark_poi` trong [hcmc_localizer.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/src/retrieval/hcmc_localizer.py) để loại bỏ nhiễu tên ngắn `<= 3` ký tự thuộc nhóm `landmark`/`attraction` ở cả hai nguồn (`hcmc_osm_pois.jsonl` và `hcmc_catalog_v2_subset.jsonl`), lọc triệt để các bản ghi rác như `'fpt'`, `'Cầu'`, `'Voi'`, `'157'`.

2. **Bảo vệ Payload Công khai & Tách Chế độ Người dùng vs Debug:**
   - Tạo [public_response.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/src/retrieval/public_response.py) với `sanitize_public_response()` (whitelist chỉ giữ `request_id`, `status_code`, `status_message`, `estimated_radius_text`, và `candidates` sạch gồm `rank`, `poi_id`, `name`, `category_label`, `address`, `district`, `province`, `lat`, `lon`, `map_url`).
   - Cắt bỏ hoàn toàn `reason_codes`, `combined_score`, `ranking_score`, `text_sim`, `visual_anchor_sim`, `hypothesis_id`, `hypothesis_sim`, `scene_match_level`, `distance_to_pred_m`, `arbiter_decision`, `vpr_evidence`, `geoclip_evidence`, `ocr_evidence`, `ood_signals`, `warnings`.
   - Cập nhật [map_builder.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/src/viz/map_builder.py) (`create_hcmc_v3_map`) thêm `debug_mode: bool = False` và `selected_poi_id: Optional[str] = None`.

3. **Tính năng Chọn Địa Điểm (`✅ Chọn địa điểm này`) trong Top-5 (`app_v2_test.py`):**
   - Cập nhật [app_v2_test.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/app_v2_test.py):
     - Mặc định chạy ở **Chế độ Người dùng sạch** (`Chế độ Kỹ thuật / Debug` = TẮT ở Sidebar).
     - Thay `Lý do:` và mọi điểm số/mã cụm bằng `Địa chỉ:` Tiếng Việt chuẩn trên cả thẻ và bản đồ Folium.
     - Giữ phần **So Sánh Với Tọa Độ Thực Tế (`lat, lon`)** luôn hiển thị ngay ở Chế độ Người dùng: khi bật đo khoảng cách thực tế, giao diện hiện bảng **`📏 So Sánh Với Tọa Độ Thực Tế`** (`Cách địa điểm đã chọn` / `Cách vùng dự đoán`, `Cách Gợi ý #1`, `Gần nhất trong Top-5`), dòng `Cách vị trí thực tế` trên từng thẻ Top-5 và ghim/đường nối trên bản đồ Folium mà vẫn ẩn hoàn toàn `Lý do:`, `Score`, `VA/C1`, `NEUTRAL`.
     - Thêm nút **`✅ Chọn địa điểm này`** (chuyển sang `✓ Đã chọn` khi đang chọn) cạnh `📍 Mở Google Maps` trên từng thẻ.
     - Thêm cache kết quả theo `sha256` ảnh + cấu hình (`st.session_state["v35d_pred_cache"]`) giúp bấm chọn/đổi địa điểm phản hồi tức thì không chạy lại AI, tự động reset lựa chọn khi đổi ảnh.
     - Hiển thị khung xác nhận **`Địa điểm bạn đã chọn`**, đồng thời highlight ghim đã chọn sang màu `darkgreen` trên bản đồ Folium và xuất sẵn `st.session_state["selected_place_payload"]` qua `build_selected_place_payload()` cho tích hợp BE/FE sau này.

---

## 2. Kết quả Kiểm chứng Thực tế

- **Kiểm tra cú pháp (`py_compile`):** PASS trên toàn bộ 7 file tạo mới/chỉnh sửa (`address_formatter.py`, `public_response.py`, `hcmc_localizer.py`, `hcmc_v3_engine.py`, `map_builder.py`, `app_v2_test.py`, `test_v3_5d_user_ui_and_selection.py`).
- **Bộ Unit & Security Test toàn repo (trước bổ sung GT trên UI người dùng):** `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` → **`127 / 127` tests PASS (`80.574s`, `EXIT:0`, 0 lỗi, 0 skip).**
- **Kiểm thử sau bổ sung So sánh Tọa độ Thực tế ở Chế độ Người dùng (`test_v3_5d_user_ui_and_selection.py` + `test_hcmc_v3_pipeline.py`):** **`10 / 10` tests PASS (`3.191s`, `EXIT:0`, 0 lỗi, 0 skip):**
  - Trong đó có 4 cổng test mới trong [test_v3_5d_user_ui_and_selection.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/tests/test_v3_5d_user_ui_and_selection.py):
    - **Gate 1:** 100% POI hợp lệ TP.HCM (`> 5,500` bản ghi) có `address` tiếng Việt không rỗng, `0` chuỗi tiếng Anh kiểu `"District 1"`/`"Ho Chi Minh City"`, `'fpt'` & `'Cầu'` bị loại khỏi `recs`.
    - **Gate 2:** Kiểm tra đệ quy xác nhận `0` khóa thuộc `FORBIDDEN_INTERNAL_KEYS` lọt qua `sanitize_public_response()`.
    - **Gate 3:** `build_selected_place_payload()` trả schema sạch; `create_hcmc_v3_map(..., debug_mode=False, selected_poi_id=...)` làm nổi bật ghim `darkgreen` / `ĐỊA ĐIỂM ĐÃ CHỌN` và không chứa chuỗi nội bộ (`NEUTRAL`, `Cách tâm cụm`, `Ground Truth`, `GeoCLIP đối chứng`).
    - **Gate 4:** Kiểm tra AST & hook giao diện trên `app_v2_test.py`.
- **Toàn vẹn dữ liệu gốc:** `data/vietnam_landmarks.csv` giữ nguyên `SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`.

---

## 3. Giới hạn & Bước tiếp theo

- **Giới hạn hiện tại:** Các bản ghi OSM vốn không có trường tên đường/số nhà gốc sẽ hiển thị ở mức **`Khu vực Quận/Huyện, TP. Hồ Chí Minh`** theo chiến lược trung thực offline (không gọi API reverse geocoding bên thứ 3 và không bịa số nhà).
- **Bước tiếp theo cho anh:**
  1. Chạy thử giao diện trực quan bằng lệnh:
     ```powershell
     .\.venv\Scripts\streamlit.exe run app_v2_test.py
     ```
  2. Kiểm tra trải nghiệm người dùng mặc định (sạch `Địa chỉ`, bấm **`✅ Chọn địa điểm này`**, xem ghim xanh lá trên bản đồ), và thử gạt công tắc **`Chế độ Kỹ thuật / Debug (Developer)`** ở cuối Sidebar khi cần đo sai số GIS hoặc kiểm tra JSON `Public API Payload`.
  3. Khi đã ưng ý, mình sẽ tiến hành giai đoạn tiếp theo là đóng gói Python FastAPI microservice và tích hợp vào `BE_Travel` / Frontend theo `sanitize_public_response()` và `selected_place_payload`.
