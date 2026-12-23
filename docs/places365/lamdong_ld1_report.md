# Báo cáo Nghiệm thu Giai đoạn LD-1: Bộ POI Cao nguyên Lâm Đồng, Visual Anchors & Tập Test Độc lập Hard-20

> **Trạng thái:** **`HOÀN THÀNH — PASS GATE LD-1 (132/132 TESTS CHẠY THẬT PASS)`**  
> **Ngày nghiệm thu:** 23/12/2026  
> **Kế hoạch gốc:** [lamdong_region_expansion_plan.md](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/docs/places365/lamdong_region_expansion_plan.md)

---

## 1. Phạm vi & Kết quả Triển khai Thực tế

1. **Bộ POI Đặc thù Cao nguyên 3 Vùng Lâm Đồng (`data/lamdong_v1/`):**
   - Tạo tool đa vùng [build_region_osm_pois.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/tools/build_region_osm_pois.py) (mở rộng bộ phân loại OSM thêm thác nước `waterfall`, hồ/đập nước `lake`, đồi/đỉnh núi/đèo `mountain_pass`, ga xe lửa cổ `railway=station`, vườn hoa/công viên `garden`, đồi chè `tea`, dinh thự lịch sử).
   - Chạy thực tế qua Overpass API cho 3 vùng (`dalat_core`, `baoloc_core`, `ql20_corridor_landmarks`) + trích Catalog V2 Lâm Đồng:
     - **OSM sạch (`lamdong_osm_pois.jsonl`):** **`499` POIs** (trong đó `viewpoint: 209`, `religious: 116`, `landmark: 99`, `park: 39`, `market: 23`, `museum: 11`, `public_space: 2`).
     - **Catalog V2 subset (`lamdong_catalog_v2_subset.jsonl`):** **`1,085` POIs**.
     - **Bộ gộp khử trùng 40m sạch (`combined_clean_pois`):** **`1,487` POIs** (`100%` đều chuẩn hóa được địa chỉ Tiếng Việt qua `OfflineRegionAdminResolver`, `0` nhiễu đường/hẻm/tên ngắn).

2. **Danh sách Visual Centroid Anchors (`configs/places365/lamdong_anchor_pois.json`):**
   - Tạo tool [build_lamdong_anchor_list.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/tools/build_lamdong_anchor_list.py) có kiểm soát chặn tên chung chung (`GENERIC_STOP_WORDS`) khi match.
   - Sinh đủ **`80` Visual Anchors** (`51` ưu tiên biểu tượng + `29` OSM sạch) phủ đều 3 vùng từ Bảo Lộc (`Thác Đambri`, `Linh Quy Pháp Ấn`, `Chợ Bảo Lộc`, `Bia chiến thắng Đèo Bảo Lộc`) → QL20 (`Thác Pongour`, `Thác Voi`, `Thác Bobla`, `Đèo D'Ran`, `Samten Hills`) → Đà Lạt & Lạc Dương (`Quảng trường Lâm Viên`, `Hồ Xuân Hương`, `Ga Đà Lạt`, `Chợ Đà Lạt`, `Nhà thờ Domaine de Marie`, `Thiền Viện Trúc Lâm`, `Hồ Tuyền Lâm`, `Thác Datanla`, `Đồi chè Cầu Đất`, `Núi Lang Biang`, `Dinh III Bảo Đại`, `Crazy House`...).

3. **Tập Kiểm thử Độc lập Hard-20 Lâm Đồng (`docs/places365/eval_manifest_lamdong_hard20.csv`):**
   - Tạo [build_lamdong_hard20_eval.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/tools/build_lamdong_hard20_eval.py), thu thập ảnh thật lưu ngoài repo `source/` tại `p:\CITD\HK3\Lập trình Python\DuAn\eval_images\lamdong_hard20_eval\images\`.
   - Kết quả: **`20 / 20` địa điểm** trải khắp 3 vùng với **`39` ảnh thật** có tọa độ GT (`19` điểm đủ `2/2` ảnh + `Thác Đambri` có `1/2` ảnh thực địa do khu vực thác thưa Mapillary/Wikimedia), trong đó có `5` ảnh chứa biển hiệu đọc được qua `EasyOCR`.
   - Toàn bộ `39` ảnh đều có `SHA256` duy nhất và khoảng cách `dHash` đôi một `> 4` (chống trùng lặp hoàn toàn).

---

## 2. Kết quả Kiểm chứng Tự động (Sau lần sửa cuối)

- **Compile (`compileall` trên `tools`, `src`, `tests/test_ld1_lamdong_pois_and_eval.py`):** PASS (`EXIT:0`).
- **Toàn bộ Test Suite toàn repo (`unittest discover -s tests -p "test_*.py"`):**
  - Tổng cộng `133` tests trong `91.473s`: **`132` PASS, `1` SKIP có điều kiện (`test_colab_bundle_zip_imports_cleanly_in_isolation`), `0` lỗi (`EXIT:0`).**
  - Trong đó `3` cổng mới tại [test_ld1_lamdong_pois_and_eval.py](file:///p:/CITD/HK3/L%E1%BA%ADp%20tr%C3%ACnh%20Python/DuAn/source/tests/test_ld1_lamdong_pois_and_eval.py) (`gate_ld1a` 1,487 POI & 100% địa chỉ VN, `gate_ld1b` 80 anchors phủ 3 vùng, `gate_ld1c` 39 ảnh Hard-20 không trùng SHA256/dHash) đều PASS.
- **Toàn vẹn dữ liệu gốc:** `data/vietnam_landmarks.csv` giữ nguyên `SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`.

---

## 3. Lưu ý & Bước tiếp theo
- **Ghi chú:** Bộ ảnh `lamdong_hard20_eval` đã gắn tag `5` ảnh có biển hiệu chữ tiếng Việt; trong quá trình chạy benchmark `LD-4` có thể đối chứng thêm ảnh biển hiệu bổ sung nếu cần.
- **Bước tiếp theo (`Giai đoạn LD-2`):** Tham số hóa các script trong `training/` (`collect_hcmc_mapillary_meta.py`, `collect_hcmc_kartaview_meta.py`, `collect_hcmc_wikimedia_meta.py`, `collect_hcmc_poi_centric.py`, `split_hcmc_dataset.py`) hỗ trợ `--region lamdong`, crawl ~`15,000–25,000` URL metadata sạch cho 3 vùng Lâm Đồng (`MAPILLARY_TOKEN` trong `.env` đã xác nhận sẵn sàng), chia tập `sequence_overlap == 0` (loại trừ `39` ảnh `eval_manifest_lamdong_hard20.csv`) và đóng gói `lamdong_v3_colab_bundle.zip` cho Google Colab T4 (`LD-3`).
