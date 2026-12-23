# Kế hoạch Cải thiện Độ chính xác Lâm Đồng, Bổ sung Khách sạn & Quán Cà phê, và Thích ứng Ảnh Thực tế Facebook (`LamDong V4 — Accuracy & Hospitality Upgrade`)

> **Trạng thái:** **`CHỜ DUYỆT — CHƯA TRIỂN KHAI`**  
> **Ngày lập kế hoạch:** 23/12/2026  
> **Phạm vi:** Khắc phục triệt để lỗi nhận diện sai địa danh nổi tiếng Đà Lạt/Lâm Đồng, bổ sung đầy đủ nhóm **Khách sạn / Homestay / Resort** & **Quán Cà phê / Quán nước**, và tối ưu hóa cho **ảnh du lịch thực tế từ nhóm Facebook Đà Lạt** (có người đứng check-in, góc sân vườn/nội thất, bộ lọc màu, ảnh chụp màn hình/watermark).  
> **Ràng buộc an toàn:**
> - **Không cần huấn luyện lại trên Google Colab ở giai đoạn sửa lỗi cốt lõi** (chạy và cập nhật trực tiếp trên laptop CPU trong vài phút).
> - **100% Offline ở runtime, 0 đồng API bên thứ 3, KHÔNG lưu ảnh `.jpg` thô vào gói triển khai/repo** (chỉ nén lưu file vector `.npy` nhẹ ~3–8 MB).
> - **Không hồi quy TP. Hồ Chí Minh** và giữ nguyên bất biến `data/vietnam_landmarks.csv` (`SHA256 = 59BA8275300972AD41B6759A0BAC0741EDFD6958F29D20493104DB888D2F5558`).

---

## 1. Chẩn đoán 5 Nguyên nhân Gốc rễ (Từ Bằng chứng Code & Log Thực tế)

Qua kiểm tra trực tiếp mã nguồn và kết quả đánh giá [`lamdong_v3_eval_results.json`](./lamdong_v3_eval_results.json) (`n = 39` ảnh Hard-20 Lâm Đồng), việc hệ thống trả sai cả 5 địa điểm trên nhiều địa danh nổi tiếng và chưa nhận tốt quán cà phê/khách sạn xuất phát từ **5 nguyên nhân kỹ thuật cụ thể**:

### Nguyên nhân 1 — `Smart Arbiter` (ngưỡng TP.HCM) bị `MegaLoc` đường phố "cướp quyền" ở Lâm Đồng *(Nặng nhất)*
- Trong `src/retrieval/hcmc_v3_engine.py` (`select_primary_anchor`), ngưỡng giải cứu `vpr_rescue_va_threshold = 0.20` và `vpr_rescue_geoclip_threshold = 0.185` được hiệu chuẩn cho đường phố dày đặc TP.HCM.
- Ở Lâm Đồng (`120 × 150 km`, dữ liệu Mapillary chủ yếu là dashcam chạy trên đèo/rừng thông), bất kỳ ảnh du lịch nào có cây thông/trời/đường đều dễ đạt độ tương đồng nhiễu `0.19 – 0.26` với 1 khung hình đèo Prenn/QL20 → **`MegaLoc` chặn sạch cả `Visual Anchor Rescue` lẫn `GeoCLIP-LamDong Rescue`** và kéo cả 5 gợi ý đi sai hàng chục km.
- **Bằng chứng thực tế trong log `Hard-20 Lâm Đồng` (`7` ca sai nặng ngay cả khi `GeoCLIP-LamDong` đã đoán gần như chính xác tuyệt đối):**
  - `LD20_014 Hồ Tuyền Lâm`: `GeoCLIP-LamDong = 0.255 km` → bị `MEGALOC_TOP1_SUGGESTION` kéo lệch **`12.353 km`** (`Hồ Đan Kia`).
  - `LD20_022 Núi Lang Biang`: `GeoCLIP-LamDong = 0.000 km` → bị `MegaLoc` kéo lệch **`3.512 km`**.
  - `LD20_023 Thác Đamb'ri`: `GeoCLIP-LamDong = 0.266 km` → bị `MegaLoc` kéo lệch **`83.326 km`** về tận `Đèo Prenn`!
  - `LD20_024 Đèo Bảo Lộc`: `GeoCLIP-LamDong = 0.532 km` → bị `MegaLoc` kéo lệch **`14.771 km`**.
  - `LD20_028 Biệt Thự Hằng Nga`: `GeoCLIP-LamDong = 0.089 km` → bị `MegaLoc` kéo lệch **`8.862 km`** (`Chùa Vạn Đức`).
  - `LD20_034 Đèo Prenn`: `GeoCLIP-LamDong = 0.129 km` → bị `MegaLoc` kéo lệch **`8.373 km`**.
  - `LD20_036 Đèo D'Ran`: `GeoCLIP-LamDong = 0.041 km` → bị `MegaLoc` kéo lệch **`24.904 km`**.

### Nguyên nhân 2 — Bộ `54` Visual Anchors hiện tại thiếu điểm nổi tiếng, `0` quán cà phê, chỉ `1` khách sạn và bị nhiễm ảnh đường phố
- Kiểm tra `weights/geoclip_lamdong/lamdong_visual_anchors_meta.json`:
  - Có tới **`14 / 54` là chợ huyện nhỏ** (`Chợ Chi Lăng`, `Chợ Châu Sơn`, `Chợ Hòa Ninh`, `Chợ Lạc Nghiệp`...) mang ảnh Mapillary đường phố gần đó → gây lỗi `LD20_007 Chợ Đà Lạt` bị `VISUAL_ANCHOR_RESCUE` nhận nhầm thành **`Chợ Chi Lăng`**.
  - **Thiếu hàng loạt biểu tượng du lịch hàng đầu Đà Lạt–Lâm Đồng** trong 54 anchors: `Nhà thờ Con Gà (Chính tòa Đà Lạt)`, `Thung lũng Tình Yêu`, `Dinh III Bảo Đại`, `Thác Pongour`, `Thác Đamb'ri` (chỉ có `Hồ Dambri`), `Núi Lang Biang`, `Vườn Ánh Sáng Lumiere`, `Mongo Land`, `Puppy Farm`, `Kombi Land`, `Quảng trường` thiếu góc cận cảnh nụ hoa Atiso/hoa Dã Quỳ...
  - Có **`0` quán cà phê** và chỉ **`1` khách sạn** (`Biệt Thự Hằng Nga`).

### Nguyên nhân 3 — Khách sạn, Homestay & Quán Cà phê đang bị "ép thua" ở cả 3 tầng mã nguồn
1. **Tầng dữ liệu OSM (`tools/build_region_osm_pois.py`):** Truy vấn Overpass **chưa lấy** `amenity=cafe` và `tourism=hotel|resort|guest_house|hostel|motel|chalet` (`0` khách sạn, `0` quán cà phê trong `499` OSM POIs Lâm Đồng; hiện chỉ còn `298` cafe + `210` khách sạn + `60` homestay cũ từ Catalog V2).
2. **Tầng xếp hạng POI (`src/retrieval/hcmc_localizer.py`):** Biến `public_cats` cộng thưởng `public_bonus = +0.14` và ưu tiên giữ lại trong `max_candidates=16` **chỉ dành cho công viên/chùa/chợ/di tích**, không có `cafe`, `hotel_or_resort`, `homestay`, `viewpoint` → khi ảnh chụp quán cà phê/homestay, địa điểm công cộng cạnh bên vẫn thắng điểm.
3. **Tầng `Places365` & `OOD Guard 2A` (`scene_category_map.json`, `ood_guard_config.json`):**
   - Các cảnh cực phổ biến ở quán cà phê/homestay Đà Lạt như `balcony/exterior`, `balcony/interior`, `porch` đang bị đánh dấu `mapped: false`.
   - Prompt OOD tiêu cực `"a close-up photo of food or a drink on a plate or table"` có ngưỡng cứng `clip_neg_hard_max = 0.19` dễ chặn nhầm ảnh check-in quán cà phê view đồi có ly nước trên bàn!

### Nguyên nhân 4 — Khoảng cách miền dữ liệu (`Domain Shift`) giữa Ảnh Dashcam/Wikimedia vs Ảnh Nhóm Du lịch Facebook
- Ảnh lấy từ các nhóm Facebook du lịch Đà Lạt có đặc điểm hoàn toàn khác ảnh Mapillary/Wikimedia:
  - **Có người đứng check-in chiếm 30–60% khung hình**, góc chụp dọc `9:16` / `4:5`, bộ lọc màu film/ấm, hoặc ảnh chụp màn hình bài đăng có chữ/watermark.
  - Các quán cà phê view đồi, homestay gỗ, khách sạn mới hot trên Facebook (`Túi Mơ To`, `Lưng Chừng`, `Bình Minh Ơi`, `Đợi Một Người`, `Chuyện Của Nắng`, `Mê Linh Coffee Garden`, `Horizon Coffee`, `Dalat Wonder`, `Terracotta`, `Ana Mandara`, `Dalat Palace`, `Golf Valley Hotel`...) **hầu như không xuất hiện trên Wikimedia Commons hay Mapillary**.
- Hiện tại `Visual Anchors` chỉ dùng đơn lẻ `CLIP` toàn ảnh, chưa kết hợp **`DINOv2/MegaLoc` (bất biến màu sắc/filter)** và chưa xử lý **crop tách nền chống người che giữa khung hình**.

### Nguyên nhân 5 — Nhiễu tên & trùng thực thể POI trong cơ sở dữ liệu Lâm Đồng
- Trong log thực tế: `Ar Ti So` đè tên `Quảng trường Lâm Viên` (`LD20_002`), tách đôi `Biệt Thự Hằng Nga` và `Crazy House`, tên tiếng Anh chung chung `Coffee plantation` đè `Thác Datanla` (`LD20_016`).

---

## 2. Kiến trúc Giải pháp (`LamDong V4 — Dual-Embedding Tourism Bank + Smart Arbiter V2`)

Thay vì ép mô hình chạy lại Colab hàng giờ mỗi khi thiếu địa điểm/quán mới, giải pháp khai thác điểm mạnh từng thành phần theo kiến trúc **4 lớp bổ trợ**:

1. **Lớp 1 — Cơ sở dữ liệu POI mở rộng & chuẩn hóa (`Địa danh + Khách sạn/Homestay/Resort + Quán Cà phê`):** Lấy đủ từ OSM Overpass + Catalog V2 + bảng POI tuyển chọn (`curated_venues.csv`) do nhóm bổ sung, làm sạch tên rác/trùng lặp.
2. **Lớp 2 — Kho Vector Tham chiếu Du lịch Đa Đặc trưng (`Dual-Embedding Reference Bank`: `CLIP 768-D` + `MegaLoc DINOv2 1024-D`):**
   - Mỗi địa danh nổi tiếng / quán cà phê / khách sạn lưu **5–12 góc chụp thực tế** (gồm cả góc mặt tiền, góc check-in đặc trưng, sân vườn/ban công) dưới dạng **vector nén `float16` (~3–8 MB tổng cộng, `0` file `.jpg` khi chạy)**.
   - Điểm khớp kết hợp: `score_dual = 0.55 * cos_CLIP + 0.45 * cos_DINOv2_MegaLoc` → vừa hiểu ngữ nghĩa (CLIP) vừa khớp chuẩn kiến trúc/decor bất chấp filter màu Facebook (DINOv2).
   - **Cập nhật siêu nhanh:** Nhóm anh chỉ cần thêm ảnh mẫu vào thư mục cục bộ và chạy 1 lệnh Python (~15–60 giây trên laptop CPU) là hệ thống nhận diện được ngay địa điểm/quán cà phê/khách sạn mới, **không cần train lại Colab**.
3. **Lớp 3 — Tiền xử lý Thích ứng Ảnh Facebook (`Facebook Photo Adapter`):**
   - Tự động phát hiện viền ảnh chụp màn hình bài đăng Facebook (thanh trắng/đen chứa caption trên/dưới): **trích OCR từ vùng caption/watermark trước** để lấy gợi ý tên quán/khách sạn, sau đó **cắt bỏ viền UI** rồi mới đưa phần ảnh cảnh vào CLIP/MegaLoc.
   - **Multi-Crop Background Fusion:** Với ảnh check-in có người đứng giữa, chạy đối chiếu thêm crop nửa trên & khung nền (`full + upper_65%`) để không bị người đứng che mất kiến trúc phía sau.
4. **Lớp 4 — Trọng tài `Smart Arbiter V2` hiệu chuẩn riêng theo `region_config` & Bảo đảm Đa nguồn Top-5:**
   - Tham số hóa ngưỡng Arbiter trong `configs/regions/lamdong.json` để **chấm dứt hoàn toàn việc `MegaLoc` cướp quyền** của `Dual-VA` và `GeoCLIP-LamDong`.
   - Khi chưa `CONFIRMED`, Top-5 **bắt buộc hội tụ đủ 3 nguồn ứng viên** (`Dual-VA Top-2` + `GeoCLIP-LamDong Top-1` + `MegaLoc VPR Top-2`) thay vì để 1 nguồn sai chiếm trọn 5 vị trí.
   - Mở thêm **bộ lọc loại hình tùy chọn** (`Tất cả` / `Địa danh tham quan` / `Quán Cà phê` / `Khách sạn & Homestay`) để người dùng khoanh vùng chuẩn xác ngay khi cần tìm khách sạn hay quán nước.

---

## 3. Lộ trình Triển khai Chi tiết (5 Giai đoạn)

### Giai đoạn V4-1: Fix Lỗi Cốt lõi `Smart Arbiter`, Mở rộng OSM (`Hotel + Cafe`) & Tinh chỉnh OOD/Places365 *(Local CPU — Triển khai ngay, 0 GPU)*
- **Công việc cụ thể:**
  1. **Cập nhật `configs/regions/lamdong.json` & `src/retrieval/hcmc_v3_engine.py`:**
     - Đọc cấu hình ngưỡng riêng từng vùng (`arbiter_thresholds` trong `lamdong.json`):
       - `vpr_rescue_va_threshold = 0.34` (thay vì `0.20` của TP.HCM)
       - `vpr_rescue_geoclip_threshold = 0.28` (thay vì `0.185`)
       - Cho phép **`Dual-VA` ưu tiên vượt qua `MegaLoc` chưa hội tụ** khi `va_sim >= 0.80` (hoặc `dual_va_score >= 0.56`) với `margin >= 0.03`.
     - Sửa phân bổ Top-5 ở trạng thái `SUGGESTIONS_ONLY`: luôn giữ ít nhất `1–2` suất cho `Visual Anchor / GeoCLIP-LamDong` song song với `MegaLoc` để tránh 5 kết quả cùng sai về 1 đèo/rừng.
  2. **Mở rộng `tools/build_region_osm_pois.py` cho Khách sạn, Homestay, Resort & Quán Cà phê:**
     - Bổ sung Overpass query lấy `amenity="cafe"`, `tourism~"^(hotel|resort|guest_house|hostel|motel|chalet)$"` ở `dalat_core`, `baoloc_core`, `ql20_corridor`.
     - Thêm quy tắc chuẩn hóa tên & gộp thực thể trùng (`Ar Ti So` → alias của `Quảng trường Lâm Viên`, hợp nhất `Biệt Thự Hằng Nga` / `Crazy House`, lọc tên chung chung tiếng Anh như `Coffee plantation`, `Hotel`, `Cafe`).
     - Chạy lại builder xuất `data/lamdong_v1/lamdong_osm_pois.jsonl` mới và kiểm đếm số lượng từng loại (`landmark/viewpoint`, `cafe`, `hotel_or_resort/homestay`).
  3. **Cân bằng `snap_pois_around_point` (`src/retrieval/hcmc_localizer.py`), `Places365` & `OOD Guard 2A`:**
     - Bỏ thiên vị `public_bonus (+0.14)` khi `Places365` dự đoán nhóm `cafe` hoặc `lodging` (`scene_bonus >= 0.35`), và thêm tham số tùy chọn `category_filter` (`all`, `landmark`, `cafe`, `lodging`).
     - Bổ sung ánh xạ `balcony/exterior`, `balcony/interior`, `porch` vào `configs/places365/scene_category_map.json`.
     - Cập nhật điều kiện override trong `hcmc_v3_engine.py` để ảnh quán cà phê/khách sạn có bối cảnh rõ hoặc khớp `Visual Anchor` / `OCR` không bị `OOD Guard` chặn nhầm vì có ly nước trên bàn.
     - Cập nhật `src/retrieval/ocr_poi_matcher.py`: tách tiền tố `"tiem ca phe"`, `"quan ca phe"`, `"khach san"`, `"homestay"`, `"resort"`, `"villa"` khi chuẩn hóa tên để khớp tốt biển hiệu quán cà phê & khách sạn Đà Lạt.
- **Gate V4-1:**
  - Chạy lại `tools/eval_lamdong_v3.py` trên **`Hard-20 Lâm Đồng` (`n = 39`)**: khắc phục toàn bộ `7` ca bị `MegaLoc` cướp quyền của `GeoCLIP-LamDong`, `Median Error <= 200 m`, `POI Top-1` & `POI Top-5` tăng rõ rệt so với mốc `46.15% / 66.67%` hiện tại.
  - `Hard-20 TP.HCM` & toàn bộ `unittest` hiện hành **0 hồi quy**.

---

### Giai đoạn V4-2: Tẩy sạch Anchor Nhiễu & Xây `Dual-Embedding Tourism Reference Bank` (`CLIP 768-D` + `MegaLoc DINOv2 1024-D`)
- **Công việc cụ thể:**
  1. **Tẩy sạch dữ liệu anchor cũ:**
     - Loại bỏ toàn bộ `14` chợ huyện lấy ảnh Mapillary đường phố khỏi danh sách Visual Anchor Lâm Đồng; **chỉ cho phép ảnh đúng đối tượng** (kiểm định bằng `CLIP text-image similarity >= 0.22` + lọc tên file/category sạch, tuyệt đối không lấy ảnh dashcam ngẫu nhiên trong bán kính POI).
     - Bổ sung đầy đủ các biểu tượng đang thiếu (`Nhà thờ Con Gà`, `Thung lũng Tình Yêu`, `Dinh III Bảo Đại`, `Thác Pongour`, `Thác Đamb'ri`, `Núi Lang Biang`, `Quảng trường Lâm Viên` đa góc...).
  2. **Xây công cụ nạp kho ảnh du lịch 1 lệnh [`tools/ingest_tourism_reference_bank.py`]:**
     - Định dạng đầu vào đơn giản cho team anh (`data/lamdong_v1/lamdong_curated_venues.csv` + thư mục ảnh ngoài repo `..\eval_images\lamdong_reference_inbox\<venue_slug>\`):
       - Cột CSV: `venue_slug, name, category (landmark|viewpoint|cafe|hotel_or_resort|homestay), lat, lon, address, aliases`.
       - Team anh có thể thả **5–10 ảnh thực tế** cho mỗi **địa điểm nổi tiếng, quán cà phê hot (Túi Mơ To, Lưng Chừng, Bình Minh Ơi, Chuyện Của Nắng, Mê Linh, Horizon...), và khách sạn/homestay Đà Lạt** vào đúng thư mục `<venue_slug>/`.
     - Script tự động:
       - Chặn trùng lặp với mọi tập eval (`dHash <= 4` so với `eval_manifest_lamdong_hard20.csv` và `eval_manifest_lamdong_fb_real.csv`).
       - Trích **song song 2 vector** (`CLIP ViT-L/14 768-D` + `MegaLoc DINOv2 PCA-1024`) kèm **multi-crop nền** (`full` + `top_65%`) cho ảnh có góc chụp dọc/check-in.
       - Xuất file nén `weights/geoclip_lamdong/lamdong_visual_anchors.npy` (CLIP) + `lamdong_visual_anchors_vpr.npy` (DINOv2/MegaLoc `1024-D`) + `lamdong_visual_anchors_meta.json` (kèm SHA-256).
       - Tự động đồng bộ thêm các venue mới từ `lamdong_curated_venues.csv` vào danh sách POI của `RegionalLocalizer` để **chắc chắn 100% quán/khách sạn vừa nạp sẽ xuất hiện trong Top-5 với địa chỉ chính xác**!
  3. **Nâng cấp `RegionalLocalizer._score_visual_anchors` & `RegionalV3Engine`:**
     - Nếu có `lamdong_visual_anchors_vpr.npy`, tự động tính điểm hợp nhất `dual_va = 0.55 * clip_sim + 0.45 * megaloc_vpr_sim` (chính xác hơn rất nhiều trên ảnh có filter màu, góc lạ hoặc 2 điểm có cảnh quan tương tự).
- **Gate V4-2:**
  - `0` anchor chợ/đường phố rác; `100%` `20/20` địa danh trọng điểm Đà Lạt–Bảo Lộc–QL20 có đủ `>= 4` góc sạch; công cụ `ingest_tourism_reference_bank.py` vượt qua CPU unit test (gồm test chống rò rỉ `dHash <= 4`, test Dual-Embedding, test nạp mới 1 quán cafe/khách sạn trong `< 10s`).

---

### Giai đoạn V4-3: Bộ Thích ứng Ảnh Facebook (`Facebook Photo Adapter`) & Giao diện Lọc Loại hình
- **Công việc cụ thể:**
  1. **Tạo module `src/core/social_image_adapter.py`:**
     - **Phát hiện viền UI / ảnh chụp màn hình bài đăng Facebook:** Kiểm tra dải màu đồng nhất trắng/đen ở đầu và cuối ảnh (thường chứa tên fanpage/caption/thanh công cụ điện thoại) → **chạy EasyOCR trên vùng toàn ảnh (giữ nguyên caption để tìm tên địa điểm/khách sạn!)**, sau đó **cắt lấy đúng khung ảnh phong cảnh** đưa vào `CLIP`, `MegaLoc`, `Places365`.
     - **Chống nhiễu người đứng check-in (Background-Aware Multi-Crop):** Khi ảnh dọc hoặc độ tự tin vòng 1 thấp, trích thêm vector từ vùng `top_65%` (lấy mái nhà, bảng hiệu, kiến trúc, bầu trời/đồi thông phía trên người) và lấy `max/weighted-blend` với ảnh gốc khi so khớp `Dual-VA`.
  2. **Cập nhật `app_v2_test.py` & `MultiRegionRouter`:**
     - Thêm tùy chọn lọc loại hình ngay ở Sidebar / thanh trên: **`Tất cả loại hình`** | **`🏞️ Địa điểm tham quan`** | **`☕ Quán Cà phê / Nước uống`** | **`🏨 Khách sạn / Homestay / Resort`** (mặc định `Tất cả`, cho phép lọc cứng hoặc ưu tiên loại hình người dùng đang tìm).
     - Giữ nguyên bộ lọc bảo mật `sanitize_public_response()`, nút **`✅ Chọn địa điểm này`**, **So sánh tọa độ thực tế**, và tối ưu RAM 1 vùng (tránh lỗi Pagefile `1455`).
- **Gate V4-3:**
  - Ảnh chụp màn hình Facebook có viền trắng + caption vẫn đọc đúng OCR và không làm tụt điểm CLIP/MegaLoc (được kiểm chứng bằng unit test).
  - Ảnh cafe/khách sạn có chọn bộ lọc loại hình chỉ trả về đúng loại hình tương ứng và giữ sạch payload public.

---

### Giai đoạn V4-4: Nghiệm thu Định lượng trên Bộ Ảnh Thực tế Facebook Đà Lạt (`FB-Real Eval`) & Báo cáo Đối chứng
- **Công việc cụ thể:**
  1. **Tạo tập kiểm thử thực tế độc lập `docs/places365/eval_manifest_lamdong_fb_real.csv`:**
     - Nhóm anh gửi/đặt **`30–45` ảnh thực tế lấy từ nhóm Facebook du lịch Đà Lạt** (chia 3 nhóm: ~`15` địa danh nổi tiếng Đà Lạt, ~`15` quán cà phê, ~`15` khách sạn/homestay) kèm tên & tọa độ thật vào thư mục ngoài repo `..\eval_images\lamdong_fb_real_eval\`.
     - Cam kết tách biệt hoàn toàn khỏi `Reference Bank` (`dHash > 4`, **tuyệt đối không để lộ ảnh test vào kho tham chiếu**).
  2. **Mở rộng `tools/eval_lamdong_v3.py` chạy báo cáo đối chứng `Trước (LD-4) vs Sau (V4)` trên 3 tập:**
     - Tập A: `Hard-20 Lâm Đồng` (`n = 39`) → Mục tiêu: **`Median Error <= 150 m`**, **`POI Top-1 >= 65%`**, **`POI Top-5 >= 85%`**.
     - Tập B: `FB-Real Đà Lạt` (`n = 30–45`, Địa danh + Cafe + Khách sạn) → Mục tiêu: **`Top-5 >= 80–85%`** cho các địa điểm/quán đã có trong `Dual-Embedding Bank`, tỷ lệ OOD chặn nhầm cafe/khách sạn **`<= 5%`**.
     - Tập C: `Cross-Region Auto-Routing` (`TP.HCM + Lâm Đồng`) → Mục tiêu: **`>= 92%`**, **`0%` hồi quy TP.HCM**.
  3. **Chạy toàn bộ `unittest discover -s tests` (0 lỗi)**, viết báo cáo nghiệm thu `docs/places365/lamdong_v4_report.md` và cập nhật tài liệu bảo vệ hội đồng.

---

## 4. Minh bạch Giới hạn Kỹ thuật & Kỳ vọng Thực tế (Rất quan trọng cho Team)

1. **Những địa điểm/quán cà phê/khách sạn NỔI TIẾNG hoặc ĐÃ NẠP 5–10 ảnh mẫu vào `Dual-Embedding Reference Bank`:**
   - Hệ thống nhận diện rất mạnh (`~80–95%` Top-5) ngay cả trên ảnh Facebook góc lạ, có filter màu hoặc có người đứng chụp — vì đã có cả cặp vector `CLIP + DINOv2` + `OCR` + `GeoCLIP-LamDong`.
2. **Những quán cà phê / homestay MỚI TINH chưa từng có trong Reference Bank và ảnh chụp góc nội thất kín không có biển hiệu:**
   - Không một mô hình self-host nào (kể cả GPT-4o nếu chưa có dữ liệu web về góc nội thất đó) có thể tự suy ra đúng địa chỉ từng căn nhà. Lúc này hệ thống sẽ trả về khu vực phù hợp nhất kèm gợi ý theo ngữ cảnh `Places365`, và **team anh chỉ cần thả thêm 5 ảnh của quán/khách sạn đó vào thư mục `lamdong_reference_inbox` rồi chạy lại 1 lệnh (~10 giây)** là nhận diện được ngay.

---

## 5. 3 Điểm Cần Anh Xác nhận Trước Khi Em Bắt đầu Triển khai

1. **Thứ tự ưu tiên:** Anh muốn em **triển khai ngay `V4-1 + V4-2 + V4-3`** trước (sửa ngay lỗi Arbiter bị MegaLoc cướp quyền, nạp thêm toàn bộ OSM Khách sạn + Quán Cà phê Lâm Đồng, tẩy sạch 14 anchor rác, xây `Dual-Embedding Reference Bank` + `Facebook Photo Adapter` + bộ lọc loại hình trên UI)?
2. **Bộ ảnh thực tế từ nhóm Facebook Đà Lạt của team anh:**
   - Team anh đã có sẵn 1 thư mục ảnh mẫu (ví dụ 10–30 ảnh Đà Lạt mà anh vừa quét bị sai, hoặc danh sách ~20–50 quán cà phê & khách sạn Đà Lạt trọng điểm muốn nhận diện chuẩn nhất) chưa?
   - Nếu có, anh chỉ cần gửi đường dẫn thư mục (hoặc danh sách tên các địa điểm/quán cà phê/khách sạn ưu tiên) để em **test tái hiện lỗi trực tiếp ngay trên đúng ảnh của anh** và đo độ cải thiện trước/sau!
3. **Phạm vi Khách sạn & Quán Cà phê:** Trước mắt mình bổ sung mạnh cho **Tỉnh Lâm Đồng (Đà Lạt – Bảo Lộc – QL20)** trước, hay muốn đồng thời bật luôn nhóm `Cafe / Khách sạn` trong OSM & Scoring cho **cả TP.HCM**?
