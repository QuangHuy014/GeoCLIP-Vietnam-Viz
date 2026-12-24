# Hướng dẫn Tích hợp Production API — VivuPlan GeoCLIP-V3 Service ↔ `BE_Travel` ↔ Frontend

- **Phiên bản API:** `v1` (`src/api/`, FastAPI `0.141`, Uvicorn `0.52`, chạy **1 worker**)
- **Phạm vi:** TP.HCM + Lâm Đồng + Toàn quốc, 100% offline ở runtime, 0 đồng API bên thứ 3.
- **Kiểm thử tự động:** [`tests/test_production_api_service.py`](../../tests/test_production_api_service.py) — `23` test, không nạp trọng số model (dùng engine giả tiêm vào `RegionPackManager`).

---

## 1. Kiến trúc & Luồng gọi

```mermaid
sequenceDiagram
    autonumber
    participant FE as Frontend Web
    participant BE as BE_Travel (Spring Boot, Hexagonal)
    participant AI as Python GeoCLIP-V3 Service (FastAPI)
    FE->>BE: POST /api/places/recognize-image (multipart "image", JWT)
    Note over BE: PlaceRecognitionController<br/>@CurrentUserId Long userId<br/>rate-limit theo user
    BE->>AI: POST /api/v1/places/recognize (multipart "file", X-API-Key)
    Note over AI: decode_image_bytes() xóa EXIF/GPS<br/>RegionPackManager (Lock + LRU)<br/>MultiRegionRouter → RegionalV3Engine
    AI-->>BE: {request_id, status_code, candidates[≤5]} (đã sanitize)
    BE-->>FE: RecognitionResult (Top-5)
    FE->>BE: Người dùng bấm "Chọn địa điểm này" (request_id, rank)
    BE->>AI: POST /api/v1/places/select {request_id, rank}
    AI-->>BE: Selected place payload (poi_id, name, address, lat, lon, map_url)
    BE->>BE: Gắn vào Trip / Itinerary của userId
```

**Nguyên tắc bảo mật:**
- Python service **không bao giờ** nhận `userId` hay JWT — danh tính chỉ do `BE_Travel` quản lý qua `@CurrentUserId Long userId` (`com.InfiniteInstinct.travel.common.security.CurrentUserId`).
- Service chỉ lắng nghe `127.0.0.1` hoặc mạng nội bộ; nếu phải mở ra ngoài, bật `VIVUPLAN_API_KEY` và để `BE_Travel` gửi header `X-API-Key`.
- `/places/select` chỉ chấp nhận ứng viên **mà chính server đã trả về** cho `request_id` đó (TTL 30 phút) — client không thể chèn địa điểm tùy ý.

---

## 2. Ba lớp chống rò rỉ dữ liệu nội bộ (Anti-Leak)

| Lớp | Cơ chế | File |
|---|---|---|
| 1 | Allowlist `sanitize_public_response()` / `build_selected_place_payload()` — chỉ giữ trường công khai | `src/retrieval/public_response.py` |
| 2 | `scrub_forbidden_keys()` xóa đệ quy mọi khóa thuộc `FORBIDDEN_INTERNAL_KEYS` | `src/api/app.py` |
| 3 | `response_model` Pydantic — trường lạ bị loại khỏi JSON và khỏi OpenAPI | `src/api/schemas.py` |

Lỗi 500 trả về thông điệp chung `INTERNAL_ERROR` — **không lộ stack trace**, không lộ nguyên nhân nạp model (ví dụ `checksum mismatch` chỉ nằm trong log server).

Test kiểm chứng: `test_recursive_zero_forbidden_keys_on_raw_text`, `test_openapi_contract_exposes_only_public_fields`, `test_region_load_failure_is_503_and_degraded`.

---

## 3. Chống tràn RAM (Anti-OOM) trên laptop 16 GB

`src/api/region_manager.py` — `RegionPackManager`:

1. **Một `threading.Lock` duy nhất** bao cả bước nạp model lẫn suy luận → không bao giờ có 2 lượt suy luận nặng chạy song song (test `test_inference_is_serialized_and_overflow_gets_503` đo `max_active == 1`).
2. **Hàng đợi có giới hạn** `VIVUPLAN_MAX_QUEUE` (mặc định `8`): request thứ 9 trở đi nhận ngay `503 SERVER_BUSY` thay vì dồn tensor vào RAM.
3. **LRU region pack** `VIVUPLAN_MAX_LOADED_REGIONS`:
   - `1` → chỉ giữ 1 vùng trong RAM, đổi vùng thì giải phóng vùng cũ + `gc.collect()` **trước khi** nạp vùng mới. Ở chế độ này `region_id=auto` (cần 2 vùng) bị từ chối bằng `422 AUTO_ROUTING_UNAVAILABLE` → FE/BE phải truyền vùng cụ thể.
   - `2` (mặc định) → giữ cả TP.HCM + Lâm Đồng, hỗ trợ `auto`.
4. Backbone CLIP/Places365/OOD nạp **một lần** dùng chung cho mọi vùng; model chỉ nạp khi có request đầu tiên (lazy) hoặc qua `VIVUPLAN_PRELOAD_REGIONS`.
5. **Luôn chạy 1 worker** (`python -m src.api.server`) — mỗi worker sẽ tự nạp một bản model riêng.

---

## 4. Cấu hình `.env`

```dotenv
# --- Python GeoCLIP-V3 Service ---
VIVUPLAN_HOST=127.0.0.1
VIVUPLAN_PORT=8008
VIVUPLAN_DEFAULT_REGION=auto          # auto | hcmc | lamdong | national
VIVUPLAN_MAX_LOADED_REGIONS=2         # 1 = máy yếu (tắt auto), 2 = hỗ trợ auto
VIVUPLAN_MAX_UPLOAD_MB=10             # 1..25
VIVUPLAN_MAX_QUEUE=8
VIVUPLAN_PRELOAD_REGIONS=             # ví dụ: lamdong,hcmc (để trống = lazy)
VIVUPLAN_ENABLE_OCR=true
VIVUPLAN_VERIFY_CHECKSUMS=true
VIVUPLAN_SELECTION_TTL_S=1800
VIVUPLAN_API_KEY=                     # đặt chuỗi ngẫu nhiên dài nếu service không chỉ nghe localhost

# Bắt buộc offline, không tải lại model về ổ C:
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

Khởi động (PowerShell, từ thư mục `source`):

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; .\.venv\Scripts\python.exe -m src.api.server --port 8008
```

---

## 5. OpenAPI Contract

Swagger UI: `http://127.0.0.1:8008/docs` — JSON: `http://127.0.0.1:8008/openapi.json`.

### 5.1. `GET /api/v1/health`

```json
{
  "status": "ok",
  "ready": true,
  "default_region": "auto",
  "max_loaded_regions": 2,
  "loaded_regions": ["lamdong"],
  "regions": {
    "hcmc":     {"region_id": "hcmc", "configured": true, "artifacts_ready": true, "loaded": false, "checksum_status": "NOT_LOADED_YET"},
    "lamdong":  {"region_id": "lamdong", "configured": true, "artifacts_ready": true, "loaded": true, "checksum_status": "VERIFIED"},
    "national": {"region_id": "national", "configured": true, "artifacts_ready": true, "loaded": true, "checksum_status": "VERIFIED"}
  },
  "rss_mb": 3120.4,
  "peak_rss_mb": 3398.7,
  "inference_busy": false,
  "queue_waiting": 0,
  "verify_checksums": true
}
```

`checksum_status`: `NOT_LOADED_YET` | `VERIFIED` | `NOT_VERIFIED` | `UNLOADED_LRU` | `FAILED: <ExceptionType>`. `status = "degraded"` khi có vùng `FAILED` hoặc không vùng nào sẵn sàng. Endpoint này **không yêu cầu API key** (dùng cho health probe).

### 5.2. `POST /api/v1/places/recognize` — `multipart/form-data`

| Trường | Kiểu | Mặc định | Ghi chú |
|---|---|---|---|
| `file` | file | bắt buộc | JPEG / PNG / WEBP, ≤ `VIVUPLAN_MAX_UPLOAD_MB` |
| `region_id` | form hoặc query | `VIVUPLAN_DEFAULT_REGION` | `auto` \| `hcmc` \| `lamdong` \| `national` |
| `category_filter` | form hoặc query | `all` | `all` \| `landmark` \| `cafe` \| `lodging` |
| `top_k` | form hoặc query | `5` | `1..5` |

Response `200`:

```json
{
  "request_id": "6f1c7b0e-1c1a-4c55-9d2b-1f0f3f6a2b11",
  "status_code": "SUGGESTIONS",
  "status_message": "Gợi ý các địa điểm phù hợp nhất — hãy chọn địa điểm đúng với ảnh của bạn.",
  "estimated_radius_text": "Bán kính lân cận (~450 m)",
  "candidates": [
    {
      "rank": 1,
      "poi_id": "curated_tui_mo_to",
      "name": "Tiệm Cà Phê Túi Mơ To",
      "category_label": "Quán cà phê",
      "address": "Hẻm 31 Sào Nam, TP. Đà Lạt, Tỉnh Lâm Đồng",
      "district": "TP. Đà Lạt",
      "province": "Tỉnh Lâm Đồng",
      "lat": 11.946518,
      "lon": 108.488504,
      "map_url": "https://www.google.com/maps?q=11.946518,108.488504"
    }
  ]
}
```

`status_code`: `MATCHED` (khớp chắc chắn bằng OCR/VPR/khu vực) | `SUGGESTIONS` (gợi ý Top-K) | `NOT_FOUND` (OOD Guard chặn hoặc không có ứng viên, `candidates = []`).

### 5.2b. Trường mới của Lâm Đồng V5 (bổ sung 24/12/2026 — tùy chọn, không đổi trường cũ)

Khi vùng được trả lời là **Lâm Đồng** (engine `poi_retrieval_v5`), response có thêm:

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `confidence_level` | `HIGH` \| `MEDIUM` \| `LOW` | `HIGH` ≥ 60% → *Khớp cao*; `MEDIUM` ≥ 20% → *Gợi ý*; `LOW` → *Không chắc chắn — có thể địa điểm chưa có trong hệ thống* (**vẫn trả 5 gợi ý**) |
| `confidence_label` | string | Nhãn tiếng Việt để hiển thị (`Khớp cao` / `Gợi ý` / `Không chắc chắn`) |
| `candidates[].confidence_pct` | int 0–100 | % tin cậy đã hiệu chỉnh (ECE ≈ 0,06 trên tập test T1). **Có thể vắng** ở gợi ý được thêm theo khu vực (xem `area_hint`) |
| `area_hint` | string | *(bổ sung 25/12/2026)* Chỉ có khi OCR đọc được tên một khu vực đã biết trên biển chữ trong ảnh, ví dụ `"Xã Xuân Trường, TP. Đà Lạt"`. Khi đó các gợi ý thuộc khu vực này được xếp lên trước; gợi ý không có `confidence_pct` là POI của khu vực đó mà ảnh chưa khớp trực tiếp |

- `status_code` **giữ nguyên tập giá trị**: `HIGH` → `MATCHED`, `MEDIUM`/`LOW` → `SUGGESTIONS`.
- Với TP.HCM (engine V3) ba trường này **không xuất hiện** (không phải `null`) — response giữ y hệt contract cũ (`response_model_exclude_unset`).
- `region_id=auto`: V5 tự tin (≥ 60% và đúng vùng) trả ngay; nếu không, router V3 cũ chọn vùng (gói V3 Lâm Đồng chỉ dùng để chấm vùng), câu trả lời Lâm Đồng luôn do V5. Định tuyến đo lại trên Set C: 92,41%, 0 hồi quy TP.HCM.

### 5.3. `POST /api/v1/places/select` — `application/json`

```json
{ "request_id": "6f1c7b0e-1c1a-4c55-9d2b-1f0f3f6a2b11", "rank": 1 }
```
(hoặc `"poi_id": "curated_tui_mo_to"` thay cho `rank`)

Response `200` — đúng cấu trúc `build_selected_place_payload()`:

```json
{
  "request_id": "6f1c7b0e-1c1a-4c55-9d2b-1f0f3f6a2b11",
  "selection_source": "user_top5_pick",
  "selected_rank": 1,
  "poi_id": "curated_tui_mo_to",
  "name": "Tiệm Cà Phê Túi Mơ To",
  "category_label": "Quán cà phê",
  "address": "Hẻm 31 Sào Nam, TP. Đà Lạt, Tỉnh Lâm Đồng",
  "district": "TP. Đà Lạt",
  "province": "Tỉnh Lâm Đồng",
  "lat": 11.946518,
  "lon": 108.488504,
  "map_url": "https://www.google.com/maps?q=11.946518,108.488504"
}
```

### 5.4. Mã lỗi — luôn có dạng `{"error": {"code": "...", "message": "..."}}`

| HTTP | `code` | Khi nào |
|---|---|---|
| 400 | `EMPTY_IMAGE`, `CORRUPT_IMAGE`, `UNSUPPORTED_FORMAT`, `MULTI_FRAME_UNSUPPORTED`, `IMAGE_PIXELS_EXCEEDED`, `DECOMPRESSION_BOMB` | Ảnh hỏng / rỗng / sai định dạng / ảnh động / quá nhiều điểm ảnh (`InvalidImageError`) |
| 401 | `UNAUTHORIZED` | Đã bật `VIVUPLAN_API_KEY` mà thiếu/sai `X-API-Key` |
| 404 | `SELECTION_EXPIRED`, `CANDIDATE_NOT_FOUND` | `request_id` hết hạn, hoặc rank/poi_id không có trong Top-K đã trả |
| 413 | `IMAGE_TOO_LARGE` | Vượt giới hạn dung lượng |
| 422 | `INVALID_REGION_ID`, `INVALID_CATEGORY_FILTER`, `INVALID_TOP_K`, `MISSING_SELECTION`, `AUTO_ROUTING_UNAVAILABLE` | Tham số sai |
| 503 | `SERVER_BUSY`, `REGION_NOT_READY`, `REGION_LOAD_FAILED`, `BACKBONE_LOAD_FAILED` | Hàng đợi đầy / vùng chưa sẵn sàng |
| 500 | `INTERNAL_ERROR` | Lỗi không lường trước (chi tiết chỉ ghi log) |

---

## 6. Mẫu `curl`

```bash
# Health
curl -s http://127.0.0.1:8008/api/v1/health

# Nhận diện (Lâm Đồng, chỉ quán cà phê, Top-5)
curl -s -X POST http://127.0.0.1:8008/api/v1/places/recognize \
  -H "X-API-Key: $VIVUPLAN_API_KEY" \
  -F "file=@checkin.jpg;type=image/jpeg" \
  -F "region_id=lamdong" -F "category_filter=cafe" -F "top_k=5"

# Chọn địa điểm từ Top-5
curl -s -X POST http://127.0.0.1:8008/api/v1/places/select \
  -H "Content-Type: application/json" -H "X-API-Key: $VIVUPLAN_API_KEY" \
  -d '{"request_id":"<request_id ở trên>","rank":1}'
```

---

## 7. Tích hợp với `BE_Travel` (đối chiếu code hiện có — chưa sửa Java)

### 7.1. Hiện trạng đã đọc trong `BE_Travel`
- Port: `application/.../place/LandmarkRecognitionPort` (`recognize(byte[] imageBytes, String mimeType, int topK)` → `RecognitionOutcome` chứa `List<RawLandmarkPrediction>`).
- Adapter đang dùng: `infrastructure/.../place/GeoClipHttpAdapter` gọi **Hugging Face Space Gradio** 2 bước (`/gradio_api/call/predict_b64` + đọc SSE), đọc `predictions[].prob_percent`.
- Controller: `presentation/.../place/PlaceRecognitionController` — `POST /api/places/recognize-image` với `@CurrentUserId Long userId` + `@RequestPart("image") MultipartFile`.
- `PlaceRecognitionService` dùng `confidencePercent` để tính `lowConfidenceHint` (`< 25.0`).

### 7.2. Khác biệt contract cần xử lý
| Trường `RawLandmarkPrediction` | Lấy từ API v1 |
|---|---|
| `rank`, `name`, `province`, `lat`, `lon` | trùng tên trường |
| `category` | `category_label` |
| `description` | `address` (địa chỉ Tiếng Việt đầy đủ) |
| `gmapsUrl` | `map_url` |
| `confidencePercent` | **Không có** — API v1 cố ý không lộ điểm số. Đề xuất ánh xạ từ `status_code`: `MATCHED` → `90.0` cho rank 1; `SUGGESTIONS` → `50.0`; `NOT_FOUND` → danh sách rỗng. Như vậy `lowConfidenceHint` vẫn hoạt động mà không lộ điểm nội bộ. |

Ngoài ra `BE_Travel` cần lưu `request_id` trong `RecognitionResult` để FE gửi lại khi người dùng chọn địa điểm.

### 7.3. Đề xuất Adapter mới (chưa áp dụng — chờ nhóm duyệt)
Thêm `GeoClipV3RestAdapter implements LandmarkRecognitionPort` ở tầng `infrastructure`, bật qua cấu hình (ví dụ `app.vision.geoclip.mode=v3-rest`) để giữ nguyên adapter Gradio cũ làm phương án dự phòng:

```java
// infrastructure/src/main/java/com/InfiniteInstinct/travel/place/GeoClipV3RestAdapter.java (ĐỀ XUẤT)
RecognitionOutcome recognize(byte[] imageBytes, String mimeType, int topK) {
    MultiValueMap<String, Object> form = new LinkedMultiValueMap<>();
    form.add("file", new ByteArrayResource(imageBytes) { public String getFilename() { return "upload"; } });
    form.add("region_id", defaultRegion);          // auto | hcmc | lamdong | national
    form.add("top_k", String.valueOf(Math.min(5, Math.max(1, topK))));
    JsonNode body = restClient.post()
            .uri(baseUrl + "/api/v1/places/recognize")
            .header("X-API-Key", apiKey)
            .contentType(MediaType.MULTIPART_FORM_DATA)
            .body(form)
            .retrieve()
            .body(JsonNode.class);
    // map candidates[] -> RawLandmarkPrediction theo bảng 7.2
}
```

Endpoint chọn địa điểm phía BE (đề xuất, tuân thủ `@CurrentUserId`):

```java
@PostMapping("/api/places/recognize-image/select")
public ResponseEntity<SelectedPlaceResult> selectRecognizedPlace(
        @CurrentUserId Long userId,
        @RequestBody @Valid SelectRecognizedPlaceRequest request   // requestId, rank | poiId, tripId, dayIndex
) {
    return ResponseEntity.ok(handler.selectAndAttachToTrip(userId, request));
}
```

`handler` gọi `POST /api/v1/places/select`, kiểm tra `tripId` thuộc về `userId`, rồi ghi hoạt động vào lịch trình qua port Trip hiện có.

---

## 8. Kiểm chứng

```powershell
$env:TMP="$PWD\_tmp_unit"; $env:TEMP=$env:TMP; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; .\.venv\Scripts\python.exe -m unittest tests.test_production_api_service -v
```

Các ca được kiểm chứng: ảnh hợp lệ → Top-5 sạch; ảnh hỏng/rỗng → `400`; ảnh quá lớn → `413`; tham số sai → `422`; ảnh OOD → `NOT_FOUND`; lọc `cafe`/`lodging`; EXIF/GPS bị xóa trước khi vào engine; `0` khóa cấm (đệ quy + raw text + OpenAPI); `/select` theo rank/poi_id, chặn chèn địa điểm, TTL hết hạn; LRU 1 vùng; `auto` bị từ chối khi giới hạn 1 vùng; suy luận tuần tự + `503` khi quá tải; `X-API-Key`.
