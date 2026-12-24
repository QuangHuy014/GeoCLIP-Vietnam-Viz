# 🌍 VivuPlan — Nhận diện Địa điểm từ Ảnh (GeoCLIP-Vietnam-Viz)

> **Đồ án IE221 — Trường Đại học Công nghệ Thông tin (UIT - VNU-HCM)**
> Người dùng gửi một bức ảnh (lấy trên Google / internet hoặc ảnh người khác chụp). Hệ thống trả về **Top-5 địa điểm có khả năng nhất**, kèm **% tin cậy**, **địa chỉ tiếng Việt**, tọa độ và `poi_id` khớp CSDL VivuPlan. Hiện hỗ trợ **TP. Hồ Chí Minh** và **tỉnh Lâm Đồng**.

---

## 📖 1. Hệ thống hiện tại

| Vùng | Engine | Cách nhận diện | Kết quả chính |
|---|---|---|---|
| **Lâm Đồng** | **V5** `LamDongPOIV5Engine` | So ảnh với **kho ảnh mẫu theo POI** (3.552 ảnh / 131 POI) bằng **MegaLoc + LoRA do nhóm fine-tune**, rồi xếp hạng lại bằng bộ chấm điểm có lựa chọn "không có trong danh sách" | Trên 228 ảnh internet chưa từng thấy: **Top-5 89,9%**, Top-1 71,1%, địa điểm ít nổi tiếng Top-5 85,9%, % tin cậy khớp thực tế (ECE 0,067) |
| **TP.HCM** | V3 `HCMCV3Engine` | GeoCLIP fine-tune + MegaLoc (VPR) + OCR biển hiệu + Places365 → snap POI | Hard-20: sai số trung vị **374 m** (GeoCLIP gốc: 4,2 km) |
| `auto` | `MultiRegionRouter` | Tự đoán ảnh thuộc vùng nào; câu trả lời Lâm Đồng luôn do V5 | Đúng vùng **92,4%**, 0 hồi quy TP.HCM |

Phiên bản đầu (v1) chỉ dự đoán tọa độ bằng GeoCLIP toàn cầu. Từ V3 hệ thống chuyển sang trả **địa điểm cụ thể**. Với Lâm Đồng, V5 bỏ cách "đoán GPS rồi lấy POI gần nhất": cách này cho Top-5 chỉ 34,7% vì thường đúng khu nhưng sai tên. V5 thay bằng nhận diện trực tiếp trong danh sách POI.

### Lâm Đồng V5 — luồng xử lý

```mermaid
flowchart LR
    A["Ảnh"] --> B["Xóa EXIF"]
    B --> C["MegaLoc + LoRA<br/>(nhóm fine-tune)"]
    C --> D["Tra kho ảnh POI<br/>→ Top-10 POI"]
    B --> E["OCR biển hiệu"]
    D & E --> F["Bộ chấm điểm<br/>+ lựa chọn 'không có trong danh sách'"]
    F --> G["Top-5 + % tin cậy<br/>🟢 Khớp cao ≥ 60% · 🟡 Gợi ý ≥ 20% · 🟠 Không chắc chắn"]
```

Chi tiết và số liệu: [`docs/places365/lamdong_v5_report.md`](docs/places365/lamdong_v5_report.md).

---

## 📂 2. Cấu trúc Thư mục

```text
source/
├── app_v2_test.py              # Giao diện Streamlit chính (TP.HCM / Lâm Đồng / auto, thẻ Top-5, bản đồ)
├── app.py                      # Dashboard v1 (GeoCLIP toàn cầu, giữ để tham khảo)
├── src/
│   ├── api/                    # FastAPI: /api/v1/health, /places/recognize, /places/select
│   ├── core/                   # Encoder (CLIP, MegaLoc, LoRA), OCR, xử lý ảnh đầu vào, hiệu chỉnh
│   ├── retrieval/              # Engine: poi_v5_engine (LĐ V5), hcmc_v3_engine, multi_region_router,
│   │                           #   poi_gallery_index, poi_rerank, ocr_poi_matcher, public_response ...
│   ├── gis/                    # Phép chiếu, RFF, khoảng cách
│   └── viz/                    # Bản đồ Folium
├── configs/regions/            # hcmc.json, lamdong.json (chọn engine theo vùng)
├── data/                       # Danh sách POI (lamdong_poi_master.csv, OSM, catalog), manifest kho ảnh
├── weights/                    # lamdong_v5/ (LoRA, kho vector, bộ chấm điểm), hcmc_v3/, geoclip_*/
├── training/                   # Script + notebook Colab (LoRA MegaLoc, GeoCLIP)
├── tools/                      # Gom ảnh, benchmark, đánh giá, đóng gói artifact, so sánh ChatGPT
├── tests/                      # unittest (contract API, engine, router, dữ liệu ...)
└── docs/places365/             # Kế hoạch, báo cáo, manifest tập test, kết quả đánh giá
```

Dữ liệu lớn nằm **ngoài repo**, trong thư mục cha:

- `..\poi_gallery_cache\`: ảnh kho, embedding, cache API.
- `..\eval_images\`: ảnh test.
- `..\colab_bundles\`: gói gửi lên Colab.

---

## 👥 3. Phân công Vai trò Nhóm (5 Thành viên)

| Vai trò | Phụ trách | Nhiệm vụ chính | Thư mục đảm nhận |
| :--- | :--- | :--- | :--- |
| **Tech Lead (Dev 1)** | Bạn | Thiết kế AI Core, Service Pipeline, Tối ưu bộ nhớ | `src/core/`, `src/retrieval/`, `src/api/` |
| **GIS Engineer (Dev 2)** | Thành viên 2 | Phép chiếu Equal Earth, RFF, Đánh giá sai số (km) | `src/gis/`, `data/` |
| **Frontend UI (3 Devs)** | Thành viên 3, 4, 5 | Xây dựng Web Dashboard Streamlit & Bản đồ tương tác | `src/viz/`, `app_v2_test.py` |

---

## 🚀 4. Cài đặt & Chạy

> Luôn dùng Python của môi trường ảo `.venv`. Python chung của máy thiếu `torchvision`. Máy local dùng **PyTorch CPU**; việc train chạy trên Google Colab.

### 4.1. Cài thư viện (máy mới)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart easyocr rapidfuzz scipy
```

Trọng số trong `weights/` đã có trong repo. Model nền (MegaLoc, CLIP) được tải một lần vào cache HuggingFace. Sau đó runtime chạy **offline**.

### 4.2. Giao diện Streamlit

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; .\.venv\Scripts\python.exe -m streamlit run app_v2_test.py
```

Trình duyệt mở tại `http://localhost:8501`. Chọn vùng (TP.HCM / Lâm Đồng / auto) rồi kéo ảnh vào. Bản đồ cần mạng để tải nền OpenStreetMap; nhận diện thì không cần mạng.

### 4.3. API cho Backend (`BE_Travel`)

```powershell
.\.venv\Scripts\python.exe -m src.api.server --port 8008
```

```powershell
curl.exe -s http://127.0.0.1:8008/api/v1/health
curl.exe -s -F "file=@anh.jpg;type=image/jpeg" -F "region_id=lamdong" -F "top_k=5" http://127.0.0.1:8008/api/v1/places/recognize
```

`region_id` nhận `auto`, `hcmc`, `lamdong` hoặc `national`; `category_filter` nhận `all`, `landmark`, `cafe` hoặc `lodging`. Nếu `.env` có đặt API key thì thêm header `-H "X-API-Key: ..."`.

Contract đầy đủ: [`docs/places365/production_api_and_be_integration_guide.md`](docs/places365/production_api_and_be_integration_guide.md).

Với Lâm Đồng, response có thêm các trường tùy chọn:

- `confidence_level`: `HIGH` / `MEDIUM` / `LOW`
- `confidence_label`
- `candidates[].confidence_pct`

### 4.4. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

---

## 💻 5. Gọi engine Lâm Đồng V5 trong code

```python
from PIL import Image
from src.retrieval.poi_v5_engine import LamDongPOIV5Engine
from src.retrieval.region_config import load_region_config

engine = LamDongPOIV5Engine(root_dir=".", region_config=load_region_config("lamdong", root_dir="."),
                            enable_ocr=False)          # kiểm tra SHA-256 mọi artifact khi nạp
res = engine.predict_pil(Image.open("anh.jpg"), top_k=5)

print(res["confidence"]["level"], res["confidence"]["label"])     # HIGH / Khớp cao ...
for c in res["candidates"]:
    print(c["rank"], c["name"], c["confidence_pct"], "%", c["address"], c["poi_id"])
```

Kết quả thô có trường nội bộ, như `v5_evidence`. Trước khi trả cho người dùng phải đi qua `sanitize_public_response()`; API đã làm sẵn việc này.

---

## 🔁 6. Tái lập Lâm Đồng V5

| Bước | Lệnh / file |
|---|---|
| Gom kho ảnh | `tools/collect_poi_reference_images.py search/download/clean/split/report`. SerpApi chỉ gọi mới khi truyền `--max-serpapi N`; mặc định chỉ dùng lại cache |
| Benchmark model nền | `tools/bench_poi_retrieval.py`, `training/lamdong_v5_backbone_bench_colab.ipynb` |
| Fine-tune LoRA (Colab T4) | `training/train_poi_retrieval.py`, `training/lamdong_v5_megaloc_lora_colab.ipynb` |
| Bộ chấm điểm + hiệu chỉnh | `tools/cache_query_ocr.py`, `tools/eval_poi_rerank.py features/fit` |
| Đóng gói runtime | `tools/build_poi_v5_runtime.py` → `weights/lamdong_v5/` |
| So sánh với ChatGPT | `tools/eval_chatgpt_comparison.py prepare/v5/score` ([hướng dẫn](docs/places365/lamdong_v5_chatgpt_protocol.md)) |

---

## ❓ 7. Xử lý Sự cố Thường gặp

1. **`ModuleNotFoundError: No module named 'src'` / `torchvision`:** chạy lệnh từ thư mục gốc `source` và dùng `.\.venv\Scripts\python.exe`.
2. **Ứng dụng cố tải model từ mạng / chậm khi khởi động:** đặt `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1` như ở mục 4.2.
3. **`V5 artifact checksum mismatch`:** file trong `weights/lamdong_v5/` bị sửa hoặc tải thiếu. Lấy lại từ git, hoặc chạy lại `tools/build_poi_v5_runtime.py`.
4. **Lỗi font tiếng Việt trên CMD (`UnicodeEncodeError`):** gõ `chcp 65001` trước khi chạy script.
5. **RAM:** V5 riêng ~1,9 GB; chế độ `auto` (V5 + TP.HCM V3 + gói định tuyến) ~4,9 GB.

---

## 📚 8. Tài liệu

- Báo cáo V5 Lâm Đồng: [`docs/places365/lamdong_v5_report.md`](docs/places365/lamdong_v5_report.md); kế hoạch + số liệu từng giai đoạn: [`lamdong_v5_poi_retrieval_plan.md`](docs/places365/lamdong_v5_poi_retrieval_plan.md)
- Kế hoạch áp dụng V5 cho TP.HCM: [`docs/places365/hcmc_v5_plan.md`](docs/places365/hcmc_v5_plan.md)
- Bảo vệ kỹ thuật TP.HCM V3: [`docs/places365/hcmc_v3_technical_defense_guide.md`](docs/places365/hcmc_v3_technical_defense_guide.md)
- Đóng gói thư viện v1: [`DOCS_LIBRARY_USAGE.md`](DOCS_LIBRARY_USAGE.md)

**Tham khảo khoa học:**

- Vivanco et al., *GeoCLIP: Clip-Inspired Alignment between Camera Images and Geographic Locations*, NeurIPS 2023.
- Berton & Masone, *MegaLoc: One Retrieval to Place Them All*, 2025 (arXiv:2502.17237).
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Wang et al., *Multi-Similarity Loss with General Pair Weighting for Deep Metric Learning*, CVPR 2019.
- Guo et al., *On Calibration of Modern Neural Networks* (temperature scaling), ICML 2017.
