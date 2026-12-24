import csv
import hashlib
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.core.image_input import InvalidImageError
from src.core.megaloc_encoder import MegaLocEncoder
from src.core.ocr_extractor import SignboardOCRExtractor
from src.gis.distance_metrics import haversine_distance
from src.retrieval.hcmc_localizer import HCMCLocalizer
from src.retrieval.hcmc_v3_engine import HCMCV3Engine
from src.retrieval.multi_region_router import MultiRegionRouter
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService
from src.retrieval.public_response import build_selected_place_payload, sanitize_public_response
from src.retrieval.regional_localizer import RegionalLocalizer
from src.retrieval.regional_v3_engine import RegionalV3Engine
from src.viz.map_builder import create_hcmc_v3_map


st.set_page_config(
    page_title="VivuPlan GeoCLIP V3 — Nhận diện Địa điểm Du lịch Đa khu vực",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def has_hcmc_weights() -> bool:
    return (ROOT_DIR / "weights" / "geoclip_hcmc" / "model_manifest.json").exists()


def has_v3_weights() -> bool:
    return (ROOT_DIR / "weights" / "hcmc_v3" / "megaloc_v3_manifest.json").exists()


def has_lamdong_weights() -> bool:
    return (
        (ROOT_DIR / "weights" / "geoclip_lamdong" / "model_manifest.json").exists()
        and (ROOT_DIR / "weights" / "lamdong_v3" / "megaloc_v3_manifest.json").exists()
    )


def parse_lat_lon_paste(text: str) -> Optional[tuple[float, float]]:
    """Parse 'lat, lon' pasted from Google Maps."""
    m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?)\s*[,;\s]\s*([-+]?\d+(?:\.\d+)?)\s*$", str(text or ""))
    if not m:
        return None
    la, lo = float(m.group(1)), float(m.group(2))
    if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
        return (la, lo)
    return None


def format_err_dist(km: float) -> str:
    if km < 1.0:
        return f"{int(round(km * 1000.0))} m"
    return f"{km:.2f} km"


def classify_error_tier(km: float) -> str:
    if km <= 0.2:
        return "🟢 Street-Level (<= 200 m)"
    if km <= 0.5:
        return "🟢 Street/Block (<= 500 m)"
    if km <= 1.0:
        return "🟡 Neighborhood (<= 1 km)"
    if km <= 5.0:
        return "🟠 District-Level (<= 5 km)"
    return "🔴 Cross-District (> 5 km)"


@st.cache_resource(show_spinner="Đang nạp CLIP + Places365 + Catalog V2 + OOD Guard 2A...")
def get_base_service(enable_ood_guard_2a: bool) -> VietnamPOIRetrievalService:
    return VietnamPOIRetrievalService(
        root_dir=str(ROOT_DIR),
        catalog_version="v2_8a77f63ed007",
        variant="B",
        offline=True,
        verify_checksums=True,
        enable_ood_guard_2a=enable_ood_guard_2a,
    )


@st.cache_resource(show_spinner="Đang nạp EasyOCR tiếng Việt...")
def get_ocr_extractor() -> SignboardOCRExtractor:
    return SignboardOCRExtractor(backend="easyocr", lazy_init=True)


@st.cache_resource(show_spinner="Đang nạp GeoCLIP-HCMC v2 & HCMC OSM Overlay...")
def get_hcmc_localizer(enable_ood_guard_2a: bool, enable_ocr: bool, load_base: bool = False) -> HCMCLocalizer:
    svc = get_base_service(enable_ood_guard_2a)
    ocr_ext = get_ocr_extractor() if enable_ocr else None
    return HCMCLocalizer(
        shared_service=svc,
        verify_checksums=True,
        load_base_for_compare=load_base,
        enable_ocr=enable_ocr,
        ocr_extractor=ocr_ext,
    )


@st.cache_resource(show_spinner="Đang nạp HCMC V3 (MegaLoc DINOv2-SALAD + Index PCA-1024)...")
def get_v3_engine(enable_ood_guard_2a: bool, enable_ocr: bool) -> HCMCV3Engine:
    loc = get_hcmc_localizer(enable_ood_guard_2a, enable_ocr, load_base=False)
    return HCMCV3Engine(
        localizer=loc,
        verify_checksums=True,
        enable_ocr=enable_ocr,
        ocr_extractor=get_ocr_extractor() if enable_ocr else None,
    )


@st.cache_resource(show_spinner="Đang nạp MegaLoc DINOv2-SALAD...")
def get_megaloc_encoder() -> MegaLocEncoder:
    return MegaLocEncoder(root_dir=str(ROOT_DIR), offline=True)


@st.cache_resource(show_spinner="Đang nạp Lâm Đồng V5 (MegaLoc + LoRA nhóm train + kho ảnh POI)...")
def get_lamdong_v5_engine(enable_ocr: bool) -> Any:
    from src.retrieval.poi_v5_engine import LamDongPOIV5Engine
    from src.retrieval.region_config import load_region_config

    return LamDongPOIV5Engine(
        root_dir=str(ROOT_DIR), region_config=load_region_config("lamdong", root_dir=str(ROOT_DIR)), verify_checksums=True,
        enable_ocr=enable_ocr, ocr_extractor=get_ocr_extractor() if enable_ocr else None,
    )


def _region_uses_v5(region_id: str) -> bool:
    from src.retrieval.region_config import V5_ENGINE, load_region_config, region_engine_kind, v5_weights_dir

    try:
        cfg = load_region_config(region_id, root_dir=str(ROOT_DIR))
    except FileNotFoundError:
        return False
    return region_engine_kind(cfg) == V5_ENGINE and os.path.exists(
        os.path.join(v5_weights_dir(str(ROOT_DIR), cfg), "v5_runtime_manifest.json"))


@st.cache_resource(show_spinner="Đang nạp Region Pack V3...")
def get_region_engine(region_id: str, enable_ood_guard_2a: bool, enable_ocr: bool) -> RegionalV3Engine:
    if _region_uses_v5(region_id):  # Lâm Đồng runs the V5 POI-retrieval engine
        return get_lamdong_v5_engine(enable_ocr)
    return get_v3_region_engine(region_id, enable_ood_guard_2a, enable_ocr)


@st.cache_resource(show_spinner="Đang nạp Region Pack V3...")
def get_v3_region_engine(region_id: str, enable_ood_guard_2a: bool, enable_ocr: bool) -> RegionalV3Engine:
    svc = get_base_service(enable_ood_guard_2a)
    ocr_ext = get_ocr_extractor() if enable_ocr else None
    megaloc_enc = get_megaloc_encoder()
    loc = RegionalLocalizer(
        shared_service=svc,
        region_config=region_id,
        verify_checksums=True,
        load_base_for_compare=False,
        enable_ocr=enable_ocr,
        ocr_extractor=ocr_ext,
    )
    return RegionalV3Engine(
        localizer=loc,
        region_config=region_id,
        megaloc_encoder=megaloc_enc,
        verify_checksums=True,
        enable_ocr=enable_ocr,
        ocr_extractor=ocr_ext,
    )


@st.cache_resource(show_spinner="Đang nạp Multi-Region V3 Router (TP.HCM + Lâm Đồng)...")
def get_multi_region_router(enable_ood_guard_2a: bool, enable_ocr: bool) -> MultiRegionRouter:
    svc = get_base_service(enable_ood_guard_2a)
    ocr_ext = get_ocr_extractor() if enable_ocr else None
    megaloc_enc = get_megaloc_encoder()
    engines = {}
    if has_v3_weights() and has_hcmc_weights():
        engines["hcmc"] = get_region_engine("hcmc", enable_ood_guard_2a, enable_ocr)
    if has_lamdong_weights():
        engines["lamdong"] = get_region_engine("lamdong", enable_ood_guard_2a, enable_ocr)
        if getattr(engines["lamdong"], "engine_kind", "") == "poi_retrieval_v5":
            # the old V3 pack only scores the region in auto mode; the V5 engine answers
            engines["lamdong"].routing_engine = get_v3_region_engine("lamdong", enable_ood_guard_2a, enable_ocr)
    return MultiRegionRouter(
        shared_service=svc,
        region_engines=engines,
        ocr_extractor=ocr_ext,
        megaloc_encoder=megaloc_enc,
        verify_checksums=True,
        enable_ocr=enable_ocr,
    )


def load_quick_samples() -> dict[str, dict[str, Any]]:
    samples: dict[str, dict[str, Any]] = {}
    candidates: list[tuple[str, Path, Optional[tuple[float, float]]]] = [
        ("Mẫu VN (data/images.jpg)", ROOT_DIR / "data" / "images.jpg", (10.795021, 106.721542)),
        ("Mẫu Nước ngoài (data/Kauai.png)", ROOT_DIR / "data" / "Kauai.png", (22.0964, -159.5261)),
    ]

    if ROOT_DIR.joinpath("imagelamdong").exists():
        for p in sorted(ROOT_DIR.joinpath("imagelamdong").iterdir()):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                candidates.append((f"[Mẫu Lâm Đồng] {p.name}", p, None))

    ld20_csv = ROOT_DIR / "docs" / "places365" / "eval_manifest_lamdong_hard20.csv"
    ld20_dir = ROOT_DIR.parent / "eval_images" / "lamdong_hard20_eval"
    if ld20_csv.exists() and ld20_dir.exists():
        seen_ld = set()
        with open(ld20_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                idx = row.get("hard20_idx")
                p = ld20_dir / row["file_reference"]
                if p.exists() and idx not in seen_ld:
                    seen_ld.add(idx)
                    gt = (float(row["gt_lat"]), float(row["gt_lon"])) if row.get("gt_lat") and row.get("gt_lon") else None
                    candidates.append((f"[Lâm Đồng] Hard-20 #{idx}: {row['poi_name_ref']}", p, gt))
                if len(seen_ld) >= 12:
                    break

    h20_csv = ROOT_DIR / "docs" / "places365" / "eval_manifest_hcmc_hard20.csv"
    h20_dir = ROOT_DIR.parent / "eval_images" / "hcmc_hard20_eval"
    if h20_csv.exists() and h20_dir.exists():
        seen_idx = set()
        with open(h20_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                idx = row.get("hard20_idx")
                p = h20_dir / row["file_reference"]
                if p.exists() and idx not in seen_idx:
                    seen_idx.add(idx)
                    gt = (float(row["gt_lat"]), float(row["gt_lon"])) if row.get("gt_lat") and row.get("gt_lon") else None
                    candidates.append((f"[TP.HCM] Hard-20 #{idx}: {row['poi_name_ref']}", p, gt))
                if len(seen_idx) >= 12:
                    break

    hcmc_dir = ROOT_DIR.parent / "eval_images" / "hcmc_stage4_holdout"
    attr_csv = hcmc_dir / "attributions.csv"
    if attr_csv.exists():
        with open(attr_csv, "r", encoding="utf-8", newline="") as f:
            for row in list(csv.DictReader(f))[:4]:
                p = hcmc_dir / row["file_rel"]
                if p.exists():
                    title_short = row["wikimedia_title"].replace("File:", "")[:40]
                    gt = (float(row["gt_lat"]), float(row["gt_lon"])) if row.get("gt_lat") and row.get("gt_lon") else None
                    candidates.append((f"Stage4: {title_short}", p, gt))

    for label, p, gt in candidates:
        if p.exists():
            samples[label] = {"path": p, "gt": gt}
    return samples


def _render_v3_evidence_inspector(result: dict) -> None:
    st.markdown("#### 🔍 Bảng Giải thích Đa tầng (`HCMC Unified V3 Evidence Inspector`)")
    arb = result.get("arbiter_decision") or {}
    if arb:
        st.info(f"⚖️ **Trọng tài (`Smart Arbiter`) chọn:** `{arb.get('selected_branch')}` — {arb.get('reason')}")
    b1, b2, b3 = st.columns(3)

    ocr_ev = result.get("ocr_evidence") or {}
    with b1:
        with st.container(border=True):
            st.markdown("**1. Tầng OCR Tiếng Việt**")
            clean_txt = (ocr_ev.get("clean_text") or "").strip()
            st.write(f"Chữ đọc được: `{clean_txt or '(không phát hiện)'}`")
            mpoi = ocr_ev.get("matched_poi")
            if mpoi:
                st.success(f"Khớp POI: **{mpoi['name']}** (`score={mpoi.get('ocr_score')}`)")
            else:
                streets = ocr_ev.get("street_matches") or []
                if streets:
                    st.info("Hành lang đường: " + ", ".join(f"`{s['street_display']}` ({s['poi_count']} POIs)" for s in streets[:2]))
                else:
                    st.caption("Không khớp POI/đường rõ (an toàn chống đoán bừa).")

    vpr_ev = result.get("vpr_evidence") or {}
    with b2:
        with st.container(border=True):
            st.markdown("**2. Tầng MegaLoc VPR (`PCA-1024`)**")
            if vpr_ev:
                st.write(f"Tâm cụm C1: `{vpr_ev['center_lat']}, {vpr_ev['center_lon']}`")
                st.caption(
                    f"`top1_sim={vpr_ev['top1_sim']}` · Cụm 250m: **{vpr_ev['cluster_count']} ảnh** / "
                    f"**{vpr_ev['distinct_sequences']} seq** · `{vpr_ev['cluster_radius_m']} m`"
                )
                if vpr_ev.get("converged"):
                    st.success("Đạt chuẩn hội tụ đa-sequence (`CONFIRMED_VPR_MATCH`).")
                else:
                    st.warning("Chưa đủ cụm đa-sequence (`SUGGESTIONS_ONLY` → rải đa cụm).")
                st.link_button("Xem điểm MegaLoc C1", vpr_ev["map_url"], width="stretch")
            else:
                st.caption("Không có tín hiệu MegaLoc VPR.")

    gc_ev = result.get("geoclip_evidence") or {}
    with b3:
        with st.container(border=True):
            st.markdown("**3. Tầng GeoCLIP-HCMC v2 & Places365**")
            if gc_ev:
                st.write(f"Tọa độ GeoCLIP: `{gc_ev['top1_lat']}, {gc_ev['top1_lon']}`")
                pr = result.get("prediction") or {}
                agree = pr.get("vpr_geoclip_agreement_km")
                agree_txt = f" · Lệch VPR `{agree} km`" if agree is not None else ""
                st.caption(f"Sim `{gc_ev['top1_sim']}` · Spread `{gc_ev['cluster_spread_km']} km`{agree_txt}")
                st.link_button("Xem điểm GeoCLIP-HCMC", gc_ev["map_url"], width="stretch")
            else:
                st.caption("Bị OOD Guard chặn trước GeoCLIP.")


def _extract_pred_center(result: dict) -> Optional[tuple[float, float]]:
    if result.get("prediction"):
        return (float(result["prediction"]["lat"]), float(result["prediction"]["lon"]))
    if result.get("hcmc_prediction"):
        return (float(result["hcmc_prediction"]["top1_lat"]), float(result["hcmc_prediction"]["top1_lon"]))
    cands = result.get("candidates") or []
    if cands:
        return (float(cands[0]["lat"]), float(cands[0]["lon"]))
    return None


def _render_selected_place_panel(
    selected_payload: Optional[dict[str, Any]],
    img_hash: str,
) -> None:
    """Hiển thị hộp xác nhận địa điểm người dùng đã chọn từ Top-5."""
    if not selected_payload:
        return
    with st.container(border=True):
        st.success(f"✅ **Địa điểm bạn đã chọn (#{selected_payload['selected_rank']})**")
        pcol1, pcol2 = st.columns([2.6, 1.4])
        with pcol1:
            st.markdown(f"### {selected_payload['name']}")
            st.write(f"**Loại hình:** {selected_payload['category_label']}")
            st.write(f"📍 **Địa chỉ:** {selected_payload['address']}")
            st.caption(f"Tọa độ: `{selected_payload['lat']}, {selected_payload['lon']}`")
        with pcol2:
            st.link_button("📍 Mở Google Maps", selected_payload["map_url"], width="stretch")
            if st.button(
                "🔄 Chọn lại / Bỏ chọn",
                key=f"clear_selected_{img_hash}",
                width="stretch",
            ):
                st.session_state["v35d_selected_poi_id"] = None
                st.session_state["selected_place_payload"] = None
                st.rerun()


def _render_select_buttons(
    cand: dict[str, Any],
    is_selected: bool,
    img_hash: str,
    request_id: str,
) -> None:
    """Render 2 nút hành động cho mỗi thẻ Top-5: Chọn địa điểm + Mở Google Maps."""
    pid = str(cand.get("poi_id") or "")
    rank = int(cand.get("rank", 1))
    btn_label = "✓ Đã chọn" if is_selected else "✅ Chọn địa điểm này"
    btn_type = "secondary" if is_selected else "primary"
    if st.button(
        btn_label,
        key=f"pick_{img_hash}_{rank}_{pid}",
        type=btn_type,
        width="stretch",
    ):
        if is_selected:
            st.session_state["v35d_selected_poi_id"] = None
            st.session_state["selected_place_payload"] = None
        else:
            st.session_state["v35d_selected_poi_id"] = pid
            st.session_state["selected_place_payload"] = build_selected_place_payload(
                cand,
                request_id=request_id,
            )
        st.rerun()
    st.link_button("📍 Mở Google Maps", cand["map_url"], width="stretch")


def main() -> None:
    st.title("📍 VivuPlan Multi-Region V3 — Nhận diện Địa điểm Du lịch")

    v3_hcmc_ready = has_v3_weights() and has_hcmc_weights()
    v3_lamdong_ready = has_lamdong_weights()
    hcmc_ready = has_hcmc_weights()

    mode_options = []
    if v3_hcmc_ready:
        mode_options.append("🏙️ TP. Hồ Chí Minh (HCMC Unified V3)")
    if v3_lamdong_ready:
        mode_options.append("🌲 Tỉnh Lâm Đồng (Đà Lạt – Bảo Lộc – QL20 " + ("V5)" if _region_uses_v5("lamdong") else "V3)"))
    if v3_hcmc_ready and v3_lamdong_ready:
        mode_options.append("🌐 Tự động Đa khu vực (Auto: TP.HCM ↔ Lâm Đồng)")
    if hcmc_ready:
        mode_options.append("GeoCLIP-HCMC (Bản cũ đối chứng)")
    mode_options.append("Vietnam Catalog V2 (Toàn quốc 26,353 POIs)")

    with st.sidebar:
        st.header("Cấu hình Kiểm tra")
        mode = st.radio("Khu vực / Chế độ chạy", options=mode_options, index=0)
        enable_ood = st.toggle(
            "Bật OOD Guard 2A",
            value=True,
            help="Chặn ảnh đồ vật/đồ ăn hoặc địa danh nước ngoài trước khi định vị.",
        )
        enable_ocr = False
        if not mode.startswith("Vietnam Catalog"):
            default_ocr = mode.startswith(("🌐", "🏙️", "🌲"))
            enable_ocr = st.toggle(
                "Bật EasyOCR Tiếng Việt",
                value=default_ocr,
                help="Đọc biển tên đường, tên chợ/cầu/công viên tiếng Việt có dấu.",
            )
        top_k = st.slider("Số gợi ý Top-K", min_value=1, max_value=5, value=5)

        cat_filter_label = "Tất cả loại hình"
        if mode.startswith(("🌐", "🏙️", "🌲")):
            cat_filter_label = st.selectbox(
                "Lọc loại hình địa điểm",
                options=[
                    "Tất cả loại hình",
                    "🏞️ Địa điểm tham quan",
                    "☕ Quán Cà phê / Nước uống",
                    "🏨 Khách sạn / Homestay / Resort",
                ],
                index=0,
                help="Khoanh vùng nhanh nếu bạn đang tìm riêng quán cà phê, khách sạn/homestay hoặc điểm tham quan.",
            )
        cat_filter_map = {
            "Tất cả loại hình": None,
            "🏞️ Địa điểm tham quan": "landmark",
            "☕ Quán Cà phê / Nước uống": "cafe",
            "🏨 Khách sạn / Homestay / Resort": "lodging",
        }
        cat_filter = cat_filter_map.get(cat_filter_label)

        variant = "B"
        if mode.startswith("Vietnam Catalog"):
            variant = st.selectbox("Variant Catalog V2", options=["B", "A", "T", "A0"], index=0)

        st.divider()
        debug_mode = st.toggle(
            "Chế độ Kỹ thuật / Debug (Developer)",
            value=False,
            help=(
                "Mặc định TẮT để giao diện người dùng chỉ hiện địa chỉ Tiếng Việt sạch "
                "và không lộ điểm số/logic nội bộ. Bật khi cần đo sai số GIS hoặc xem Evidence Inspector."
            ),
        )

        st.divider()
        ready_tags = []
        if v3_hcmc_ready:
            ready_tags.append("**TP.HCM V3**")
        if v3_lamdong_ready:
            ready_tags.append("**Lâm Đồng V5** (kho ảnh POI + LoRA nhóm train)" if _region_uses_v5("lamdong") else "**Lâm Đồng V3**")
        if ready_tags:
            st.success("Sẵn sàng: " + " + ".join(ready_tags))
        elif hcmc_ready:
            st.info("Đã nạp **GeoCLIP-HCMC**.")
        else:
            st.warning("Chưa thấy trọng số khu vực; đang chạy chế độ toàn quốc.")

    if debug_mode:
        st.caption(
            "Chế độ Kỹ thuật (Debug đang BẬT): hiển thị Multi-Region Routing, Evidence Inspector, "
            "Smart Arbiter, Lý do kỹ thuật, điểm số nội bộ và đo sai số GIS."
        )
    else:
        st.caption(
            "Tải ảnh địa điểm để hệ thống gợi ý Top-5 địa điểm phù hợp nhất (TP.HCM / Lâm Đồng / Toàn quốc) và chọn địa điểm đúng với bạn."
        )

    quick_samples = load_quick_samples()
    col_left, col_right = st.columns([1, 1.65], gap="large")

    raw_bytes: bytes | None = None
    image_label = ""
    sample_gt: Optional[tuple[float, float]] = None

    with col_left:
        st.subheader("1. Tải ảnh lên")
        uploaded = st.file_uploader(
            "Chọn ảnh bất kỳ (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        sample_choice = None
        if quick_samples:
            sample_choice = st.selectbox(
                "Hoặc chọn nhanh ảnh mẫu có sẵn:",
                options=["— Không dùng ảnh mẫu —", *quick_samples.keys()],
            )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            image_label = uploaded.name
        elif sample_choice and sample_choice in quick_samples:
            entry = quick_samples[sample_choice]
            raw_bytes = entry["path"].read_bytes()
            image_label = entry["path"].name
            sample_gt = entry["gt"]

        img_hash = hashlib.sha256(raw_bytes).hexdigest()[:16] if raw_bytes is not None else ""
        if img_hash and st.session_state.get("v35d_last_img_hash") != img_hash:
            st.session_state["v35d_last_img_hash"] = img_hash
            st.session_state["v35d_selected_poi_id"] = None
            st.session_state["selected_place_payload"] = None

        if raw_bytes is not None:
            st.image(raw_bytes, caption=f"Ảnh đầu vào: {image_label}", width="stretch")
        else:
            st.info("Hãy kéo thả hoặc chọn 1 tấm ảnh địa điểm để bắt đầu nhận diện.")

        gt_coords: Optional[tuple[float, float]] = None
        with st.expander("📍 So Sánh Với Tọa Độ Thực Tế (Ground Truth Validation)", expanded=(sample_gt is not None)):
            enable_gt = st.checkbox("Bật đo khoảng cách sai số so với tọa độ thực tế", value=(sample_gt is not None))
            if enable_gt:
                paste_txt = st.text_input(
                    "Dán nhanh tọa độ Google Maps (`lat, lon`):",
                    value="",
                    placeholder="VD: 10.792024, 106.707553",
                )
                parsed_paste = parse_lat_lon_paste(paste_txt)
                def_lat = parsed_paste[0] if parsed_paste else (sample_gt[0] if sample_gt else 10.792024)
                def_lon = parsed_paste[1] if parsed_paste else (sample_gt[1] if sample_gt else 106.707553)
                g1, g2 = st.columns(2)
                in_lat = g1.number_input("Vĩ độ thật (Lat):", value=float(def_lat), format="%.6f")
                in_lon = g2.number_input("Kinh độ thật (Lon):", value=float(def_lon), format="%.6f")
                gt_coords = (in_lat, in_lon)

    with col_right:
        st.subheader("2. Kết quả nhận diện")
        if raw_bytes is None:
            st.write("Chưa có ảnh đầu vào.")
            return

        cache_key = (img_hash, mode, enable_ood, enable_ocr, int(top_k), variant, cat_filter)
        cached_entry = st.session_state.get("v35d_pred_cache")
        if cached_entry and cached_entry.get("cache_key") == cache_key:
            result = cached_entry["result"]
            latency_ms = float(cached_entry["latency_ms"])
        else:
            t0 = time.perf_counter()
            try:
                if mode.startswith("🌐"):
                    router = get_multi_region_router(enable_ood, enable_ocr)
                    result = router.predict_bytes(
                        raw_bytes, region_id="auto", top_k=top_k, skip_ood_guard=not enable_ood,
                        use_ocr=enable_ocr, category_filter=cat_filter,
                    )
                elif mode.startswith("🏙️"):
                    eng = get_region_engine("hcmc", enable_ood, enable_ocr)
                    result = eng.predict_bytes(
                        raw_bytes, top_k=top_k, skip_ood_guard=not enable_ood,
                        use_ocr=enable_ocr, category_filter=cat_filter,
                    )
                elif mode.startswith("🌲"):
                    eng = get_region_engine("lamdong", enable_ood, enable_ocr)
                    result = eng.predict_bytes(
                        raw_bytes, top_k=top_k, skip_ood_guard=not enable_ood,
                        use_ocr=enable_ocr, category_filter=cat_filter,
                    )
                elif mode.startswith("GeoCLIP-HCMC"):
                    localizer = get_hcmc_localizer(enable_ood, enable_ocr, load_base=True)
                    result = localizer.predict_bytes(raw_bytes, top_k=top_k, skip_ood_guard=not enable_ood, use_ocr=enable_ocr)
                else:
                    svc = get_base_service(enable_ood)
                    result = svc.predict_bytes(raw_bytes, top_k=top_k, variant=variant, include_diagnostics=False)
            except InvalidImageError as exc:
                st.error(f"Ảnh không hợp lệ: {exc}")
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1455 or "1455" in str(exc) or "paging file" in str(exc).lower():
                    st.error(
                        "Lỗi tràn Pagefile / RAM Windows (`os error 1455`): ổ `C:` hiện còn quá ít dung lượng trống hoặc các app khác đang chiếm RAM. "
                        "Hãy chọn chế độ **1 khu vực riêng** (`TP.HCM` hoặc `Lâm Đồng`), tắt bớt tab/app nặng, hoặc giải phóng 3–5 GB trống trên ổ `C:` rồi thử lại."
                    )
                else:
                    st.error(f"Lỗi xử lý ảnh: {exc}")
                return
            except Exception as exc:
                st.error(f"Lỗi xử lý ảnh: {exc}")
                return
            latency_ms = (time.perf_counter() - t0) * 1000.0
            st.session_state["v35d_pred_cache"] = {
                "cache_key": cache_key,
                "result": result,
                "latency_ms": latency_ms,
            }

        public_result = sanitize_public_response(result)
        public_candidates = public_result["candidates"]
        raw_candidates = result.get("candidates", [])
        pred_center = _extract_pred_center(result)
        uncertainty = result.get("uncertainty")

        # Keep selected POI synchronized with active candidate list
        selected_poi_id: Optional[str] = st.session_state.get("v35d_selected_poi_id")
        selected_payload: Optional[dict[str, Any]] = None
        if selected_poi_id:
            match_cand = next((c for c in public_candidates if c["poi_id"] == selected_poi_id), None)
            if match_cand is not None:
                selected_payload = build_selected_place_payload(match_cand, request_id=public_result["request_id"])
                st.session_state["selected_place_payload"] = selected_payload
            else:
                selected_poi_id = None
                st.session_state["v35d_selected_poi_id"] = None
                st.session_state["selected_place_payload"] = None

        # ==================================================================
        # CHẾ ĐỘ NGƯỜI DÙNG SẠCH (MẶC ĐỊNH — debug_mode = False)
        # ==================================================================
        if not debug_mode:
            pub_status = public_result["status_code"]
            tier = public_result.get("confidence_level")
            if pub_status == "NOT_FOUND":
                st.error(public_result["status_message"])
            elif tier == "HIGH":
                st.success(f"🟢 **{public_result.get('confidence_label', 'Khớp cao')}** — {public_result['status_message']}")
            elif tier == "MEDIUM":
                st.info(f"🟡 **{public_result.get('confidence_label', 'Gợi ý')}** — {public_result['status_message']}")
            elif tier == "LOW":
                st.warning(f"🟠 **{public_result.get('confidence_label', 'Không chắc chắn')}** — {public_result['status_message']}")
            elif pub_status == "MATCHED":
                st.success(public_result["status_message"])
            else:
                st.info(public_result["status_message"])

            if public_result.get("area_hint"):
                st.caption(f"🪧 Khu vực đọc được trên biển chữ trong ảnh: **{public_result['area_hint']}** "
                           "(gợi ý không có % là địa điểm thuộc khu vực này, ảnh chưa khớp trực tiếp)")
            if public_result.get("estimated_radius_text"):
                st.caption(f"📍 Phạm vi ước tính: **{public_result['estimated_radius_text']}**")

            if gt_coords is not None and pred_center is not None:
                with st.container(border=True):
                    st.markdown("**📏 So Sánh Với Tọa Độ Thực Tế**")
                    err_center_km = haversine_distance(gt_coords, pred_center)
                    err_top1_km = (
                        haversine_distance(gt_coords, (float(public_candidates[0]["lat"]), float(public_candidates[0]["lon"])))
                        if public_candidates
                        else err_center_km
                    )
                    best_c = (
                        min(public_candidates, key=lambda c: haversine_distance(gt_coords, (float(c["lat"]), float(c["lon"]))))
                        if public_candidates
                        else None
                    )
                    err_best_km = (
                        haversine_distance(gt_coords, (float(best_c["lat"]), float(best_c["lon"])))
                        if best_c
                        else err_center_km
                    )
                    e1, e2, e3 = st.columns(3)
                    if selected_payload is not None:
                        err_sel_km = haversine_distance(gt_coords, (float(selected_payload["lat"]), float(selected_payload["lon"])))
                        e1.metric("Cách địa điểm đã chọn", format_err_dist(err_sel_km), classify_error_tier(err_sel_km))
                    else:
                        e1.metric("Cách vùng dự đoán", format_err_dist(err_center_km), classify_error_tier(err_center_km))
                    e2.metric("Cách Gợi ý #1", format_err_dist(err_top1_km), classify_error_tier(err_top1_km))
                    best_lbl = f"#{best_c['rank']} {best_c['name'][:22]}" if best_c else "-"
                    e3.metric("Gần nhất trong Top-5", format_err_dist(err_best_km), best_lbl)

            _render_selected_place_panel(selected_payload, img_hash)

            if public_candidates:
                st.markdown("#### Danh sách địa điểm gợi ý — Chọn địa điểm phù hợp nhất")
                for c in public_candidates:
                    is_sel = bool(selected_poi_id and c["poi_id"] == selected_poi_id)
                    with st.container(border=True):
                        hcol, lcol = st.columns([2.65, 1.35])
                        with hcol:
                            sel_badge = " · ✓ **Đang chọn**" if is_sel else ""
                            st.markdown(f"**#{c['rank']} — {c['name']}**{sel_badge}")
                            dist_gt_txt = ""
                            if gt_coords is not None:
                                d_gt = haversine_distance(gt_coords, (float(c["lat"]), float(c["lon"])))
                                dist_gt_txt = f" · 📏 Cách vị trí thực tế: **`{format_err_dist(d_gt)}`**"
                            conf_txt = f" · 🎯 Độ tin cậy: **{c['confidence_pct']}%**" if c.get("confidence_pct") is not None else ""
                            st.caption(f"Loại hình: **{c['category_label']}**{conf_txt}{dist_gt_txt}")
                            st.write(f"📍 **Địa chỉ:** {c['address']}")
                        with lcol:
                            _render_select_buttons(c, is_sel, img_hash, public_result["request_id"])

                if pred_center is not None:
                    st.subheader("Bản đồ vị trí & Khoảng cách thực tế")
                    fmap = create_hcmc_v3_map(
                        pred_center=pred_center,
                        candidates=public_candidates,
                        expected_error_meters=(uncertainty["expected_error_meters"] if uncertainty else None),
                        status=pub_status,
                        ground_truth=gt_coords,
                        geoclip_center=None,
                        selected_poi_id=selected_poi_id,
                        debug_mode=False,
                    )
                    components.html(fmap._repr_html_(), height=460)
            return

        # ==================================================================
        # CHẾ ĐỘ KỸ THUẬT / DEBUG (CHỈ HIỂN THỊ KHI BẬT TOGGLE)
        # ==================================================================
        status = result["status"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Trạng thái", status)
        m2.metric("Thời gian xử lý", f"{latency_ms:.0f} ms")
        m3.metric("Số gợi ý Top-K", len(raw_candidates))

        if status == "UNKNOWN":
            st.error("Ảnh bị từ chối (`UNKNOWN`) — Không phải địa điểm Việt Nam hoặc kích hoạt `OOD Guard 2A`.")
        elif status == "CONFIRMED_OCR_MATCH":
            st.success("`CONFIRMED_OCR_MATCH` — Khớp biển hiệu tên địa điểm tiếng Việt.")
        elif status == "CONFIRMED_VPR_MATCH":
            st.success("`CONFIRMED_VPR_MATCH` — Cụm hình ảnh đường phố MegaLoc hội tụ đa-sequence (`<= 250 m`).")
        elif status == "CONFIRMED_LOCAL_AREA":
            st.success("`CONFIRMED_LOCAL_AREA` — Tọa độ dự đoán hội tụ chặt trong khu vực TP.HCM.")
        else:
            st.info("`SUGGESTIONS_ONLY` — Gợi ý đa cụm khu vực có xác suất giống ảnh cao nhất.")

        warnings = result.get("warnings", [])
        if warnings:
            st.caption("Tín hiệu / Warnings: " + ", ".join(f"`{w}`" for w in warnings))

        scenes = result.get("scene_categories", [])
        if scenes:
            scene_str = " | ".join(
                f"{s.get('label', 'unknown')} ({float(s.get('scene_score', s.get('prob', 0.0))):.2f})"
                for s in scenes[:3]
            )
            st.caption(f"Places365 Top Scenes: {scene_str}")

        _render_selected_place_panel(selected_payload, img_hash)

        if pred_center is not None:
            with st.container(border=True):
                st.markdown("**📐 Đo Đạc Sai Số GIS & Vùng Bất Định**")
                unc_txt = (
                    f"±{format_err_dist(uncertainty['expected_error_meters'] / 1000.0)} · {uncertainty['error_tier_label']}"
                    if uncertainty
                    else "Chưa hiệu chuẩn bán kính"
                )
                pr_meta = result.get("prediction") or {}
                agree_km = pr_meta.get("vpr_geoclip_agreement_km")
                agree_note = f" | Độ lệch VPR vs GeoCLIP: `{agree_km} km`" if agree_km is not None else ""
                st.caption(f"Bán kính sai số ước lượng: **`{unc_txt}`**{agree_note}")

                if gt_coords is not None:
                    err_center_km = haversine_distance(gt_coords, pred_center)
                    err_top1_km = (
                        haversine_distance(gt_coords, (float(raw_candidates[0]["lat"]), float(raw_candidates[0]["lon"])))
                        if raw_candidates
                        else err_center_km
                    )
                    best_c = (
                        min(raw_candidates, key=lambda c: haversine_distance(gt_coords, (float(c["lat"]), float(c["lon"]))))
                        if raw_candidates
                        else None
                    )
                    err_best_km = (
                        haversine_distance(gt_coords, (float(best_c["lat"]), float(best_c["lon"])))
                        if best_c
                        else err_center_km
                    )
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Sai số Tâm AI dự đoán", format_err_dist(err_center_km), classify_error_tier(err_center_km))
                    e2.metric("Sai số Top-1 POI", format_err_dist(err_top1_km), classify_error_tier(err_top1_km))
                    best_lbl = f"#{best_c['rank']} {best_c['name'][:22]}" if best_c else "-"
                    e3.metric("Tốt nhất trong Top-5", format_err_dist(err_best_km), best_lbl)

        routing_info = result.get("routing")
        if routing_info:
            st.info(
                f"🧭 **Multi-Region Router:** Chọn `{routing_info.get('selected_region')}` "
                f"(`{routing_info.get('routing_reason')}`)"
            )

        if result.get("engine") == "poi_retrieval_v5":
            conf = result.get("confidence") or {}
            st.info(f"🌲 **Lâm Đồng V5** — mức `{conf.get('level')}` · P(Top-1) = `{conf.get('p_top1')}` · "
                    f"P(không có trong danh sách) = `{conf.get('p_not_in_list')}`")
            st.json(result.get("v5_evidence") or {})
        elif str(result.get("scope") or "").endswith("_v3"):
            _render_v3_evidence_inspector(result)
        else:
            hcmc_pred = result.get("hcmc_prediction")
            base_pred = result.get("base_prediction")
            if hcmc_pred:
                c_new, c_old = st.columns(2)
                with c_new:
                    with st.container(border=True):
                        st.markdown("**🎯 Tọa độ GeoCLIP-HCMC**")
                        st.write(f"Lat/Lon: `{hcmc_pred['top1_lat']}, {hcmc_pred['top1_lon']}`")
                        st.caption(f"Độ phân tán Top-5: `{hcmc_pred['cluster_spread_km']} km` · Sim: `{hcmc_pred['top1_sim']}`")
                        st.link_button("Xem điểm dự đoán HCMC", hcmc_pred["map_url"], width="stretch")
                if base_pred:
                    with c_old:
                        with st.container(border=True):
                            st.markdown("**🧭 Tọa độ GeoCLIP Gốc (Đối chứng)**")
                            st.write(f"Lat/Lon: `{base_pred['lat']}, {base_pred['lon']}`")
                            st.caption(f"Sim trên lưới TP.HCM: `{base_pred['sim']}`")
                            st.link_button("Xem điểm dự đoán Gốc", base_pred["map_url"], width="stretch")

        if raw_candidates:
            div_mode = result.get("candidate_diversity_mode")
            unique_hyps = {c.get("hypothesis_id") for c in raw_candidates if c.get("hypothesis_id")}
            if div_mode == "SINGLE_CONFIRMED_CENTER":
                st.markdown("#### 4. Danh sách địa điểm chốt cuối (Tập trung 1 tâm xác nhận)")
            elif div_mode:
                st.markdown(f"#### 4. Danh sách địa điểm đề xuất (**Đa cụm giả thuyết** · trải qua `{len(unique_hyps)}` cụm độc lập)")
            else:
                st.markdown("#### 4. Danh sách địa điểm đề xuất")

            for c, pc in zip(raw_candidates, public_candidates):
                is_sel = bool(selected_poi_id and pc["poi_id"] == selected_poi_id)
                with st.container(border=True):
                    hcol, lcol = st.columns([2.65, 1.35])
                    with hcol:
                        hyp_tag = f" · `{c['hypothesis_id']}`" if c.get("hypothesis_id") else ""
                        if isinstance(c.get("hypothesis_sim"), (int, float)):
                            hyp_tag += f" (sim `{c['hypothesis_sim']:.3f}`)"
                        sel_badge = " · ✓ **Đang chọn**" if is_sel else ""
                        st.markdown(f"**#{c['rank']} — {c['name']}**{hyp_tag}{sel_badge}")
                        dist_txt = f" · Cách tâm cụm ~`{c['distance_to_pred_m']} m`" if "distance_to_pred_m" in c else ""
                        gt_txt = ""
                        if gt_coords is not None:
                            d_gt = haversine_distance(gt_coords, (float(c["lat"]), float(c["lon"])))
                            gt_txt = f" · **Cách GT `{format_err_dist(d_gt)}`**"
                        prov = c.get("district") or c.get("province") or "TP. Hồ Chí Minh"
                        score_val = c.get("combined_score", c.get("ranking_score", 0.0))
                        sc_lvl = c.get("scene_match_level")
                        sc_txt = f" · Cảnh: `{sc_lvl}`" if sc_lvl else ""
                        reasons = ", ".join(c.get("reason_codes") or [])
                        st.caption(
                            f"Loại: `{c['category_label']}` (`{c['category']}`) · **{prov}**{dist_txt}{gt_txt}{sc_txt} · Score: `{score_val:.4f}`"
                        )
                        if reasons:
                            st.caption(f"Lý do: `{reasons}`")
                        st.write(f"📍 Địa chỉ: {pc['address']}")
                    with lcol:
                        _render_select_buttons(pc, is_sel, img_hash, public_result["request_id"])

            if pred_center is not None:
                st.subheader("Bản đồ trực quan & Khoảng cách Sai số (Folium)")
                gc_ev = result.get("geoclip_evidence") or {}
                gc_center = (
                    (float(gc_ev["top1_lat"]), float(gc_ev["top1_lon"]))
                    if gc_ev.get("top1_lat") is not None
                    else None
                )
                fmap = create_hcmc_v3_map(
                    pred_center=pred_center,
                    candidates=raw_candidates,
                    expected_error_meters=(uncertainty["expected_error_meters"] if uncertainty else None),
                    status=status,
                    ground_truth=gt_coords,
                    geoclip_center=gc_center,
                    selected_poi_id=selected_poi_id,
                    debug_mode=True,
                )
                components.html(fmap._repr_html_(), height=480)

        with st.expander("Xem JSON (Public API vs Debug Nội bộ)"):
            tab_pub, tab_sel, tab_raw = st.tabs(["Public API Payload (An toàn)", "Địa điểm đã chọn", "Raw Debug JSON (Nội bộ)"])
            with tab_pub:
                st.json(public_result)
            with tab_sel:
                st.json(selected_payload or {"selected": None})
            with tab_raw:
                st.json(result)


if __name__ == "__main__":
    main()
