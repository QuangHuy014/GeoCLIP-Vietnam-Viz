# ==============================================================================
# MODULE: Signboard OCR Extractor & Vietnamese Street Noise Sanitizer
# RESPONSIBILITY: Extract & clean Vietnamese signboard / street / landmark text
#                 using EasyOCR (Py3.13 CPU/GPU), RapidOCR, or Tesseract safely
# ==============================================================================

import importlib.util
import re
from typing import Any, Callable, Dict, List, Optional

from PIL import Image, ImageOps


# Loại bỏ SĐT (9-11 chữ số, gồm cả đầu +84 / 0xxx), giá tiền, ngày tháng, biển số xe VN
_PHONE_RE = re.compile(r"(?:\+?84|0)[\d\.\-\s]{7,12}\d\b")
_PRICE_RE = re.compile(
    r"\b\d{1,3}(?:[.,]\d{3})+\s*(?:đ|d|vnd|k)?\b|\b\d+\s*(?:k|đ|vnd)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})\b")
_LICENSE_PLATE_RE = re.compile(
    r"\b\d{2}\s*[-.\s]?\s*[A-ZĐ]{1,2}\d?\s*[-.\s]?\s*\d{3}(?:[.\s]?\d{2})?\b",
    re.IGNORECASE,
)
_PURE_NUM_TOKEN_RE = re.compile(r"^\d[\d\.\-/,]*$")


def sanitize_ocr_line(raw_text: str) -> str:
    """Làm sạch 1 dòng text OCR đường phố Việt Nam: bỏ SĐT, giá, ngày, biển số xe, nhiễu < 3 ký tự."""
    if not raw_text:
        return ""
    s = str(raw_text).strip()
    s = _LICENSE_PLATE_RE.sub(" ", s)
    s = _PHONE_RE.sub(" ", s)
    s = _PRICE_RE.sub(" ", s)
    s = _DATE_RE.sub(" ", s)
    # Chuẩn hóa ký tự nhiễu rìa nhưng giữ lại chữ cái tiếng Việt và dấu cơ bản (/ -)
    s = re.sub(r"[^\w\sÀ-ỹĐđ/\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" /-_.")
    if not s:
        return ""

    # Bỏ các token toàn chữ số nếu cả dòng không đủ chữ cái có nghĩa (giữ lại kiểu "Quận 6", "3/2")
    alpha_chars = sum(1 for ch in s if ch.isalpha())
    non_space_len = len(s.replace(" ", ""))
    if alpha_chars < 2 or non_space_len < 3:
        return ""

    # Nếu dòng chỉ là các token số + 1 chữ cái đơn lẻ (vd "70 B", "C11", "41 A-C")
    meaningful_alpha_tokens = [tok for tok in s.split() if sum(1 for c in tok if c.isalpha()) >= 2]
    if not meaningful_alpha_tokens:
        return ""

    # Loại cụm mã sạp ngắn kiểu "A-C" hay số đơn lẻ đầu/cuối nếu phần chữ còn lại < 3 ký tự
    if alpha_chars < 3 and _PURE_NUM_TOKEN_RE.sub("", s).strip() == s:
        return ""
    return s


def sanitize_signboard_text(raw_lines: List[str]) -> str:
    """Làm sạch danh sách dòng text OCR -> ghép chuỗi sạch."""
    cleaned_parts: List[str] = []
    for line in raw_lines:
        clean = sanitize_ocr_line(line)
        if clean:
            cleaned_parts.append(clean)
    return " ".join(cleaned_parts)


def _scale_down_rgb(image: Image.Image, max_side: int) -> Image.Image:
    im = ImageOps.exif_transpose(image).convert("RGB")
    if max_side > 0 and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


class SignboardOCRExtractor:
    """
    Bộ trích xuất chữ bảng hiệu đa backend (ưu tiên EasyOCR hỗ trợ tiếng Việt có dấu trên Py3.13,
    fallback RapidOCR hoặc Tesseract). Hỗ trợ lazy-init để không tốn RAM/thời gian khi chưa gọi OCR.
    """

    def __init__(
        self,
        custom_ocr_fn: Optional[Callable[[Image.Image], List[str]]] = None,
        backend: str = "auto",
        lazy_init: bool = True,
        langs: Optional[List[str]] = None,
    ):
        self.custom_ocr_fn = custom_ocr_fn
        self.langs = list(langs or ["vi", "en"])
        self._engine: Any = None
        self._initialized: bool = False
        self.backend_name: str = "none"

        if custom_ocr_fn is not None:
            self.backend_name = "custom"
            self._initialized = True
            return

        self.backend_name = self._detect_backend(backend)
        if not lazy_init and self.backend_name != "none":
            self._ensure_engine_loaded()

    @staticmethod
    def _detect_backend(preferred: str) -> str:
        pref = (preferred or "auto").strip().lower()
        checks = {
            "easyocr": lambda: importlib.util.find_spec("easyocr") is not None,
            "rapidocr": lambda: (
                importlib.util.find_spec("rapidocr") is not None
                or importlib.util.find_spec("rapidocr_onnxruntime") is not None
            ),
            "pytesseract": lambda: importlib.util.find_spec("pytesseract") is not None,
        }
        if pref in checks:
            return pref if checks[pref]() else "none"
        for cand in ("easyocr", "rapidocr", "pytesseract"):
            if checks[cand]():
                return cand
        return "none"

    def _ensure_engine_loaded(self) -> None:
        if self._initialized or self.backend_name in ("none", "custom"):
            self._initialized = True
            return

        if self.backend_name == "easyocr":
            import easyocr  # type: ignore
            import torch

            use_gpu = bool(torch.cuda.is_available())
            self._engine = easyocr.Reader(self.langs, gpu=use_gpu, verbose=False)
            self._initialized = True
            return

        if self.backend_name == "rapidocr":
            try:
                from rapidocr import RapidOCR  # type: ignore
                self._engine = RapidOCR()
            except Exception:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
                self._engine = RapidOCR()
            self._initialized = True
            return

        if self.backend_name == "pytesseract":
            import pytesseract  # type: ignore
            self._engine = pytesseract
            self._initialized = True
            return

    def extract_lines_detailed(
        self,
        image: Image.Image,
        max_side: int = 1024,
        min_conf: float = 0.45,
    ) -> List[Dict[str, Any]]:
        """
        Trích xuất từng dòng chữ đã lọc nhiễu:
        Trả về list dict: {"text", "raw_text", "confidence", "bbox_area_ratio"}.
        """
        if self.backend_name == "none":
            return []

        self._ensure_engine_loaded()
        work_img = _scale_down_rgb(image, max_side=max_side)
        w, h = work_img.size
        img_area = float(max(1, w * h))
        results: List[Dict[str, Any]] = []

        if self.backend_name == "custom" and self.custom_ocr_fn is not None:
            raw_lines = self.custom_ocr_fn(work_img) or []
            for item in raw_lines:
                if isinstance(item, dict):
                    raw_txt = str(item.get("text") or "")
                    conf = float(item.get("confidence", 1.0))
                    area_ratio = float(item.get("bbox_area_ratio", 0.01))
                else:
                    raw_txt = str(item or "")
                    conf = 1.0
                    area_ratio = 0.01
                if conf < min_conf:
                    continue
                clean = sanitize_ocr_line(raw_txt)
                if clean:
                    results.append(
                        {
                            "text": clean,
                            "raw_text": raw_txt.strip(),
                            "confidence": round(conf, 4),
                            "bbox_area_ratio": round(area_ratio, 6),
                        }
                    )
            return results

        if self.backend_name == "easyocr" and self._engine is not None:
            import numpy as np

            canvas_cap = min(1280, max(640, int(max_side)))
            raw_res = (
                self._engine.readtext(
                    np.array(work_img),
                    canvas_size=canvas_cap,
                    batch_size=8,
                )
                or []
            )
            for entry in raw_res:
                if len(entry) < 3:
                    continue
                box, raw_txt, conf = entry[0], str(entry[1] or ""), float(entry[2])
                if conf < min_conf:
                    continue
                clean = sanitize_ocr_line(raw_txt)
                if not clean:
                    continue
                try:
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    box_area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
                except Exception:
                    box_area = 0.0
                results.append(
                    {
                        "text": clean,
                        "raw_text": raw_txt.strip(),
                        "confidence": round(conf, 4),
                        "bbox_area_ratio": round(box_area / img_area, 6),
                    }
                )
            return results

        if self.backend_name == "rapidocr" and self._engine is not None:
            import numpy as np

            out = self._engine(np.array(work_img))
            res = out[0] if isinstance(out, tuple) else getattr(out, "boxes", out)
            if isinstance(out, tuple) and res:
                for entry in res:
                    if len(entry) < 3:
                        continue
                    box, raw_txt, conf = entry[0], str(entry[1] or ""), float(entry[2])
                    if conf < min_conf:
                        continue
                    clean = sanitize_ocr_line(raw_txt)
                    if not clean:
                        continue
                    try:
                        xs = [float(p[0]) for p in box]
                        ys = [float(p[1]) for p in box]
                        box_area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
                    except Exception:
                        box_area = 0.0
                    results.append(
                        {
                            "text": clean,
                            "raw_text": raw_txt.strip(),
                            "confidence": round(conf, 4),
                            "bbox_area_ratio": round(box_area / img_area, 6),
                        }
                    )
            return results

        if self.backend_name == "pytesseract" and self._engine is not None:
            text = self._engine.image_to_string(work_img, lang="vie+eng")
            for raw_txt in str(text or "").splitlines():
                clean = sanitize_ocr_line(raw_txt)
                if clean:
                    results.append(
                        {
                            "text": clean,
                            "raw_text": raw_txt.strip(),
                            "confidence": 0.75,
                            "bbox_area_ratio": 0.0,
                        }
                    )
            return results

        return results

    def extract_text(self, image: Image.Image, max_side: int = 1024, min_conf: float = 0.45) -> str:
        """Nhận ảnh PIL -> trả về chuỗi OCR đã lọc nhiễu."""
        detailed = self.extract_lines_detailed(image, max_side=max_side, min_conf=min_conf)
        return " ".join(item["text"] for item in detailed)
