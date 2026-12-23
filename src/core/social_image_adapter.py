# ==============================================================================
# MODULE: Social & Facebook Photo Adapter (V4-3 / V4-4)
# RESPONSIBILITY:
#   1) Detect & strip flat top/bottom mobile/Facebook UI screenshot bars AFTER
#      preserving the full frame for EasyOCR caption/watermark reading.
#   2) Provide occlusion-resistant background crops (upper band + left/right
#      architectural strips + center-masked view) so check-in selfies / people
#      standing in the foreground do not hide the architecture behind them.
#   3) Provide a local-contrast OCR enhancer for neon / night / art signboards
#      (e.g. "Hoa đỏ HOMESTAY" neon, wooden "ZOODOO CAFE" boards).
#
# LATENCY CONTRACT (V4-4):
#   The adapter itself only does cheap PIL/NumPy crops — negligible cost. The
#   EXPENSIVE part (extra CLIP encodings of background crops) is left to the
#   caller via build_background_crops(), which returns an empty list for normal
#   landscape photos and only yields extra crops for tall check-in portraits,
#   keeping the average CPU latency increase well under 15%.
# ==============================================================================

from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

try:  # cv2 is available in the project .venv; degrade gracefully if ever missing
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False


def _is_flat_ui_row(row_rgb: np.ndarray) -> bool:
    """Detect uniform white/black/solid UI header or footer scanlines."""
    std_rgb = float(np.std(row_rgb))
    if std_rgb > 16.0:
        return False
    # Check horizontal gradient is also near zero (skies often have gentle brightness gradient)
    dx = np.abs(np.diff(row_rgb.astype(np.float32), axis=0)).mean()
    return float(dx) <= 3.5


def detect_screenshot_vertical_crop(img: Image.Image) -> tuple[int, int, bool]:
    """Return (top_y, bottom_y, was_cropped) removing solid top/bottom FB/mobile UI bars."""
    w, h = img.size
    if h < 180 or w < 120:
        return 0, h, False

    small = img.resize((min(160, w), min(240, h)), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    sh, sw, _ = arr.shape

    top_rows = 0
    max_trim_top = int(sh * 0.28)
    for y in range(max_trim_top):
        if _is_flat_ui_row(arr[y]):
            top_rows += 1
        else:
            break

    bot_rows = 0
    max_trim_bot = int(sh * 0.28)
    for y in range(sh - 1, sh - 1 - max_trim_bot, -1):
        if _is_flat_ui_row(arr[y]):
            bot_rows += 1
        else:
            break

    scale_y = h / float(sh)
    top_y = int(round(top_rows * scale_y)) if top_rows >= max(3, int(sh * 0.035)) else 0
    bot_y = h - int(round(bot_rows * scale_y)) if bot_rows >= max(3, int(sh * 0.035)) else h

    kept_h = bot_y - top_y
    if kept_h < int(h * 0.45) or (top_y == 0 and bot_y == h):
        return 0, h, False
    return top_y, bot_y, True


def _estimate_checkin_portrait(scene_img: Image.Image) -> bool:
    """
    Cheap heuristic: a tall frame whose central column carries most of the visual
    'busyness' (a person standing in the middle) relative to the side columns is
    treated as a check-in portrait that benefits from background crops.
    """
    sw, sh = scene_img.size
    if sh < 160 or sw < 120:
        return False
    aspect_tall = sh >= int(sw * 1.12)
    if not aspect_tall:
        return False
    # Compare edge-energy of center vs side strips on a tiny grayscale thumbnail.
    thumb = scene_img.convert("L").resize((90, 120), Image.Resampling.BILINEAR)
    a = np.asarray(thumb, dtype=np.float32)
    gx = np.abs(np.diff(a, axis=1))
    center = gx[:, 30:60].mean() if gx.shape[1] >= 60 else gx.mean()
    sides = np.concatenate([gx[:, :30].ravel(), gx[:, 60:].ravel()]) if gx.shape[1] >= 60 else gx.ravel()
    side_mean = float(sides.mean()) if sides.size else 1.0
    return float(center) >= 1.10 * (side_mean + 1e-6)


def _center_masked(scene_img: Image.Image) -> Image.Image:
    """Replace the central foreground box with a neutral mean-gray so CLIP pools
    the surrounding architecture/sky instead of the person standing in the middle."""
    sw, sh = scene_img.size
    out = scene_img.copy()
    arr = np.asarray(scene_img, dtype=np.float32)
    mean_rgb = tuple(int(x) for x in arr.reshape(-1, arr.shape[-1]).mean(axis=0)[:3]) if arr.ndim == 3 else (128, 128, 128)
    x0, x1 = int(sw * 0.28), int(sw * 0.72)
    y0, y1 = int(sh * 0.30), int(sh * 0.98)
    if x1 > x0 and y1 > y0:
        patch = Image.new("RGB", (x1 - x0, y1 - y0), color=mean_rgb)
        out.paste(patch, (x0, y0))
    return out


def adapt_social_image(clean_img: Image.Image) -> Dict[str, Any]:
    """
    Prepare aligned views without disk writes:
      - full_image:        keep captions/watermarks for EasyOCR
      - scene_image:       inner photo without UI bars for CLIP / MegaLoc / Places365
      - top_crop_image:    upper 65% of scene_image (legacy key, kept stable)
      - upper_crop_image:  upper 60% band (background above the subject)
      - left_strip_image:  left 42% vertical architectural strip
      - right_strip_image: right 42% vertical architectural strip
      - center_masked_image: center foreground neutralized (people-in-the-middle)
      - is_checkin_portrait: cheap heuristic flag for tall check-in selfies
    """
    top_y, bot_y, cropped = detect_screenshot_vertical_crop(clean_img)
    w, h = clean_img.size
    scene_img = clean_img.crop((0, top_y, w, bot_y)) if cropped else clean_img

    sw, sh = scene_img.size
    if sh >= 120:
        top_crop_img = scene_img.crop((0, 0, sw, max(80, int(round(sh * 0.65)))))
        upper_crop_img = scene_img.crop((0, 0, sw, max(72, int(round(sh * 0.60)))))
    else:
        top_crop_img = scene_img
        upper_crop_img = scene_img

    if sw >= 120:
        left_strip_img = scene_img.crop((0, 0, max(60, int(round(sw * 0.42))), sh))
        right_strip_img = scene_img.crop((min(sw - 60, int(round(sw * 0.58))), 0, sw, sh))
    else:
        left_strip_img = scene_img
        right_strip_img = scene_img

    is_portrait = _estimate_checkin_portrait(scene_img)
    center_masked_img = _center_masked(scene_img) if is_portrait else scene_img

    return {
        "full_image": clean_img,
        "scene_image": scene_img,
        "top_crop_image": top_crop_img,
        "upper_crop_image": upper_crop_img,
        "left_strip_image": left_strip_img,
        "right_strip_image": right_strip_img,
        "center_masked_image": center_masked_img,
        "is_checkin_portrait": is_portrait,
        "cropped_ui_borders": cropped,
        "crop_box": (0, top_y, w, bot_y),
    }


def build_background_crops(views: Dict[str, Any], budget: int = 2) -> List[Tuple[str, Image.Image]]:
    """
    Return a latency-budgeted list of (name, PIL.Image) background crops the caller
    should additionally CLIP-encode for occlusion-resistant visual-anchor matching.

    For ordinary landscape photos this returns [] (zero extra encodings). For a tall
    check-in portrait it returns at most `budget` crops that look *past* the person
    standing in the middle of the frame.
    """
    if budget <= 0 or not views.get("is_checkin_portrait"):
        return []
    scene = views.get("scene_image")
    candidates: List[Tuple[str, Image.Image]] = [
        ("center_masked", views.get("center_masked_image")),
        ("upper_crop", views.get("upper_crop_image")),
        ("left_strip", views.get("left_strip_image")),
        ("right_strip", views.get("right_strip_image")),
    ]
    out: List[Tuple[str, Image.Image]] = []
    for name, im in candidates:
        if im is None or scene is None:
            continue
        if im.size == scene.size and name != "center_masked":
            continue
        out.append((name, im))
        if len(out) >= budget:
            break
    return out


def enhance_ocr_contrast(img: Image.Image) -> Image.Image:
    """
    Boost local contrast of neon / night / low-contrast art signboards for EasyOCR
    (CLAHE on the L channel of LAB). Returns an RGB PIL image. Falls back to a PIL
    autocontrast approximation when cv2 is unavailable. Never raises on bad input.
    """
    try:
        rgb = img.convert("RGB")
    except Exception:  # pragma: no cover
        return img
    if not _HAS_CV2:  # pragma: no cover - cv2 is present in project venv
        from PIL import ImageOps
        return ImageOps.autocontrast(rgb, cutoff=1)
    arr = np.asarray(rgb)
    try:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        merged = cv2.merge((l2, a, b))
        out = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        return Image.fromarray(out)
    except Exception:  # pragma: no cover
        return rgb
