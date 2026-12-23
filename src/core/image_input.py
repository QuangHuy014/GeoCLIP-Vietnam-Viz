# ==============================================================================
# MODULE: Safe Pixel-Only Image Input & Places365 Preprocessing (P3-03)
# RESPONSIBILITY: Validate uploaded image bytes, strip metadata/EXIF, decode RGB safely
# ==============================================================================

import io
from typing import Tuple

import torch
from PIL import Image, ImageOps
from torchvision import transforms as trn

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_IMAGE_PIXELS = 20_000_000       # 20 MP
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

# Official CSAILVision/places365 preprocessing (run_placesCNN_basic.py)
PLACES365_TRANSFORM = trn.Compose([
    trn.Resize((256, 256)),
    trn.CenterCrop(224),
    trn.ToTensor(),
    trn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class InvalidImageError(ValueError):
    """Raised when uploaded image bytes fail safety, format, or size validation."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def decode_image_bytes(
    raw_bytes: bytes,
    max_bytes: int = MAX_IMAGE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """
    Decode raw bytes into a clean RGB PIL.Image with ALL metadata/EXIF stripped.
    Rejects empty, oversized, corrupt, multi-frame, or unsupported images.
    """
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise InvalidImageError("EMPTY_IMAGE", "Image byte payload is empty.")
    if len(raw_bytes) > max_bytes:
        raise InvalidImageError(
            "IMAGE_TOO_LARGE",
            f"Image size {len(raw_bytes)} exceeds limit {max_bytes} bytes.",
        )

    old_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise InvalidImageError(
                    "UNSUPPORTED_FORMAT",
                    f"Format '{fmt}' is not in allowed formats {sorted(ALLOWED_FORMATS)}.",
                )
            if getattr(img, "n_frames", 1) > 1:
                raise InvalidImageError(
                    "MULTI_FRAME_UNSUPPORTED",
                    "Animated / multi-frame images are not supported.",
                )
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                raise InvalidImageError(
                    "IMAGE_PIXELS_EXCEEDED",
                    f"Image dimensions {w}x{h} exceed pixel limit {max_pixels}.",
                )
            # Apply EXIF orientation to pixels if present, then strip ALL metadata
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode in ("RGBA", "LA") or (
                oriented.mode == "P" and "transparency" in oriented.info
            ):
                rgba = oriented.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = oriented.convert("RGB")
            # Re-wrap raw pixel bytes so no info/EXIF/ICC dictionary remains
            clean_img = Image.frombytes("RGB", rgb.size, rgb.tobytes())
            return clean_img
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("DECOMPRESSION_BOMB", str(exc)) from exc
    except Exception as exc:
        raise InvalidImageError("CORRUPT_IMAGE", f"Failed to decode image: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_max


def load_image_file_safe(
    path: str,
    max_bytes: int = MAX_IMAGE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Read local image file as bytes and decode safely without metadata."""
    with open(path, "rb") as f:
        data = f.read(max_bytes + 1)
    return decode_image_bytes(data, max_bytes=max_bytes, max_pixels=max_pixels)


def strip_pil_metadata(image: Image.Image) -> Image.Image:
    """Convert any PIL.Image into a metadata-free RGB Image."""
    if image.mode in ("RGBA", "LA"):
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        rgb = bg
    else:
        rgb = image.convert("RGB")
    return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def preprocess_for_places365(image: Image.Image) -> torch.Tensor:
    """
    Apply exact upstream CSAILVision/places365 ResNet18 preprocessing:
    RGB -> Resize(256, 256) -> CenterCrop(224) -> ToTensor -> ImageNet Normalize.
    Returns tensor of shape (1, 3, 224, 224), dtype float32.
    """
    clean_rgb = strip_pil_metadata(image)
    tensor = PLACES365_TRANSFORM(clean_rgb)
    return tensor.unsqueeze(0).to(dtype=torch.float32)
