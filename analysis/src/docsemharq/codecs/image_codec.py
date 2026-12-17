"""Encode images with Pillow for the reconstruction experiments.

WebP, JPEG and JPEG2000 use the installed Pillow codecs. An unavailable codec
raises an error; no substitute codec is used. Region boxes start in original
image coordinates and are scaled to transmission coordinates before cropping.
Pillow is imported only when an image operation needs it."""

from __future__ import annotations

import io
import math
from typing import Any

# Map our integer codec ids / names to Pillow format strings.
_PIL_FORMAT = {
    "webp": "WEBP",
    "jpeg": "JPEG",
    "jpg": "JPEG",
    "jp2": "JPEG2000",
    "jpeg2000": "JPEG2000",
    "png": "PNG",
}


class CodecUnavailableError(RuntimeError):
    """Raised when the requested codec cannot be encoded by the active Pillow build."""


def _require_pil():
    from PIL import Image  # noqa: PLC0415  (lazy: optional dependency)

    return Image


def load_image(path: str) -> Any:
    """Open an image as RGB."""
    Image = _require_pil()
    return Image.open(path).convert("RGB")


def resize_to_long_side(img: Any, long_side: int) -> tuple[Any, float]:
    """Downscale images that exceed long_side; return the image and scale factor."""
    Image = _require_pil()
    w, h = img.size
    longest = max(w, h)
    if longest <= long_side or longest == 0:
        return img, 1.0
    scale = long_side / longest
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(new_size, Image.Resampling.BILINEAR), scale


def rescale_bbox(bbox: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    """Scale a valid bbox while preserving at least one output pixel per axis."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox must have positive area: {bbox}")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("bbox scale must be finite and positive")
    scaled_x1 = int(round(x1 * scale))
    scaled_y1 = int(round(y1 * scale))
    scaled_x2 = max(scaled_x1 + 1, int(round(x2 * scale)))
    scaled_y2 = max(scaled_y1 + 1, int(round(y2 * scale)))
    return scaled_x1, scaled_y1, scaled_x2, scaled_y2


def crop_region_bounds(
    img: Any, bbox: tuple[int, int, int, int], pad: int = 0,
) -> tuple[int, int, int, int]:
    """Return the exact padded, page-clipped crop coordinates."""
    w, h = img.size
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1) - pad, w - 1))
    y1 = max(0, min(int(y1) - pad, h - 1))
    x2 = max(x1 + 1, min(int(x2) + pad, w))
    y2 = max(y1 + 1, min(int(y2) + pad, h))
    return x1, y1, x2, y2


def crop_region(img: Any, bbox: tuple[int, int, int, int], pad: int = 0) -> Any:
    """Crop a bbox from an image, clamped to bounds, with optional padding."""
    return img.crop(crop_region_bounds(img, bbox, pad))


def encode_image(img: Any, codec: str = "webp", quality: int = 70) -> bytes:
    """Encode an image using the requested codec.

    Clamp quality to 1-100 for WebP and JPEG. For JPEG2000, map it to a requested
    compression ratio of 100 / quality. Raise CodecUnavailableError if the codec
    is unavailable."""
    Image = _require_pil()  # noqa: F841  (ensures Pillow present)
    codec = codec.lower()
    if codec not in _PIL_FORMAT:
        raise ValueError(f"unsupported codec: {codec}")
    fmt = _PIL_FORMAT[codec]
    buf = io.BytesIO()
    q = int(max(1, min(100, quality)))
    try:
        if fmt == "WEBP":
            img.save(buf, format="WEBP", quality=q, method=4)
        elif fmt == "JPEG":
            img.save(buf, format="JPEG", quality=q, optimize=True)
        elif fmt == "JPEG2000":
            # quality_layers in 'rates' mode is a target compression ratio.
            ratio = max(1.0, 100.0 / q)
            img.save(buf, format="JPEG2000", quality_mode="rates", quality_layers=[ratio])
        elif fmt == "PNG":
            img.save(buf, format="PNG", optimize=True)
        else:  # pragma: no cover - defensive
            img.save(buf, format="WEBP", quality=q)
    except (OSError, KeyError, ValueError) as exc:
        raise CodecUnavailableError(
            f"Pillow cannot encode requested codec {codec!r}; no fallback is permitted"
        ) from exc
    return buf.getvalue()


def encoded_size_bits(img: Any, codec: str = "webp", quality: int = 70) -> int:
    """Convenience: bits of the encoded payload (8 * byte length)."""
    return len(encode_image(img, codec=codec, quality=quality)) * 8
