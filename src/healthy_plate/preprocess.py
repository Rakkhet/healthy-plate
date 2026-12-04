"""Image loading helpers. Internally everything is RGB uint8 (H,W,3)."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1280

try:  # iPhone photos are HEIC by default; decode them when the optional plugin is installed
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:  # pragma: no cover - depends on the environment
    HEIC_SUPPORTED = False


def load_rgb(source: bytes | str | Path, max_side: int = MAX_SIDE) -> np.ndarray:
    """Load an image from bytes or a path, apply EXIF rotation, return RGB uint8."""
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    else:
        img = Image.open(io.BytesIO(source))
    img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos carry rotation in EXIF
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    return np.asarray(img).copy()


def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_png_b64(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", rgb_to_bgr(rgb))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def encode_jpeg_b64(rgb: np.ndarray, max_side: int = 320, quality: int = 80) -> str:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", rgb_to_bgr(small), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
