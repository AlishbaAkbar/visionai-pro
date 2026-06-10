"""
image_utils.py
--------------
Image I/O and conversion utilities used across VisionAI Pro.
"""

import io
import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ── Format conversions ────────────────────────────────────────────────────────

def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """PIL (RGB) → OpenCV (BGR) numpy array."""
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    """OpenCV (BGR or grayscale) → PIL Image."""
    if len(cv2_img.shape) == 2:
        return Image.fromarray(cv2_img, mode="L")
    rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def gray_to_display(img: np.ndarray) -> np.ndarray:
    """Ensure an image is 3-channel BGR for consistent display."""
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def bytes_to_cv2(raw: bytes) -> Optional[np.ndarray]:
    """Decode raw file bytes into an OpenCV BGR image."""
    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.error("Failed to decode image bytes: %s", exc)
        return None


def image_to_bytes(img: np.ndarray, fmt: str = "PNG") -> bytes:
    """Encode an OpenCV image to bytes (for Streamlit download buttons)."""
    pil = cv2_to_pil(img)
    buf = io.BytesIO()
    pil.save(buf, format=fmt)
    return buf.getvalue()


# ── Geometry helpers ──────────────────────────────────────────────────────────

def smart_resize(
    image: np.ndarray,
    max_w: int = 900,
    max_h: int = 700,
) -> np.ndarray:
    """
    Downscale image to fit within (max_w × max_h) while preserving aspect ratio.
    Never upscales.
    """
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        return cv2.resize(image, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)
    return image


# ── Stats ─────────────────────────────────────────────────────────────────────

def get_image_stats(image: np.ndarray) -> dict:
    """Return a dict of basic image metadata for the UI header."""
    h, w = image.shape[:2]
    ch   = image.shape[2] if len(image.shape) == 3 else 1
    return {
        "width":        w,
        "height":       h,
        "channels":     ch,
        "total_pixels": f"{w * h:,}",
        "size_mb":      round(image.nbytes / (1024 ** 2), 2),
        "dtype":        str(image.dtype),
    }
