"""Shared synthetic image and dataset fixtures for offline CP1 unit tests."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image


def make_synthetic_shelf_bgr(
    width: int = 240,
    height: int = 180,
    seed: int = 7,
) -> NDArray[np.uint8]:
    """Generate a deterministic textured synthetic shelf image (BGR uint8)."""
    rng = np.random.default_rng(seed)
    img: NDArray[np.uint8] = rng.integers(40, 215, size=(height, width, 3), dtype=np.uint8)
    # Draw high-contrast rectangles mimicking shelf packages
    cv2.rectangle(img, (20, 20), (80, 90), (15, 220, 30), -1)
    cv2.rectangle(img, (110, 30), (180, 120), (230, 40, 20), -1)
    return img


def make_jpeg_with_exif(frame_bgr: NDArray[np.uint8]) -> bytes:
    """Encode BGR frame as JPEG containing synthetic EXIF Artist/Camera tags."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb, mode="RGB")
    exif = Image.Exif()
    exif[0x010F] = "ShopperPhoneCam"  # Make
    exif[0x013B] = "PrivateBystander"  # Artist
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


def save_synthetic_jpg(path: Path, frame_bgr: NDArray[np.uint8]) -> None:
    """Persist a synthetic BGR array as a JPEG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), frame_bgr)
    assert ok, f"Failed writing synthetic image {path}"
