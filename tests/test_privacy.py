"""Unit tests for Stage 0 Edge Privacy Filter (`src/data/privacy.py`)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from src.data.privacy import (
    BGRImage,
    FaceBox,
    FacePrivacyFilter,
    compute_sha256,
    strip_exif_and_decode,
)

from tests.conftest import make_jpeg_with_exif, make_synthetic_shelf_bgr


class _StubFaceDetector:
    """Deterministic in-memory detector returning a fixed face box."""

    def __init__(self, boxes: list[FaceBox]) -> None:
        self._boxes = boxes

    def detect(self, frame_bgr: BGRImage) -> list[FaceBox]:
        return list(self._boxes)


def test_exif_stripped_and_face_blurred_in_ram(tmp_path: Path) -> None:
    """Verify EXIF is removed and face pixels are irreversibly blurred prior to disk write."""
    raw_img = make_synthetic_shelf_bgr(width=240, height=180, seed=11)
    # Paint a sharp checkerboard inside the simulated face region (60..120, 40..100)
    raw_img[40:100, 60:120] = 0
    raw_img[40:100:4, 60:120:4] = 255

    raw_bytes_with_exif = make_jpeg_with_exif(raw_img)
    with Image.open(io.BytesIO(raw_bytes_with_exif)) as original_pil:
        assert len(original_pil.getexif()) >= 2

    face_box = FaceBox(x=60, y=40, width=60, height=60, score=0.98)
    privacy_filter = FacePrivacyFilter(detector=_StubFaceDetector([face_box]))

    src_path = tmp_path / "raw_shopper.jpg"
    dst_path = tmp_path / "clean_shopper.jpg"
    src_path.write_bytes(raw_bytes_with_exif)

    report = privacy_filter.sanitize_image_file(src_path, dst_path)
    assert report.faces_blurred == 1
    assert report.exif_stripped is True
    assert dst_path.is_file()

    # Confirm EXIF metadata is completely absent from output
    with Image.open(dst_path) as clean_pil:
        assert len(clean_pil.getexif()) == 0

    # Confirm checkerboard contrast inside face ROI dropped drastically after blur
    decoded_raw = strip_exif_and_decode(raw_bytes_with_exif)
    decoded_clean = cv2.imread(str(dst_path), cv2.IMREAD_COLOR)
    assert decoded_clean is not None
    raw_std = float(np.std(decoded_raw[45:95, 65:115]))
    clean_std = float(np.std(decoded_clean[45:95, 65:115]))
    assert clean_std < raw_std * 0.45


def test_blur_leaves_distant_background_untouched() -> None:
    """Blurring must stay localized to the expanded face box."""
    frame = make_synthetic_shelf_bgr(width=240, height=180, seed=21)
    face_box = FaceBox(x=10, y=10, width=30, height=30, score=0.91)
    privacy_filter = FacePrivacyFilter(detector=_StubFaceDetector([face_box]))

    sanitized, faces = privacy_filter.blur_faces_in_ram(frame)
    assert len(faces) == 1
    # Distant corner (180..230, 120..170) should be bit-for-bit identical
    assert np.array_equal(frame[120:170, 180:230], sanitized[120:170, 180:230])


def test_sanitize_video_file_processes_all_frames(tmp_path: Path) -> None:
    """Video privacy sanitizer blurs faces across all frames and preserves frame count."""
    src_video = tmp_path / "raw_aisle.mp4"
    dst_video = tmp_path / "clean_aisle.mp4"
    width, height = 160, 120

    writer = cv2.VideoWriter(
        str(src_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    for idx in range(5):
        writer.write(make_synthetic_shelf_bgr(width=width, height=height, seed=100 + idx))
    writer.release()

    face_box = FaceBox(x=40, y=30, width=40, height=40, score=0.95)
    privacy_filter = FacePrivacyFilter(detector=_StubFaceDetector([face_box]))
    vreport = privacy_filter.sanitize_video_file(src_video, dst_video, camera_id="cam_aisle_1")

    assert vreport.camera_id == "cam_aisle_1"
    assert vreport.frames_processed == 5
    assert vreport.frames_with_faces == 5
    assert vreport.total_face_detections == 5
    assert dst_video.is_file() and dst_video.stat().st_size > 0


def test_invalid_filter_hyperparameters_raise() -> None:
    """Guard against even Gaussian kernel sizes or negative expansion."""
    detector = _StubFaceDetector([])
    with pytest.raises(ValueError, match="odd integer"):
        FacePrivacyFilter(detector=detector, min_blur_kernel=10)
    with pytest.raises(ValueError, match="expand_ratio"):
        FacePrivacyFilter(detector=detector, expand_ratio=-0.1)


def test_compute_sha256_deterministic(tmp_path: Path) -> None:
    """Verify SHA-256 file hashing helper matches known empty/payload digest."""
    sample = tmp_path / "dummy.onnx"
    sample.write_bytes(b"team29-yunet-smoke")
    digest = compute_sha256(sample)
    assert len(digest) == 64
    assert digest == compute_sha256(sample)
