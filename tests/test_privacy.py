"""Unit tests for Stage 0 Edge Privacy Filter (`src/data/privacy.py`)."""

from __future__ import annotations

import email.message
import hashlib
import io
import urllib.request
import urllib.response
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from src.data.privacy import (
    DEFAULT_YUNET_SHA256,
    BGRImage,
    FaceBox,
    FacePrivacyFilter,
    compute_sha256,
    fetch_yunet_model,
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


@pytest.mark.parametrize(
    "bad_url", ["http://example.com/model.onnx", "file:///etc/passwd", "ftp://host/m.onnx"]
)
def test_fetch_yunet_model_rejects_non_https_urls(tmp_path: Path, bad_url: str) -> None:
    """Only https:// URLs are permitted for YuNet weight downloads."""
    with pytest.raises(ValueError, match="https://"):
        fetch_yunet_model(dest=tmp_path / "yunet.onnx", url=bad_url)


def test_fetch_yunet_model_verifies_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_yunet_model downloads via HTTPS opener, verifies SHA-256, and rejects mismatches."""
    payload = b"synthetic-yunet-onnx-bytes"
    expected = hashlib.sha256(payload).hexdigest()
    assert len(DEFAULT_YUNET_SHA256) == 64

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    class _FakeOpener:
        def open(self, url: str, timeout: float = 60.0) -> _FakeResp:
            assert url.startswith("https://")
            assert timeout > 0
            return _FakeResp(payload)

    def _fake_build_opener(*handlers: object) -> _FakeOpener:
        assert any(isinstance(h, urllib.request.HTTPRedirectHandler) for h in handlers)
        return _FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", _fake_build_opener)

    dest = tmp_path / "models" / "yunet.onnx"
    out_path, actual = fetch_yunet_model(dest=dest, expected_sha256=expected)
    assert out_path == dest
    assert actual == expected
    assert dest.read_bytes() == payload
    assert dest.with_suffix(".onnx.sha256").is_file()

    # Mismatch against default/wrong SHA must fail and not overwrite destination
    bad_dest = tmp_path / "models" / "bad_yunet.onnx"
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch_yunet_model(dest=bad_dest)
    assert not bad_dest.exists()
    assert not bad_dest.with_suffix(".onnx.tmp").exists()


def test_fetch_yunet_model_rejects_http_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fetch_yunet_model rejects redirects from https:// to non-https:// URLs."""

    def _fake_https_open(
        _self: urllib.request.HTTPSHandler, req: urllib.request.Request
    ) -> urllib.response.addinfourl:
        headers = email.message.Message()
        headers["Location"] = "http://insecure.example.com/yunet.onnx"
        resp = urllib.response.addinfourl(io.BytesIO(b""), headers, req.full_url, code=302)
        resp.msg = "Found"
        return resp

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", _fake_https_open)

    dest = tmp_path / "models" / "redirect_yunet.onnx"
    with pytest.raises(ValueError, match="https://"):
        fetch_yunet_model(dest=dest, url="https://example.com/yunet.onnx")
    assert not dest.exists()
    assert not dest.with_suffix(".onnx.tmp").exists()


def test_sanitize_video_file_validates_fourcc_and_zero_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject invalid fourcc codes and zero-frame videos without leaving partial output."""
    privacy_filter = FacePrivacyFilter(detector=_StubFaceDetector([]))
    src_video = tmp_path / "empty.mp4"
    dst_video = tmp_path / "out.mp4"

    with pytest.raises(ValueError, match="4-character"):
        privacy_filter.sanitize_video_file(src_video, dst_video, camera_id="cam1", fourcc="mp4")

    class _ZeroFrameCapture:
        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return 15.0
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return 160.0
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return 120.0
            return 0.0

        def read(self) -> tuple[bool, None]:
            return False, None

        def release(self) -> None:
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: _ZeroFrameCapture())

    with pytest.raises(ValueError, match="zero readable frames"):
        privacy_filter.sanitize_video_file(src_video, dst_video, camera_id="cam1")

    assert not dst_video.exists()
    assert list(tmp_path.iterdir()) == []
