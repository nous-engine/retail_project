"""Stage 0 Edge Privacy Filter (India DPDP Rules 2025).

Performs in-RAM OpenCV YuNet face detection, irreversible Gaussian face
blurring, and EXIF metadata stripping prior to any disk write or external call.
Supports both single shelf images and aisle pan videos.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import shutil
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

YUNET_DEFAULT_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_DEFAULT_FILENAME = "face_detection_yunet_2023mar.onnx"
DEFAULT_YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

BGRImage = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class FaceBox:
    """Detected face bounding box in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    score: float


@dataclass(frozen=True, slots=True)
class PrivacyReport:
    """Audit summary for a sanitized image."""

    source_path: str
    output_path: str
    faces_blurred: int
    width: int
    height: int
    exif_stripped: bool


@dataclass(frozen=True, slots=True)
class VideoPrivacyReport:
    """Audit summary for a sanitized video stream."""

    camera_id: str
    source_path: str
    output_path: str
    frames_processed: int
    frames_with_faces: int
    total_face_detections: int
    fps: float


class FaceDetectorProtocol(Protocol):
    """Minimal detector interface enabling deterministic offline unit testing."""

    def detect(self, frame_bgr: BGRImage) -> list[FaceBox]:
        """Return detected faces for a single BGR image frame."""


class OpenCVYuNetDetector:
    """OpenCV FaceDetectorYN wrapper for face_detection_yunet_2023mar.onnx."""

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"YuNet ONNX model not found at {model_path}. "
                "Run `python -m src.data.privacy fetch-model` first."
            )
        self.model_path = model_path
        self._detector = cv2.FaceDetectorYN.create(
            model=str(model_path),
            config="",
            input_size=(320, 320),
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k,
        )

    def detect(self, frame_bgr: BGRImage) -> list[FaceBox]:
        """Detect faces in a BGR numpy array."""
        height, width = frame_bgr.shape[:2]
        if width <= 0 or height <= 0:
            return []
        self._detector.setInputSize((width, height))
        _, raw_faces = self._detector.detect(frame_bgr)
        if raw_faces is None:
            return []

        boxes: list[FaceBox] = []
        for row in raw_faces:
            x = int(round(float(row[0])))
            y = int(round(float(row[1])))
            w = int(round(float(row[2])))
            h = int(round(float(row[3])))
            score = float(row[14]) if len(row) > 14 else 1.0
            if w > 0 and h > 0:
                boxes.append(FaceBox(x=x, y=y, width=w, height=h, score=score))
        return boxes


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects that leave the https:// scheme."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError(
                f"Only https:// redirect targets are permitted for fetch_yunet_model, got: {newurl!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_yunet_model(
    dest: Path,
    url: str = YUNET_DEFAULT_URL,
    expected_sha256: str | None = DEFAULT_YUNET_SHA256,
    force: bool = False,
    timeout: float = 60.0,
) -> tuple[Path, str]:
    """Download and verify the OpenCV YuNet ONNX face detection model atomically."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs are permitted for fetch_yunet_model, got: {url!r}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        actual = compute_sha256(dest)
        if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"Checksum mismatch for existing {dest}: expected {expected_sha256}, got {actual}"
            )
        return dest, actual

    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with opener.open(url, timeout=timeout) as resp, tmp_path.open("wb") as out_fh:
            shutil.copyfileobj(resp, out_fh)
        actual = compute_sha256(tmp_path)
        if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"Downloaded YuNet checksum mismatch: expected {expected_sha256}, got {actual}"
            )
        tmp_path.replace(dest)
        sidecar = dest.with_suffix(dest.suffix + ".sha256")
        sidecar.write_text(f"{actual}  {dest.name}\n", encoding="utf-8")
        return dest, actual
    finally:
        tmp_path.unlink(missing_ok=True)


def strip_exif_and_decode(raw_bytes: bytes) -> BGRImage:
    """Decode raw image bytes in RAM, apply EXIF orientation, and drop all metadata."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb_img = transposed.convert("RGB")
        rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    bgr_array: BGRImage = np.asarray(cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR), dtype=np.uint8)
    return bgr_array


def encode_clean_image_bytes(
    frame_bgr: BGRImage,
    image_format: str = "JPEG",
    quality: int = 95,
) -> bytes:
    """Encode a BGR image into metadata-free bytes in RAM (zero EXIF/ICC tags)."""
    rgb_array = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_array, mode="RGB")
    buf = io.BytesIO()
    fmt = image_format.upper()
    if fmt in {"JPG", "JPEG"}:
        pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    else:
        pil_img.save(buf, format=fmt)
    return buf.getvalue()


def _odd_kernel_size(box_dim: int, ratio: float, min_kernel: int) -> int:
    """Compute an odd Gaussian kernel size >= min_kernel scaled to face size."""
    raw = max(min_kernel, int(round(box_dim * ratio)))
    return raw if raw % 2 == 1 else raw + 1


class FacePrivacyFilter:
    """In-RAM Stage 0 privacy filter applying irreversible Gaussian face blur & EXIF strip."""

    def __init__(
        self,
        detector: FaceDetectorProtocol,
        blur_kernel_ratio: float = 0.45,
        min_blur_kernel: int = 31,
        expand_ratio: float = 0.15,
        blur_passes: int = 2,
    ) -> None:
        if blur_kernel_ratio <= 0:
            raise ValueError("blur_kernel_ratio must be > 0")
        if min_blur_kernel < 3 or min_blur_kernel % 2 == 0:
            raise ValueError("min_blur_kernel must be an odd integer >= 3")
        if expand_ratio < 0:
            raise ValueError("expand_ratio must be >= 0")
        if blur_passes < 1:
            raise ValueError("blur_passes must be >= 1")

        self.detector = detector
        self.blur_kernel_ratio = blur_kernel_ratio
        self.min_blur_kernel = min_blur_kernel
        self.expand_ratio = expand_ratio
        self.blur_passes = blur_passes

    @classmethod
    def from_onnx(
        cls,
        model_path: Path,
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
    ) -> FacePrivacyFilter:
        """Instantiate filter backed by OpenCV YuNet ONNX weights."""
        detector = OpenCVYuNetDetector(
            model_path=model_path,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
        )
        return cls(detector=detector)

    def blur_faces_in_ram(self, frame_bgr: BGRImage) -> tuple[BGRImage, list[FaceBox]]:
        """Detect faces and apply irreversible Gaussian blur to a copy of the frame in RAM."""
        faces = self.detector.detect(frame_bgr)
        sanitized: BGRImage = frame_bgr.copy()
        img_h, img_w = sanitized.shape[:2]

        for face in faces:
            pad_x = int(round(face.width * self.expand_ratio))
            pad_y = int(round(face.height * self.expand_ratio))
            x1 = max(0, face.x - pad_x)
            y1 = max(0, face.y - pad_y)
            x2 = min(img_w, face.x + face.width + pad_x)
            y2 = min(img_h, face.y + face.height + pad_y)
            if x2 <= x1 or y2 <= y1:
                continue

            roi = sanitized[y1:y2, x1:x2]
            kx = _odd_kernel_size(x2 - x1, self.blur_kernel_ratio, self.min_blur_kernel)
            ky = _odd_kernel_size(y2 - y1, self.blur_kernel_ratio, self.min_blur_kernel)
            blurred = roi
            for _ in range(self.blur_passes):
                blurred = np.asarray(
                    cv2.GaussianBlur(blurred, (kx, ky), sigmaX=0, sigmaY=0),
                    dtype=np.uint8,
                )
            sanitized[y1:y2, x1:x2] = blurred

        return sanitized, faces

    def sanitize_image_bytes(
        self,
        raw_bytes: bytes,
        output_format: str = "JPEG",
        quality: int = 95,
    ) -> tuple[bytes, int, tuple[int, int]]:
        """Strip EXIF, detect and blur faces, and re-encode clean bytes strictly in RAM."""
        bgr_frame = strip_exif_and_decode(raw_bytes)
        sanitized_bgr, faces = self.blur_faces_in_ram(bgr_frame)
        clean_bytes = encode_clean_image_bytes(
            sanitized_bgr,
            image_format=output_format,
            quality=quality,
        )
        height, width = sanitized_bgr.shape[:2]
        return clean_bytes, len(faces), (width, height)

    def sanitize_image_file(
        self,
        src_path: Path,
        dst_path: Path,
        quality: int = 95,
    ) -> PrivacyReport:
        """Read raw image bytes, sanitize completely in RAM, then persist clean bytes."""
        raw_bytes = src_path.read_bytes()
        ext = dst_path.suffix.lower().lstrip(".")
        fmt = "PNG" if ext == "png" else "JPEG"
        clean_bytes, face_count, (width, height) = self.sanitize_image_bytes(
            raw_bytes=raw_bytes,
            output_format=fmt,
            quality=quality,
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(clean_bytes)
        return PrivacyReport(
            source_path=str(src_path),
            output_path=str(dst_path),
            faces_blurred=face_count,
            width=width,
            height=height,
            exif_stripped=True,
        )

    def sanitize_video_file(
        self,
        src_path: Path,
        dst_path: Path,
        camera_id: str,
        fourcc: str = "mp4v",
    ) -> VideoPrivacyReport:
        """Sanitize every frame of a video in RAM before writing the clean video container."""
        if len(fourcc) != 4:
            raise ValueError(f"fourcc must be a 4-character codec string, got {fourcc!r}")

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise OSError(f"Unable to open video file: {src_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            cap.release()
            raise ValueError(f"Invalid video dimensions ({width}x{height}) for {src_path}")

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=dst_path.parent,
            prefix=f".{dst_path.stem}_",
            suffix=dst_path.suffix or ".mp4",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)

        frames_processed = 0
        frames_with_faces = 0
        total_faces = 0
        try:
            writer: cv2.VideoWriter | None = None
            try:
                writer = cv2.VideoWriter(
                    str(tmp_path),
                    cv2.VideoWriter.fourcc(fourcc[0], fourcc[1], fourcc[2], fourcc[3]),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise OSError(f"Unable to open VideoWriter for: {dst_path}")

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    sanitized, faces = self.blur_faces_in_ram(np.asarray(frame, dtype=np.uint8))
                    writer.write(sanitized)
                    frames_processed += 1
                    if faces:
                        frames_with_faces += 1
                        total_faces += len(faces)
            finally:
                cap.release()
                if writer is not None:
                    writer.release()

            if frames_processed == 0:
                raise ValueError(f"Video contained zero readable frames: {src_path}")

            tmp_path.replace(dst_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        return VideoPrivacyReport(
            camera_id=camera_id,
            source_path=str(src_path),
            output_path=str(dst_path),
            frames_processed=frames_processed,
            frames_with_faces=frames_with_faces,
            total_face_detections=total_faces,
            fps=fps,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.privacy",
        description="Stage 0 Edge Privacy Filter (OpenCV YuNet face blur + EXIF stripping).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-model", help="Download and verify YuNet ONNX weights.")
    p_fetch.add_argument(
        "--dest",
        type=Path,
        default=Path("checkpoints") / YUNET_DEFAULT_FILENAME,
        help="Destination path for YuNet ONNX weights.",
    )
    p_fetch.add_argument("--url", type=str, default=YUNET_DEFAULT_URL)
    p_fetch.add_argument("--sha256", type=str, default=DEFAULT_YUNET_SHA256)
    p_fetch.add_argument("--force", action="store_true")

    p_img = sub.add_parser("sanitize-image", help="Blur faces and strip EXIF on a shelf image.")
    p_img.add_argument("--input", type=Path, required=True)
    p_img.add_argument("--output", type=Path, required=True)
    p_img.add_argument(
        "--model",
        type=Path,
        default=Path("checkpoints") / YUNET_DEFAULT_FILENAME,
    )
    p_img.add_argument("--score-threshold", type=float, default=0.60)

    p_vid = sub.add_parser("sanitize-video", help="Blur faces frame-by-frame on a pan video.")
    p_vid.add_argument("--input", type=Path, required=True)
    p_vid.add_argument("--output", type=Path, required=True)
    p_vid.add_argument("--camera-id", type=str, required=True)
    p_vid.add_argument(
        "--model",
        type=Path,
        default=Path("checkpoints") / YUNET_DEFAULT_FILENAME,
    )
    p_vid.add_argument("--score-threshold", type=float, default=0.60)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 0 Edge Privacy Filter."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)

    if args.command == "fetch-model":
        path, digest = fetch_yunet_model(
            dest=args.dest,
            url=args.url,
            expected_sha256=args.sha256,
            force=args.force,
        )
        logger.info("YuNet model ready: %s (sha256=%s)", path, digest)
        return 0

    privacy_filter = FacePrivacyFilter.from_onnx(
        model_path=args.model,
        score_threshold=args.score_threshold,
    )
    if args.command == "sanitize-image":
        report = privacy_filter.sanitize_image_file(args.input, args.output)
        logger.info(
            "Sanitized image %s -> %s (faces_blurred=%d, size=%dx%d)",
            report.source_path,
            report.output_path,
            report.faces_blurred,
            report.width,
            report.height,
        )
        return 0

    if args.command == "sanitize-video":
        vreport = privacy_filter.sanitize_video_file(
            args.input,
            args.output,
            camera_id=args.camera_id,
        )
        logger.info(
            "Sanitized video [%s] %s -> %s (frames=%d, face_frames=%d, total_faces=%d)",
            vreport.camera_id,
            vreport.source_path,
            vreport.output_path,
            vreport.frames_processed,
            vreport.frames_with_faces,
            vreport.total_face_detections,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
