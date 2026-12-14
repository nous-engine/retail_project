"""Static-photo-only tiled inference (SAHI-style) for dense shelf detection.

Implements a zero-extra-dependency deterministic `StaticTileSlicer` using NumPy
and OpenCV/PIL. Tiling is strictly restricted to ``input_mode="static_photo"``
and fails closed with ``ValueError`` when invoked with ``input_mode="video"``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.evaluation.detection_eval import ImagePrediction, PredictedBox

InputMode = Literal["static_photo", "video"]
SourcePolicy = Literal["public_benchmark_exempt", "stage0_sanitized"]
_ALLOWED_SOURCE_POLICIES: frozenset[str] = frozenset(
    {"public_benchmark_exempt", "stage0_sanitized"}
)
TilePredictor = Callable[[NDArray[np.uint8]], Sequence["TileDetection"]]
TileBatchPredictor = Callable[[Sequence[NDArray[np.uint8]]], Sequence[Sequence["TileDetection"]]]


@dataclass(frozen=True, slots=True)
class TileWindow:
    """Axis-aligned pixel crop window ``(x1, y1, x2, y2)`` inside a full image."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        """Return tile window width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Return tile window height in pixels."""
        return self.y2 - self.y1


@dataclass(frozen=True, slots=True)
class TileDetection:
    """Single detection box in pixel xyxy coordinates with score and class_id."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0


def assert_static_photo_mode(input_mode: InputMode) -> None:
    """Enforce the hard invariant that tiling never runs on pan video."""
    if input_mode == "video":
        raise ValueError(
            "Static-photo tiling is forbidden when input_mode='video' "
            "(SAHI/tiling is restricted to static_photo shelf captures only)."
        )
    if input_mode != "static_photo":
        raise ValueError(f"Unsupported input_mode for tiling: {input_mode!r}")


def _axis_windows(length: int, tile_dim: int, overlap_ratio: float) -> list[tuple[int, int]]:
    """Compute boundary-clamped 1D slice intervals covering ``[0, length]``."""
    if length <= 0:
        raise ValueError(f"Image dimension must be > 0, got {length}")
    if tile_dim <= 0:
        raise ValueError(f"tile_dim must be > 0, got {tile_dim}")
    if not (0.0 <= overlap_ratio < 0.95):
        raise ValueError(f"overlap_ratio must be in [0.0, 0.95), got {overlap_ratio}")

    if length <= tile_dim:
        return [(0, length)]

    stride = max(1, int(tile_dim * (1.0 - overlap_ratio)))
    windows: list[tuple[int, int]] = []
    pos = 0
    while pos + tile_dim < length:
        windows.append((pos, pos + tile_dim))
        pos += stride

    tail = (length - tile_dim, length)
    if not windows or windows[-1] != tail:
        windows.append(tail)
    return windows


def generate_tile_windows(
    image_width: int,
    image_height: int,
    *,
    tile_size: tuple[int, int] = (640, 640),
    overlap_ratio: float = 0.2,
    input_mode: InputMode = "static_photo",
) -> list[TileWindow]:
    """Generate boundary-clamped row-major tile windows covering ``(W, H)``."""
    assert_static_photo_mode(input_mode)
    tile_w, tile_h = tile_size
    xs = _axis_windows(image_width, tile_w, overlap_ratio)
    ys = _axis_windows(image_height, tile_h, overlap_ratio)
    return [TileWindow(x1=x1, y1=y1, x2=x2, y2=y2) for y1, y2 in ys for x1, x2 in xs]


def _greedy_nms_single_class(
    boxes: Sequence[TileDetection],
    merge_iou: float,
) -> list[TileDetection]:
    if not boxes:
        return []

    ordered = sorted(boxes, key=lambda b: (-b.score, b.x1, b.y1, b.x2, b.y2))
    coords = np.asarray([[b.x1, b.y1, b.x2, b.y2] for b in ordered], dtype=np.float64)
    x1 = coords[:, 0]
    y1 = coords[:, 1]
    x2 = coords[:, 2]
    y2 = coords[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    remaining = np.arange(len(ordered), dtype=np.int64)
    keep: list[int] = []
    while remaining.size > 0:
        idx = int(remaining[0])
        keep.append(idx)
        if remaining.size == 1:
            break

        rest = remaining[1:]
        inter_x1 = np.maximum(x1[idx], x1[rest])
        inter_y1 = np.maximum(y1[idx], y1[rest])
        inter_x2 = np.minimum(x2[idx], x2[rest])
        inter_y2 = np.minimum(y2[idx], y2[rest])

        inter_w = np.maximum(0.0, inter_x2 - inter_x1)
        inter_h = np.maximum(0.0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        union = areas[idx] + areas[rest] - inter
        ious = np.where(union > 0.0, inter / union, 0.0)
        remaining = rest[ious <= merge_iou]

    return [ordered[i] for i in keep]


def merge_tile_detections_nms(
    detections: Sequence[TileDetection],
    *,
    merge_iou: float = 0.5,
    max_det: int = 1000,
) -> list[TileDetection]:
    """Run deterministic per-class greedy IoU NMS, sort by score desc, and cap at max_det."""
    if not (0.0 <= merge_iou <= 1.0):
        raise ValueError(f"merge_iou must be in [0.0, 1.0], got {merge_iou}")
    if max_det < 1:
        raise ValueError(f"max_det must be >= 1, got {max_det}")
    if not detections:
        return []

    by_class: dict[int, list[TileDetection]] = defaultdict(list)
    for det in detections:
        by_class[det.class_id].append(det)

    merged: list[TileDetection] = []
    for class_id in sorted(by_class):
        merged.extend(_greedy_nms_single_class(by_class[class_id], merge_iou=merge_iou))

    merged.sort(key=lambda b: (-b.score, b.class_id, b.x1, b.y1, b.x2, b.y2))
    return merged[:max_det]


def load_static_image_bgr(
    image_path: Path,
    *,
    source_policy: SourcePolicy = "public_benchmark_exempt",
) -> NDArray[np.uint8]:
    """Load an image file into a contiguous uint8 BGR array.

    Precondition: Public SKU-110K evaluation is exempt from Stage 0 privacy;
    any future live store photo caller must pass Stage-0-sanitized images from
    ``src.data.privacy.FacePrivacyFilter``.
    """
    if source_policy not in _ALLOWED_SOURCE_POLICIES:
        raise ValueError(
            f"Unsupported source_policy={source_policy!r} for load_static_image_bgr; "
            "live or raw store media must first pass Stage-0 sanitization via "
            "src.data.privacy.FacePrivacyFilter "
            "(allowed: 'public_benchmark_exempt', 'stage0_sanitized')."
        )
    if not image_path.is_file():
        raise FileNotFoundError(f"Static shelf image not found: {image_path}")
    decoded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if decoded is not None and decoded.size > 0:
        return np.ascontiguousarray(decoded, dtype=np.uint8)
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(bgr, dtype=np.uint8)


class StaticTileSlicer:
    """Deterministic static-photo tiled detector wrapper using NumPy + OpenCV."""

    def __init__(
        self,
        *,
        tile_size: tuple[int, int] = (640, 640),
        overlap_ratio: float = 0.2,
        merge_iou: float = 0.5,
        max_det: int = 1000,
    ) -> None:
        if len(tile_size) != 2 or tile_size[0] <= 0 or tile_size[1] <= 0:
            raise ValueError(f"tile_size must be a positive (w, h) tuple, got {tile_size!r}")
        if not (0.0 <= overlap_ratio < 0.95):
            raise ValueError(f"overlap_ratio must be in [0.0, 0.95), got {overlap_ratio}")
        if not (0.0 <= merge_iou <= 1.0):
            raise ValueError(f"merge_iou must be in [0.0, 1.0], got {merge_iou}")
        if max_det < 1:
            raise ValueError(f"max_det must be >= 1, got {max_det}")

        self.tile_size = (int(tile_size[0]), int(tile_size[1]))
        self.overlap_ratio = float(overlap_ratio)
        self.merge_iou = float(merge_iou)
        self.max_det = int(max_det)

    def build_windows(
        self,
        image_width: int,
        image_height: int,
        *,
        input_mode: InputMode = "static_photo",
    ) -> list[TileWindow]:
        """Compute tile windows for an image of shape ``(W, H)``."""
        return generate_tile_windows(
            image_width,
            image_height,
            tile_size=self.tile_size,
            overlap_ratio=self.overlap_ratio,
            input_mode=input_mode,
        )

    def _remap_and_clamp(
        self,
        window: TileWindow,
        local_dets: Sequence[TileDetection],
        image_width: int,
        image_height: int,
    ) -> list[TileDetection]:
        remapped: list[TileDetection] = []
        max_w = float(image_width)
        max_h = float(image_height)
        for det in local_dets:
            vals = (det.x1, det.y1, det.x2, det.y2, det.score)
            if not all(math.isfinite(v) for v in vals):
                continue
            gx1 = max(0.0, min(max_w, float(det.x1) + float(window.x1)))
            gy1 = max(0.0, min(max_h, float(det.y1) + float(window.y1)))
            gx2 = max(0.0, min(max_w, float(det.x2) + float(window.x1)))
            gy2 = max(0.0, min(max_h, float(det.y2) + float(window.y1)))
            if gx2 <= gx1 or gy2 <= gy1:
                continue
            score = max(0.0, min(1.0, float(det.score)))
            remapped.append(
                TileDetection(
                    x1=gx1,
                    y1=gy1,
                    x2=gx2,
                    y2=gy2,
                    score=score,
                    class_id=int(det.class_id),
                )
            )
        return remapped

    def predict(
        self,
        image: NDArray[np.uint8],
        *,
        tile_predictor: TilePredictor | None = None,
        tile_batch_predictor: TileBatchPredictor | None = None,
        batch_size: int = 8,
        input_mode: InputMode = "static_photo",
    ) -> list[TileDetection]:
        """Slice a static photo, run predictor on tiles, remap coordinates, and merge."""
        assert_static_photo_mode(input_mode)
        if tile_predictor is None and tile_batch_predictor is None:
            raise ValueError("Provide either tile_predictor or tile_batch_predictor")
        if image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
            raise ValueError(f"Expected non-empty HxW[xC] image array, got shape {image.shape}")

        height, width = int(image.shape[0]), int(image.shape[1])
        windows = self.build_windows(width, height, input_mode=input_mode)
        crops = [np.ascontiguousarray(image[w.y1 : w.y2, w.x1 : w.x2]) for w in windows]

        raw_global: list[TileDetection] = []
        if tile_batch_predictor is not None:
            chunk = max(1, batch_size)
            for start in range(0, len(crops), chunk):
                batch_crops = crops[start : start + chunk]
                batch_windows = windows[start : start + chunk]
                batch_dets = tile_batch_predictor(batch_crops)
                if len(batch_dets) != len(batch_crops):
                    raise RuntimeError(
                        f"tile_batch_predictor returned {len(batch_dets)} items "
                        f"for {len(batch_crops)} tiles"
                    )
                for window, local_dets in zip(batch_windows, batch_dets, strict=True):
                    raw_global.extend(self._remap_and_clamp(window, local_dets, width, height))
        else:
            assert tile_predictor is not None
            for window, crop in zip(windows, crops, strict=True):
                local_dets = tile_predictor(crop)
                raw_global.extend(self._remap_and_clamp(window, local_dets, width, height))

        return merge_tile_detections_nms(
            raw_global,
            merge_iou=self.merge_iou,
            max_det=self.max_det,
        )


def detections_to_predicted_boxes(detections: Sequence[TileDetection]) -> list[PredictedBox]:
    """Convert SKU-110K TileDetection objects (class_id=0) into PredictedBox models."""
    return [
        PredictedBox(
            x1=d.x1,
            y1=d.y1,
            x2=d.x2,
            y2=d.y2,
            score=d.score,
            class_id=d.class_id,
        )
        for d in detections
    ]


def export_yolo_predictions_dir(
    predictions: Sequence[ImagePrediction],
    image_sizes: Mapping[str, tuple[int, int]],
    output_dir: Path,
    *,
    conf_floor: float = 0.0,
) -> Path:
    """Export standard 6-field YOLO prediction .txt files (cls cx cy w h conf)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_by_id = {p.image_id: p for p in predictions}
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    for image_id in sorted(image_sizes):
        width, height = image_sizes[image_id]
        name = Path(image_id).name
        suffix = Path(name).suffix
        stem = name[: -len(suffix)] if suffix.lower() in image_suffixes else name
        out_txt = output_dir / f"{stem}.txt"

        pred = pred_by_id.get(image_id)
        lines: list[str] = []
        if pred is not None:
            for box in pred.boxes:
                if box.score < conf_floor:
                    continue
                x1 = max(0.0, min(float(width), box.x1))
                y1 = max(0.0, min(float(height), box.y1))
                x2 = max(0.0, min(float(width), box.x2))
                y2 = max(0.0, min(float(height), box.y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                xc = min(1.0, max(0.0, ((x1 + x2) / 2.0) / float(width)))
                yc = min(1.0, max(0.0, ((y1 + y2) / 2.0) / float(height)))
                bw = min(1.0, max(0.0, (x2 - x1) / float(width)))
                bh = min(1.0, max(0.0, (y2 - y1) / float(height)))
                bw_str = f"{bw:.6f}"
                bh_str = f"{bh:.6f}"
                if bw <= 0.0 or bh <= 0.0 or bw_str == "0.000000" or bh_str == "0.000000":
                    continue
                lines.append(f"{box.class_id} {xc:.6f} {yc:.6f} {bw_str} {bh_str} {box.score:.6f}")

        content = ("\n".join(lines) + "\n") if lines else ""
        out_txt.write_text(content, encoding="utf-8")

    return output_dir
