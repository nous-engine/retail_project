"""Unit tests for static-photo-only shelf tiling (StaticTileSlicer)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from pydantic import ValidationError
from src.inference.tiling import (
    StaticTileSlicer,
    TileDetection,
    TileWindow,
    detections_to_predicted_boxes,
    generate_tile_windows,
    load_static_image_bgr,
)


def test_tile_window_coverage_standard_clamped_and_small() -> None:
    """Cover 1000x800, boundary-clamped 1280x960, and <640px single-tile images."""
    windows_std = generate_tile_windows(1000, 800, tile_size=(640, 640), overlap_ratio=0.2)
    assert windows_std == [
        TileWindow(0, 0, 640, 640),
        TileWindow(360, 0, 1000, 640),
        TileWindow(0, 160, 640, 800),
        TileWindow(360, 160, 1000, 800),
    ]
    for win in windows_std:
        assert win.width == 640
        assert win.height == 640

    windows_1280 = generate_tile_windows(1280, 960, tile_size=(640, 640), overlap_ratio=0.2)
    assert windows_1280[0] == TileWindow(0, 0, 640, 640)
    assert windows_1280[1] == TileWindow(512, 0, 1152, 640)
    assert windows_1280[2] == TileWindow(640, 0, 1280, 640)
    assert windows_1280[-1] == TileWindow(640, 320, 1280, 960)

    # Image smaller than tile_size produces exactly 1 clamped tile
    windows_small = generate_tile_windows(400, 300, tile_size=(640, 640), overlap_ratio=0.2)
    assert windows_small == [TileWindow(0, 0, 400, 300)]


def test_tiling_remaps_offsets_suppresses_duplicates_and_caps_max_det() -> None:
    """Verify coordinate remapping, per-class greedy IoU NMS, and max_det cap."""
    image = np.zeros((800, 1000, 3), dtype=np.uint8)
    slicer = StaticTileSlicer(
        tile_size=(640, 640),
        overlap_ratio=0.2,
        merge_iou=0.5,
        max_det=3,
    )

    call_idx = 0

    def _mock_predictor(tile: NDArray[np.uint8]) -> list[TileDetection]:
        nonlocal call_idx
        assert tile.shape == (640, 640, 3)
        idx = call_idx
        call_idx += 1
        if idx == 0:  # window (0, 0, 640, 640)
            return [
                # Overlap region box around global x=400..460, y=50..110 (score 0.92)
                TileDetection(x1=400.0, y1=50.0, x2=460.0, y2=110.0, score=0.92, class_id=0),
                # Distinct box in class 0
                TileDetection(x1=20.0, y1=20.0, x2=60.0, y2=60.0, score=0.70, class_id=0),
                # Distinct class 1 box at same location as class 0 must NOT be suppressed by class 0
                TileDetection(x1=400.0, y1=50.0, x2=460.0, y2=110.0, score=0.85, class_id=1),
            ]
        if idx == 1:  # window (360, 0, 1000, 640) -> local x=40..100 maps to global x=400..460
            return [
                # Duplicate of global (400, 50, 460, 110) with lower score -> must be suppressed
                TileDetection(x1=42.0, y1=51.0, x2=101.0, y2=110.0, score=0.80, class_id=0),
                # Out-of-tile-right box clamped to full image width 1000
                TileDetection(x1=610.0, y1=100.0, x2=660.0, y2=150.0, score=0.88, class_id=0),
            ]
        if idx == 2:  # window (0, 160, 640, 800)
            return [
                # Global y = 160 + 500 = 660..700
                TileDetection(x1=100.0, y1=500.0, x2=140.0, y2=540.0, score=0.60, class_id=0),
            ]
        return []

    results = slicer.predict(image, tile_predictor=_mock_predictor, input_mode="static_photo")
    assert call_idx == 4
    # 5 unique survivors before cap -> capped at max_det=3 sorted by score descending
    assert len(results) == 3
    assert [r.score for r in results] == pytest.approx([0.92, 0.88, 0.85])
    # First box is class 0 overlap survivor at (400, 50, 460, 110)
    assert (results[0].x1, results[0].y1, results[0].x2, results[0].y2) == pytest.approx(
        (400.0, 50.0, 460.0, 110.0)
    )
    # Second box remapped (+360, +0) and clamped to W=1000
    assert (results[1].x1, results[1].y1, results[1].x2, results[1].y2) == pytest.approx(
        (970.0, 100.0, 1000.0, 150.0)
    )
    # Third box is class 1 survivor (per-class NMS preserved it)
    assert results[2].class_id == 1


def test_tiling_rejects_video_input_mode() -> None:
    """Static-photo invariant raises ValueError when input_mode='video'."""
    with pytest.raises(ValueError, match="video"):
        generate_tile_windows(1280, 720, input_mode="video")

    slicer = StaticTileSlicer()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="video"):
        slicer.predict(image, tile_predictor=lambda _: [], input_mode="video")


def test_detections_to_predicted_boxes_rejects_non_zero_class_id() -> None:
    """SKU-110K 1-class converter rejects non-zero class_id values."""
    valid = detections_to_predicted_boxes(
        [TileDetection(x1=1.0, y1=2.0, x2=10.0, y2=20.0, score=0.85, class_id=0)]
    )
    assert len(valid) == 1
    assert valid[0].class_id == 0

    with pytest.raises(ValidationError, match="1-class taxonomy"):
        detections_to_predicted_boxes(
            [TileDetection(x1=1.0, y1=2.0, x2=10.0, y2=20.0, score=0.85, class_id=1)]
        )


def test_load_static_image_bgr_enforces_stage0_source_policy(tmp_path: Path) -> None:
    """load_static_image_bgr requires source_policy and rejects unsupported policies."""
    img_path = tmp_path / "shelf.jpg"
    Image.new("RGB", (32, 32), color=(128, 128, 128)).save(img_path)

    with pytest.raises(TypeError, match="source_policy"):
        cast(Any, load_static_image_bgr)(img_path)

    loaded_exempt = load_static_image_bgr(img_path, source_policy="public_benchmark_exempt")
    assert loaded_exempt.shape == (32, 32, 3)

    loaded_sanitized = load_static_image_bgr(img_path, source_policy="stage0_sanitized")
    assert loaded_sanitized.shape == (32, 32, 3)

    with pytest.raises(ValueError, match="FacePrivacyFilter"):
        load_static_image_bgr(img_path, source_policy=cast(Any, "raw_store_media"))
