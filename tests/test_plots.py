"""Offline synthetic unit tests for detection evaluation and residual plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from src.evaluation.detection_eval import (
    BoxXYXY,
    GroundTruthImage,
    ImagePrediction,
    PredictedBox,
    evaluate_detections,
    run_goldman_sweep,
)
from src.evaluation.plots import (
    DetectionGridSample,
    plot_count_residuals,
    plot_detection_grid,
    plot_goldman_tradeoff,
)

PNG_MAGIC = b"\x89PNG"


def test_plots_write_valid_png_headers(tmp_path: Path) -> None:
    """Save Goldman curve, residual histogram, and 2-panel 64x64x3 grid PNGs."""
    gt_boxes = [
        BoxXYXY(x1=5.0, y1=5.0, x2=25.0, y2=25.0),
        BoxXYXY(x1=32.0, y1=32.0, x2=55.0, y2=55.0),
    ]
    pred_boxes = [
        PredictedBox(x1=5.0, y1=5.0, x2=25.0, y2=25.0, score=0.92, class_id=0),
        PredictedBox(x1=30.0, y1=30.0, x2=56.0, y2=56.0, score=0.40, class_id=0),
        PredictedBox(x1=10.0, y1=40.0, x2=24.0, y2=58.0, score=0.18, class_id=0),
    ]
    gts = [
        GroundTruthImage(image_id="img_a", width=64, height=64, boxes=gt_boxes),
        GroundTruthImage(image_id="img_b", width=64, height=64, boxes=gt_boxes[:1]),
    ]
    preds = [
        ImagePrediction(image_id="img_a", boxes=pred_boxes),
        ImagePrediction(image_id="img_b", boxes=pred_boxes[:1]),
    ]

    sweep = run_goldman_sweep(
        gts,
        preds,
        conf_thresholds=[0.15, 0.25, 0.50],
        iou_thresholds=[0.70],
    )
    _, records = evaluate_detections(gts, preds, conf_threshold=0.25, iou_threshold=0.70)

    goldman_png = tmp_path / "goldman.png"
    residual_png = tmp_path / "residuals.png"
    grid_png = tmp_path / "grid.png"

    fig_goldman = plot_goldman_tradeoff(sweep, output_path=goldman_png)
    fig_residual = plot_count_residuals(records, output_path=residual_png)

    rng = np.random.default_rng(7)
    samples = [
        DetectionGridSample(
            image_rgb=rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8),
            image_id="img_a",
            gt_boxes=gt_boxes,
            pred_boxes=pred_boxes,
        ),
        DetectionGridSample(
            image_rgb=rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8),
            image_id="img_b",
            gt_boxes=gt_boxes[:1],
            pred_boxes=pred_boxes[:1],
        ),
    ]
    fig_grid = plot_detection_grid(samples, max_cols=2, conf_threshold=0.25, output_path=grid_png)

    for fig, path in (
        (fig_goldman, goldman_png),
        (fig_residual, residual_png),
        (fig_grid, grid_png),
    ):
        assert isinstance(fig, Figure)
        assert path.is_file()
        raw = path.read_bytes()
        assert len(raw) > 100
        assert raw.startswith(PNG_MAGIC)


def test_plots_handle_empty_inputs(tmp_path: Path) -> None:
    """Empty count records and empty detection sample grids render valid PNG figures."""
    empty_res_png = tmp_path / "empty_residuals.png"
    empty_grid_png = tmp_path / "empty_grid.png"

    fig_res = plot_count_residuals([], output_path=empty_res_png)
    fig_grid = plot_detection_grid([], output_path=empty_grid_png)

    for fig, path in ((fig_res, empty_res_png), (fig_grid, empty_grid_png)):
        assert isinstance(fig, Figure)
        assert path.is_file()
        raw = path.read_bytes()
        assert len(raw) > 100
        assert raw.startswith(PNG_MAGIC)
