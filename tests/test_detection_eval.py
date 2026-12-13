"""Offline synthetic unit tests for dense shelf detection evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from src.evaluation.detection_eval import (
    BoxXYXY,
    EvalManifest,
    GroundTruthImage,
    ImagePrediction,
    PredictedBox,
    apply_nms,
    compute_iou_matrix,
    evaluate_detections,
    load_yolo_labels_dir,
    load_yolo_predictions_dir,
    run_goldman_sweep,
    write_eval_manifest,
)


def _make_grid_boxes(
    count: int,
    *,
    box_size: float = 20.0,
    stride: float = 25.0,
    cols: int = 25,
) -> list[BoxXYXY]:
    """Generate non-overlapping synthetic boxes on a regular grid."""
    boxes: list[BoxXYXY] = []
    for idx in range(count):
        row = idx // cols
        col = idx % cols
        x1 = 10.0 + col * stride
        y1 = 10.0 + row * stride
        boxes.append(BoxXYXY(x1=x1, y1=y1, x2=x1 + box_size, y2=y1 + box_size))
    return boxes


def _as_preds(boxes: list[BoxXYXY], *, score: float = 0.95) -> list[PredictedBox]:
    return [
        PredictedBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, score=score, class_id=0) for b in boxes
    ]


def test_perfect_match_sanity() -> None:
    """Perfect predictions yield mAP@50=1.0, mAP@50:95=1.0, MAE=0.0, exact_rate=1.0."""
    boxes = _make_grid_boxes(6, box_size=40.0, stride=50.0, cols=3)
    gts = [GroundTruthImage(image_id="img_1", width=640, height=480, boxes=boxes)]
    preds = [ImagePrediction(image_id="img_1", boxes=_as_preds(boxes, score=0.9))]

    metrics, records = evaluate_detections(
        gts,
        preds,
        conf_threshold=0.25,
        iou_threshold=0.70,
        max_det=1000,
    )
    assert metrics.map50 == pytest.approx(1.0)
    assert metrics.map50_95 == pytest.approx(1.0)
    assert metrics.precision_at_conf == pytest.approx(1.0)
    assert metrics.recall_at_conf == pytest.approx(1.0)
    assert metrics.count.mae == pytest.approx(0.0)
    assert metrics.count.rmse == pytest.approx(0.0)
    assert metrics.count.signed_bias == pytest.approx(0.0)
    assert metrics.count.exact_count_rate == pytest.approx(1.0)
    assert len(records) == 1
    assert records[0].residual == 0
    assert records[0].stratum == "lt_150"


def test_scale_bucket_boundaries_and_empty_buckets() -> None:
    """Verify small (<32^2), medium (32^2..96^2), and large (>=96^2) AP buckets."""
    small = BoxXYXY(x1=0.0, y1=0.0, x2=30.0, y2=30.0)  # area = 900 < 1024
    medium = BoxXYXY(x1=50.0, y1=0.0, x2=82.0, y2=32.0)  # area = 1024 == 32^2
    large = BoxXYXY(x1=150.0, y1=0.0, x2=246.0, y2=96.0)  # area = 9216 == 96^2

    gts = [
        GroundTruthImage(
            image_id="all_scales",
            width=400,
            height=200,
            boxes=[small, medium, large],
        )
    ]
    preds = [
        ImagePrediction(
            image_id="all_scales",
            boxes=_as_preds([small, medium, large], score=0.92),
        )
    ]
    metrics_all, _ = evaluate_detections(gts, preds, conf_threshold=0.25)
    assert metrics_all.ap_small == pytest.approx(1.0)
    assert metrics_all.ap_medium == pytest.approx(1.0)
    assert metrics_all.ap_large == pytest.approx(1.0)

    # Only small box present -> medium and large return None
    gts_small = [GroundTruthImage(image_id="small_only", width=200, height=200, boxes=[small])]
    preds_small = [ImagePrediction(image_id="small_only", boxes=_as_preds([small], score=0.9))]
    metrics_small, _ = evaluate_detections(gts_small, preds_small, conf_threshold=0.25)
    assert metrics_small.ap_small == pytest.approx(1.0)
    assert metrics_small.ap_medium is None
    assert metrics_small.ap_large is None


def test_empty_predictions_and_empty_gt_and_alignment_errors() -> None:
    """Handle empty prediction/GT arrays cleanly and reject bad image_ids."""
    empty = np.zeros((0, 4), dtype=np.float64)
    box_arr = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float64)
    assert compute_iou_matrix(empty, box_arr).shape == (0, 1)
    assert compute_iou_matrix(box_arr, empty).shape == (1, 0)
    assert compute_iou_matrix(empty, empty).shape == (0, 0)
    assert apply_nms([], iou_threshold=0.5) == []

    gts = [GroundTruthImage(image_id="img_a", width=200, height=200, boxes=[])]
    metrics_empty, _ = evaluate_detections(gts, [], conf_threshold=0.25)
    assert metrics_empty.map50 == pytest.approx(0.0)
    assert metrics_empty.count.mae == pytest.approx(0.0)
    assert metrics_empty.ap_small is None

    with pytest.raises(ValueError, match="Unknown prediction image_id"):
        evaluate_detections(gts, [ImagePrediction(image_id="unknown_img", boxes=[])])

    with pytest.raises(ValueError, match="Duplicate ground-truth image_id"):
        evaluate_detections([gts[0], gts[0]], [])


def test_strict_sku110k_one_class_enforcement() -> None:
    """PredictedBox rejects non-zero class_id and boolean values."""
    with pytest.raises(ValidationError):
        PredictedBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0, score=0.9, class_id=1)

    with pytest.raises(ValidationError):
        PredictedBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0, score=0.9, class_id=False)


def test_max_det_300_vs_1000_truncation_on_dense_shelf() -> None:
    """350-item dense shelf truncates under max_det=300 but stays exact under max_det=1000."""
    boxes = _make_grid_boxes(350, box_size=15.0, stride=20.0, cols=25)
    gts = [GroundTruthImage(image_id="dense_350", width=1000, height=1000, boxes=boxes)]
    preds = [ImagePrediction(image_id="dense_350", boxes=_as_preds(boxes, score=0.9))]

    m_300, rec_300 = evaluate_detections(gts, preds, conf_threshold=0.25, max_det=300)
    assert rec_300[0].pred_count == 300
    assert m_300.count.mae == pytest.approx(50.0)
    assert m_300.count.signed_bias == pytest.approx(-50.0)

    m_1000, rec_1000 = evaluate_detections(gts, preds, conf_threshold=0.25, max_det=1000)
    assert rec_1000[0].pred_count == 350
    assert m_1000.count.mae == pytest.approx(0.0)
    assert m_1000.map50 == pytest.approx(1.0)


def test_density_strata_lt_150_150_300_gt_300() -> None:
    """Verify density strata bucketing across 50, 200, and 350 item shelves."""
    b50 = _make_grid_boxes(50, box_size=12.0, stride=16.0, cols=25)
    b200 = _make_grid_boxes(200, box_size=12.0, stride=16.0, cols=25)
    b350 = _make_grid_boxes(350, box_size=12.0, stride=16.0, cols=25)

    gts = [
        GroundTruthImage(image_id="s_50", width=1000, height=1000, boxes=b50),
        GroundTruthImage(image_id="s_200", width=1000, height=1000, boxes=b200),
        GroundTruthImage(image_id="s_350", width=1000, height=1000, boxes=b350),
    ]
    preds = [
        ImagePrediction(image_id="s_50", boxes=_as_preds(b50)),
        ImagePrediction(image_id="s_200", boxes=_as_preds(b200)),
        ImagePrediction(image_id="s_350", boxes=_as_preds(b350)),
    ]

    metrics, _ = evaluate_detections(gts, preds, conf_threshold=0.25, max_det=1000)
    assert set(metrics.strata) == {"lt_150", "150_300", "gt_300"}
    assert metrics.strata["lt_150"].n_images == 1
    assert metrics.strata["lt_150"].mean_gt_count == pytest.approx(50.0)
    assert metrics.strata["150_300"].n_images == 1
    assert metrics.strata["150_300"].mean_gt_count == pytest.approx(200.0)
    assert metrics.strata["gt_300"].n_images == 1
    assert metrics.strata["gt_300"].mean_gt_count == pytest.approx(350.0)


def test_golden_coco_ap_and_conf_invariance() -> None:
    """Verify exact hand-derived COCO AP and invariance to conf_threshold."""
    gt0 = BoxXYXY(x1=0.0, y1=0.0, x2=100.0, y2=100.0)
    gt1 = BoxXYXY(x1=200.0, y1=0.0, x2=300.0, y2=100.0)
    gts = [GroundTruthImage(image_id="golden", width=600, height=200, boxes=[gt0, gt1])]

    # p0: exact TP (IoU=1.0, score=0.90)
    # p2: pure FP (IoU=0.0, score=0.70)
    # p1: partial TP (IoU=0.60 with gt1 -> TP at 0.50..0.60, FP at 0.65..0.95; score=0.40)
    preds = [
        ImagePrediction(
            image_id="golden",
            boxes=[
                PredictedBox(x1=0.0, y1=0.0, x2=100.0, y2=100.0, score=0.90, class_id=0),
                PredictedBox(x1=400.0, y1=0.0, x2=500.0, y2=100.0, score=0.70, class_id=0),
                PredictedBox(x1=200.0, y1=0.0, x2=260.0, y2=100.0, score=0.40, class_id=0),
            ],
        )
    ]

    expected_map50 = 253.0 / 303.0
    expected_map50_95 = 61.0 / 101.0

    m_low, rec_low = evaluate_detections(gts, preds, conf_threshold=0.10, iou_threshold=0.70)
    m_high, rec_high = evaluate_detections(gts, preds, conf_threshold=0.50, iou_threshold=0.70)

    assert m_low.map50 == pytest.approx(expected_map50, abs=1e-4)
    assert m_low.map50_95 == pytest.approx(expected_map50_95, abs=1e-4)
    assert m_high.map50 == pytest.approx(m_low.map50, abs=1e-12)
    assert m_high.map50_95 == pytest.approx(m_low.map50_95, abs=1e-12)

    assert rec_low[0].pred_count == 3
    assert rec_high[0].pred_count == 2
    assert m_low.count.mae == pytest.approx(1.0)
    assert m_high.count.mae == pytest.approx(0.0)
    assert m_low.recall_at_conf == pytest.approx(1.0)
    assert m_high.recall_at_conf == pytest.approx(0.5)
    assert m_low.precision_at_conf == pytest.approx(2.0 / 3.0)
    assert m_high.precision_at_conf == pytest.approx(0.5)


def test_goldman_ap_vs_mae_paradox_and_pareto_frontier() -> None:
    """Higher NMS IoU retains packed TPs + duplicates (higher AP, worse MAE) alongside conf tuning."""
    # Packed adjacent pair (IoU(gt0, gt1) = 280/520 ~= 0.5385) + 8 isolated GT boxes
    gt_boxes = [
        BoxXYXY(x1=0.0, y1=0.0, x2=20.0, y2=20.0),
        BoxXYXY(x1=6.0, y1=0.0, x2=26.0, y2=20.0),
        *[
            BoxXYXY(x1=100.0 + idx * 30.0, y1=0.0, x2=120.0 + idx * 30.0, y2=20.0)
            for idx in range(8)
        ],
    ]
    pred_boxes = [
        PredictedBox(x1=gt_boxes[0].x1, y1=0.0, x2=gt_boxes[0].x2, y2=20.0, score=0.90, class_id=0),
        PredictedBox(x1=gt_boxes[1].x1, y1=0.0, x2=gt_boxes[1].x2, y2=20.0, score=0.80, class_id=0),
        *[
            PredictedBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, score=0.90, class_id=0)
            for b in gt_boxes[2:]
        ],
        # Duplicate detections (IoU=0.60 with gt0 and gt2): suppressed at iou=0.45, kept at iou=0.70
        PredictedBox(x1=0.0, y1=0.0, x2=12.0, y2=20.0, score=0.65, class_id=0),
        PredictedBox(x1=100.0, y1=0.0, x2=112.0, y2=20.0, score=0.65, class_id=0),
        # Low-confidence isolated FPs: pruned at conf=0.50, inflate MAE at conf=0.20
        *[
            PredictedBox(
                x1=500.0 + idx * 30.0,
                y1=500.0,
                x2=520.0 + idx * 30.0,
                y2=520.0,
                score=0.30,
                class_id=0,
            )
            for idx in range(3)
        ],
    ]

    gts = [GroundTruthImage(image_id="paradox", width=1000, height=1000, boxes=gt_boxes)]
    preds = [ImagePrediction(image_id="paradox", boxes=pred_boxes)]

    sweep = run_goldman_sweep(
        gts,
        preds,
        conf_thresholds=[0.20, 0.50],
        iou_thresholds=[0.45, 0.70],
        max_det=1000,
    )
    assert sweep.best_map50_point.iou_threshold == pytest.approx(0.70)
    assert sweep.best_map50_point.conf_threshold == pytest.approx(0.50)
    assert sweep.best_mae_point.iou_threshold == pytest.approx(0.45)
    assert sweep.best_mae_point.conf_threshold == pytest.approx(0.50)
    assert sweep.best_map50_point != sweep.best_mae_point
    assert sweep.best_map50_point.metrics.map50 > sweep.best_mae_point.metrics.map50
    assert sweep.best_mae_point.metrics.count.mae < sweep.best_map50_point.metrics.count.mae
    assert len(sweep.pareto_frontier) == 2


def test_atomic_manifest_roundtrip_and_yolo_dir_loaders(tmp_path: Path) -> None:
    """Verify YOLO .txt loaders, EvalManifest v2.0.0 immutability, and atomic write round-trip."""
    labels_dir = tmp_path / "labels"
    preds_dir = tmp_path / "preds"
    labels_dir.mkdir()
    preds_dir.mkdir()

    # 100x100 image, box centered at (0.5, 0.5) size (0.2, 0.4) -> (40, 30, 60, 70)
    (labels_dir / "img_1.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    (labels_dir / "img_2.txt").write_text("", encoding="utf-8")
    (preds_dir / "img_1.txt").write_text("0 0.5 0.5 0.2 0.4 0.88\n", encoding="utf-8")

    image_sizes = {"img_1": (100, 100), "img_2": (100, 100)}
    gts = load_yolo_labels_dir(labels_dir, image_sizes)
    preds = load_yolo_predictions_dir(preds_dir, image_sizes)

    assert len(gts) == 2
    assert len(gts[0].boxes) == 1
    assert gts[0].boxes[0].x1 == pytest.approx(40.0)
    assert gts[1].boxes == []
    assert preds[0].boxes[0].score == pytest.approx(0.88)

    sweep = run_goldman_sweep(gts, preds, conf_thresholds=[0.25], iou_thresholds=[0.70])
    metrics, records = evaluate_detections(gts, preds, conf_threshold=0.25, iou_threshold=0.70)
    manifest = EvalManifest(
        run_id="unit_test_run",
        experiment_id="D2",
        created_at_utc="2026-12-13T00:00:00+00:00",
        git_sha="0" * 40,
        split="val",
        split_manifest_sha256="a" * 64,
        model_family="yolo11s.pt",
        hf_artifact_ref=None,
        inference_params={"conf": 0.25, "max_det": 1000},
        headline_metrics=metrics,
        goldman_sweep=sweep,
        per_image_counts=records,
    )
    assert manifest.schema_version == "2.0.0"
    assert manifest.dataset_name == "sku110k"
    with pytest.raises(ValidationError):
        manifest.run_id = "mutated"  # type: ignore[misc]

    out_path = tmp_path / "out" / "manifest.json"
    written = write_eval_manifest(manifest, out_path)
    assert written == out_path
    text = out_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    reloaded = EvalManifest.model_validate_json(text)
    assert reloaded == manifest


def test_yolo_loaders_strict_validation_and_opt_ins(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify strict missing-label, 6-field prediction, float class, and degenerate-box checks."""
    labels_dir = tmp_path / "labels"
    preds_dir = tmp_path / "preds"
    labels_dir.mkdir()
    preds_dir.mkdir()
    image_sizes = {"img_1": (100, 100), "img_2": (100, 100)}

    # Missing label file for img_2 fails by default, passes when allow_missing_labels=True
    (labels_dir / "img_1.txt").write_text("0.0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="img_2"):
        load_yolo_labels_dir(labels_dir, image_sizes)

    caplog.clear()
    with caplog.at_level("WARNING"):
        gts_allowed = load_yolo_labels_dir(labels_dir, image_sizes, allow_missing_labels=True)
    assert len(gts_allowed[0].boxes) == 1
    assert gts_allowed[1].boxes == []
    assert "Missing YOLO label .txt files" in caplog.text

    # 5-field prediction rejected by default, accepted when allow_missing_score=True
    (preds_dir / "img_1.txt").write_text("0.0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"img_1\.txt:1: expected 6 fields"):
        load_yolo_predictions_dir(preds_dir, image_sizes)
    preds_no_score = load_yolo_predictions_dir(preds_dir, image_sizes, allow_missing_score=True)
    assert preds_no_score[0].boxes[0].score == pytest.approx(1.0)
    (preds_dir / "img_1.txt").write_text("0.0 0.5 0.5 0.2 0.4 0.90\n", encoding="utf-8")

    # Non-integer float class_id ("0.5") rejected in both loaders
    (labels_dir / "img_2.txt").write_text("0.5 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"img_2\.txt:1:"):
        load_yolo_labels_dir(labels_dir, image_sizes)

    (preds_dir / "img_2.txt").write_text("0.5 0.5 0.5 0.2 0.2 0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"img_2\.txt:1:"):
        load_yolo_predictions_dir(preds_dir, image_sizes)

    # Degenerate box raises path:line ValueError by default, skips with warning when opted in
    (labels_dir / "img_2.txt").write_text(
        "0 0.5 0.5 0.0 0.2\n0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"img_2\.txt:1:"):
        load_yolo_labels_dir(labels_dir, image_sizes)
    gts_skipped = load_yolo_labels_dir(labels_dir, image_sizes, skip_degenerate=True)
    assert len(gts_skipped[1].boxes) == 1

    (preds_dir / "img_2.txt").write_text(
        "0 1.5 0.5 0.1 0.1 0.8\n0 0.5 0.5 0.2 0.2 0.85\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"img_2\.txt:1:"):
        load_yolo_predictions_dir(preds_dir, image_sizes)
    caplog.clear()
    with caplog.at_level("WARNING"):
        preds_skipped = load_yolo_predictions_dir(preds_dir, image_sizes, skip_degenerate=True)
    assert len(preds_skipped[1].boxes) == 1
    assert "skipping degenerate box" in caplog.text


def test_apply_nms_overlap_suppression_and_tie_order() -> None:
    """Verify greedy NMS suppression, equal-score tie determinism, and max_det cap."""
    b_high = PredictedBox(x1=0.0, y1=0.0, x2=20.0, y2=20.0, score=0.90, class_id=0)
    # IoU with b_high = 320 / 480 ~= 0.6667
    b_overlap = PredictedBox(x1=4.0, y1=0.0, x2=24.0, y2=20.0, score=0.80, class_id=0)
    b_tie_first = PredictedBox(x1=100.0, y1=0.0, x2=120.0, y2=20.0, score=0.75, class_id=0)
    # IoU with b_tie_first = 320 / 480 ~= 0.6667, identical score=0.75
    b_tie_overlap = PredictedBox(x1=104.0, y1=0.0, x2=124.0, y2=20.0, score=0.75, class_id=0)
    b_tie_far = PredictedBox(x1=200.0, y1=0.0, x2=220.0, y2=20.0, score=0.75, class_id=0)

    kept_tight = apply_nms(
        [b_overlap, b_high, b_tie_first, b_tie_overlap, b_tie_far],
        iou_threshold=0.50,
        max_det=1000,
    )
    assert kept_tight == [b_high, b_tie_first, b_tie_far]

    kept_loose = apply_nms(
        [b_overlap, b_high, b_tie_first, b_tie_overlap, b_tie_far],
        iou_threshold=0.70,
        max_det=1000,
    )
    assert kept_loose == [b_high, b_overlap, b_tie_first, b_tie_overlap, b_tie_far]

    kept_capped = apply_nms([b_high, b_tie_first, b_tie_far], iou_threshold=0.50, max_det=2)
    assert kept_capped == [b_high, b_tie_first]


def test_goldman_sweep_24_point_timing_sanity() -> None:
    """24-point Goldman sweep on 25 images x 100 boxes completes cleanly."""
    base_boxes = _make_grid_boxes(100, box_size=15.0, stride=20.0, cols=10)
    gts = [
        GroundTruthImage(image_id=f"shelf_{idx:02d}", width=1000, height=1000, boxes=base_boxes)
        for idx in range(25)
    ]
    preds = [
        ImagePrediction(
            image_id=f"shelf_{idx:02d}",
            boxes=[
                PredictedBox(
                    x1=b.x1 + 0.5,
                    y1=b.y1 + 0.5,
                    x2=b.x2 + 0.5,
                    y2=b.y2 + 0.5,
                    score=0.20 + 0.75 * ((box_idx % 10) / 9.0),
                    class_id=0,
                )
                for box_idx, b in enumerate(base_boxes)
            ],
        )
        for idx in range(25)
    ]

    sweep = run_goldman_sweep(
        gts,
        preds,
        conf_thresholds=[0.15, 0.20, 0.25, 0.30, 0.35, 0.45],
        iou_thresholds=[0.45, 0.55, 0.65, 0.70],
        max_det=1000,
    )
    assert len(sweep.points) == 24


def test_yolo_loaders_reject_nan_before_clamping_and_preserve_dotted_stems(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reject or skip NaN YOLO coords before clamping; preserve dotted stems and reject collisions."""
    labels_dir = tmp_path / "labels"
    preds_dir = tmp_path / "preds"
    labels_dir.mkdir()
    preds_dir.mkdir()

    # Dotted image ID (shelf.v1.jpg -> stem shelf.v1) loads cleanly for both labels & predictions
    dotted_sizes = {"shelf.v1.jpg": (100, 100)}
    (labels_dir / "shelf.v1.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    (preds_dir / "shelf.v1.txt").write_text("0 0.5 0.5 0.2 0.4 0.90\n", encoding="utf-8")

    dotted_gts = load_yolo_labels_dir(labels_dir, dotted_sizes)
    dotted_preds = load_yolo_predictions_dir(preds_dir, dotted_sizes)
    assert dotted_gts[0].image_id == "shelf.v1.jpg"
    assert len(dotted_gts[0].boxes) == 1
    assert dotted_preds[0].image_id == "shelf.v1.jpg"
    assert len(dotted_preds[0].boxes) == 1

    # Duplicate stems (a/shelf.jpg + b/shelf.jpg -> stem 'shelf') raise ValueError in both loaders
    dup_sizes = {"a/shelf.jpg": (100, 100), "b/shelf.jpg": (100, 100)}
    with pytest.raises(ValueError, match="Duplicate YOLO .txt stem"):
        load_yolo_labels_dir(labels_dir, dup_sizes)
    with pytest.raises(ValueError, match="Duplicate YOLO .txt stem"):
        load_yolo_predictions_dir(preds_dir, dup_sizes)

    # NaN coordinates must not silently clamp into valid (0, 0, W, H) boxes
    (labels_dir / "shelf.v1.txt").write_text(
        "0 nan 0.5 0.2 0.4\n0 0.5 0.5 0.2 0.4\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_yolo_labels_dir(labels_dir, dotted_sizes)

    caplog.clear()
    with caplog.at_level("WARNING"):
        gts_skipped = load_yolo_labels_dir(labels_dir, dotted_sizes, skip_degenerate=True)
    assert len(gts_skipped[0].boxes) == 1
    assert "skipping degenerate box" in caplog.text

    (preds_dir / "shelf.v1.txt").write_text(
        "0 0.5 0.5 nan 0.4 0.85\n0 0.5 0.5 0.2 0.4 0.90\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_yolo_predictions_dir(preds_dir, dotted_sizes)

    preds_skipped = load_yolo_predictions_dir(preds_dir, dotted_sizes, skip_degenerate=True)
    assert len(preds_skipped[0].boxes) == 1
    assert preds_skipped[0].boxes[0].score == pytest.approx(0.90)
