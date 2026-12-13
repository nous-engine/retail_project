"""Dense detection evaluation and visualization helpers for Team 29."""

from __future__ import annotations

from src.evaluation.detection_eval import (
    BoxXYXY,
    CountMetrics,
    DetectionMetrics,
    EvalManifest,
    GroundTruthImage,
    ImagePrediction,
    PerImageCountRecord,
    PredictedBox,
    SweepPoint,
    SweepResult,
    apply_nms,
    compute_iou_matrix,
    evaluate_detections,
    load_yolo_labels_dir,
    load_yolo_predictions_dir,
    run_goldman_sweep,
    write_eval_manifest,
)

__all__ = [
    "BoxXYXY",
    "CountMetrics",
    "DetectionMetrics",
    "EvalManifest",
    "GroundTruthImage",
    "ImagePrediction",
    "PerImageCountRecord",
    "PredictedBox",
    "SweepPoint",
    "SweepResult",
    "apply_nms",
    "compute_iou_matrix",
    "evaluate_detections",
    "load_yolo_labels_dir",
    "load_yolo_predictions_dir",
    "run_goldman_sweep",
    "write_eval_manifest",
]
