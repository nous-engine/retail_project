"""I1 localization versus recognition decomposition on RPC checkout images."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.evaluation.detection_eval import BoxXYXY, compute_iou_matrix


class RpcGroundTruth(BoxXYXY):
    sku_id: int = Field(ge=0, lt=200)
    recognized_sku_id: int = Field(ge=-1, lt=200)


class RpcDetection(BoxXYXY):
    """Detector score is separate from the recognizer's RPC class assignment."""

    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    recognized_sku_id: int = Field(ge=-1, lt=200)


class I1Counts(BaseModel):
    model_config = ConfigDict(frozen=True)

    ground_truth_items: int
    gt_crop_correct: int
    localization_misses: int
    matched_recognition_errors: int
    matched_correct: int
    unmatched_detections: int


def decompose_image(
    ground_truth: Sequence[RpcGroundTruth],
    detections: Sequence[RpcDetection],
    *,
    iou_threshold: float = 0.5,
) -> I1Counts:
    """Match detections by descending detector confidence without using SKU labels."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    gt_boxes = np.asarray([[box.x1, box.y1, box.x2, box.y2] for box in ground_truth]).reshape(-1, 4)
    pred_boxes = np.asarray([[box.x1, box.y1, box.x2, box.y2] for box in detections]).reshape(-1, 4)
    overlaps = compute_iou_matrix(pred_boxes, gt_boxes)
    matched: set[int] = set()
    correct = 0
    for index in sorted(range(len(detections)), key=lambda i: -detections[i].score):
        candidates = sorted(range(len(ground_truth)), key=lambda j: -overlaps[index, j])
        for gt_index in candidates:
            if overlaps[index, gt_index] < iou_threshold:
                break
            if gt_index in matched:
                continue
            matched.add(gt_index)
            correct += int(detections[index].recognized_sku_id == ground_truth[gt_index].sku_id)
            break
    return I1Counts(
        ground_truth_items=len(ground_truth),
        gt_crop_correct=sum(box.recognized_sku_id == box.sku_id for box in ground_truth),
        localization_misses=len(ground_truth) - len(matched),
        matched_recognition_errors=len(matched) - correct,
        matched_correct=correct,
        unmatched_detections=len(detections) - len(matched),
    )
