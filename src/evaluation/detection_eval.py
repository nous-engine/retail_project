"""Pure-NumPy + Pydantic v2 dense shelf detection evaluation engine (SKU-110K).

Implements Goldman et al. (CVPR 2019) joint AP-vs-count-MAE sweeping,
COCO 101-point interpolated AP across overall and scale buckets (small/medium/large),
density-stratified shelf count metrics, YOLO label/prediction loaders, and atomic
evaluation manifest serialization.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
COCO_RECALL_POINTS: NDArray[np.float64] = np.linspace(0.0, 1.0, 101, dtype=np.float64)
SMALL_MAX_AREA = float(32**2)
MEDIUM_MAX_AREA = float(96**2)
STRATUM_KEYS: tuple[Literal["lt_150", "150_300", "gt_300"], ...] = (
    "lt_150",
    "150_300",
    "gt_300",
)


class BoxXYXY(BaseModel):
    """Axis-aligned pixel bounding box in (x1, y1, x2, y2) format."""

    model_config = ConfigDict(extra="forbid")

    x1: float = Field(ge=0.0)
    y1: float = Field(ge=0.0)
    x2: float = Field(ge=0.0)
    y2: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_geometry(self) -> BoxXYXY:
        coords = (self.x1, self.y1, self.x2, self.y2)
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(f"Box coordinates must be finite: {coords}")
        if self.x2 <= self.x1:
            raise ValueError(f"x2 ({self.x2}) must be > x1 ({self.x1})")
        if self.y2 <= self.y1:
            raise ValueError(f"y2 ({self.y2}) must be > y1 ({self.y1})")
        return self

    @property
    def area(self) -> float:
        """Return box area in square pixels."""
        return (self.x2 - self.x1) * (self.y2 - self.y1)


class PredictedBox(BoxXYXY):
    """Predicted detection box enforcing SKU-110K 1-class (product = 0) taxonomy."""

    score: float = Field(ge=0.0, le=1.0)
    class_id: int = 0

    @field_validator("score")
    @classmethod
    def _validate_finite_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"score must be finite, got {value!r}")
        return value

    @field_validator("class_id", mode="before")
    @classmethod
    def _validate_sku110k_class_id(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"SKU-110K class_id must be integer 0 ('product'), got {value!r}")
        if value != 0:
            raise ValueError(
                f"SKU-110K enforces 1-class taxonomy (product = 0); got class_id={value}"
            )
        return value


class GroundTruthImage(BaseModel):
    """Ground-truth annotations for a single shelf image."""

    model_config = ConfigDict(extra="forbid")

    image_id: str = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    boxes: list[BoxXYXY] = Field(default_factory=list)
    lighting_stratum: str | None = None


class ImagePrediction(BaseModel):
    """Predicted boxes for a single shelf image."""

    model_config = ConfigDict(extra="forbid")

    image_id: str = Field(min_length=1)
    boxes: list[PredictedBox] = Field(default_factory=list)


class CountMetrics(BaseModel):
    """Shelf product counting metrics across an image set or density stratum."""

    model_config = ConfigDict(extra="forbid")

    n_images: int = Field(ge=0)
    mae: float = Field(ge=0.0)
    rmse: float = Field(ge=0.0)
    signed_bias: float
    exact_count_rate: float = Field(ge=0.0, le=1.0)
    mean_gt_count: float = Field(ge=0.0)
    mean_pred_count: float = Field(ge=0.0)


class DetectionMetrics(BaseModel):
    """Joint localization (COCO AP) and shelf-count metrics at an operating point."""

    model_config = ConfigDict(extra="forbid")

    map50: float = Field(ge=0.0, le=1.0)
    map50_95: float = Field(ge=0.0, le=1.0)
    ap_small: float | None = Field(default=None, ge=0.0, le=1.0)
    ap_medium: float | None = Field(default=None, ge=0.0, le=1.0)
    ap_large: float | None = Field(default=None, ge=0.0, le=1.0)
    precision_at_conf: float = Field(ge=0.0, le=1.0)
    recall_at_conf: float = Field(ge=0.0, le=1.0)
    count: CountMetrics
    strata: dict[str, CountMetrics]


class PerImageCountRecord(BaseModel):
    """Per-image ground-truth vs. predicted count record."""

    model_config = ConfigDict(extra="forbid")

    image_id: str
    gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    residual: int
    stratum: Literal["lt_150", "150_300", "gt_300"]


class SweepPoint(BaseModel):
    """Single evaluated operating point in a Goldman (conf, iou, max_det) sweep."""

    model_config = ConfigDict(extra="forbid")

    conf_threshold: float = Field(ge=0.0, le=1.0)
    iou_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_det: int = Field(ge=1)
    metrics: DetectionMetrics


class SweepResult(BaseModel):
    """Joint Goldman AP-vs-MAE threshold sweep summary with Pareto frontier."""

    model_config = ConfigDict(extra="forbid")

    points: list[SweepPoint]
    best_map50_point: SweepPoint
    best_mae_point: SweepPoint
    pareto_frontier: list[SweepPoint]


class EvalManifest(BaseModel):
    """Immutable evaluation manifest persisted to evals/manifests/<run_id>.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["2.0.0"] = "2.0.0"
    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    dataset_name: Literal["sku110k"] = "sku110k"
    split: str = Field(min_length=1)
    split_manifest_sha256: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    hf_artifact_ref: str | None = None
    inference_params: dict[str, Any]
    headline_metrics: DetectionMetrics
    goldman_sweep: SweepResult
    per_image_counts: list[PerImageCountRecord]


def _classify_density_stratum(gt_count: int) -> Literal["lt_150", "150_300", "gt_300"]:
    if gt_count < 150:
        return "lt_150"
    if gt_count <= 300:
        return "150_300"
    return "gt_300"


def _boxes_to_array(boxes: Sequence[BoxXYXY]) -> NDArray[np.float64]:
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(
        [[b.x1, b.y1, b.x2, b.y2] for b in boxes],
        dtype=np.float64,
    )


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> NDArray[np.float64]:
    """Compute pairwise IoU matrix of shape (N, M) in float64."""
    arr_a = np.asarray(boxes_a, dtype=np.float64)
    arr_b = np.asarray(boxes_b, dtype=np.float64)

    if arr_a.ndim != 2 or arr_a.shape[1] != 4:
        raise ValueError(f"boxes_a must have shape (N, 4), got {arr_a.shape}")
    if arr_b.ndim != 2 or arr_b.shape[1] != 4:
        raise ValueError(f"boxes_b must have shape (M, 4), got {arr_b.shape}")

    n_a = arr_a.shape[0]
    n_b = arr_b.shape[0]
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float64)

    inter_x1 = np.maximum(arr_a[:, None, 0], arr_b[None, :, 0])
    inter_y1 = np.maximum(arr_a[:, None, 1], arr_b[None, :, 1])
    inter_x2 = np.minimum(arr_a[:, None, 2], arr_b[None, :, 2])
    inter_y2 = np.minimum(arr_a[:, None, 3], arr_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, arr_a[:, 2] - arr_a[:, 0]) * np.maximum(0.0, arr_a[:, 3] - arr_a[:, 1])
    area_b = np.maximum(0.0, arr_b[:, 2] - arr_b[:, 0]) * np.maximum(0.0, arr_b[:, 3] - arr_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area

    iou = np.zeros((n_a, n_b), dtype=np.float64)
    valid = union > 0.0
    iou[valid] = inter_area[valid] / union[valid]
    return iou


def apply_nms(
    boxes: Sequence[PredictedBox],
    iou_threshold: float,
    max_det: int = 1000,
) -> list[PredictedBox]:
    """Run deterministic greedy descending-score NMS capped at max_det."""
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in [0.0, 1.0], got {iou_threshold}")
    if max_det < 0:
        raise ValueError(f"max_det must be >= 0, got {max_det}")
    if not boxes or max_det == 0:
        return []

    ordered = sorted(boxes, key=lambda b: -b.score)
    coords = _boxes_to_array(ordered)
    x1 = coords[:, 0]
    y1 = coords[:, 1]
    x2 = coords[:, 2]
    y2 = coords[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    remaining = np.arange(len(ordered), dtype=np.int64)
    keep_indices: list[int] = []

    while remaining.size > 0 and len(keep_indices) < max_det:
        idx = int(remaining[0])
        keep_indices.append(idx)
        if remaining.size == 1 or len(keep_indices) >= max_det:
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
        remaining = rest[ious <= iou_threshold]

    return [ordered[i] for i in keep_indices]


def _compute_count_metrics(records: Sequence[PerImageCountRecord]) -> CountMetrics:
    if not records:
        return CountMetrics(
            n_images=0,
            mae=0.0,
            rmse=0.0,
            signed_bias=0.0,
            exact_count_rate=0.0,
            mean_gt_count=0.0,
            mean_pred_count=0.0,
        )

    gt_counts = np.asarray([r.gt_count for r in records], dtype=np.float64)
    pred_counts = np.asarray([r.pred_count for r in records], dtype=np.float64)
    diffs = pred_counts - gt_counts
    return CountMetrics(
        n_images=len(records),
        mae=float(np.mean(np.abs(diffs))),
        rmse=float(np.sqrt(np.mean(diffs**2))),
        signed_bias=float(np.mean(diffs)),
        exact_count_rate=float(np.mean(diffs == 0.0)),
        mean_gt_count=float(np.mean(gt_counts)),
        mean_pred_count=float(np.mean(pred_counts)),
    )


def _compute_coco_ap_for_range(
    image_data: Sequence[
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ],
    iou_thresholds: Sequence[float],
    min_area: float,
    max_area: float,
) -> float | None:
    """Compute COCO 101-point interpolated AP averaged across iou_thresholds for an area range.

    Returns None when zero ground-truth boxes fall inside [min_area, max_area).
    """
    n_gt_in_range = sum(
        int(np.sum((gt_areas >= min_area) & (gt_areas < max_area)))
        for gt_areas, _, _, _ in image_data
    )
    if n_gt_in_range == 0:
        return None

    aps: list[float] = []
    for iou_thr in iou_thresholds:
        scored_matches: list[tuple[float, int]] = []
        for gt_areas, pred_scores, pred_areas, iou_mat in image_data:
            n_pred = pred_scores.shape[0]
            if n_pred == 0:
                continue

            gt_ignore = (gt_areas < min_area) | (gt_areas >= max_area)
            # Evaluate non-ignored GTs before ignored GTs (COCO evaluateImg convention)
            gt_order = np.argsort(gt_ignore.astype(np.int8), kind="stable")
            gt_matched = np.zeros(gt_areas.shape[0], dtype=bool)

            for p_idx in range(n_pred):
                score = float(pred_scores[p_idx])
                best_iou = iou_thr - 1e-12
                best_gt = -1
                best_is_ignored = False

                if gt_areas.shape[0] > 0:
                    ious_p = iou_mat[p_idx]
                    for g_idx_np in gt_order:
                        g_idx = int(g_idx_np)
                        if gt_matched[g_idx]:
                            continue
                        # Once we enter ignored GTs, keep an existing non-ignored match
                        g_ign = bool(gt_ignore[g_idx])
                        if best_gt != -1 and not best_is_ignored and g_ign:
                            break
                        iou_val = float(ious_p[g_idx])
                        if iou_val >= iou_thr and iou_val > best_iou:
                            best_iou = iou_val
                            best_gt = g_idx
                            best_is_ignored = g_ign

                if best_gt != -1:
                    gt_matched[best_gt] = True
                    if not best_is_ignored:
                        scored_matches.append((score, 1))
                    # Matched to an out-of-range (ignored) GT -> ignored prediction
                else:
                    p_area = float(pred_areas[p_idx])
                    if min_area <= p_area < max_area:
                        scored_matches.append((score, 0))

        if not scored_matches:
            aps.append(0.0)
            continue

        scored_matches.sort(key=lambda item: -item[0])
        tps = np.asarray([m[1] for m in scored_matches], dtype=np.float64)
        fps = 1.0 - tps
        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)

        recalls = tp_cum / float(n_gt_in_range)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        prec_env = np.maximum.accumulate(precisions[::-1])[::-1]

        interp_indices = np.searchsorted(recalls, COCO_RECALL_POINTS, side="left")
        interpolated = np.where(
            interp_indices < prec_env.shape[0],
            prec_env[np.minimum(interp_indices, prec_env.shape[0] - 1)],
            0.0,
        )
        aps.append(float(np.mean(interpolated)))

    return float(np.mean(aps))


def _compute_operating_point_pr_at_iou50(
    image_data: Sequence[
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ],
) -> tuple[float, float]:
    """Compute micro-averaged precision and recall at IoU >= 0.50 across images."""
    tp_total = 0
    fp_total = 0
    gt_total = 0

    for gt_areas, pred_scores, _, iou_mat in image_data:
        n_gt = gt_areas.shape[0]
        n_pred = pred_scores.shape[0]
        gt_total += n_gt
        if n_pred == 0:
            continue
        if n_gt == 0:
            fp_total += n_pred
            continue

        matched_gt = np.zeros(n_gt, dtype=bool)
        tp_img = 0
        for p_idx in range(n_pred):
            ious = iou_mat[p_idx]
            best_gt = -1
            best_iou = 0.50 - 1e-12
            for g_idx in range(n_gt):
                if not matched_gt[g_idx] and ious[g_idx] >= 0.50 and ious[g_idx] > best_iou:
                    best_iou = float(ious[g_idx])
                    best_gt = g_idx
            if best_gt != -1:
                matched_gt[best_gt] = True
                tp_img += 1
        tp_total += tp_img
        fp_total += n_pred - tp_img

    total_preds = tp_total + fp_total
    precision = float(tp_total / total_preds) if total_preds > 0 else 0.0
    recall = float(tp_total / gt_total) if gt_total > 0 else 0.0
    return precision, recall


def evaluate_detections(
    ground_truths: Sequence[GroundTruthImage],
    predictions: Sequence[ImagePrediction],
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float | None = None,
    max_det: int = 1000,
) -> tuple[DetectionMetrics, list[PerImageCountRecord]]:
    """Evaluate dense detections at a fixed (conf, iou, max_det) operating point."""
    if not (0.0 <= conf_threshold <= 1.0):
        raise ValueError(f"conf_threshold must be in [0.0, 1.0], got {conf_threshold}")
    if iou_threshold is not None and not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in [0.0, 1.0], got {iou_threshold}")
    if max_det < 1:
        raise ValueError(f"max_det must be >= 1, got {max_det}")

    gt_by_id: dict[str, GroundTruthImage] = {}
    for gt in ground_truths:
        if gt.image_id in gt_by_id:
            raise ValueError(f"Duplicate ground-truth image_id: {gt.image_id!r}")
        gt_by_id[gt.image_id] = gt

    pred_by_id: dict[str, ImagePrediction] = {}
    for pred in predictions:
        if pred.image_id in pred_by_id:
            raise ValueError(f"Duplicate prediction image_id: {pred.image_id!r}")
        if pred.image_id not in gt_by_id:
            raise ValueError(f"Unknown prediction image_id not in ground_truths: {pred.image_id!r}")
        pred_by_id[pred.image_id] = pred

    count_records: list[PerImageCountRecord] = []
    ap_image_eval_data: list[
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ] = []
    op_image_eval_data: list[
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ] = []

    for gt in ground_truths:
        raw_preds = pred_by_id[gt.image_id].boxes if gt.image_id in pred_by_id else []
        if iou_threshold is not None:
            post_nms_preds = apply_nms(raw_preds, iou_threshold=iou_threshold, max_det=max_det)
        else:
            post_nms_preds = sorted(raw_preds, key=lambda b: -b.score)[:max_det]

        op_preds = [b for b in post_nms_preds if b.score >= conf_threshold]

        gt_count = len(gt.boxes)
        pred_count = len(op_preds)
        stratum = _classify_density_stratum(gt_count)
        count_records.append(
            PerImageCountRecord(
                image_id=gt.image_id,
                gt_count=gt_count,
                pred_count=pred_count,
                residual=pred_count - gt_count,
                stratum=stratum,
            )
        )

        gt_arr = _boxes_to_array(gt.boxes)
        post_nms_arr = _boxes_to_array(post_nms_preds)
        gt_areas = np.asarray([b.area for b in gt.boxes], dtype=np.float64)
        post_nms_areas = np.asarray([b.area for b in post_nms_preds], dtype=np.float64)
        post_nms_scores = np.asarray([b.score for b in post_nms_preds], dtype=np.float64)
        post_nms_iou_mat = compute_iou_matrix(post_nms_arr, gt_arr)
        ap_image_eval_data.append((gt_areas, post_nms_scores, post_nms_areas, post_nms_iou_mat))

        keep_mask = post_nms_scores >= conf_threshold
        op_image_eval_data.append(
            (
                gt_areas,
                post_nms_scores[keep_mask],
                post_nms_areas[keep_mask],
                post_nms_iou_mat[keep_mask],
            )
        )

    map50_opt = _compute_coco_ap_for_range(ap_image_eval_data, (0.50,), 0.0, float("inf"))
    map50_95_opt = _compute_coco_ap_for_range(
        ap_image_eval_data, COCO_IOU_THRESHOLDS, 0.0, float("inf")
    )
    ap_small = _compute_coco_ap_for_range(
        ap_image_eval_data, COCO_IOU_THRESHOLDS, 0.0, SMALL_MAX_AREA
    )
    ap_medium = _compute_coco_ap_for_range(
        ap_image_eval_data, COCO_IOU_THRESHOLDS, SMALL_MAX_AREA, MEDIUM_MAX_AREA
    )
    ap_large = _compute_coco_ap_for_range(
        ap_image_eval_data, COCO_IOU_THRESHOLDS, MEDIUM_MAX_AREA, float("inf")
    )

    precision_at_conf, recall_at_conf = _compute_operating_point_pr_at_iou50(op_image_eval_data)
    overall_count = _compute_count_metrics(count_records)
    strata_metrics: dict[str, CountMetrics] = {
        key: _compute_count_metrics([r for r in count_records if r.stratum == key])
        for key in STRATUM_KEYS
    }

    metrics = DetectionMetrics(
        map50=0.0 if map50_opt is None else map50_opt,
        map50_95=0.0 if map50_95_opt is None else map50_95_opt,
        ap_small=ap_small,
        ap_medium=ap_medium,
        ap_large=ap_large,
        precision_at_conf=precision_at_conf,
        recall_at_conf=recall_at_conf,
        count=overall_count,
        strata=strata_metrics,
    )
    return metrics, count_records


def _compute_pareto_frontier(points: Sequence[SweepPoint]) -> list[SweepPoint]:
    """Return non-dominated operating points maximizing map50 and minimizing count.mae."""
    frontier: list[SweepPoint] = []
    for idx, candidate in enumerate(points):
        c_ap = candidate.metrics.map50
        c_mae = candidate.metrics.count.mae
        dominated = False
        for jdx, other in enumerate(points):
            if idx == jdx:
                continue
            o_ap = other.metrics.map50
            o_mae = other.metrics.count.mae
            if o_ap >= c_ap and o_mae <= c_mae and (o_ap > c_ap or o_mae < c_mae):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)

    frontier.sort(
        key=lambda p: (
            p.metrics.count.mae,
            -p.metrics.map50,
            p.conf_threshold,
            -1.0 if p.iou_threshold is None else p.iou_threshold,
        )
    )
    return frontier


def run_goldman_sweep(
    ground_truths: Sequence[GroundTruthImage],
    predictions: Sequence[ImagePrediction],
    *,
    conf_thresholds: Sequence[float],
    iou_thresholds: Sequence[float | None],
    max_det: int = 1000,
) -> SweepResult:
    """Sweep (conf, iou) grid jointly on AP and shelf-count MAE (Goldman et al. 2019)."""
    if not conf_thresholds:
        raise ValueError("conf_thresholds must be non-empty")
    if not iou_thresholds:
        raise ValueError("iou_thresholds must be non-empty")

    points: list[SweepPoint] = []
    for conf in conf_thresholds:
        for iou in iou_thresholds:
            metrics, _ = evaluate_detections(
                ground_truths,
                predictions,
                conf_threshold=conf,
                iou_threshold=iou,
                max_det=max_det,
            )
            points.append(
                SweepPoint(
                    conf_threshold=conf,
                    iou_threshold=iou,
                    max_det=max_det,
                    metrics=metrics,
                )
            )

    best_map50_point = min(
        points,
        key=lambda p: (-p.metrics.map50, p.metrics.count.mae, p.conf_threshold),
    )
    best_mae_point = min(
        points,
        key=lambda p: (p.metrics.count.mae, -p.metrics.map50, p.conf_threshold),
    )
    pareto_frontier = _compute_pareto_frontier(points)
    return SweepResult(
        points=points,
        best_map50_point=best_map50_point,
        best_mae_point=best_mae_point,
        pareto_frontier=pareto_frontier,
    )


def write_eval_manifest(manifest: EvalManifest, output_path: Path) -> Path:
    """Atomically write EvalManifest JSON with UTF-8, indent=2, and trailing newline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump_json(indent=2) + "\n"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return output_path


def _yolo_norm_to_xyxy(
    xc: float,
    yc: float,
    w: float,
    h: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x1 = max(0.0, (xc - w / 2.0) * float(width))
    y1 = max(0.0, (yc - h / 2.0) * float(height))
    x2 = min(float(width), (xc + w / 2.0) * float(width))
    y2 = min(float(height), (yc + h / 2.0) * float(height))
    return x1, y1, x2, y2


def _index_txt_files_by_stem(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"YOLO directory not found: {directory}")
    by_stem: dict[str, Path] = {}
    for path in sorted(directory.glob("*.txt")):
        by_stem[path.stem] = path
    return by_stem


def _resolve_image_key_map(
    image_sizes: Mapping[str, tuple[int, int]],
    txt_by_stem: Mapping[str, Path],
) -> None:
    known_stems = {Path(img_id).stem for img_id in image_sizes}
    unknown = sorted(set(txt_by_stem) - known_stems)
    if unknown:
        raise ValueError(f"YOLO .txt files missing from image_sizes mapping: {unknown[:5]}")


def _parse_yolo_class_id(raw: str) -> int:
    float_val = float(raw)
    if not math.isfinite(float_val) or not float_val.is_integer():
        raise ValueError(f"YOLO class_id must be an integer value, got {raw!r}")
    return int(float_val)


def _parse_yolo_cls_and_xyxy(
    txt_path: Path,
    line_num: int,
    parts: Sequence[str],
    width: int,
    height: int,
    *,
    skip_degenerate: bool,
) -> tuple[int, tuple[float, float, float, float]] | None:
    """Parse class_id=0 and clamped (x1, y1, x2, y2); return None if degenerate and skipped."""
    try:
        cls_id = _parse_yolo_class_id(parts[0])
    except ValueError as exc:
        raise ValueError(f"{txt_path}:{line_num}: {exc}") from exc
    if cls_id != 0:
        raise ValueError(f"{txt_path}:{line_num}: violates SKU-110K 1-class (product=0): {cls_id}")

    try:
        xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
    except ValueError as exc:
        raise ValueError(f"{txt_path}:{line_num}: invalid coordinate float: {exc}") from exc

    try:
        coords = _yolo_norm_to_xyxy(xc, yc, w, h, width, height)
        if (
            not all(math.isfinite(c) for c in coords)
            or coords[2] <= coords[0]
            or coords[3] <= coords[1]
        ):
            raise ValueError(f"degenerate box after clamping: {coords}")
    except ValueError as exc:
        if skip_degenerate:
            logger.warning("%s:%d: skipping degenerate box (%s)", txt_path, line_num, exc)
            return None
        raise ValueError(f"{txt_path}:{line_num}: {exc}") from exc

    return cls_id, coords


def load_yolo_labels_dir(
    labels_dir: Path,
    image_sizes: Mapping[str, tuple[int, int]],
    *,
    lighting_strata: Mapping[str, str] | None = None,
    allow_missing_labels: bool = False,
    skip_degenerate: bool = False,
) -> list[GroundTruthImage]:
    """Load 1-class YOLO ground-truth .txt files using image_sizes (width, height)."""
    txt_by_stem = _index_txt_files_by_stem(labels_dir)
    _resolve_image_key_map(image_sizes, txt_by_stem)

    missing_ids = [img_id for img_id in sorted(image_sizes) if Path(img_id).stem not in txt_by_stem]
    if missing_ids:
        if not allow_missing_labels:
            raise FileNotFoundError(
                f"Missing YOLO label .txt files in {labels_dir} for image_ids: {missing_ids}"
            )
        logger.warning(
            "Missing YOLO label .txt files in %s for %d image(s) (emitting empty boxes): %s",
            labels_dir,
            len(missing_ids),
            missing_ids[:10],
        )

    images: list[GroundTruthImage] = []
    for image_id in sorted(image_sizes):
        width, height = image_sizes[image_id]
        stem = Path(image_id).stem
        txt_path = txt_by_stem.get(stem)
        boxes: list[BoxXYXY] = []
        if txt_path is not None:
            for line_num, raw_line in enumerate(
                txt_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) != 5:
                    raise ValueError(
                        f"{txt_path}:{line_num}: expected 5 YOLO fields, got {len(parts)}"
                    )
                parsed = _parse_yolo_cls_and_xyxy(
                    txt_path, line_num, parts, width, height, skip_degenerate=skip_degenerate
                )
                if parsed is None:
                    continue
                _, (x1, y1, x2, y2) = parsed
                try:
                    boxes.append(BoxXYXY(x1=x1, y1=y1, x2=x2, y2=y2))
                except ValidationError as exc:
                    if skip_degenerate:
                        logger.warning(
                            "%s:%d: skipping degenerate box (%s)", txt_path, line_num, exc
                        )
                        continue
                    raise ValueError(f"{txt_path}:{line_num}: {exc}") from exc

        lighting = lighting_strata.get(image_id) if lighting_strata is not None else None
        images.append(
            GroundTruthImage(
                image_id=image_id,
                width=width,
                height=height,
                boxes=boxes,
                lighting_stratum=lighting,
            )
        )
    return images


def load_yolo_predictions_dir(
    predictions_dir: Path,
    image_sizes: Mapping[str, tuple[int, int]],
    *,
    allow_missing_score: bool = False,
    skip_degenerate: bool = False,
) -> list[ImagePrediction]:
    """Load 1-class YOLO prediction .txt files (requiring 6 fields unless allow_missing_score)."""
    txt_by_stem = _index_txt_files_by_stem(predictions_dir)
    _resolve_image_key_map(image_sizes, txt_by_stem)

    predictions: list[ImagePrediction] = []
    for image_id in sorted(image_sizes):
        width, height = image_sizes[image_id]
        stem = Path(image_id).stem
        txt_path = txt_by_stem.get(stem)
        boxes: list[PredictedBox] = []
        if txt_path is not None:
            for line_num, raw_line in enumerate(
                txt_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if not allow_missing_score:
                    if len(parts) != 6:
                        raise ValueError(
                            f"{txt_path}:{line_num}: expected 6 fields (cls cx cy w h conf), got {len(parts)}"
                        )
                elif len(parts) not in (5, 6):
                    raise ValueError(
                        f"{txt_path}:{line_num}: expected 5 or 6 YOLO fields, got {len(parts)}"
                    )

                try:
                    score = float(parts[5]) if len(parts) == 6 else 1.0
                except ValueError as exc:
                    raise ValueError(f"{txt_path}:{line_num}: invalid score float: {exc}") from exc
                if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                    raise ValueError(
                        f"{txt_path}:{line_num}: score must be finite in [0.0, 1.0], got {score!r}"
                    )

                parsed = _parse_yolo_cls_and_xyxy(
                    txt_path, line_num, parts, width, height, skip_degenerate=skip_degenerate
                )
                if parsed is None:
                    continue
                cls_id, (x1, y1, x2, y2) = parsed
                try:
                    boxes.append(
                        PredictedBox(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=cls_id)
                    )
                except ValidationError as exc:
                    if skip_degenerate:
                        logger.warning(
                            "%s:%d: skipping degenerate box (%s)", txt_path, line_num, exc
                        )
                        continue
                    raise ValueError(f"{txt_path}:{line_num}: {exc}") from exc

        predictions.append(ImagePrediction(image_id=image_id, boxes=boxes))
    return predictions
