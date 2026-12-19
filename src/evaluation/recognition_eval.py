"""Closed-set and open-set recognition metrics with validation-only calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class RecognitionPredictions:
    """One ranked prediction per crop; unknown ground truth uses the label -1.

    Scores in [0, 1] represent confidence in correct known-SKU identification.
    Quality-gated crops can use predicted label -1 and confidence zero.
    """

    labels: NDArray[np.int64]
    predicted: NDArray[np.int64]
    confidence: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.labels.ndim != 1 or self.labels.size == 0:
            raise ValueError("Expected a nonempty one-dimensional label array")
        if self.predicted.shape != self.labels.shape or self.confidence.shape != self.labels.shape:
            raise ValueError("Labels, predictions and confidence must have equal shapes")
        if (
            not np.isfinite(self.confidence).all()
            or not ((self.confidence >= 0) & (self.confidence <= 1)).all()
        ):
            raise ValueError("Confidence must be finite and in [0, 1]")
        if (
            not ((self.labels >= -1) & (self.labels < 200)).all()
            or not ((self.predicted >= -1) & (self.predicted < 200)).all()
        ):
            raise ValueError("RPC labels must be in 0..199 or -1 for unknown")


@dataclass(frozen=True, slots=True)
class RecognitionMetrics:
    top1: float
    macro_f1: float
    oscr: float
    auroc: float
    aupr: float
    fpr_at_95_tpr: float
    ece: float
    aurc: float


def reliability_bins(predictions: RecognitionPredictions) -> list[tuple[int, float, float]]:
    """Return count, mean score and correct-known fraction for each occupied bin."""
    correct = (predictions.labels != -1) & (predictions.predicted == predictions.labels)
    bins = np.minimum((predictions.confidence * 15).astype(int), 14)
    result = []
    for bin_id in range(15):
        mask = bins == bin_id
        if mask.any():
            result.append(
                (
                    int(mask.sum()),
                    float(predictions.confidence[mask].mean()),
                    float(correct[mask].mean()),
                )
            )
    return result


def save_reliability_plot(predictions: RecognitionPredictions, path: Path) -> None:
    """Write a 15-bin reliability diagram without opening a display window."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    bins = reliability_bins(predictions)
    figure = Figure(figsize=(5, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    axis.scatter([row[1] for row in bins], [row[2] for row in bins], label="Observed accuracy")
    axis.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="Recognition score", ylabel="Correct known-SKU fraction"
    )
    axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)


def evaluate_recognition(predictions: RecognitionPredictions) -> RecognitionMetrics:
    """Evaluate known identification and unknown rejection, grouping tied scores."""
    labels, predicted, confidence = (
        predictions.labels,
        predictions.predicted,
        predictions.confidence,
    )
    known = labels != -1
    correct = known & (predicted == labels)
    known_count = int(known.sum())
    unknown_count = len(labels) - known_count
    if not known_count or not unknown_count:
        raise ValueError("Open-set evaluation requires known and unknown ground truth")

    f1 = []
    for label in np.unique(labels[known]):
        true_positive = int(((labels == label) & (predicted == label)).sum())
        denominator = int((labels == label).sum() + (predicted == label).sum())
        f1.append(2 * true_positive / denominator)

    # All samples sharing a confidence enter the acceptance set together.
    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    endpoints = np.r_[np.flatnonzero(np.diff(sorted_conf) != 0), len(labels) - 1]
    accepted = endpoints + 1
    true_known = np.cumsum(known[order])[endpoints]
    false_known = np.cumsum(~known[order])[endpoints]
    true_correct = np.cumsum(correct[order])[endpoints]
    tpr = np.r_[0.0, true_known / known_count]
    fpr = np.r_[0.0, false_known / unknown_count]
    ccr = np.r_[0.0, true_correct / known_count]
    precision = true_known / accepted
    coverage = np.r_[0.0, accepted / len(labels)]
    risk = 1 - true_correct / accepted

    ece = sum(
        count / len(labels) * abs(accuracy - score)
        for count, score, accuracy in reliability_bins(predictions)
    )

    # Trapezoidal area is equivalent to averaging tied ranks for ROC/OSCR.
    return RecognitionMetrics(
        top1=float(correct.sum() / known_count),
        macro_f1=float(np.mean(f1)),
        oscr=float(np.sum(np.diff(fpr) * (ccr[:-1] + ccr[1:]) / 2)),
        auroc=float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)),
        aupr=float(np.sum(np.diff(tpr) * precision)),
        fpr_at_95_tpr=float(fpr[np.flatnonzero(tpr >= 0.95)[0]]),
        ece=ece,
        aurc=float(np.sum(np.diff(coverage) * risk)),
    )


def calibrate_rejection_threshold(
    predictions: RecognitionPredictions, *, split: str, max_unknown_accept_rate: float
) -> float:
    """Choose the lowest validation threshold meeting the unknown false-accept budget.

    A threshold above one means all predictions must be rejected. Callers should
    freeze the returned value before scoring held-out test crops.
    """
    if split != "val":
        raise ValueError("Rejection thresholds must be calibrated on validation only")
    if not 0 <= max_unknown_accept_rate <= 1:
        raise ValueError("Unknown accept rate must be in [0, 1]")
    unknown_scores = predictions.confidence[predictions.labels == -1]
    if unknown_scores.size == 0 or not (predictions.labels != -1).any():
        raise ValueError("Calibration requires both known and unknown validation samples")
    allowed = int(np.floor(max_unknown_accept_rate * unknown_scores.size))
    if allowed == unknown_scores.size:
        return 0.0
    sorted_scores = np.sort(unknown_scores)[::-1]
    return float(np.nextafter(sorted_scores[allowed], np.inf))
