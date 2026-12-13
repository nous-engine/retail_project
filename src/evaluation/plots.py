"""Headless-safe and notebook-ready detection evaluation plots.

Uses Matplotlib's object-oriented Figure API with an Agg canvas so functions
work identically in headless batch scripts (`output_path` PNG export) and
interactive Kaggle notebooks (returning a `matplotlib.figure.Figure`) without
leaking global pyplot figure state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from src.evaluation.detection_eval import (
    BoxXYXY,
    PerImageCountRecord,
    PredictedBox,
    SweepResult,
)


@dataclass(frozen=True, slots=True)
class DetectionGridSample:
    """Single shelf image with GT and predicted boxes for visual QA grids."""

    image_rgb: NDArray[np.uint8]
    image_id: str
    gt_boxes: Sequence[BoxXYXY]
    pred_boxes: Sequence[PredictedBox]


def _finalize_figure(fig: Figure, output_path: Path | None) -> Figure:
    """Attach an Agg canvas and optionally write a PNG file."""
    FigureCanvasAgg(fig)
    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, format="png", dpi=150, bbox_inches="tight")
    return fig


def plot_goldman_tradeoff(
    sweep: SweepResult,
    *,
    title: str = "Goldman AP vs. Count MAE Tradeoff",
    output_path: Path | None = None,
) -> Figure:
    """Plot mAP@50 vs. shelf-count MAE across the Goldman sweep with Pareto frontier."""
    fig = Figure(figsize=(8.0, 5.5))
    ax = fig.add_subplot(1, 1, 1)

    maes = [pt.metrics.count.mae for pt in sweep.points]
    maps = [pt.metrics.map50 for pt in sweep.points]
    confs = [pt.conf_threshold for pt in sweep.points]

    scatter = ax.scatter(
        maes,
        maps,
        c=confs,
        cmap="viridis",
        s=55,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.6,
        label="Sweep points",
    )
    fig.colorbar(scatter, ax=ax, label="Confidence threshold")

    frontier_maes = [pt.metrics.count.mae for pt in sweep.pareto_frontier]
    frontier_maps = [pt.metrics.map50 for pt in sweep.pareto_frontier]
    if frontier_maes:
        ax.plot(
            frontier_maes,
            frontier_maps,
            color="#d62728",
            linewidth=2.0,
            linestyle="--",
            marker="o",
            markersize=6,
            label="Pareto frontier",
        )

    best_ap = sweep.best_map50_point
    ax.scatter(
        [best_ap.metrics.count.mae],
        [best_ap.metrics.map50],
        marker="^",
        s=140,
        color="#1f77b4",
        edgecolors="black",
        zorder=5,
        label=f"Best mAP@50 (conf={best_ap.conf_threshold:.2f})",
    )

    best_mae = sweep.best_mae_point
    ax.scatter(
        [best_mae.metrics.count.mae],
        [best_mae.metrics.map50],
        marker="*",
        s=180,
        color="#2ca02c",
        edgecolors="black",
        zorder=5,
        label=f"Best MAE (conf={best_mae.conf_threshold:.2f})",
    )

    ax.set_title(title)
    ax.set_xlabel("Shelf Count MAE (lower is better)")
    ax.set_ylabel("mAP@50 (higher is better)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)
    return _finalize_figure(fig, output_path)


def plot_count_residuals(
    records: Sequence[PerImageCountRecord],
    *,
    title: str = "Shelf Count Residual Distribution (pred - gt)",
    output_path: Path | None = None,
) -> Figure:
    """Plot histogram of per-image count residuals (pred_count - gt_count)."""
    fig = Figure(figsize=(8.0, 5.0))
    ax = fig.add_subplot(1, 1, 1)

    residuals = np.asarray([r.residual for r in records], dtype=np.float64)
    if residuals.size > 0:
        n_bins = min(30, max(5, int(np.sqrt(residuals.size))))
        ax.hist(
            residuals,
            bins=n_bins,
            color="#4c78a8",
            edgecolor="white",
            alpha=0.85,
        )
        mean_bias = float(np.mean(residuals))
        mae = float(np.mean(np.abs(residuals)))
        ax.axvline(0.0, color="#2ca02c", linestyle="--", linewidth=1.6, label="Zero error")
        ax.axvline(
            mean_bias,
            color="#d62728",
            linestyle="-",
            linewidth=1.6,
            label=f"Mean bias = {mean_bias:+.2f} (MAE = {mae:.2f})",
        )
        ax.legend(loc="best", fontsize=9)
    else:
        ax.text(
            0.5,
            0.5,
            "No count records available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_title(title)
    ax.set_xlabel("Count Residual (pred_count - gt_count)")
    ax.set_ylabel("Image Count")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    return _finalize_figure(fig, output_path)


def plot_detection_grid(
    samples: Sequence[DetectionGridSample],
    *,
    max_cols: int = 2,
    conf_threshold: float = 0.25,
    output_path: Path | None = None,
) -> Figure:
    """Plot a grid of shelf images with green GT boxes and orange predicted boxes.

    Callers must pass public benchmarks (`SKU-110K`/`RPC`) or Stage-0 `YuNet`-sanitized
    frames only (never raw live-store or Hyderabad `I2` media).
    """
    if max_cols < 1:
        raise ValueError(f"max_cols must be >= 1, got {max_cols}")

    if not samples:
        fig = Figure(figsize=(6.0, 4.0))
        ax = fig.add_subplot(1, 1, 1)
        ax.text(0.5, 0.5, "No detection samples", ha="center", va="center")
        ax.axis("off")
        return _finalize_figure(fig, output_path)

    n_samples = len(samples)
    cols = min(max_cols, n_samples)
    rows = math.ceil(n_samples / cols)
    fig = Figure(figsize=(5.5 * cols, 4.5 * rows))

    for idx, sample in enumerate(samples, start=1):
        ax = fig.add_subplot(rows, cols, idx)
        ax.imshow(sample.image_rgb)

        for box in sample.gt_boxes:
            rect = patches.Rectangle(
                (box.x1, box.y1),
                box.x2 - box.x1,
                box.y2 - box.y1,
                linewidth=1.4,
                edgecolor="#2ca02c",
                facecolor="none",
            )
            ax.add_patch(rect)

        kept_preds = [b for b in sample.pred_boxes if b.score >= conf_threshold]
        for pred in kept_preds:
            rect = patches.Rectangle(
                (pred.x1, pred.y1),
                pred.x2 - pred.x1,
                pred.y2 - pred.y1,
                linewidth=1.2,
                edgecolor="#ff7f0e",
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)

        ax.set_title(
            f"{sample.image_id} | GT={len(sample.gt_boxes)} Pred={len(kept_preds)} "
            f"(conf>={conf_threshold:.2f})",
            fontsize=9,
        )
        ax.axis("off")

    return _finalize_figure(fig, output_path)
