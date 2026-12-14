"""Training and evaluation orchestration for Team 29 SKU-110K dense detectors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import yaml
from PIL import Image

from src.data.hf_registry import push_artifact
from src.evaluation.detection_eval import (
    DetectionMetrics,
    EvalManifest,
    GroundTruthImage,
    ImagePrediction,
    PerImageCountRecord,
    PredictedBox,
    SweepResult,
    evaluate_detections,
    load_yolo_labels_dir,
    run_goldman_sweep,
    write_eval_manifest,
)
from src.inference.tiling import (
    StaticTileSlicer,
    TileDetection,
    detections_to_predicted_boxes,
    export_yolo_predictions_dir,
    load_static_image_bgr,
)
from src.training.config import DetectorTrainConfig, NmsMode, load_train_config

if TYPE_CHECKING:
    import mlflow as mlflow_types
    from ultralytics import YOLO as UltralyticsYOLO

logger = logging.getLogger(__name__)

_COMMIT_SHA_RE = re.compile(r"(?:^|/)([0-9a-f]{40})(?:$|[/?#])")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_END2END_MAX_DET = 300
_ULTRALYTICS_MIN_DUAL_HEAD_VERSION = (8, 4, 225)
_ALLOWED_BENCHMARK_DATASETS_FOR_TILING: frozenset[str] = frozenset({"sku110k"})
_VALID_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
_DEFAULT_SPLITS_CSV = Path(__file__).resolve().parents[2] / "data" / "manifests" / "splits.csv"
_DFINE_NOT_IMPLEMENTED_MSG = (
    "DFineBackend real training/inference and 6-field YOLO exporter are scheduled for "
    "CP2-2 (#18); configs/d4_dfine_s.yaml and --dry-run remain supported."
)


def _is_valid_xyxy_box(x1: float, y1: float, x2: float, y2: float) -> bool:
    """Return True when pixel xyxy coordinates are finite and have positive width and height."""
    return all(math.isfinite(coord) for coord in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1


@dataclass(frozen=True, slots=True)
class _ResolvedEvalMode:
    """Resolved evaluation mode name and sweep settings for a training backend."""

    mode_name: str
    predict_nms_mode: NmsMode
    max_det: int
    iou_thresholds: list[float | None]
    headline_iou: float | None


@dataclass(frozen=True, slots=True)
class TrainArtifacts:
    """Artifacts emitted by a detector training backend."""

    checkpoint_path: Path
    output_dir: Path
    extra_paths: dict[str, Path] = field(default_factory=dict)


class DetectorBackend(Protocol):
    """Backend protocol abstracting Ultralytics YOLO and D-FINE training/inference."""

    def train(
        self,
        config: DetectorTrainConfig,
        data_yaml: Path,
        output_dir: Path,
    ) -> TrainArtifacts:
        """Train detector weights and return local artifact paths."""

    def predict(
        self,
        config: DetectorTrainConfig,
        artifacts: TrainArtifacts,
        image_paths: Mapping[str, Path],
        *,
        nms_mode: NmsMode = "nms_auto",
    ) -> list[ImagePrediction]:
        """Run inference over image_paths and return ImagePrediction records."""


def seed_everything(seed: int) -> None:
    """Deterministically seed Python, NumPy, and PyTorch (if installed)."""
    # Note: PYTHONHASHSEED affects child processes spawned after this call.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        logger.debug("torch not installed; skipping torch deterministic seeding")


def get_git_sha(repo_dir: Path | None = None) -> str:
    """Return current git HEAD SHA or 'unknown' when git metadata is unavailable."""
    resolved_repo = repo_dir if repo_dir is not None else Path(__file__).resolve().parents[2]
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=resolved_repo,
            check=True,
            capture_output=True,
            text=True,
        )
        sha = res.stdout.strip()
        return sha if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _compute_split_content_sha256(
    data_yaml: Path,
    ground_truths: Sequence[GroundTruthImage],
) -> str:
    """Compute deterministic SHA-256 over data_yaml bytes and loaded ground-truth boxes."""
    digest = hashlib.sha256()
    if data_yaml.is_file():
        digest.update(data_yaml.read_bytes())
    for gt in sorted(ground_truths, key=lambda item: item.image_id):
        sorted_boxes = sorted(
            (round(b.x1, 6), round(b.y1, 6), round(b.x2, 6), round(b.y2, 6)) for b in gt.boxes
        )
        digest.update(f"{gt.image_id}:{gt.width}x{gt.height}:{sorted_boxes}\n".encode())
    return digest.hexdigest()


def _parse_expected_csv_int(
    row: Mapping[str, str],
    field: str,
    actual: int,
    *,
    split: str,
    splits_csv: Path,
) -> bool:
    """Verify optional integer column in splits.csv matches actual count."""
    raw_value = (row.get(field) or "").strip()
    if not raw_value:
        return True
    try:
        expected = int(raw_value)
    except ValueError:
        logger.warning(
            "Invalid %s %r for split %r in %s; falling back to content SHA-256.",
            field,
            raw_value,
            split,
            splits_csv,
        )
        return False
    if actual != expected:
        logger.warning(
            "Mounted split %r has %s=%d vs %d in %s; falling back to content SHA-256.",
            split,
            field,
            actual,
            expected,
            splits_csv,
        )
        return False
    return True


def _resolve_split_shas(
    data_yaml: Path,
    ground_truths: Sequence[GroundTruthImage],
    *,
    split: str | None = None,
    dataset_name: str = "sku110k",
    splits_csv_path: Path | None = None,
) -> tuple[str, str]:
    """Return (split_manifest_sha256, loaded_content_sha256)."""
    content_sha = _compute_split_content_sha256(data_yaml, ground_truths)
    splits_csv = splits_csv_path if splits_csv_path is not None else _DEFAULT_SPLITS_CSV
    if not (splits_csv.is_file() and split is not None):
        return content_sha, content_sha

    matched_row: dict[str, str] | None = None
    with splits_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if (row.get("split") or "").strip() != split:
                continue
            if "dataset" in row and (row.get("dataset") or "").strip() != dataset_name:
                continue
            matched_row = row
            break

    if matched_row is None:
        logger.warning(
            "Split %r not found in %s; falling back to content SHA-256.",
            split,
            splits_csv,
        )
        return content_sha, content_sha

    split_sha = (matched_row.get("split_sha256") or "").strip()
    if not _SHA256_HEX_RE.fullmatch(split_sha):
        logger.warning(
            "Invalid split_sha256 %r for split %r in %s; falling back to content SHA-256.",
            split_sha,
            split,
            splits_csv,
        )
        return content_sha, content_sha

    total_boxes = sum(len(gt.boxes) for gt in ground_truths)
    counts_match = _parse_expected_csv_int(
        matched_row,
        "image_count",
        len(ground_truths),
        split=split,
        splits_csv=splits_csv,
    ) and _parse_expected_csv_int(
        matched_row,
        "valid_box_count",
        total_boxes,
        split=split,
        splits_csv=splits_csv,
    )

    expected_label_sha = (matched_row.get("label_sha256") or "").strip()
    labels_match = True
    if expected_label_sha:
        if not _SHA256_HEX_RE.fullmatch(expected_label_sha):
            logger.warning(
                "Invalid label_sha256 %r for split %r in %s; falling back to content SHA-256.",
                expected_label_sha,
                split,
                splits_csv,
            )
            labels_match = False
        elif data_yaml.is_file():
            from src.data.audit_sku110k import compute_labels_dir_sha256

            try:
                _, labels_dir = _resolve_split_dirs(data_yaml, split)
                actual_label_sha = compute_labels_dir_sha256(labels_dir)
            except (FileNotFoundError, ValueError) as exc:
                logger.warning(
                    "Unable to verify label_sha256 for split %r from %s (%s); "
                    "falling back to content SHA-256.",
                    split,
                    data_yaml,
                    exc,
                )
                labels_match = False
            else:
                if actual_label_sha != expected_label_sha:
                    logger.warning(
                        "Mounted split %r has label_sha256=%s vs %s in %s; falling back to content SHA-256.",
                        split,
                        actual_label_sha,
                        expected_label_sha,
                        splits_csv,
                    )
                    labels_match = False

    if counts_match and labels_match:
        return split_sha, content_sha
    return content_sha, content_sha


def _parse_manifest_int(
    row: Mapping[str, str],
    column: str,
    *,
    split: str,
    splits_csv: Path,
) -> int:
    raw_value = (row.get(column) or "").strip()
    if not raw_value:
        raise ValueError(f"Missing {column!r} for split {split!r} in {splits_csv}")
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer {raw_value!r} for column {column!r} (split={split!r}) in {splits_csv}"
        ) from exc


def validate_splits_manifest_entry(
    data_yaml: Path,
    ground_truths: Sequence[GroundTruthImage],
    *,
    split: str,
    dataset_name: str = "sku110k",
    splits_csv_path: Path | None = None,
) -> str:
    """Strictly validate splits.csv counts, clipped_box_count, and label_sha256."""
    splits_csv = splits_csv_path if splits_csv_path is not None else _DEFAULT_SPLITS_CSV
    if not splits_csv.is_file():
        raise FileNotFoundError(f"splits.csv not found: {splits_csv}")

    matched_row: dict[str, str] | None = None
    with splits_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("split") or "").strip() != split:
                continue
            if "dataset" in row and (row.get("dataset") or "").strip() != dataset_name:
                continue
            matched_row = row
            break

    if matched_row is None:
        raise ValueError(f"Split {split!r} (dataset={dataset_name!r}) missing from {splits_csv}")

    split_sha = (matched_row.get("split_sha256") or "").strip()
    if not _SHA256_HEX_RE.fullmatch(split_sha):
        raise ValueError(f"Invalid split_sha256 {split_sha!r} for split {split!r} in {splits_csv}")

    expected_imgs = _parse_manifest_int(
        matched_row, "image_count", split=split, splits_csv=splits_csv
    )
    if len(ground_truths) != expected_imgs:
        raise ValueError(
            f"image_count mismatch for split {split!r}: actual={len(ground_truths)} vs {expected_imgs}"
        )

    expected_boxes = _parse_manifest_int(
        matched_row, "valid_box_count", split=split, splits_csv=splits_csv
    )
    actual_boxes = sum(len(gt.boxes) for gt in ground_truths)
    if actual_boxes != expected_boxes:
        raise ValueError(
            f"valid_box_count mismatch for split {split!r}: actual={actual_boxes} vs {expected_boxes}"
        )

    raw_clipped = (matched_row.get("clipped_box_count") or "").strip()
    if raw_clipped:
        clipped_count = _parse_manifest_int(
            matched_row, "clipped_box_count", split=split, splits_csv=splits_csv
        )
        if clipped_count < 0 or clipped_count > expected_boxes:
            raise ValueError(
                f"Invalid clipped_box_count={clipped_count} for split {split!r} (valid={expected_boxes})"
            )

    expected_label_sha = (matched_row.get("label_sha256") or "").strip()
    if expected_label_sha:
        if not _SHA256_HEX_RE.fullmatch(expected_label_sha):
            raise ValueError(
                f"Invalid label_sha256 {expected_label_sha!r} for split {split!r} in {splits_csv}"
            )
        from src.data.audit_sku110k import compute_labels_dir_sha256

        _, labels_dir = _resolve_split_dirs(data_yaml, split)
        actual_label_sha = compute_labels_dir_sha256(labels_dir)
        if actual_label_sha != expected_label_sha:
            raise ValueError(
                f"label_sha256 mismatch for split {split!r}: "
                f"actual={actual_label_sha} vs {expected_label_sha}"
            )

    return split_sha


def compute_split_manifest_sha256(
    data_yaml: Path,
    ground_truths: Sequence[GroundTruthImage],
    *,
    split: str | None = None,
    dataset_name: str = "sku110k",
    splits_csv_path: Path | None = None,
) -> str:
    """Compute SHA-256 fingerprint of the dataset split manifest or labels."""
    split_sha, _ = _resolve_split_shas(
        data_yaml,
        ground_truths,
        split=split,
        dataset_name=dataset_name,
        splits_csv_path=splits_csv_path,
    )
    return split_sha


def _resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    yaml_path = data_yaml.resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YOLO data YAML not found: {data_yaml}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or split not in raw:
        raise ValueError(f"data_yaml {yaml_path} must define split key {split!r}")

    raw_path = raw.get("path")
    if raw_path is None or str(raw_path).strip() == "":
        base_dir = yaml_path.parent
    else:
        candidate = Path(str(raw_path))
        base_dir = (
            candidate if candidate.is_absolute() else (yaml_path.parent / candidate).resolve()
        )

    split_entry = Path(str(raw[split]))
    images_dir = split_entry if split_entry.is_absolute() else (base_dir / split_entry).resolve()
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Split images directory not found: {images_dir}")

    # Standard YOLO layout: .../images/<split> -> .../labels/<split>
    if images_dir.parent.name == "images":
        labels_dir = images_dir.parent.parent / "labels" / images_dir.name
    else:
        labels_dir = images_dir.parent / "labels"
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Split labels directory not found: {labels_dir}")
    return images_dir, labels_dir


def load_dataset_split_from_yaml(
    data_yaml: Path,
    split: str,
) -> tuple[list[GroundTruthImage], dict[str, Path]]:
    """Load GroundTruthImage records and image paths from a YOLO data YAML."""
    images_dir, labels_dir = _resolve_split_dirs(data_yaml, split)
    valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    image_paths: dict[str, Path] = {}
    image_sizes: dict[str, tuple[int, int]] = {}

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in valid_suffixes:
            continue
        image_id = img_path.stem
        if image_id in image_paths:
            raise ValueError(
                f"Duplicate image stem {image_id!r} in {images_dir}: "
                f"{image_paths[image_id].name!r} and {img_path.name!r}"
            )
        with Image.open(img_path) as im:
            width, height = im.size
        image_paths[image_id] = img_path
        image_sizes[image_id] = (width, height)

    if not image_sizes:
        raise ValueError(f"No images found in {images_dir}")

    ground_truths = load_yolo_labels_dir(labels_dir, image_sizes)
    return ground_truths, image_paths


class UltralyticsBackend:
    """Ultralytics YOLO11s / YOLO26s training and prediction backend."""

    @staticmethod
    def _check_ultralytics_version_for_dual_head(version_str: str) -> None:
        """Ensure installed ultralytics >= 8.4.225 when YOLO26 end2end_no_nms is requested."""
        match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", version_str)
        if match is None:
            raise RuntimeError(
                f"Unable to parse ultralytics version {version_str!r}; "
                "YOLO26 'end2end_no_nms' requires ultralytics>=8.4.225 "
                "(8.4.8 ignores the `nms` argument on YOLO26 checkpoints)."
            )
        parsed = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if parsed < _ULTRALYTICS_MIN_DUAL_HEAD_VERSION:
            raise RuntimeError(
                f"Installed ultralytics {version_str!r} is below 8.4.225; "
                "ultralytics 8.4.8 ignores `nms` on YOLO26 checkpoints. "
                "Upgrade to ultralytics>=8.4.225 to run 'end2end_no_nms'."
            )

    @staticmethod
    def build_predict_kwargs(
        config: DetectorTrainConfig,
        *,
        nms_mode: NmsMode,
        imgsz_override: int | tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Build Ultralytics model.predict kwargs for nms_auto vs. end2end_no_nms."""
        base: dict[str, Any] = {
            "imgsz": imgsz_override if imgsz_override is not None else config.imgsz,
            "conf": config.ultralytics.predict_conf_floor,
            "device": config.ultralytics.device,
            "verbose": False,
        }
        if nms_mode == "nms_auto":
            base["nms"] = None
            base["iou"] = 0.90
            base["max_det"] = config.ultralytics.max_det
        elif nms_mode == "end2end_no_nms":
            base["nms"] = False
            base["max_det"] = min(config.ultralytics.max_det, _END2END_MAX_DET)
        else:
            raise ValueError(f"Unsupported Ultralytics nms_mode: {nms_mode!r}")
        return base

    def train(
        self,
        config: DetectorTrainConfig,
        data_yaml: Path,
        output_dir: Path,
    ) -> TrainArtifacts:
        """Train an Ultralytics YOLO model and preserve unfused best.pt weights."""
        import ultralytics
        from ultralytics import YOLO

        _verify_cuda_if_requested(
            config,
            import_torch_if_missing=getattr(ultralytics, "__file__", None) is not None,
        )

        if "end2end_no_nms" in config.ultralytics.nms_modes:
            self._check_ultralytics_version_for_dual_head(
                str(getattr(ultralytics, "__version__", ""))
            )

        seed_everything(config.seed)
        output_dir.mkdir(parents=True, exist_ok=True)
        model: UltralyticsYOLO = YOLO(config.model_name)

        train_kwargs: dict[str, Any] = {
            "data": str(data_yaml),
            "epochs": config.epochs,
            "imgsz": config.imgsz,
            "batch": config.batch,
            "seed": config.seed,
            "deterministic": True,
            "optimizer": config.ultralytics.optimizer,
            "lr0": config.ultralytics.lr0,
            "lrf": config.ultralytics.lrf,
            "weight_decay": config.ultralytics.weight_decay,
            "warmup_epochs": config.ultralytics.warmup_epochs,
            "mosaic": config.ultralytics.mosaic,
            "close_mosaic": config.ultralytics.close_mosaic,
            "patience": config.ultralytics.patience,
            "workers": config.ultralytics.workers,
            "amp": config.ultralytics.amp,
            "device": config.ultralytics.device,
            "project": str(output_dir),
            "name": config.run_id,
            "exist_ok": True,
        }
        # Ultralytics saves .pt checkpoints unfused; model.fuse() is never called prior to eval.
        model.train(**train_kwargs)

        run_dir = output_dir / config.run_id
        best_pt = run_dir / "weights" / "best.pt"
        if not best_pt.is_file():
            last_pt = run_dir / "weights" / "last.pt"
            if last_pt.is_file():
                best_pt = last_pt
            else:
                raise FileNotFoundError(
                    f"Expected checkpoint not found under {run_dir / 'weights'}"
                )

        extra: dict[str, Path] = {}
        last_pt = run_dir / "weights" / "last.pt"
        if last_pt.is_file():
            extra["last_pt"] = last_pt
        return TrainArtifacts(checkpoint_path=best_pt, output_dir=run_dir, extra_paths=extra)

    @staticmethod
    def _extract_valid_boxes(
        result: Any,
    ) -> tuple[list[tuple[float, float, float, float, float, int]], int]:
        """Extract finite, positive-area raw detections and count degenerate ones."""
        boxes_obj = getattr(result, "boxes", None)
        valid: list[tuple[float, float, float, float, float, int]] = []
        dropped = 0
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy_list = boxes_obj.xyxy.cpu().tolist()
            conf_list = boxes_obj.conf.cpu().tolist()
            cls_list = boxes_obj.cls.cpu().tolist()
            for coords, score, cls_raw in zip(xyxy_list, conf_list, cls_list, strict=True):
                x1 = float(coords[0])
                y1 = float(coords[1])
                x2 = float(coords[2])
                y2 = float(coords[3])
                if not _is_valid_xyxy_box(x1, y1, x2, y2):
                    dropped += 1
                    continue
                valid.append((x1, y1, x2, y2, float(score), int(cls_raw)))
        return valid, dropped

    @classmethod
    def _extract_result_tile_detections(cls, result: Any) -> tuple[list[TileDetection], int]:
        valid_rows, dropped = cls._extract_valid_boxes(result)
        return (
            [
                TileDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=score,
                    class_id=class_id,
                )
                for x1, y1, x2, y2, score, class_id in valid_rows
            ],
            dropped,
        )

    @staticmethod
    def _warn_dropped_degenerate_boxes(
        dropped_count: int,
        image_count: int,
        nms_mode: NmsMode,
    ) -> None:
        if dropped_count > 0:
            logger.warning(
                "Dropped %d degenerate raw Ultralytics box prediction(s) "
                "(non-finite or non-positive width/height) across %d image(s) [nms_mode=%s].",
                dropped_count,
                image_count,
                nms_mode,
            )

    def predict(
        self,
        config: DetectorTrainConfig,
        artifacts: TrainArtifacts,
        image_paths: Mapping[str, Path],
        *,
        nms_mode: NmsMode = "nms_auto",
    ) -> list[ImagePrediction]:
        """Run Ultralytics prediction on images using the unfused checkpoint."""
        if (
            config.tiling.enabled
            and config.dataset_name not in _ALLOWED_BENCHMARK_DATASETS_FOR_TILING
        ):
            raise ValueError(
                f"Tiled inference with source_policy='public_benchmark_exempt' is restricted to "
                f"public benchmark datasets {sorted(_ALLOWED_BENCHMARK_DATASETS_FOR_TILING)}, got "
                f"dataset_name={config.dataset_name!r}. Live or private store images must first be "
                "sanitized via src.data.privacy.FacePrivacyFilter."
            )

        import ultralytics
        from ultralytics import YOLO

        if nms_mode == "end2end_no_nms":
            self._check_ultralytics_version_for_dual_head(
                str(getattr(ultralytics, "__version__", ""))
            )

        model: UltralyticsYOLO = YOLO(str(artifacts.checkpoint_path))
        ordered_ids = sorted(image_paths)
        chunk_size = max(1, min(config.batch, 16))
        dropped_degenerate_boxes = 0
        progress = _EvalProgressTracker(nms_mode, len(ordered_ids))

        if config.tiling.enabled:
            tile_w, tile_h = config.tiling.tile_size
            tile_imgsz: int | tuple[int, int] = tile_w if tile_w == tile_h else (tile_h, tile_w)
            predict_kwargs = self.build_predict_kwargs(
                config,
                nms_mode=nms_mode,
                imgsz_override=tile_imgsz,
            )
            effective_max_det = int(predict_kwargs["max_det"])
            slicer = StaticTileSlicer(
                tile_size=config.tiling.tile_size,
                overlap_ratio=config.tiling.overlap_ratio,
                merge_iou=config.tiling.merge_iou,
                max_det=effective_max_det,
            )

            def _predict_tile_batch(
                crops: Sequence[np.ndarray],
            ) -> list[list[TileDetection]]:
                nonlocal dropped_degenerate_boxes
                results = list(model.predict(source=list(crops), stream=True, **predict_kwargs))
                if len(results) != len(crops):
                    raise RuntimeError(
                        f"Ultralytics tiled predict returned {len(results)} result(s) "
                        f"for {len(crops)} tile(s)"
                    )
                batch_dets: list[list[TileDetection]] = []
                for res in results:
                    tile_dets, dropped = self._extract_result_tile_detections(res)
                    dropped_degenerate_boxes += dropped
                    batch_dets.append(tile_dets)
                return batch_dets

            tiled_predictions: list[ImagePrediction] = []
            for idx, image_id in enumerate(ordered_ids, start=1):
                image_bgr = load_static_image_bgr(
                    image_paths[image_id], source_policy="public_benchmark_exempt"
                )
                merged = slicer.predict(
                    image_bgr,
                    tile_batch_predictor=_predict_tile_batch,
                    batch_size=chunk_size,
                    input_mode="static_photo",
                )
                tiled_predictions.append(
                    ImagePrediction(
                        image_id=image_id,
                        boxes=detections_to_predicted_boxes(merged),
                    )
                )
                progress.update(idx)
            self._warn_dropped_degenerate_boxes(
                dropped_degenerate_boxes, len(ordered_ids), nms_mode
            )
            return tiled_predictions

        predict_kwargs = self.build_predict_kwargs(config, nms_mode=nms_mode)
        predictions: list[ImagePrediction] = []
        for start in range(0, len(ordered_ids), chunk_size):
            chunk_ids = ordered_ids[start : start + chunk_size]
            chunk_sources = [str(image_paths[img_id]) for img_id in chunk_ids]
            chunk_results = list(model.predict(source=chunk_sources, stream=True, **predict_kwargs))
            if len(chunk_results) != len(chunk_ids):
                raise RuntimeError(
                    f"Ultralytics predict returned {len(chunk_results)} result(s) "
                    f"for {len(chunk_ids)} input image(s)"
                )
            for image_id, result in zip(chunk_ids, chunk_results, strict=True):
                valid_rows, dropped = self._extract_valid_boxes(result)
                dropped_degenerate_boxes += dropped
                pred_boxes = [
                    PredictedBox(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        score=score,
                        class_id=class_id,
                    )
                    for x1, y1, x2, y2, score, class_id in valid_rows
                ]
                predictions.append(ImagePrediction(image_id=image_id, boxes=pred_boxes))
            progress.update(start + len(chunk_ids))
        self._warn_dropped_degenerate_boxes(dropped_degenerate_boxes, len(ordered_ids), nms_mode)
        return predictions


class DFineBackend:
    """Subprocess adapter for D-FINE dense detector training and inference."""

    def _validate_repo(self, config: DetectorTrainConfig) -> Path:
        if not config.dfine.repo_dir:
            raise FileNotFoundError(
                "D-FINE repository path is missing (`dfine.repo_dir` is unset). "
                "Clone https://github.com/Peterande/D-FINE and set `dfine.repo_dir` in the YAML config."
            )
        repo_path = Path(config.dfine.repo_dir).resolve()
        if not repo_path.is_dir():
            raise FileNotFoundError(
                f"D-FINE repository directory does not exist: {repo_path}. "
                "Clone D-FINE to that path or update `dfine.repo_dir` in the YAML config."
            )
        return repo_path

    def _resolve_dfine_config(self, repo_path: Path, config: DetectorTrainConfig) -> Path:
        if not config.dfine.config_path:
            raise ValueError("dfine.config_path must be set for D-FINE")
        dfine_cfg = Path(config.dfine.config_path)
        if not dfine_cfg.is_absolute():
            dfine_cfg = repo_path / dfine_cfg
        dfine_cfg = dfine_cfg.resolve()
        if not dfine_cfg.is_file():
            raise FileNotFoundError(f"D-FINE model config not found: {dfine_cfg}")
        return dfine_cfg

    def train(
        self,
        config: DetectorTrainConfig,
        data_yaml: Path,
        output_dir: Path,
    ) -> TrainArtifacts:
        """Fail closed until CP2-2 (#18) verified D-FINE training runner lands."""
        del data_yaml
        repo_path = self._validate_repo(config)
        train_script = (repo_path / config.dfine.train_script).resolve()
        if not train_script.is_file():
            raise FileNotFoundError(f"D-FINE training script not found: {train_script}")
        self._resolve_dfine_config(repo_path, config)
        if config.dfine.weights_path:
            weights_path = Path(config.dfine.weights_path)
            if not weights_path.is_absolute():
                weights_path = repo_path / weights_path
            weights_path.resolve()
        run_dir = output_dir.resolve() / config.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        raise NotImplementedError(_DFINE_NOT_IMPLEMENTED_MSG)

    def predict(
        self,
        config: DetectorTrainConfig,
        artifacts: TrainArtifacts,
        image_paths: Mapping[str, Path],
        *,
        nms_mode: NmsMode = "nms_auto",
    ) -> list[ImagePrediction]:
        """Fail closed until CP2-2 (#18) D-FINE 6-field YOLO exporter lands."""
        del image_paths, nms_mode
        repo_path = self._validate_repo(config)
        infer_script = (repo_path / config.dfine.infer_script).resolve()
        if not infer_script.is_file():
            raise FileNotFoundError(f"D-FINE inference script not found: {infer_script}")
        self._resolve_dfine_config(repo_path, config)
        artifacts.checkpoint_path.resolve()
        pred_parent = artifacts.output_dir.resolve()
        pred_parent.mkdir(parents=True, exist_ok=True)
        Path(tempfile.mkdtemp(prefix="predictions_", dir=pred_parent))
        raise NotImplementedError(_DFINE_NOT_IMPLEMENTED_MSG)


def _select_backend(config: DetectorTrainConfig) -> DetectorBackend:
    if config.backend == "ultralytics":
        return UltralyticsBackend()
    if config.backend == "dfine":
        return DFineBackend()
    raise ValueError(f"Unsupported backend: {config.backend!r}")


def _extract_commit_sha(commit_url: str) -> str:
    match = _COMMIT_SHA_RE.search(commit_url)
    if match is None:
        raise ValueError(f"Could not extract 40-char commit SHA from HF URL: {commit_url!r}")
    return match.group(1)


def _log_to_mlflow(
    config: DetectorTrainConfig,
    manifest: EvalManifest,
    manifest_path: Path,
    *,
    require_mlflow: bool,
) -> None:
    if not config.mlflow.enabled:
        if require_mlflow:
            raise ValueError("--require-mlflow cannot be combined with mlflow.enabled=false")
        return
    try:
        import mlflow as _mlflow
    except ImportError as exc:
        if require_mlflow:
            raise RuntimeError(
                "MLflow logging requested (--require-mlflow), but mlflow is not installed."
            ) from exc
        logger.warning("mlflow is not installed; skipping MLflow logging for %s", manifest.run_id)
        return

    try:
        mlflow: mlflow_types = _mlflow
        if config.mlflow.tracking_uri:
            mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)
        run_name = config.mlflow.run_name or manifest.run_id
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "experiment_id": manifest.experiment_id,
                    "run_id": manifest.run_id,
                    "backend": config.backend,
                    "model_family": manifest.model_family,
                    "imgsz": config.imgsz,
                    "epochs": config.epochs,
                    "batch": config.batch,
                    "seed": config.seed,
                    **{f"inf_{k}": v for k, v in manifest.inference_params.items()},
                }
            )
            hl = manifest.headline_metrics
            mlflow.log_metrics(
                {
                    "map50": hl.map50,
                    "map50_95": hl.map50_95,
                    "precision_at_conf": hl.precision_at_conf,
                    "recall_at_conf": hl.recall_at_conf,
                    "count_mae": hl.count.mae,
                    "count_rmse": hl.count.rmse,
                    "signed_count_bias": hl.count.signed_bias,
                    "exact_count_rate": hl.count.exact_count_rate,
                }
            )
            mlflow.log_artifact(str(manifest_path))
    except Exception as exc:
        if require_mlflow:
            raise
        logger.warning(
            "MLflow logging failed for %s (%s); keeping written manifest %s",
            manifest.run_id,
            exc,
            manifest_path,
        )


def _resolve_eval_modes_and_sweeps(config: DetectorTrainConfig) -> list[_ResolvedEvalMode]:
    """Resolve effective mode names, max_det caps, and Goldman IoU grids for a config."""
    if config.backend == "dfine":
        return [
            _ResolvedEvalMode(
                mode_name="dfine_end2end",
                predict_nms_mode="nms_auto",
                max_det=min(config.dfine.max_det, config.eval_sweep.max_det),
                iou_thresholds=[None],
                headline_iou=None,
            )
        ]

    resolved: list[_ResolvedEvalMode] = []
    for mode in config.ultralytics.nms_modes:
        if mode == "end2end_no_nms":
            resolved.append(
                _ResolvedEvalMode(
                    mode_name="end2end_no_nms",
                    predict_nms_mode="end2end_no_nms",
                    max_det=min(
                        config.ultralytics.max_det,
                        config.eval_sweep.max_det,
                        _END2END_MAX_DET,
                    ),
                    iou_thresholds=[None],
                    headline_iou=None,
                )
            )
        else:
            resolved.append(
                _ResolvedEvalMode(
                    mode_name="nms_auto",
                    predict_nms_mode="nms_auto",
                    max_det=min(config.ultralytics.max_det, config.eval_sweep.max_det),
                    iou_thresholds=list(config.eval_sweep.iou_thresholds),
                    headline_iou=config.eval_sweep.headline_iou,
                )
            )
    return resolved


def _resolve_manifest_path(
    base_manifest_out: Path,
    mode_name: str,
    total_modes: int,
) -> Path:
    if total_modes == 1:
        return base_manifest_out
    return base_manifest_out.with_name(
        f"{base_manifest_out.stem}_{mode_name}{base_manifest_out.suffix}"
    )


class _EvalProgressTracker:
    """Emit throttled flushed evaluation progress lines across chunks or tiled images."""

    def __init__(
        self,
        mode: str,
        total: int,
        *,
        image_interval: int = 25,
        time_interval_s: float = 15.0,
    ) -> None:
        self._mode = mode
        self._total = total
        self._image_interval = image_interval
        self._time_interval_s = time_interval_s
        self._start_t = time.monotonic()
        self._last_log_t = self._start_t
        self._last_log_done = 0

    def update(self, done: int) -> None:
        """Emit progress if interval elapsed or final image reached."""
        if self._total <= 0:
            return
        now = time.monotonic()
        if (
            done >= self._total
            or (done - self._last_log_done) >= self._image_interval
            or (now - self._last_log_t) >= self._time_interval_s
        ):
            elapsed = now - self._start_t
            pct = (100.0 * done) / float(self._total)
            eta = (elapsed * (self._total - done) / float(done)) if 0 < done < self._total else 0.0
            print(
                f"[EVAL {self._mode}] {done}/{self._total} images ({pct:.1f}%) | "
                f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )
            self._last_log_t = now
            self._last_log_done = done


def _requests_cuda_device(device: str) -> bool:
    """Return True when an Ultralytics device string targets CUDA GPU(s)."""
    normalized = str(device).strip().lower()
    return normalized not in {"", "cpu", "mps"}


def _verify_cuda_if_requested(
    config: DetectorTrainConfig,
    *,
    import_torch_if_missing: bool = False,
) -> None:
    """Fail fast when CUDA is requested and loaded PyTorch reports no CUDA device."""
    if config.backend != "ultralytics" or not _requests_cuda_device(config.ultralytics.device):
        return
    torch_mod: Any = sys.modules.get("torch")
    if torch_mod is None and import_torch_if_missing:
        try:
            import torch as imported_torch

            torch_mod = imported_torch
        except ImportError:
            torch_mod = None
    if torch_mod is not None and not bool(torch_mod.cuda.is_available()):
        raise RuntimeError(
            f"CUDA device {config.ultralytics.device!r} requested for {config.run_id}, "
            "but torch.cuda.is_available() returned False."
        )


def _emit_stage(stage_num: int, total_stages: int, label: str, t0: float) -> None:
    """Emit a single-line flushed stage banner with elapsed wall-clock seconds."""
    elapsed = time.monotonic() - t0
    print(f"[STAGE {stage_num}/{total_stages}] {label} (elapsed={elapsed:.1f}s)", flush=True)


def preflight_training(
    config: DetectorTrainConfig,
    *,
    data_yaml: Path | None,
    push_hf: bool = False,
    strict_splits: bool = False,
    repo_dir: Path | None = None,
    git_sha: str | None = None,
    verify_cuda: bool = False,
) -> str:
    """Run fast-fail (<2s) preflight checks and print flushed configuration summary."""
    resolved_git_sha = git_sha if git_sha is not None else get_git_sha(repo_dir=repo_dir)
    resolved_modes = [m.mode_name for m in _resolve_eval_modes_and_sweeps(config)]
    print(
        f"[PREFLIGHT] run_id={config.run_id} | imgsz={config.imgsz} | "
        f"tiling={config.tiling.enabled} | nms_modes={resolved_modes} | "
        f"strict_splits={strict_splits} | push_hf={push_hf} | git_sha={resolved_git_sha}",
        flush=True,
    )

    if push_hf and resolved_git_sha == "unknown":
        raise RuntimeError(
            "Refusing to push artifacts to HF Hub with git_sha='unknown'; "
            "pass a valid git repository via repo_dir."
        )

    if data_yaml is not None:
        if not data_yaml.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
        val_images_dir, val_labels_dir = _resolve_split_dirs(data_yaml, "val")
        val_image_count = sum(
            1
            for p in val_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _VALID_IMAGE_SUFFIXES
        )
        if val_image_count == 0:
            raise ValueError(f"Validation images directory is empty: {val_images_dir}")
        val_label_count = sum(
            1 for p in val_labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
        )
        if val_label_count == 0:
            raise ValueError(f"Validation labels directory is empty: {val_labels_dir}")
        print(
            f"[PREFLIGHT] dataset_yaml={data_yaml} | val_images={val_image_count} | "
            f"val_labels={val_label_count}",
            flush=True,
        )

    _verify_cuda_if_requested(config, import_torch_if_missing=verify_cuda)
    return resolved_git_sha


def run_training_pipeline(
    config: DetectorTrainConfig,
    *,
    data_yaml: Path,
    output_dir: Path,
    manifest_out: Path,
    push_hf: bool = False,
    require_mlflow: bool = False,
    strict_splits: bool = False,
    splits_csv_path: Path | None = None,
    repo_dir: Path | None = None,
    backend: DetectorBackend | None = None,
    ground_truths: Sequence[GroundTruthImage] | None = None,
    verify_cuda: bool = False,
) -> list[EvalManifest]:
    """Run deterministic detector training, Goldman sweep evaluation, and manifest emission."""
    if require_mlflow and not config.mlflow.enabled:
        raise ValueError("--require-mlflow cannot be combined with mlflow.enabled=false")

    pipeline_t0 = time.monotonic()
    _emit_stage(1, 5, "Preflight & split verification", pipeline_t0)
    git_sha = preflight_training(
        config,
        data_yaml=data_yaml if ground_truths is None else None,
        push_hf=push_hf,
        strict_splits=strict_splits,
        repo_dir=repo_dir,
        verify_cuda=verify_cuda,
    )

    seed_everything(config.seed)
    active_backend = backend if backend is not None else _select_backend(config)

    if ground_truths is None:
        loaded_gts, image_paths = load_dataset_split_from_yaml(data_yaml, config.split)
    else:
        loaded_gts = list(ground_truths)
        image_paths = {gt.image_id: Path(f"{gt.image_id}.jpg") for gt in loaded_gts}

    if strict_splits:
        split_sha = validate_splits_manifest_entry(
            data_yaml,
            loaded_gts,
            split=config.split,
            dataset_name=config.dataset_name,
            splits_csv_path=splits_csv_path,
        )
        split_content_sha = _compute_split_content_sha256(data_yaml, loaded_gts)
    else:
        split_sha, split_content_sha = _resolve_split_shas(
            data_yaml,
            loaded_gts,
            split=config.split,
            dataset_name=config.dataset_name,
            splits_csv_path=splits_csv_path,
        )

    _emit_stage(2, 5, "Training detector", pipeline_t0)
    artifacts = active_backend.train(config, data_yaml, output_dir)

    resolved_modes = _resolve_eval_modes_and_sweeps(config)
    evaluated_modes: list[
        tuple[
            _ResolvedEvalMode,
            int,
            int,
            SweepResult,
            DetectionMetrics,
            list[PerImageCountRecord],
        ]
    ] = []

    image_sizes = {gt.image_id: (gt.width, gt.height) for gt in loaded_gts}
    conf_floor = config.ultralytics.predict_conf_floor if config.backend == "ultralytics" else 0.0

    for resolved in resolved_modes:
        _emit_stage(3, 5, f"Running evaluation predictions ({resolved.mode_name})", pipeline_t0)
        predictions = active_backend.predict(
            config,
            artifacts,
            image_paths,
            nms_mode=resolved.predict_nms_mode,
        )
        if config.tiling.enabled:
            preds_dir = artifacts.output_dir / f"predictions_{resolved.mode_name}"
            export_yolo_predictions_dir(
                predictions,
                image_sizes,
                preds_dir,
                conf_floor=conf_floor,
            )

        effective_max_det = resolved.max_det
        truncated_gt_images = sum(1 for gt in loaded_gts if len(gt.boxes) > effective_max_det)
        pred_hit_max_det_cap_images = sum(
            1 for pred in predictions if len(pred.boxes) >= effective_max_det
        )
        if truncated_gt_images > 0:
            logger.warning(
                "Mode %s prediction cap (max_det=%d) binds on %d shelf image(s) with >%d GT items",
                resolved.mode_name,
                effective_max_det,
                truncated_gt_images,
                effective_max_det,
            )

        _emit_stage(
            4,
            5,
            f"Goldman AP-vs-MAE sweep & manifest export ({resolved.mode_name})",
            pipeline_t0,
        )
        sweep = run_goldman_sweep(
            loaded_gts,
            predictions,
            conf_thresholds=config.eval_sweep.conf_thresholds,
            iou_thresholds=resolved.iou_thresholds,
            max_det=effective_max_det,
        )
        headline_metrics, count_records = evaluate_detections(
            loaded_gts,
            predictions,
            conf_threshold=config.eval_sweep.headline_conf,
            iou_threshold=resolved.headline_iou,
            max_det=effective_max_det,
        )
        evaluated_modes.append(
            (
                resolved,
                truncated_gt_images,
                pred_hit_max_det_cap_images,
                sweep,
                headline_metrics,
                count_records,
            )
        )

    _emit_stage(5, 5, "Finalizing artifacts & HF Hub push", pipeline_t0)
    hf_weight_ref: str | None = None
    if push_hf and config.hf_hub.push_weights:
        remote_weight = f"{config.hf_hub.remote_dir.rstrip('/')}/{config.run_id}/{artifacts.checkpoint_path.name}"
        commit_url = push_artifact(
            local_path=artifacts.checkpoint_path,
            path_in_repo=remote_weight,
            commit_message=f"feat({config.experiment_id.lower()}): upload {config.run_id} weights",
            repo_id=config.hf_hub.repo_id,
        )
        commit_sha = _extract_commit_sha(commit_url)
        hf_weight_ref = f"{config.hf_hub.repo_id}@{commit_sha}:{remote_weight}"

    manifests: list[EvalManifest] = []
    for (
        resolved,
        truncated_gt_images,
        pred_hit_max_det_cap_images,
        sweep,
        headline_metrics,
        count_records,
    ) in evaluated_modes:
        run_id = (
            config.run_id if len(resolved_modes) == 1 else f"{config.run_id}_{resolved.mode_name}"
        )
        manifest_path = _resolve_manifest_path(
            manifest_out, resolved.mode_name, len(resolved_modes)
        )

        manifest = EvalManifest(
            run_id=run_id,
            experiment_id=config.experiment_id,
            created_at_utc=datetime.now(UTC).isoformat(),
            git_sha=git_sha,
            dataset_name=config.dataset_name,
            split=config.split,
            split_manifest_sha256=split_sha,
            model_family=config.model_name,
            hf_artifact_ref=hf_weight_ref,
            inference_params={
                "backend": config.backend,
                "imgsz": config.imgsz,
                "effective_imgsz": list(config.tiling.tile_size)
                if config.tiling.enabled
                else config.imgsz,
                "nms_mode": resolved.mode_name,
                "predict_nms_arg": (
                    False if resolved.predict_nms_mode == "end2end_no_nms" else None
                )
                if config.backend == "ultralytics"
                else None,
                "predict_conf_floor": config.ultralytics.predict_conf_floor
                if config.backend == "ultralytics"
                else None,
                "headline_conf": config.eval_sweep.headline_conf,
                "headline_iou": resolved.headline_iou,
                "max_det": resolved.max_det,
                "max_det_comparable_to_1000": resolved.max_det == 1000,
                "max_det_cap_truncation_images": truncated_gt_images,
                "pred_hit_max_det_cap_images": pred_hit_max_det_cap_images,
                "save_unfused": config.ultralytics.save_unfused
                if config.backend == "ultralytics"
                else False,
                "tiling_enabled": config.tiling.enabled,
                "tiling_input_mode": "static_photo" if config.tiling.enabled else None,
                "tiling_tile_size": list(config.tiling.tile_size)
                if config.tiling.enabled
                else None,
                "tiling_overlap_ratio": config.tiling.overlap_ratio
                if config.tiling.enabled
                else None,
                "tiling_merge_iou": config.tiling.merge_iou if config.tiling.enabled else None,
                "tiling_cross_tile_fusion": (
                    f"greedy_nms@{config.tiling.merge_iou}" if config.tiling.enabled else None
                ),
                "is_strictly_nms_free": (
                    resolved.predict_nms_mode == "end2end_no_nms" and not config.tiling.enabled
                ),
                "split_content_sha256": split_content_sha,
            },
            headline_metrics=headline_metrics,
            goldman_sweep=sweep,
            per_image_counts=count_records,
        )
        write_eval_manifest(manifest, manifest_path)

        if push_hf and config.hf_hub.push_manifest:
            remote_manifest = f"manifests/{run_id}.json"
            push_artifact(
                local_path=manifest_path,
                path_in_repo=remote_manifest,
                commit_message=f"feat({config.experiment_id.lower()}): upload {run_id} eval manifest",
                repo_id=config.hf_hub.repo_id,
            )

        _log_to_mlflow(config, manifest, manifest_path, require_mlflow=require_mlflow)
        manifests.append(manifest)

    return manifests


def build_execution_plan(
    config: DetectorTrainConfig,
    *,
    data_yaml: Path | None,
    output_dir: Path,
    manifest_out: Path,
    push_hf: bool,
    strict_splits: bool = False,
) -> dict[str, Any]:
    """Build a structured dry-run execution plan without running training."""
    resolved_modes = _resolve_eval_modes_and_sweeps(config)
    return {
        "dry_run": True,
        "experiment_id": config.experiment_id,
        "run_id": config.run_id,
        "backend": config.backend,
        "model_name": config.model_name,
        "dataset_name": config.dataset_name,
        "split": config.split,
        "seed": config.seed,
        "imgsz": config.imgsz,
        "effective_imgsz": list(config.tiling.tile_size) if config.tiling.enabled else config.imgsz,
        "epochs": config.epochs,
        "batch": config.batch,
        "nms_modes": [m.mode_name for m in resolved_modes],
        "max_det": max(m.max_det for m in resolved_modes),
        "eval_modes": [
            {
                "mode": m.mode_name,
                "max_det": m.max_det,
                "iou_thresholds": m.iou_thresholds,
                "headline_iou": m.headline_iou,
            }
            for m in resolved_modes
        ],
        "data_yaml": str(data_yaml) if data_yaml is not None else None,
        "output_dir": str(output_dir),
        "manifest_out": str(manifest_out),
        "push_hf": push_hf,
        "strict_splits": strict_splits,
        "hf_repo_id": config.hf_hub.repo_id,
        "tiling": config.tiling.model_dump(),
        "tiling_cross_tile_fusion": (
            f"greedy_nms@{config.tiling.merge_iou}" if config.tiling.enabled else None
        ),
        "is_strictly_nms_free": all(
            m.predict_nms_mode == "end2end_no_nms" and not config.tiling.enabled
            for m in resolved_modes
        ),
        "goldman_sweep": {
            "conf_thresholds": config.eval_sweep.conf_thresholds,
            "iou_thresholds": resolved_modes[0].iou_thresholds
            if len(resolved_modes) == 1
            else config.eval_sweep.iou_thresholds,
            "headline_conf": config.eval_sweep.headline_conf,
            "headline_iou": resolved_modes[0].headline_iou
            if len(resolved_modes) == 1
            else config.eval_sweep.headline_iou,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.training.train_detector",
        description="Train and Goldman-evaluate SKU-110K dense shelf detectors.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Path to YOLO data YAML (required unless --dry-run).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/detection"),
        help="Directory for training runs and checkpoints.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("evals/manifests/eval_manifest.json"),
        help="Output path for the JSON EvalManifest.",
    )
    parser.add_argument(
        "--push-hf",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Upload trained weights and manifest to private HF Hub.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print structured execution plan without training.",
    )
    parser.add_argument(
        "--require-mlflow",
        action="store_true",
        help="Fail instead of warning if mlflow is not installed.",
    )
    parser.add_argument(
        "--strict-splits",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail closed unless splits.csv counts and label_sha256 match.",
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=None,
        help="Optional override path to splits.csv manifest.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for SKU-110K detector training and Goldman evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    config = load_train_config(args.config)

    if args.dry_run:
        plan = build_execution_plan(
            config,
            data_yaml=args.data_yaml,
            output_dir=args.output_dir,
            manifest_out=args.manifest_out,
            push_hf=bool(args.push_hf),
            strict_splits=bool(args.strict_splits),
        )
        print(json.dumps(plan, indent=2))
        return 0

    if args.data_yaml is None:
        raise ValueError("--data-yaml is required when --dry-run is not set")

    manifests = run_training_pipeline(
        config,
        data_yaml=args.data_yaml,
        output_dir=args.output_dir,
        manifest_out=args.manifest_out,
        push_hf=bool(args.push_hf),
        require_mlflow=bool(args.require_mlflow),
        strict_splits=bool(args.strict_splits),
        splits_csv_path=args.splits_csv,
    )
    for manifest in manifests:
        logger.info(
            "Completed %s (%s): mAP@50=%.4f, count_MAE=%.2f",
            manifest.run_id,
            manifest.inference_params.get("nms_mode"),
            manifest.headline_metrics.map50,
            manifest.headline_metrics.count.mae,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
