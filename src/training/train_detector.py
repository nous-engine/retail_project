"""Training and evaluation orchestration for Team 29 SKU-110K dense detectors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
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
    load_yolo_predictions_dir,
    run_goldman_sweep,
    write_eval_manifest,
)
from src.training.config import DetectorTrainConfig, NmsMode, load_train_config

if TYPE_CHECKING:
    import mlflow as mlflow_types
    from ultralytics import YOLO as UltralyticsYOLO

logger = logging.getLogger(__name__)

_COMMIT_SHA_RE = re.compile(r"(?:^|/)([0-9a-f]{40})(?:$|[/?#])")
_END2END_MAX_DET = 300
_DEFAULT_SPLITS_CSV = Path(__file__).resolve().parents[2] / "data" / "manifests" / "splits.csv"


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
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
        )
        sha = res.stdout.strip()
        return sha if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def compute_split_manifest_sha256(
    data_yaml: Path,
    ground_truths: Sequence[GroundTruthImage],
    *,
    split: str | None = None,
    dataset_name: str = "sku110k",
    splits_csv_path: Path | None = None,
) -> str:
    """Compute SHA-256 fingerprint of the dataset split manifest or labels."""
    splits_csv = splits_csv_path if splits_csv_path is not None else _DEFAULT_SPLITS_CSV
    if splits_csv.is_file() and split is not None:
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
        else:
            split_sha = (matched_row.get("split_sha256") or "").strip()
            raw_count = (matched_row.get("image_count") or "").strip()
            count_matches = True
            if raw_count:
                try:
                    expected_count = int(raw_count)
                except ValueError:
                    logger.warning(
                        "Invalid image_count %r for split %r in %s; falling back to content SHA-256.",
                        raw_count,
                        split,
                        splits_csv,
                    )
                    count_matches = False
                else:
                    if len(ground_truths) != expected_count:
                        logger.warning(
                            "Mounted split %r has %d image(s) vs %d in %s; falling back to content SHA-256.",
                            split,
                            len(ground_truths),
                            expected_count,
                            splits_csv,
                        )
                        count_matches = False

            if count_matches and split_sha:
                return split_sha

    digest = hashlib.sha256()
    if data_yaml.is_file():
        digest.update(data_yaml.read_bytes())
    for gt in sorted(ground_truths, key=lambda item: item.image_id):
        sorted_boxes = sorted(
            (round(b.x1, 6), round(b.y1, 6), round(b.x2, 6), round(b.y2, 6)) for b in gt.boxes
        )
        digest.update(f"{gt.image_id}:{gt.width}x{gt.height}:{sorted_boxes}\n".encode())
    return digest.hexdigest()


def _resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"YOLO data YAML not found: {data_yaml}")
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or split not in raw:
        raise ValueError(f"data_yaml {data_yaml} must define split key {split!r}")

    base_dir = Path(str(raw.get("path", data_yaml.parent)))
    if not base_dir.is_absolute():
        base_dir = (data_yaml.parent / base_dir).resolve()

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
    valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths: dict[str, Path] = {}
    image_sizes: dict[str, tuple[int, int]] = {}

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in valid_suffixes:
            continue
        image_id = img_path.stem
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
    def build_predict_kwargs(
        config: DetectorTrainConfig,
        *,
        nms_mode: NmsMode,
    ) -> dict[str, Any]:
        """Build Ultralytics model.predict kwargs for nms_auto vs. end2end_no_nms."""
        base: dict[str, Any] = {
            "imgsz": config.imgsz,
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
        from ultralytics import YOLO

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

    def predict(
        self,
        config: DetectorTrainConfig,
        artifacts: TrainArtifacts,
        image_paths: Mapping[str, Path],
        *,
        nms_mode: NmsMode = "nms_auto",
    ) -> list[ImagePrediction]:
        """Run Ultralytics prediction on images using the unfused checkpoint."""
        from ultralytics import YOLO

        model: UltralyticsYOLO = YOLO(str(artifacts.checkpoint_path))
        predict_kwargs = self.build_predict_kwargs(config, nms_mode=nms_mode)

        ordered_ids = sorted(image_paths)
        sources = [str(image_paths[img_id]) for img_id in ordered_ids]
        results = model.predict(source=sources, stream=True, **predict_kwargs)

        predictions: list[ImagePrediction] = []
        for image_id, result in zip(ordered_ids, results, strict=True):
            boxes_obj = getattr(result, "boxes", None)
            pred_boxes: list[PredictedBox] = []
            if boxes_obj is not None and len(boxes_obj) > 0:
                xyxy_list = boxes_obj.xyxy.cpu().tolist()
                conf_list = boxes_obj.conf.cpu().tolist()
                cls_list = boxes_obj.cls.cpu().tolist()
                for coords, score, cls_raw in zip(xyxy_list, conf_list, cls_list, strict=True):
                    pred_boxes.append(
                        PredictedBox(
                            x1=float(coords[0]),
                            y1=float(coords[1]),
                            x2=float(coords[2]),
                            y2=float(coords[3]),
                            score=float(score),
                            class_id=int(cls_raw),
                        )
                    )
            predictions.append(ImagePrediction(image_id=image_id, boxes=pred_boxes))
        return predictions


class DFineBackend:
    """Subprocess adapter for D-FINE dense detector training and inference."""

    def _validate_repo(self, config: DetectorTrainConfig) -> Path:
        if not config.dfine.repo_dir:
            raise FileNotFoundError(
                "D-FINE repository path is missing (`dfine.repo_dir` is unset). "
                "Clone https://github.com/Peterande/D-FINE and set `dfine.repo_dir` in the YAML config."
            )
        repo_path = Path(config.dfine.repo_dir)
        if not repo_path.is_dir():
            raise FileNotFoundError(
                f"D-FINE repository directory does not exist: {repo_path}. "
                "Clone D-FINE to that path or update `dfine.repo_dir` in the YAML config."
            )
        return repo_path

    def train(
        self,
        config: DetectorTrainConfig,
        data_yaml: Path,
        output_dir: Path,
    ) -> TrainArtifacts:
        """Invoke D-FINE training script via subprocess."""
        repo_path = self._validate_repo(config)
        train_script = repo_path / config.dfine.train_script
        if not train_script.is_file():
            raise FileNotFoundError(f"D-FINE training script not found: {train_script}")
        if not config.dfine.config_path:
            raise ValueError("dfine.config_path must be set for D-FINE training")
        dfine_cfg = Path(config.dfine.config_path)
        if not dfine_cfg.is_absolute():
            dfine_cfg = repo_path / dfine_cfg
        if not dfine_cfg.is_file():
            raise FileNotFoundError(f"D-FINE model config not found: {dfine_cfg}")

        run_dir = output_dir / config.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(train_script),
            "-c",
            str(dfine_cfg),
            "--output-dir",
            str(run_dir),
            "--seed",
            str(config.seed),
        ]
        if not any("optimizer.lr" in arg for arg in config.dfine.extra_args):
            cmd.extend(["-u", f"optimizer.lr={config.dfine.lr}"])
        cmd.extend(config.dfine.extra_args)
        if config.dfine.weights_path:
            cmd.extend(["-t", config.dfine.weights_path])
        subprocess.run(cmd, cwd=repo_path, check=True)

        checkpoint = run_dir / "best_stg2.pth"
        if not checkpoint.is_file():
            checkpoint = run_dir / "last.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"D-FINE checkpoint not produced in {run_dir}")
        return TrainArtifacts(checkpoint_path=checkpoint, output_dir=run_dir)

    def predict(
        self,
        config: DetectorTrainConfig,
        artifacts: TrainArtifacts,
        image_paths: Mapping[str, Path],
        *,
        nms_mode: NmsMode = "nms_auto",
    ) -> list[ImagePrediction]:
        """Invoke D-FINE inference subprocess exporting YOLO prediction files.

        Note: exact upstream Peterande/D-FINE CLI verification occurs in CP2-2 (#18).
        """
        del nms_mode
        repo_path = self._validate_repo(config)
        infer_script = repo_path / config.dfine.infer_script
        if not infer_script.is_file():
            raise FileNotFoundError(f"D-FINE inference script not found: {infer_script}")
        if not config.dfine.config_path:
            raise ValueError("dfine.config_path must be set for D-FINE inference")
        dfine_cfg = Path(config.dfine.config_path)
        if not dfine_cfg.is_absolute():
            dfine_cfg = repo_path / dfine_cfg

        pred_dir = artifacts.output_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(infer_script),
            "-c",
            str(dfine_cfg),
            "-r",
            str(artifacts.checkpoint_path),
            "--output-dir",
            str(pred_dir),
        ]
        subprocess.run(cmd, cwd=repo_path, check=True)

        image_sizes: dict[str, tuple[int, int]] = {}
        for image_id, img_path in image_paths.items():
            with Image.open(img_path) as im:
                image_sizes[image_id] = im.size
        return load_yolo_predictions_dir(pred_dir, image_sizes)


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


def run_training_pipeline(
    config: DetectorTrainConfig,
    *,
    data_yaml: Path,
    output_dir: Path,
    manifest_out: Path,
    push_hf: bool = False,
    require_mlflow: bool = False,
    backend: DetectorBackend | None = None,
    ground_truths: Sequence[GroundTruthImage] | None = None,
) -> list[EvalManifest]:
    """Run deterministic detector training, Goldman sweep evaluation, and manifest emission."""
    if config.tiling.enabled:
        raise NotImplementedError("Static-photo tiling ablation is scheduled for CP2-2 (#18)")

    seed_everything(config.seed)
    active_backend = backend if backend is not None else _select_backend(config)

    if ground_truths is None:
        loaded_gts, image_paths = load_dataset_split_from_yaml(data_yaml, config.split)
    else:
        loaded_gts = list(ground_truths)
        image_paths = {gt.image_id: Path(f"{gt.image_id}.jpg") for gt in loaded_gts}

    split_sha = compute_split_manifest_sha256(
        data_yaml,
        loaded_gts,
        split=config.split,
        dataset_name=config.dataset_name,
    )
    git_sha = get_git_sha()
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

    for resolved in resolved_modes:
        predictions = active_backend.predict(
            config,
            artifacts,
            image_paths,
            nms_mode=resolved.predict_nms_mode,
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
                "nms_mode": resolved.mode_name,
                "headline_conf": config.eval_sweep.headline_conf,
                "headline_iou": resolved.headline_iou,
                "max_det": resolved.max_det,
                "max_det_comparable_to_1000": resolved.max_det >= 1000,
                "max_det_cap_truncation_images": truncated_gt_images,
                "pred_hit_max_det_cap_images": pred_hit_max_det_cap_images,
                "save_unfused": config.ultralytics.save_unfused
                if config.backend == "ultralytics"
                else False,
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
        "hf_repo_id": config.hf_hub.repo_id,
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
