"""Pydantic v2 training configuration schemas for SKU-110K dense detectors."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NmsMode = Literal["nms_auto", "end2end_no_nms"]


def _default_nms_modes() -> list[NmsMode]:
    return ["nms_auto"]


def _default_iou_thresholds() -> list[float | None]:
    return [0.50, 0.60, 0.70]


class UltralyticsParams(BaseModel):
    """Ultralytics YOLO training and inference configuration."""

    model_config = ConfigDict(extra="forbid")

    max_det: int = Field(default=1000, ge=1, le=5000)
    save_unfused: bool = True
    nms_modes: list[NmsMode] = Field(default_factory=_default_nms_modes)
    optimizer: str = "AdamW"
    lr0: float = Field(default=0.001, gt=0.0)
    lrf: float = Field(default=0.01, gt=0.0)
    weight_decay: float = Field(default=0.0005, ge=0.0)
    warmup_epochs: float = Field(default=3.0, ge=0.0)
    mosaic: float = Field(default=1.0, ge=0.0, le=1.0)
    close_mosaic: int = Field(default=10, ge=0)
    patience: int = Field(default=20, ge=1)
    workers: int = Field(default=4, ge=0)
    amp: bool = True
    device: str = "0"
    predict_conf_floor: float = Field(default=0.001, gt=0.0, lt=1.0)

    @field_validator("nms_modes")
    @classmethod
    def _validate_non_empty_nms_modes(cls, value: list[NmsMode]) -> list[NmsMode]:
        if not value:
            raise ValueError("ultralytics.nms_modes must contain at least one mode")
        if len(set(value)) != len(value):
            raise ValueError(f"ultralytics.nms_modes must not contain duplicate entries: {value}")
        return value


class DFineParams(BaseModel):
    """D-FINE subprocess training and inference configuration."""

    model_config = ConfigDict(extra="forbid")

    repo_dir: str | None = None
    config_path: str | None = None
    weights_path: str | None = None
    train_script: str = "tools/train.py"
    infer_script: str = "tools/inference/torch_inf.py"
    max_det: int = Field(default=1000, ge=1, le=5000)
    lr: float = Field(default=0.0002, gt=0.0)
    extra_args: list[str] = Field(default_factory=list)


class EvalSweepConfig(BaseModel):
    """Goldman AP-vs-count-MAE joint validation sweep grid."""

    model_config = ConfigDict(extra="forbid")

    conf_thresholds: list[float] = Field(
        default_factory=lambda: [0.15, 0.20, 0.25, 0.30, 0.35, 0.45]
    )
    iou_thresholds: list[float | None] = Field(default_factory=_default_iou_thresholds)
    max_det: int = Field(default=1000, ge=1, le=5000)
    headline_conf: float = Field(default=0.25, ge=0.0, le=1.0)
    headline_iou: float | None = Field(default=0.70, ge=0.0, le=1.0)

    @field_validator("conf_thresholds")
    @classmethod
    def _validate_conf_thresholds(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("conf_thresholds must be non-empty")
        for val in values:
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"conf_threshold must be in [0, 1], got {val}")
        return values

    @field_validator("iou_thresholds")
    @classmethod
    def _validate_iou_thresholds(cls, values: list[float | None]) -> list[float | None]:
        if not values:
            raise ValueError("iou_thresholds must be non-empty")
        for val in values:
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"iou_threshold must be in [0, 1] or null, got {val}")
        return values

    @model_validator(mode="after")
    def _validate_headline_conf_in_grid(self) -> EvalSweepConfig:
        if not any(abs(c - self.headline_conf) < 1e-9 for c in self.conf_thresholds):
            raise ValueError(
                f"headline_conf ({self.headline_conf}) must appear in "
                f"conf_thresholds ({self.conf_thresholds})"
            )
        return self


class TilingConfig(BaseModel):
    """Optional SAHI-style high-res static-photo shelf tiling settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    tile_size: tuple[int, int] = (640, 640)
    overlap_ratio: float = Field(default=0.2, ge=0.0, lt=0.9)
    merge_iou: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_nms_iou(cls, data: Any) -> Any:
        if isinstance(data, dict) and "nms_iou_threshold" in data and "merge_iou" not in data:
            copied = dict(data)
            copied["merge_iou"] = copied.pop("nms_iou_threshold")
            return copied
        return data

    @field_validator("tile_size", mode="before")
    @classmethod
    def _validate_tile_size(cls, value: Any) -> tuple[int, int]:
        if isinstance(value, bool):
            raise ValueError("tile_size cannot be a boolean")
        if isinstance(value, int):
            pair = (value, value)
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            w, h = value
            if (
                isinstance(w, bool)
                or isinstance(h, bool)
                or not isinstance(w, int)
                or not isinstance(h, int)
            ):
                raise ValueError(f"tile_size elements must be integers, got {value!r}")
            pair = (w, h)
        else:
            raise ValueError(f"tile_size must be an int or (w, h) pair, got {value!r}")
        if pair[0] < 128 or pair[1] < 128:
            raise ValueError(f"tile_size dimensions must be >= 128, got {pair!r}")
        return pair


class MlflowConfig(BaseModel):
    """Optional MLflow 3.17+ experiment tracking settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    experiment_name: str = "team29-sku110k-detection"
    tracking_uri: str | None = None
    run_name: str | None = None


class HfHubConfig(BaseModel):
    """Private Team 29 Hugging Face Hub upload settings."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = "nous-engine/retail-cv-bi-artifacts"
    remote_dir: str = "weights/detection"
    push_weights: bool = True
    push_manifest: bool = True

    @field_validator("repo_id")
    @classmethod
    def _validate_repo_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[^/\s]+/[^/\s]+", cleaned):
            raise ValueError(
                f"hf_hub.repo_id must be a non-empty 'owner/repo' string, got {value!r}"
            )
        return cleaned


class DetectorTrainConfig(BaseModel):
    """Top-level configuration schema for CP2 detection training & evaluation."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    backend: Literal["ultralytics", "dfine"]
    model_name: str = Field(min_length=1)
    dataset_name: Literal["sku110k"] = "sku110k"
    split: Literal["train", "val", "test"] = "val"
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    imgsz: int = Field(default=1280, ge=128)
    epochs: int = Field(default=80, ge=1)
    batch: int = Field(default=8, ge=1)
    ultralytics: UltralyticsParams = Field(default_factory=UltralyticsParams)
    dfine: DFineParams = Field(default_factory=DFineParams)
    eval_sweep: EvalSweepConfig = Field(default_factory=EvalSweepConfig)
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)
    hf_hub: HfHubConfig = Field(default_factory=HfHubConfig)

    @model_validator(mode="after")
    def _validate_backend_alignment(self) -> DetectorTrainConfig:
        if self.tiling.enabled and self.backend != "ultralytics":
            raise ValueError(
                f"tiling.enabled=True is only supported for backend='ultralytics' "
                f"(got backend={self.backend!r})"
            )
        if (
            self.tiling.enabled
            and self.backend == "ultralytics"
            and "end2end_no_nms" in self.ultralytics.nms_modes
        ):
            raise ValueError(
                "tiling.enabled=True cannot be combined with ultralytics.nms_modes='end2end_no_nms' "
                "because cross-tile greedy NMS contradicts end2end_no_nms."
            )
        if self.backend == "dfine":
            if self.eval_sweep.headline_iou is not None:
                raise ValueError(
                    "dfine backend expects eval_sweep.headline_iou to be null (no NMS)"
                )
            if self.eval_sweep.iou_thresholds != [None]:
                raise ValueError(
                    "dfine backend expects eval_sweep.iou_thresholds to be [null] (no NMS), "
                    f"got {self.eval_sweep.iou_thresholds!r}"
                )
        if (
            self.backend == "ultralytics"
            and min(self.eval_sweep.conf_thresholds) < self.ultralytics.predict_conf_floor
        ):
            raise ValueError(
                "min(eval_sweep.conf_thresholds) "
                f"({min(self.eval_sweep.conf_thresholds)}) must be >= "
                f"ultralytics.predict_conf_floor ({self.ultralytics.predict_conf_floor})"
            )
        if (
            self.backend == "ultralytics"
            and "end2end_no_nms" in self.ultralytics.nms_modes
            and "yolo26" not in self.model_name.lower()
        ):
            raise ValueError(
                "ultralytics.nms_modes='end2end_no_nms' is only supported for YOLO26 models "
                f"(got model_name={self.model_name!r})"
            )
        return self


def load_train_config(path: Path) -> DetectorTrainConfig:
    """Load and strictly validate a YAML detector training config."""
    if not path.is_file():
        raise FileNotFoundError(f"Training config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training config YAML must be a mapping: {path}")
    return DetectorTrainConfig.model_validate(raw)
