"""Deterministic crop screening shared by RPC benchmarks and store inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.data.audit_rpc import pad_to_square_crop

RejectionReason = Literal["invalid_crop", "small_area", "aspect_ratio", "blur"]


class CropQualityConfig(BaseModel):
    """Thresholds from the shared recognition configuration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    min_box_area_px: int = Field(default=400, ge=1)
    min_laplacian_var: float = Field(default=25.0, ge=0)
    min_aspect_ratio: float = Field(default=0.15, gt=0)
    max_aspect_ratio: float = Field(default=6.5, gt=0)
    pad_to_square: bool = True

    @model_validator(mode="after")
    def validate_aspect_range(self) -> CropQualityConfig:
        if self.min_aspect_ratio > self.max_aspect_ratio:
            raise ValueError("min_aspect_ratio must not exceed max_aspect_ratio")
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> CropQualityConfig:
        with path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        return cls.model_validate(config["crop_quality_gate"])


@dataclass(frozen=True, slots=True)
class CropQualityResult:
    crop: NDArray[np.uint8] | None
    reason: RejectionReason | None
    area_px: int = 0
    aspect_ratio: float | None = None
    laplacian_var: float | None = None

    @property
    def accepted(self) -> bool:
        return self.crop is not None


def screen_crop(
    crop_bgr: NDArray[np.uint8],
    config: CropQualityConfig,
) -> CropQualityResult:
    """Screen an original BGR crop before padding or model-specific resizing.

    A rejected result retains the reason and measured quality so evaluation
    callers can account for rejected examples in their metrics.
    """
    if crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3 or crop_bgr.dtype != np.uint8:
        return CropQualityResult(None, "invalid_crop")
    height, width = crop_bgr.shape[:2]
    if height == 0 or width == 0:
        return CropQualityResult(None, "invalid_crop")

    area = height * width
    aspect = width / height
    if area < config.min_box_area_px:
        return CropQualityResult(None, "small_area", area, aspect)
    if not config.min_aspect_ratio <= aspect <= config.max_aspect_ratio:
        return CropQualityResult(None, "aspect_ratio", area, aspect)

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if variance < config.min_laplacian_var:
        return CropQualityResult(None, "blur", area, aspect, variance)

    crop = pad_to_square_crop(crop_bgr) if config.pad_to_square else crop_bgr
    return CropQualityResult(crop, None, area, aspect, variance)
