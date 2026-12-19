from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from src.inference.crop_quality import CropQualityConfig, screen_crop


def test_crop_quality_rejects_invalid_small_distorted_and_blurred_crops() -> None:
    config = CropQualityConfig()
    assert screen_crop(np.zeros((0, 20, 3), dtype=np.uint8), config).reason == "invalid_crop"
    assert screen_crop(np.zeros((10, 10, 3), dtype=np.uint8), config).reason == "small_area"
    assert screen_crop(np.zeros((10, 100, 3), dtype=np.uint8), config).reason == "aspect_ratio"
    result = screen_crop(np.zeros((20, 30, 3), dtype=np.uint8), config)
    assert result.reason == "blur"
    assert result.laplacian_var == 0.0
    assert not result.accepted


def test_crop_quality_measures_original_geometry_before_padding() -> None:
    config = CropQualityConfig.from_yaml(Path("configs/recognizer.yaml"))
    crop = np.random.default_rng(42).integers(0, 256, (20, 40, 3), dtype=np.uint8)
    result = screen_crop(crop, config)
    assert result.accepted
    assert result.reason is None
    assert result.area_px == 800
    assert result.aspect_ratio == 2.0
    assert result.crop is not None
    assert result.crop.shape == (40, 40, 3)
    np.testing.assert_array_equal(result.crop[10:30], crop)


def test_crop_quality_can_preserve_geometry_and_validates_config() -> None:
    crop = np.random.default_rng(42).integers(0, 256, (20, 40, 3), dtype=np.uint8)
    assert screen_crop(crop, CropQualityConfig(pad_to_square=False)).crop is crop
    with pytest.raises(ValidationError):
        CropQualityConfig(min_aspect_ratio=2.0, max_aspect_ratio=1.0)
