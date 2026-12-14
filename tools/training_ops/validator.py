"""Manifest validation and WhatsApp status formatting for Team 29 Training Control Plane."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tools.training_ops.models import (
    MAX_MANIFEST_BYTES,
    ExperimentSpec,
    RunState,
    SubmittedManifestSummary,
)

FORBIDDEN_EXTENSIONS = (".pt", ".onnx", ".faiss", ".jpg", ".jpeg", ".png")


class _CountMetricsPayload(BaseModel):
    """Pure-Python mirror of src.evaluation.detection_eval.CountMetrics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    n_images: int = Field(ge=0)
    mae: float = Field(ge=0.0)
    rmse: float = Field(ge=0.0)
    signed_bias: float
    exact_count_rate: float = Field(ge=0.0, le=1.0)
    mean_gt_count: float = Field(ge=0.0)
    mean_pred_count: float = Field(ge=0.0)


class _DetectionMetricsPayload(BaseModel):
    """Pure-Python mirror of src.evaluation.detection_eval.DetectionMetrics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    map50: float = Field(ge=0.0, le=1.0)
    map50_95: float = Field(ge=0.0, le=1.0)
    ap_small: float | None = Field(default=None, ge=0.0, le=1.0)
    ap_medium: float | None = Field(default=None, ge=0.0, le=1.0)
    ap_large: float | None = Field(default=None, ge=0.0, le=1.0)
    precision_at_conf: float = Field(ge=0.0, le=1.0)
    recall_at_conf: float = Field(ge=0.0, le=1.0)
    count: _CountMetricsPayload
    strata: dict[str, _CountMetricsPayload]


class _PerImageCountRecordPayload(BaseModel):
    """Pure-Python mirror of src.evaluation.detection_eval.PerImageCountRecord."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    image_id: str
    gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    residual: int
    stratum: Literal["lt_150", "150_300", "gt_300"]


class _SweepPointPayload(BaseModel):
    """Pure-Python mirror of src.evaluation.detection_eval.SweepPoint."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    conf_threshold: float = Field(ge=0.0, le=1.0)
    iou_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_det: int = Field(ge=1)
    metrics: _DetectionMetricsPayload


class _SweepResultPayload(BaseModel):
    """Pure-Python mirror of src.evaluation.detection_eval.SweepResult."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    points: list[_SweepPointPayload]
    best_map50_point: _SweepPointPayload
    best_mae_point: _SweepPointPayload
    pareto_frontier: list[_SweepPointPayload]


class _EvalManifestV2Payload(BaseModel):
    """Pure-Python mirror of src.evaluation.detection_eval.EvalManifest (v2.0.0)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["2.0.0"]
    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    dataset_name: Literal["sku110k"]
    split: str = Field(min_length=1)
    split_manifest_sha256: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    hf_artifact_ref: str | None = None
    inference_params: dict[str, Any]
    headline_metrics: _DetectionMetricsPayload
    goldman_sweep: _SweepResultPayload
    per_image_counts: list[_PerImageCountRecordPayload]


class ManifestValidationError(ValueError):
    """Raised when uploaded evaluation manifest files fail structural or metric checks."""


def _validate_filename(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if not cleaned:
        raise ManifestValidationError("Uploaded filename cannot be empty.")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ManifestValidationError(
            f"Invalid filename (path traversal not allowed): {raw_name!r}"
        )
    lowered = cleaned.lower()
    if lowered.endswith(FORBIDDEN_EXTENSIONS):
        raise ManifestValidationError(
            f"Forbidden binary/image file {cleaned!r}; upload only .json eval manifests."
        )
    if not lowered.endswith(".json"):
        raise ManifestValidationError(f"Only .json manifest files are allowed, got {cleaned!r}.")
    return Path(cleaned).name


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ManifestValidationError(f"{field_name} must be numeric, got {value!r}")
    try:
        num = float(value)
    except (OverflowError, ValueError) as exc:
        raise ManifestValidationError(
            f"{field_name} must be a convertible finite float, got {value!r}: {exc}"
        ) from exc
    if not math.isfinite(num):
        raise ManifestValidationError(f"{field_name} must be finite, got {value!r}")
    if min_value is not None and num < min_value:
        raise ManifestValidationError(f"{field_name} must be >= {min_value}, got {num}")
    if max_value is not None and num > max_value:
        raise ManifestValidationError(f"{field_name} must be <= {max_value}, got {num}")
    return num


def _extract_headline_metrics(
    payload: Mapping[str, Any], filename: str
) -> tuple[float, float, float, float]:
    raw_metrics = payload.get("headline_metrics")
    if not isinstance(raw_metrics, Mapping):
        raise ManifestValidationError(f"{filename}: missing or invalid 'headline_metrics' object.")

    map50 = _require_finite_float(
        raw_metrics.get("map50"),
        field_name=f"{filename}: headline_metrics.map50",
        min_value=0.0,
        max_value=1.0,
    )
    map50_95 = _require_finite_float(
        raw_metrics.get("map50_95"),
        field_name=f"{filename}: headline_metrics.map50_95",
        min_value=0.0,
        max_value=1.0,
    )

    nested_count = raw_metrics.get("count")
    if not isinstance(nested_count, Mapping):
        raise ManifestValidationError(
            f"{filename}: missing or invalid 'headline_metrics.count' object."
        )

    best_mae = _require_finite_float(
        nested_count.get("mae"),
        field_name=f"{filename}: headline_metrics.count.mae",
        min_value=0.0,
    )
    best_rmse = _require_finite_float(
        nested_count.get("rmse"),
        field_name=f"{filename}: headline_metrics.count.rmse",
        min_value=0.0,
    )
    return map50, map50_95, best_mae, best_rmse


def validate_uploaded_manifests(
    spec: ExperimentSpec,
    uploaded_files: Sequence[tuple[str, bytes]],
    expected_split_shas: Mapping[str, str],
) -> list[SubmittedManifestSummary]:
    """Validate uploaded JSON eval manifests against schema, split SHA, and dual-head rules."""
    if not uploaded_files:
        raise ManifestValidationError("No manifest files uploaded.")

    if len(uploaded_files) != spec.expected_manifests:
        raise ManifestValidationError(
            f"Experiment '{spec.exp_id}' requires exactly {spec.expected_manifests} "
            f"manifest file(s), got {len(uploaded_files)}."
        )

    is_smoke = spec.is_smoke

    seen_names: set[str] = set()
    summaries: list[SubmittedManifestSummary] = []
    raw_records: list[tuple[SubmittedManifestSummary, Mapping[str, Any]]] = []

    for raw_name, raw_bytes in uploaded_files:
        filename = _validate_filename(raw_name)
        if filename in seen_names:
            raise ManifestValidationError(f"Duplicate manifest filename uploaded: {filename!r}")
        seen_names.add(filename)

        if len(raw_bytes) == 0:
            raise ManifestValidationError(f"{filename}: file is empty.")
        if len(raw_bytes) > MAX_MANIFEST_BYTES:
            raise ManifestValidationError(
                f"{filename}: file size {len(raw_bytes)} bytes exceeds 500 KB limit ({MAX_MANIFEST_BYTES} bytes)."
            )

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ManifestValidationError(f"{filename}: invalid UTF-8 encoding.") from exc

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ManifestValidationError(f"{filename}: invalid JSON ({exc.msg}).") from exc

        if not isinstance(payload, dict):
            raise ManifestValidationError(f"{filename}: top-level JSON must be an object.")

        try:
            validated = _EvalManifestV2Payload.model_validate(payload)
        except ValidationError as exc:
            raise ManifestValidationError(
                f"{filename}: invalid EvalManifest v2.0.0 schema: {exc}"
            ) from exc

        if validated.split not in {"val", "test"}:
            raise ManifestValidationError(
                f"{filename}: split must be 'val' or 'test', got {validated.split!r}."
            )
        split_literal: Literal["val", "test"] = "val" if validated.split == "val" else "test"
        if not is_smoke and split_literal != spec.expected_split:
            raise ManifestValidationError(
                f"{filename}: experiment '{spec.exp_id}' expects split {spec.expected_split!r}, "
                f"got {split_literal!r}."
            )

        split_sha_clean = validated.split_manifest_sha256.strip()
        if not split_sha_clean:
            raise ManifestValidationError(f"{filename}: missing non-empty 'split_manifest_sha256'.")
        if not is_smoke:
            expected_sha_for_split = (expected_split_shas.get(split_literal) or "").strip()
            if not expected_sha_for_split:
                raise ManifestValidationError(
                    f"{filename}: no expected split_manifest_sha256 configured for split {split_literal!r}."
                )
            if split_sha_clean != expected_sha_for_split:
                raise ManifestValidationError(
                    f"{filename}: split_manifest_sha256 {split_sha_clean!r} does not match "
                    f"expected {split_literal!r} SHA ({expected_sha_for_split!r})."
                )

        map50, map50_95, best_mae, best_rmse = _extract_headline_metrics(payload, filename)

        if not is_smoke and not validated.goldman_sweep.points:
            raise ManifestValidationError(
                f"{filename}: non-smoke manifest requires a non-empty 'goldman_sweep.points' list."
            )

        raw_params = validated.inference_params

        raw_mode = raw_params.get("nms_mode") or payload.get("mode") or "nms_auto"
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            raise ManifestValidationError(f"{filename}: missing inference_params.nms_mode.")
        mode = raw_mode.strip()

        raw_max_det = raw_params.get("max_det")
        raw_comparable = raw_params.get("max_det_comparable_to_1000")
        if isinstance(raw_comparable, bool):
            comparable = raw_comparable
        elif isinstance(raw_max_det, int) and not isinstance(raw_max_det, bool):
            comparable = raw_max_det >= 1000
        else:
            comparable = False

        if mode == "nms_auto":
            has_valid_max_det = (
                isinstance(raw_max_det, int)
                and not isinstance(raw_max_det, bool)
                and raw_max_det >= 1000
            )
            explicitly_below_1000 = (
                isinstance(raw_max_det, int)
                and not isinstance(raw_max_det, bool)
                and raw_max_det < 1000
            )
            if explicitly_below_1000 or not (comparable or has_valid_max_det):
                raise ManifestValidationError(
                    f"{filename}: 'nms_auto' manifest requires max_det >= 1000 "
                    "(or max_det_comparable_to_1000=True)."
                )

        raw_hit_cap = raw_params.get("pred_hit_max_det_cap_images", 0)
        if isinstance(raw_hit_cap, bool) or not isinstance(raw_hit_cap, int) or raw_hit_cap < 0:
            raise ManifestValidationError(
                f"{filename}: pred_hit_max_det_cap_images must be an integer >= 0, got {raw_hit_cap!r}."
            )

        raw_imgsz = raw_params.get("effective_imgsz", raw_params.get("imgsz"))
        parsed_imgsz: int | list[int] | None
        if raw_imgsz is None:
            parsed_imgsz = None
        elif type(raw_imgsz) is int and raw_imgsz > 0:
            parsed_imgsz = raw_imgsz
        elif (
            isinstance(raw_imgsz, list)
            and len(raw_imgsz) > 0
            and all(type(item) is int and item > 0 for item in raw_imgsz)
        ):
            parsed_imgsz = list(raw_imgsz)
        else:
            raise ManifestValidationError(
                f"{filename}: effective_imgsz/imgsz must be a positive int or list of positive ints, "
                f"got {raw_imgsz!r}."
            )

        summary = SubmittedManifestSummary(
            mode=mode,
            split=split_literal,
            imgsz=parsed_imgsz,
            map50=map50,
            map50_95=map50_95,
            best_mae=best_mae,
            best_rmse=best_rmse,
            split_manifest_sha256=split_sha_clean,
            max_det_comparable_to_1000=comparable,
            pred_hit_max_det_cap_images=raw_hit_cap,
            filename=filename,
        )
        summaries.append(summary)
        raw_records.append((summary, raw_params))

    if spec.expected_modes:
        observed_modes = [s.mode for s in summaries]
        if len(set(observed_modes)) != len(observed_modes) or set(observed_modes) != set(
            spec.expected_modes
        ):
            raise ManifestValidationError(
                f"{spec.exp_id}: expected manifest modes {sorted(spec.expected_modes)}, "
                f"got {observed_modes}."
            )

    for summary, params in raw_records:
        if summary.mode == "end2end_no_nms":
            raw_e2e_max_det = params.get("max_det")
            if (
                params.get("max_det_comparable_to_1000") is not False
                or type(raw_e2e_max_det) is not int
                or raw_e2e_max_det != 300
            ):
                raise ManifestValidationError(
                    f"{spec.exp_id} 'end2end_no_nms' manifest ({summary.filename}) must prove "
                    "300-box truncation with max_det=300 and max_det_comparable_to_1000=False."
                )

    return summaries


def pick_primary_manifest(
    manifests: Sequence[SubmittedManifestSummary],
) -> SubmittedManifestSummary:
    """Return the primary comparable manifest (preferring nms_auto over ablation modes)."""
    for item in manifests:
        if item.mode == "nms_auto":
            return item
    return manifests[0]


def format_whatsapp_update(spec: ExperimentSpec, state: RunState) -> str:
    """Return a crisp 3-line WhatsApp status summary for a completed run."""
    owner = state.owner or "Unassigned"
    host = state.host or "unknown"
    run_url = state.run_url or "N/A"
    hf_sha = state.hf_commit_sha[:12] if state.hf_commit_sha else "N/A (smoke)"

    if state.manifests:
        primary = pick_primary_manifest(state.manifests)
        metrics_line = (
            f"Headline ({primary.mode}): mAP@50={primary.map50:.4f}, "
            f"mAP@50:95={primary.map50_95:.4f}, MAE={primary.best_mae:.2f}"
        )
    else:
        metrics_line = "Headline: Pending manifest metrics"

    line1 = f"{spec.exp_id} ({spec.title}) | {owner} on {host}"
    line2 = f"Run: {run_url} | HF: {hf_sha}"
    return f"{line1}\n{line2}\n{metrics_line}"
