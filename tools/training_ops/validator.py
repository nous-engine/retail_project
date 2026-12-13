"""Manifest validation and WhatsApp status formatting for Team 29 Training Control Plane."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from tools.training_ops.models import (
    MAX_MANIFEST_BYTES,
    ExperimentSpec,
    RunState,
    SubmittedManifestSummary,
)

FORBIDDEN_EXTENSIONS = (".pt", ".onnx", ".faiss", ".jpg", ".jpeg", ".png")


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
    num = float(value)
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
    valid_split_shas = {sha.strip() for sha in expected_split_shas.values() if sha and sha.strip()}
    if not is_smoke and not valid_split_shas:
        raise ManifestValidationError(
            "No expected split_manifest_sha256 configured for non-smoke validation."
        )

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

        if payload.get("schema_version") != "2.0.0":
            raise ManifestValidationError(
                f"{filename}: schema_version must be '2.0.0', got {payload.get('schema_version')!r}."
            )

        dataset_name = payload.get("dataset_name")
        if dataset_name != "sku110k":
            raise ManifestValidationError(
                f"{filename}: dataset_name must be 'sku110k', got {dataset_name!r}."
            )

        raw_split = payload.get("split")
        if not isinstance(raw_split, str) or raw_split not in {"val", "test"}:
            raise ManifestValidationError(
                f"{filename}: split must be 'val' or 'test', got {raw_split!r}."
            )
        split_literal: Literal["val", "test"] = "val" if raw_split == "val" else "test"

        split_sha = payload.get("split_manifest_sha256")
        if not isinstance(split_sha, str) or not split_sha.strip():
            raise ManifestValidationError(f"{filename}: missing non-empty 'split_manifest_sha256'.")
        split_sha_clean = split_sha.strip()
        if not is_smoke and split_sha_clean not in valid_split_shas:
            raise ManifestValidationError(
                f"{filename}: split_manifest_sha256 {split_sha_clean!r} does not match "
                f"expected val/test SHAs ({sorted(valid_split_shas)})."
            )

        map50, map50_95, best_mae, best_rmse = _extract_headline_metrics(payload, filename)

        if not is_smoke:
            raw_sweep = payload.get("goldman_sweep")
            if isinstance(raw_sweep, list):
                has_sweep = len(raw_sweep) > 0
            elif isinstance(raw_sweep, Mapping):
                points = raw_sweep.get("points")
                has_sweep = isinstance(points, list) and len(points) > 0
            else:
                has_sweep = False
            if not has_sweep:
                raise ManifestValidationError(
                    f"{filename}: non-smoke manifest requires a non-empty 'goldman_sweep' list."
                )

        raw_params = payload.get("inference_params")
        if not isinstance(raw_params, Mapping):
            raise ManifestValidationError(
                f"{filename}: missing or invalid 'inference_params' object."
            )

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

        summary = SubmittedManifestSummary(
            mode=mode,
            split=split_literal,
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

    if is_smoke:
        by_mode = {s.mode: params for s, params in raw_records}
        if "end2end_no_nms" in by_mode:
            e2e_params = by_mode["end2end_no_nms"]
            if e2e_params.get("max_det_comparable_to_1000") is not False:
                raise ManifestValidationError(
                    f"{spec.exp_id} 'end2end_no_nms' manifest must prove 300-box truncation with "
                    "max_det_comparable_to_1000=False."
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
