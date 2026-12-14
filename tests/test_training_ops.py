"""Deterministic offline unit tests for tools/training_ops (zero streamlit required)."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from tools.training_ops.catalog import (
    DEFAULT_MATRIX_PATH,
    HOST_ORDER,
    build_host_run_guide,
    describe_action_button_help,
    describe_next_step_callout,
    evaluate_dependencies,
    get_host_warnings,
    load_experiment_matrix,
    render_run_instructions,
    resolve_expected_split_shas,
    summarize_mission_and_hosts,
)
from tools.training_ops.harvest import harvest_from_store, update_kaggle_readme
from tools.training_ops.models import (
    MAX_MANIFEST_BYTES,
    BoardConfig,
    Cp1Baseline,
    ExperimentMatrix,
    ExperimentSpec,
    RunState,
    SubmittedManifestSummary,
    validate_https_url,
    verify_passcode,
)
from tools.training_ops.store import (
    BoardStoreError,
    ConcurrentUpdateError,
    HFHubBoardStore,
    MemoryBoardStore,
)
from tools.training_ops.validator import (
    ManifestValidationError,
    _require_finite_float,
    format_whatsapp_update,
    validate_uploaded_manifests,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_SPLIT_SHA = "82d99144f8acc1f39154163874b103c8f44136a681b790262452447fa032c36a"
TEST_SPLIT_SHA = "91c8a70398720117edbee166c7be1aed067f3d03a676a85f743bc42d5ed54c3a"
ACTIVE_GIT_SHA = "fe6e16a955bbcce4d26a1fe1179f95eef6217b95"
HF_WEIGHT_SHA = "a" * 40
_SECRET_LITERAL_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")


_UNSET = object()


def _make_manifest_bytes(
    *,
    schema_version: str = "2.0.0",
    dataset_name: str = "sku110k",
    split: str = "val",
    split_sha: str = VAL_SPLIT_SHA,
    nms_mode: str = "nms_auto",
    max_det: int = 1000,
    max_det_comparable_to_1000: bool = True,
    pred_hit_max_det_cap_images: int = 0,
    map50: Any = 0.8123,
    map50_95: float = 0.5012,
    count_mae: Any = 14.5,
    count_rmse: float = 21.1,
    nested_count: bool = True,
    goldman_sweep: object = _UNSET,
    per_image_counts: object = _UNSET,
    imgsz: object = _UNSET,
    effective_imgsz: object = _UNSET,
) -> bytes:
    if nested_count:
        count_metrics: dict[str, object] = {
            "n_images": 1,
            "mae": count_mae,
            "rmse": count_rmse,
            "signed_bias": 0.0,
            "exact_count_rate": 0.0,
            "mean_gt_count": 120.0,
            "mean_pred_count": 120.0,
        }
        headline_metrics: dict[str, object] = {
            "map50": map50,
            "map50_95": map50_95,
            "ap_small": 0.25,
            "ap_medium": 0.50,
            "ap_large": 0.65,
            "precision_at_conf": 0.82,
            "recall_at_conf": 0.78,
            "count": count_metrics,
            "strata": {"lt_150": count_metrics},
        }
    else:
        headline_metrics = {
            "map50": map50,
            "map50_95": map50_95,
            "precision_at_conf": 0.82,
            "recall_at_conf": 0.78,
            "count_mae": count_mae,
            "count_rmse": count_rmse,
            "strata": {},
        }
    sweep_value: object
    if goldman_sweep is _UNSET:
        sweep_point: dict[str, object] = {
            "conf_threshold": 0.25,
            "iou_threshold": 0.70,
            "max_det": max_det,
            "metrics": headline_metrics,
        }
        sweep_value = {
            "points": [sweep_point],
            "best_map50_point": sweep_point,
            "best_mae_point": sweep_point,
            "pareto_frontier": [sweep_point],
        }
    else:
        sweep_value = goldman_sweep

    payload: dict[str, object] = {
        "schema_version": schema_version,
        "run_id": f"test_{nms_mode}",
        "experiment_id": "D2",
        "created_at_utc": "2026-12-13T00:00:00+00:00",
        "git_sha": ACTIVE_GIT_SHA,
        "dataset_name": dataset_name,
        "split": split,
        "split_manifest_sha256": split_sha,
        "model_family": "yolo11s.pt",
        "hf_artifact_ref": None,
        "inference_params": {
            "nms_mode": nms_mode,
            "max_det": max_det,
            "max_det_comparable_to_1000": max_det_comparable_to_1000,
            "pred_hit_max_det_cap_images": pred_hit_max_det_cap_images,
            **({"imgsz": imgsz} if imgsz is not _UNSET else {}),
            **({"effective_imgsz": effective_imgsz} if effective_imgsz is not _UNSET else {}),
        },
        "headline_metrics": headline_metrics,
    }
    if sweep_value is not None:
        payload["goldman_sweep"] = sweep_value
    if per_image_counts is _UNSET:
        payload["per_image_counts"] = [
            {
                "image_id": "val_0001",
                "gt_count": 120,
                "pred_count": 120,
                "residual": 0,
                "stratum": "lt_150",
            }
        ]
    elif per_image_counts is not None:
        payload["per_image_counts"] = per_image_counts
    return json.dumps(payload).encode("utf-8")


def test_experiment_matrix_loads_and_dependencies_gated() -> None:
    """Catalog loads cleanly; d3_smoke is ready, d2_640..d3_tiled wait on d3_smoke, d4_640 is blocked."""
    assert "streamlit" not in sys.modules

    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    assert matrix.dataset_slug == "akshatsaha/sku110k-yolo-team29"
    assert matrix.hf_repo_id == "nous-engine/retail-cv-bi-artifacts"
    assert matrix.cp1_baseline.map50 == pytest.approx(0.7317)
    assert matrix.cp1_baseline.best_mae == pytest.approx(23.3)
    assert len(matrix.experiments) == 11

    mandatory_exps = [exp for exp in matrix.experiments if exp.tier == "mandatory"]
    optional_exps = [exp for exp in matrix.experiments if exp.tier == "optional"]
    assert len(mandatory_exps) == 8
    assert len(optional_exps) == 3
    assert {exp.exp_id for exp in optional_exps} == {"d4_1280", "d2_test_eval", "d3_test_eval"}

    empty_states = {exp.exp_id: RunState(exp_id=exp.exp_id) for exp in matrix.experiments}

    smoke_ready, smoke_reasons = evaluate_dependencies(
        matrix.get_experiment("d3_smoke"), empty_states
    )
    assert smoke_ready is True
    assert smoke_reasons == []

    for exp_id in ("d2_640", "d3_640", "d2_1280", "d3_1280", "d2_tiled", "d3_tiled"):
        ready, reasons = evaluate_dependencies(matrix.get_experiment(exp_id), empty_states)
        assert ready is False
        assert any("d3_smoke" in r for r in reasons)

    d4_ready, d4_reasons = evaluate_dependencies(matrix.get_experiment("d4_640"), empty_states)
    assert d4_ready is False
    assert any("PR #26" in r for r in d4_reasons)

    # Once d3_smoke is done, d2_640..d3_tiled unblock while d4_640 remains blocked.
    after_smoke = {
        **empty_states,
        "d3_smoke": RunState(exp_id="d3_smoke", status="done"),
    }
    for exp_id in ("d2_640", "d3_640", "d2_1280", "d3_1280", "d2_tiled", "d3_tiled"):
        ready, reasons = evaluate_dependencies(matrix.get_experiment(exp_id), after_smoke)
        assert ready is True
        assert reasons == []

    d4_ready_after, d4_reasons_after = evaluate_dependencies(
        matrix.get_experiment("d4_640"), after_smoke
    )
    assert d4_ready_after is False
    assert any("Blocked:" in r for r in d4_reasons_after)

    # Verify expected_split bindings
    assert matrix.get_experiment("d2_test_eval").expected_split == "test"
    assert matrix.get_experiment("d3_test_eval").expected_split == "test"
    for exp in matrix.experiments:
        if exp.exp_id not in {"d2_test_eval", "d3_test_eval"}:
            assert exp.expected_split == "val"

    # Optional test-split eval runs remain gated by blocked_reason even after 1280px runs finish.
    d2_test_ready_before, d2_test_reasons_before = evaluate_dependencies(
        matrix.get_experiment("d2_test_eval"), after_smoke
    )
    assert d2_test_ready_before is False
    assert any("d2_1280" in r for r in d2_test_reasons_before)
    assert any("eval-only --weights" in r for r in d2_test_reasons_before)

    d3_test_ready_before, d3_test_reasons_before = evaluate_dependencies(
        matrix.get_experiment("d3_test_eval"), after_smoke
    )
    assert d3_test_ready_before is False
    assert any("d3_1280" in r for r in d3_test_reasons_before)
    assert any("eval-only --weights" in r for r in d3_test_reasons_before)

    after_1280 = {
        **after_smoke,
        "d2_1280": RunState(exp_id="d2_1280", status="done"),
        "d3_1280": RunState(exp_id="d3_1280", status="done"),
    }
    d2_test_ready_after, d2_test_reasons_after = evaluate_dependencies(
        matrix.get_experiment("d2_test_eval"), after_1280
    )
    assert d2_test_ready_after is False
    assert any("Blocked:" in r and "eval-only --weights" in r for r in d2_test_reasons_after)
    d3_test_ready_after, d3_test_reasons_after = evaluate_dependencies(
        matrix.get_experiment("d3_test_eval"), after_1280
    )
    assert d3_test_ready_after is False
    assert any("Blocked:" in r and "eval-only --weights" in r for r in d3_test_reasons_after)


def test_host_warnings_and_rendered_instructions_no_secrets() -> None:
    """Platform warnings and launch code generation match host rules and contain zero secrets."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)

    d2_1280 = matrix.get_experiment("d2_1280")
    colab_warnings = get_host_warnings(d2_1280, "colab")
    assert any("discouraged" in w.lower() and "1280" in w for w in colab_warnings)

    lightning_warnings = get_host_warnings(d2_1280, "lightning")
    assert any(
        "KAGGLEHUB_CACHE=/tmp/kagglehub_cache" in w and "10 GB" in w for w in lightning_warnings
    )

    # Kaggle smoke: uses --smoke-dual-head, omits --push-hf
    smoke_spec = matrix.get_experiment("d3_smoke")
    assert smoke_spec.is_smoke is True
    assert smoke_spec.allowed_hosts == ["kaggle"]
    assert smoke_spec.expected_modes == ["nms_auto", "end2end_no_nms"]
    _, kaggle_smoke = render_run_instructions(matrix, smoke_spec, "kaggle", ACTIVE_GIT_SHA)
    assert ACTIVE_GIT_SHA in kaggle_smoke
    assert matrix.dataset_slug in kaggle_smoke
    assert "notebooks/kaggle/d3_sku110k/train_d3.py" in kaggle_smoke
    assert "--smoke-dual-head" in kaggle_smoke
    assert "--push-hf" not in kaggle_smoke
    assert "--strict-splits" in kaggle_smoke
    assert "HF_TOKEN" not in kaggle_smoke
    assert _SECRET_LITERAL_RE.search(kaggle_smoke) is None

    # Kaggle tiled D2: includes --tiling, --push-hf, and Kaggle Secret HF_TOKEN
    d2_tiled = matrix.get_experiment("d2_tiled")
    _, kaggle_tiled = render_run_instructions(matrix, d2_tiled, "kaggle", ACTIVE_GIT_SHA)
    assert "notebooks/kaggle/d2_sku110k/train_d2.py" in kaggle_tiled
    assert "--tiling" in kaggle_tiled
    assert "--push-hf" in kaggle_tiled
    assert "--imgsz" in kaggle_tiled
    assert 'UserSecretsClient().get_secret("HF_TOKEN")' in kaggle_tiled
    assert _SECRET_LITERAL_RE.search(kaggle_tiled) is None

    # Colab D2: /content/retail_project, userdata.get, ultralytics>=8.4.225, --strict-splits
    _, colab_code = render_run_instructions(matrix, d2_tiled, "colab", ACTIVE_GIT_SHA)
    assert ACTIVE_GIT_SHA in colab_code
    assert matrix.dataset_slug in colab_code
    assert "/content/retail_project" in colab_code
    assert "ultralytics>=8.4.225" in colab_code
    assert 'userdata.get("HF_TOKEN")' in colab_code
    assert '"-m"' in colab_code and '"src.training.train_detector"' in colab_code
    assert "--strict-splits" in colab_code
    assert "--push-hf" in colab_code
    assert _SECRET_LITERAL_RE.search(colab_code) is None

    # Lightning D3 1280: tmux, KAGGLEHUB_CACHE=/tmp/kagglehub_cache, /tmp/runs, no-echo prompt
    d3_1280 = matrix.get_experiment("d3_1280")
    _, lightning_code = render_run_instructions(matrix, d3_1280, "lightning", ACTIVE_GIT_SHA)
    assert ACTIVE_GIT_SHA in lightning_code
    assert matrix.dataset_slug in lightning_code
    assert "tmux new -s d3_1280" in lightning_code
    assert "KAGGLEHUB_CACHE=/tmp/kagglehub_cache" in lightning_code
    assert "/tmp/runs" in lightning_code
    assert 'read -r -s -p "HF_TOKEN: " HF_TOKEN && echo && export HF_TOKEN' in lightning_code
    assert 'export HF_TOKEN="' not in lightning_code
    assert "src.training.train_detector" in lightning_code
    assert _SECRET_LITERAL_RE.search(lightning_code) is None

    # d3_tiled Colab & Lightning snippets override nms_modes to ['nms_auto'] to emit 1 manifest.
    d3_tiled = matrix.get_experiment("d3_tiled")
    _, d3_tiled_colab = render_run_instructions(matrix, d3_tiled, "colab", ACTIVE_GIT_SHA)
    assert 'base_cfg.setdefault("ultralytics", {})["nms_modes"] = [\'nms_auto\']' in d3_tiled_colab
    _, d3_tiled_lightning = render_run_instructions(matrix, d3_tiled, "lightning", ACTIVE_GIT_SHA)
    assert 'cfg.setdefault("ultralytics", {})["nms_modes"] = [\'nms_auto\']' in d3_tiled_lightning

    # Colab & Lightning snippets must NEVER pass --smoke-dual-head, --imgsz, or --tiling as CLI flags.
    forbidden_cli_flags = ("--smoke-dual-head", "--imgsz", "--tiling")
    specs_to_check = list(matrix.experiments) + [
        ExperimentSpec(
            exp_id="custom_no_push",
            experiment_code="D3",
            variant="smoke",
            is_smoke=True,
            title="Custom no push check",
            model="YOLO26s",
            config_path="configs/d3_yolo26s.yaml",
            imgsz=640,
            tiling=True,
            recommended_host="colab",
            allowed_hosts=["colab", "lightning"],
            expected_manifests=1,
            expected_modes=["nms_auto"],
            requires_hf_push=False,
        )
    ]
    for exp in specs_to_check:
        for host_name in ("colab", "lightning"):
            _, rendered = render_run_instructions(matrix, exp, host_name, ACTIVE_GIT_SHA)
            for flag in forbidden_cli_flags:
                assert flag not in rendered, f"{host_name} snippet for {exp.exp_id} emitted {flag}"
            if not exp.requires_hf_push:
                assert "--push-hf" not in rendered


def test_manifest_validator_accepts_valid_and_rejects_invalid() -> None:
    """Manifest validator enforces schema_version, size, split SHA, counts, and D3-smoke proof."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    expected_shas = resolve_expected_split_shas(matrix)
    assert expected_shas["val"] == VAL_SPLIT_SHA
    assert expected_shas["test"] == TEST_SPLIT_SHA

    d2_spec = matrix.get_experiment("d2_640")
    d2_bytes = _make_manifest_bytes(
        split="val", split_sha=VAL_SPLIT_SHA, nested_count=True, imgsz=640
    )
    d2_summaries = validate_uploaded_manifests(d2_spec, [("d2_640.json", d2_bytes)], expected_shas)
    assert len(d2_summaries) == 1
    assert d2_summaries[0].mode == "nms_auto"
    assert d2_summaries[0].split == "val"
    assert d2_summaries[0].imgsz == 640
    assert d2_summaries[0].map50 == pytest.approx(0.8123)
    assert d2_summaries[0].best_mae == pytest.approx(14.5)

    # effective_imgsz overrides imgsz when both are present
    d2_eff_bytes = _make_manifest_bytes(
        split="val", split_sha=VAL_SPLIT_SHA, imgsz=640, effective_imgsz=[640, 640]
    )
    d2_eff_summaries = validate_uploaded_manifests(
        d2_spec, [("d2_eff.json", d2_eff_bytes)], expected_shas
    )
    assert d2_eff_summaries[0].imgsz == [640, 640]

    # Valid D3 dual-head (2 files)
    d3_spec = matrix.get_experiment("d3_640")
    nms_bytes = _make_manifest_bytes(
        nms_mode="nms_auto", max_det=1000, max_det_comparable_to_1000=True
    )
    e2e_bytes = _make_manifest_bytes(
        nms_mode="end2end_no_nms",
        max_det=300,
        max_det_comparable_to_1000=False,
        pred_hit_max_det_cap_images=42,
    )
    d3_summaries = validate_uploaded_manifests(
        d3_spec,
        [("d3_nms.json", nms_bytes), ("d3_e2e.json", e2e_bytes)],
        expected_shas,
    )
    assert len(d3_summaries) == 2

    # Valid D3-smoke (even with synthetic split SHA)
    smoke_spec = matrix.get_experiment("d3_smoke")
    smoke_nms = _make_manifest_bytes(
        split_sha="deadbeef", nms_mode="nms_auto", max_det=1000, max_det_comparable_to_1000=True
    )
    smoke_e2e = _make_manifest_bytes(
        split_sha="deadbeef",
        nms_mode="end2end_no_nms",
        max_det=300,
        max_det_comparable_to_1000=False,
        pred_hit_max_det_cap_images=5,
    )
    smoke_summaries = validate_uploaded_manifests(
        smoke_spec,
        [("smoke_nms.json", smoke_nms), ("smoke_e2e.json", smoke_e2e)],
        expected_shas,
    )
    assert len(smoke_summaries) == 2

    # Reject > 500 KB
    oversized = b"{" + b" " * (MAX_MANIFEST_BYTES + 10) + b"}"
    with pytest.raises(ManifestValidationError, match="500 KB"):
        validate_uploaded_manifests(d2_spec, [("big.json", oversized)], expected_shas)

    # Reject forbidden extensions
    with pytest.raises(ManifestValidationError, match="Forbidden"):
        validate_uploaded_manifests(d2_spec, [("best.pt", b"123")], expected_shas)

    # Reject wrong schema_version
    bad_schema = _make_manifest_bytes(schema_version="1.0.0")
    with pytest.raises(ManifestValidationError, match="schema_version"):
        validate_uploaded_manifests(d2_spec, [("d2.json", bad_schema)], expected_shas)

    # Reject mismatched split_manifest_sha256 on non-smoke
    bad_split = _make_manifest_bytes(split_sha="0" * 64)
    with pytest.raises(ManifestValidationError, match="split_manifest_sha256"):
        validate_uploaded_manifests(d2_spec, [("d2.json", bad_split)], expected_shas)

    # Reject wrong file count
    with pytest.raises(ManifestValidationError, match="exactly 2"):
        validate_uploaded_manifests(d3_spec, [("only_one.json", nms_bytes)], expected_shas)

    # Reject D3-smoke missing 300-box truncation proof (max_det_comparable_to_1000=True on end2end)
    bad_smoke_e2e = _make_manifest_bytes(
        split_sha="deadbeef",
        nms_mode="end2end_no_nms",
        max_det=1000,
        max_det_comparable_to_1000=True,
    )
    with pytest.raises(ManifestValidationError, match="300-box truncation"):
        validate_uploaded_manifests(
            smoke_spec,
            [("smoke_nms.json", smoke_nms), ("smoke_e2e.json", bad_smoke_e2e)],
            expected_shas,
        )

    # Reject non-sku110k dataset (e.g. "rpc")
    rpc_bytes = _make_manifest_bytes(dataset_name="rpc")
    with pytest.raises(ManifestValidationError, match="dataset_name"):
        validate_uploaded_manifests(d2_spec, [("d2_rpc.json", rpc_bytes)], expected_shas)

    # Reject non-val/test split
    train_split_bytes = _make_manifest_bytes(split="train")
    with pytest.raises(ManifestValidationError, match="split must be 'val' or 'test'"):
        validate_uploaded_manifests(d2_spec, [("d2_train.json", train_split_bytes)], expected_shas)

    # Reject loose flat count_mae/count_rmse without canonical headline_metrics.count.{mae, rmse}
    flat_count_bytes = _make_manifest_bytes(nested_count=False)
    with pytest.raises(ManifestValidationError, match="headline_metrics.count"):
        validate_uploaded_manifests(d2_spec, [("d2_flat.json", flat_count_bytes)], expected_shas)

    # Reject missing or empty goldman_sweep on non-smoke runs
    no_sweep_bytes = _make_manifest_bytes(goldman_sweep=None)
    with pytest.raises(ManifestValidationError, match="goldman_sweep"):
        validate_uploaded_manifests(d2_spec, [("d2_no_sweep.json", no_sweep_bytes)], expected_shas)

    empty_sweep_bytes = _make_manifest_bytes(goldman_sweep={"points": []})
    with pytest.raises(ManifestValidationError, match="goldman_sweep"):
        validate_uploaded_manifests(
            d2_spec, [("d2_empty_sweep.json", empty_sweep_bytes)], expected_shas
        )

    # Reject duplicate nms_auto uploads on d3_640 (enforcing expected_modes set equality)
    nms_bytes_2 = _make_manifest_bytes(
        nms_mode="nms_auto", max_det=1000, max_det_comparable_to_1000=True
    )
    with pytest.raises(ManifestValidationError, match="expected manifest modes"):
        validate_uploaded_manifests(
            d3_spec,
            [("d3_nms_1.json", nms_bytes), ("d3_nms_2.json", nms_bytes_2)],
            expected_shas,
        )

    # Reject max_det=300 on nms_auto
    low_max_det_bytes = _make_manifest_bytes(
        nms_mode="nms_auto", max_det=300, max_det_comparable_to_1000=False
    )
    with pytest.raises(ManifestValidationError, match="max_det >= 1000"):
        validate_uploaded_manifests(
            d2_spec, [("d2_low_det.json", low_max_det_bytes)], expected_shas
        )


def test_memory_store_optimistic_locking() -> None:
    """MemoryBoardStore raises ConcurrentUpdateError when parent_commit is stale."""
    store = MemoryBoardStore()
    _, head_0 = store.load_all_runs(["d3_smoke", "d2_640"])

    claim_a = RunState(exp_id="d3_smoke", status="claimed", owner="Akshat", host="kaggle")
    head_1 = store.save_run(claim_a, expected_parent_sha=head_0, commit_message="claim a")
    assert head_1 != head_0

    claim_b_stale = RunState(exp_id="d3_smoke", status="claimed", owner="Rajesh", host="colab")
    with pytest.raises(ConcurrentUpdateError):
        store.save_run(claim_b_stale, expected_parent_sha=head_0, commit_message="stale claim")

    # Config save also checks optimistic lock
    cfg = BoardConfig(active_pinned_sha=ACTIVE_GIT_SHA, updated_by="Akshat")
    with pytest.raises(ConcurrentUpdateError):
        store.save_config(cfg, expected_parent_sha=head_0, commit_message="stale config")
    head_2 = store.save_config(cfg, expected_parent_sha=head_1, commit_message="valid config")
    loaded_cfg, loaded_head = store.load_config()
    assert loaded_head == head_2
    assert loaded_cfg.active_pinned_sha == ACTIVE_GIT_SHA

    snap_head, snap_runs, snap_cfg = store.load_snapshot(["d3_smoke", "d2_640"])
    assert snap_head == head_2
    assert snap_runs["d3_smoke"].owner == "Akshat"
    assert snap_runs["d2_640"].status == "not_started"
    assert snap_cfg.active_pinned_sha == ACTIVE_GIT_SHA

    snap_head_all, snap_runs_all, _ = store.load_snapshot()
    assert snap_head_all == head_2
    assert set(snap_runs_all) == {"d3_smoke"}


def test_verify_passcode_constant_time() -> None:
    """verify_passcode rejects empty, whitespace, and wrong passcodes while accepting exact match."""
    assert verify_passcode("team29-secret", "team29-secret") is True
    assert verify_passcode("wrong", "team29-secret") is False
    assert verify_passcode("", "team29-secret") is False
    assert verify_passcode("   ", "team29-secret") is False
    assert verify_passcode("team29-secret", "") is False
    assert verify_passcode("", "") is False


def test_harvest_copies_manifests_and_updates_readme_idempotently(tmp_path: Path) -> None:
    """harvest_from_store writes manifest JSONs and updates README rows idempotently."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    store = MemoryBoardStore()
    head = store.get_head_revision()

    d2_bytes = _make_manifest_bytes(
        split_sha=VAL_SPLIT_SHA,
        nms_mode="nms_auto",
        map50=0.8456,
        map50_95=0.5321,
        count_mae=12.34,
        count_rmse=18.9,
    )
    d2_state = RunState(
        exp_id="d2_640",
        status="done",
        owner="Jyotiman",
        host="kaggle",
        pinned_sha=ACTIVE_GIT_SHA,
        run_url="https://www.kaggle.com/code/jyotiman/d2-640-run",
        hf_commit_sha=HF_WEIGHT_SHA,
        manifests=[
            SubmittedManifestSummary(
                mode="nms_auto",
                map50=0.8456,
                map50_95=0.5321,
                best_mae=12.34,
                best_rmse=18.9,
                split_manifest_sha256=VAL_SPLIT_SHA,
                max_det_comparable_to_1000=True,
                pred_hit_max_det_cap_images=0,
                filename="d2_640.json",
            )
        ],
    )
    head = store.save_run(
        d2_state,
        expected_parent_sha=head,
        commit_message="submit d2_640",
        manifest_files=[("d2_640.json", d2_bytes)],
    )

    # Also commit a done d3_smoke run with synthetic split SHA; harvest must skip it.
    smoke_nms = _make_manifest_bytes(
        split_sha="deadbeef",
        nms_mode="nms_auto",
        max_det=1000,
        max_det_comparable_to_1000=True,
        goldman_sweep=None,
    )
    smoke_e2e = _make_manifest_bytes(
        split_sha="deadbeef",
        nms_mode="end2end_no_nms",
        max_det=300,
        max_det_comparable_to_1000=False,
        goldman_sweep=None,
    )
    smoke_state = RunState(
        exp_id="d3_smoke",
        status="done",
        owner="Akshat",
        host="kaggle",
        pinned_sha=ACTIVE_GIT_SHA,
        run_url="https://www.kaggle.com/code/akshatsaha/d3-smoke-check",
        manifests=[
            SubmittedManifestSummary(
                mode="nms_auto",
                split="val",
                map50=0.75,
                map50_95=0.45,
                best_mae=20.0,
                best_rmse=28.0,
                split_manifest_sha256="deadbeef",
                max_det_comparable_to_1000=True,
                pred_hit_max_det_cap_images=0,
                filename="smoke_nms.json",
            ),
            SubmittedManifestSummary(
                mode="end2end_no_nms",
                split="val",
                map50=0.70,
                map50_95=0.40,
                best_mae=25.0,
                best_rmse=34.0,
                split_manifest_sha256="deadbeef",
                max_det_comparable_to_1000=False,
                pred_hit_max_det_cap_images=10,
                filename="smoke_e2e.json",
            ),
        ],
    )
    store.save_run(
        smoke_state,
        expected_parent_sha=head,
        commit_message="submit d3_smoke",
        manifest_files=[("smoke_nms.json", smoke_nms), ("smoke_e2e.json", smoke_e2e)],
    )

    readme_copy = tmp_path / "notebooks" / "kaggle" / "README.md"
    readme_copy.parent.mkdir(parents=True, exist_ok=True)
    readme_copy.write_text(
        (REPO_ROOT / "notebooks" / "kaggle" / "README.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    evals_dir = tmp_path / "evals" / "manifests"

    res1 = harvest_from_store(matrix, store, evals_dir=evals_dir, readme_path=readme_copy)
    assert res1.updated_readme is True
    assert res1.updated_exp_ids == ["d2_640"]
    assert res1.downloaded_paths == [evals_dir / "d2_640.json"]
    assert (evals_dir / "d2_640.json").read_bytes() == d2_bytes
    assert not (evals_dir / "smoke_nms.json").exists()
    assert not (evals_dir / "smoke_e2e.json").exists()

    updated_text = readme_copy.read_text(encoding="utf-8")
    assert "https://www.kaggle.com/code/jyotiman/d2-640-run" in updated_text
    assert f"`{ACTIVE_GIT_SHA[:7]}`" in updated_text
    assert f"`{matrix.hf_repo_id}@{HF_WEIGHT_SHA}`" in updated_text
    assert "`mAP@50 = 0.8456`, `MAE = 12.34`" in updated_text
    assert "[`evals/manifests/d2_640.json`](../../evals/manifests/d2_640.json)" in updated_text
    # Unrelated rows untouched
    assert "team29-cp1-visual-demo" in updated_text
    assert "`D3`" in updated_text
    assert "`R2`" in updated_text

    # Second harvest run is idempotent
    res2 = harvest_from_store(matrix, store, evals_dir=evals_dir, readme_path=readme_copy)
    assert res2.updated_readme is False
    assert readme_copy.read_text(encoding="utf-8") == updated_text

    # Also check WhatsApp formatter returns exactly 3 crisp lines
    wa = format_whatsapp_update(matrix.get_experiment("d2_640"), d2_state)
    assert len(wa.splitlines()) == 3
    assert "d2_640" in wa
    assert "0.8456" in wa

    # Direct update_kaggle_readme sanity check with empty runs leaves text unchanged
    unchanged, ids = update_kaggle_readme(updated_text, matrix, {})
    assert ids == []
    assert unchanged == updated_text


def test_harvest_fails_loudly_on_corrupted_remote_manifest(tmp_path: Path) -> None:
    """harvest_from_store re-validates downloaded manifests and fails before writing corrupted bytes."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    store = MemoryBoardStore()
    head = store.get_head_revision()

    d2_state = RunState(
        exp_id="d2_640",
        status="done",
        owner="Jyotiman",
        host="kaggle",
        pinned_sha=ACTIVE_GIT_SHA,
        run_url="https://www.kaggle.com/code/jyotiman/d2-640-run",
        hf_commit_sha=HF_WEIGHT_SHA,
        manifests=[
            SubmittedManifestSummary(
                mode="nms_auto",
                split="val",
                map50=0.8456,
                map50_95=0.5321,
                best_mae=12.34,
                best_rmse=18.9,
                split_manifest_sha256=VAL_SPLIT_SHA,
                max_det_comparable_to_1000=True,
                pred_hit_max_det_cap_images=0,
                filename="d2_640.json",
            )
        ],
    )
    store.save_run(
        d2_state,
        expected_parent_sha=head,
        commit_message="submit corrupted d2_640",
        manifest_files=[("d2_640.json", b"{not valid json")],
    )

    evals_dir = tmp_path / "evals" / "manifests"
    with pytest.raises(ManifestValidationError, match="invalid JSON"):
        harvest_from_store(
            matrix,
            store,
            evals_dir=evals_dir,
            readme_path=tmp_path / "missing_readme.md",
        )
    assert not (evals_dir / "d2_640.json").exists()


def test_models_slug_url_and_cycle_validation() -> None:
    """Models reject unsafe exp_ids, credentialed/non-allowlisted URLs, and dependency cycles."""
    for bad_slug in ("../bad", "Bad_ID", "a", "foo/bar", "-bad"):
        with pytest.raises(ValidationError):
            RunState(exp_id=bad_slug)

    for bad_url in (
        "https://user:pass@kaggle.com/code/a/b",
        "https://user@kaggle.com/code/a/b",
        "https://evil.example.com/run",
        "https://kaggle.com.evil.com/run",
        "http://www.kaggle.com/code/a/b",
    ):
        with pytest.raises(ValueError):
            validate_https_url(bad_url)

    for good_url in (
        "https://kaggle.com/code/a/b",
        "https://www.kaggle.com/code/a/b",
        "https://colab.research.google.com/drive/123",
        "https://lightning.ai/team/studio",
        "https://huggingface.co/nous-engine/retail-cv-bi-artifacts",
        "https://github.com/nous-engine/retail_project.git",
    ):
        assert validate_https_url(good_url) == good_url

    baseline = Cp1Baseline(
        exp_id="D1",
        model="YOLO11n",
        host="kaggle",
        map50=0.73,
        map50_95=0.42,
        best_mae=23.3,
        best_rmse=33.3,
        hf_commit_sha=HF_WEIGHT_SHA,
        run_url="https://www.kaggle.com/code/a/b",
        manifest_path="evals/manifests/cp1.json",
    )

    def _spec(exp_id: str, deps: list[str]) -> ExperimentSpec:
        return ExperimentSpec(
            exp_id=exp_id,
            experiment_code="D2",
            variant="640",
            title="Test",
            model="YOLO11s",
            config_path="configs/d2_yolo11s.yaml",
            imgsz=640,
            recommended_host="kaggle",
            allowed_hosts=["kaggle"],
            expected_manifests=1,
            expected_modes=["nms_auto"],
            depends_on=deps,
        )

    # Self-dependency
    with pytest.raises(ValidationError, match="self-dependency"):
        ExperimentMatrix(
            repo_url="https://github.com/nous-engine/retail_project.git",
            default_pinned_sha=ACTIVE_GIT_SHA,
            dataset_slug="owner/ds",
            hf_repo_id="owner/hf",
            teammates=["Akshat"],
            cp1_baseline=baseline,
            experiments=[_spec("exp_a", ["exp_a"])],
        )

    # Multi-node cycle
    with pytest.raises(ValidationError, match="Dependency cycle"):
        ExperimentMatrix(
            repo_url="https://github.com/nous-engine/retail_project.git",
            default_pinned_sha=ACTIVE_GIT_SHA,
            dataset_slug="owner/ds",
            hf_repo_id="owner/hf",
            teammates=["Akshat"],
            cp1_baseline=baseline,
            experiments=[_spec("exp_a", ["exp_b"]), _spec("exp_b", ["exp_a"])],
        )


def test_hf_hub_board_store_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """HFHubBoardStore handles missing tokens, 409/412 CAS conflicts, path layout, and single-head snapshots."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    hf_errors = pytest.importorskip("huggingface_hub.errors")
    HfHubHTTPError = hf_errors.HfHubHTTPError

    unauth_store = HFHubBoardStore(repo_id="nous-engine/retail-cv-bi-artifacts", token=None)
    with pytest.raises(BoardStoreError, match="HF_TOKEN is required"):
        unauth_store.save_run(
            RunState(exp_id="d3_smoke"),
            expected_parent_sha="0" * 40,
            commit_message="should fail",
        )

    head_sha_1 = "1" * 40
    head_sha_2 = "2" * 40
    commit_calls: list[dict[str, Any]] = []
    repo_info_calls = 0
    list_revs: list[str] = []
    download_revs: list[tuple[str, str]] = []
    next_http_status: list[int] = [409, 412]

    run_file = tmp_path / "d3_smoke.json"
    run_file.write_text(
        RunState(
            exp_id="d3_smoke", status="claimed", owner="Akshat", host="kaggle"
        ).model_dump_json(),
        encoding="utf-8",
    )
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        BoardConfig(active_pinned_sha=ACTIVE_GIT_SHA, updated_by="Akshat").model_dump_json(),
        encoding="utf-8",
    )

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def repo_info(self, *, repo_id: str, repo_type: str, token: str | None = None) -> object:
            nonlocal repo_info_calls
            repo_info_calls += 1
            sha = head_sha_1 if repo_info_calls == 1 else head_sha_2
            return SimpleNamespace(sha=sha)

        def list_repo_files(
            self, *, repo_id: str, revision: str, repo_type: str, token: str | None = None
        ) -> list[str]:
            list_revs.append(revision)
            return ["ops/runs/d3_smoke.json", "ops/config.json"]

        def create_commit(self, **kwargs: Any) -> object:
            commit_calls.append(kwargs)
            if next_http_status:
                status = next_http_status.pop(0)
                raise HfHubHTTPError(
                    f"HTTP {status}",
                    response=SimpleNamespace(status_code=status, headers={}, request=None),  # type: ignore[arg-type]
                )
            return SimpleNamespace(oid=head_sha_2)

    def _fake_download(
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        revision: str,
        force_download: bool,
        token: str | None = None,
    ) -> str:
        download_revs.append((filename, revision))
        if filename == "ops/runs/d3_smoke.json":
            return str(run_file)
        if filename == "ops/config.json":
            return str(cfg_file)
        raise AssertionError(f"Unexpected download filename: {filename}")

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    store = HFHubBoardStore(repo_id="nous-engine/retail-cv-bi-artifacts", token="fake-token")

    # load_snapshot calls get_head_revision() exactly once and reads all files at that exact SHA.
    snap_sha, runs, cfg = store.load_snapshot(["d3_smoke", "d2_640"])
    assert repo_info_calls == 1
    assert snap_sha == head_sha_1
    assert list_revs == [head_sha_1]
    assert download_revs == [
        ("ops/runs/d3_smoke.json", head_sha_1),
        ("ops/config.json", head_sha_1),
    ]
    assert runs["d3_smoke"].owner == "Akshat"
    assert runs["d2_640"].status == "not_started"
    assert cfg.active_pinned_sha == ACTIVE_GIT_SHA

    # 409 and 412 HTTP errors map to ConcurrentUpdateError
    state = RunState(exp_id="d2_640", status="claimed", owner="Rajesh", host="kaggle")
    with pytest.raises(ConcurrentUpdateError):
        store.save_run(state, expected_parent_sha=head_sha_1, commit_message="conflict 409")
    with pytest.raises(ConcurrentUpdateError):
        store.save_run(state, expected_parent_sha=head_sha_1, commit_message="conflict 412")

    # Successful save_run commits ops/runs/<exp_id>.json and ops/manifests/<exp_id>/<file>
    new_oid = store.save_run(
        state,
        expected_parent_sha=head_sha_1,
        commit_message="commit d2_640",
        manifest_files=[("d2_640.json", b'{"ok": true}')],
    )
    assert new_oid == head_sha_2
    last_call = commit_calls[-1]
    assert last_call["parent_commit"] == head_sha_1
    op_paths = [op.path_in_repo for op in last_call["operations"]]
    assert op_paths == ["ops/runs/d2_640.json", "ops/manifests/d2_640/d2_640.json"]


def test_streamlit_isolation_and_python311_ast_guard() -> None:
    """Verify app.py compiles, only app.py imports streamlit, and no Python 3.12+ syntax is used."""
    pkg_dir = REPO_ROOT / "tools" / "training_ops"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        assert _SECRET_LITERAL_RE.search(source) is None, f"Secret literal in {py_file}"
        tree = ast.parse(source, filename=str(py_file), feature_version=(3, 11))
        compile(tree, filename=str(py_file), mode="exec")

        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module.split(".")[0])

        if py_file.name == "app.py":
            assert "streamlit" in imported_modules
        else:
            assert "streamlit" not in imported_modules, f"{py_file.name} must not import streamlit"
        assert "numpy" not in imported_modules, f"{py_file.name} must not import numpy"
        assert "src" not in imported_modules, f"{py_file.name} must not import src.*"


def test_positive_manifest_fixture_matches_eval_manifest_contract() -> None:
    """Positive manifest fixture validates cleanly against src.evaluation.detection_eval.EvalManifest."""
    from src.evaluation.detection_eval import EvalManifest

    raw_bytes = _make_manifest_bytes(split="val", split_sha=VAL_SPLIT_SHA)
    parsed = EvalManifest.model_validate_json(raw_bytes.decode("utf-8"))
    assert parsed.schema_version == "2.0.0"
    assert parsed.dataset_name == "sku110k"
    assert len(parsed.per_image_counts) == 1


def test_duplicate_yaml_and_split_keys_rejected(tmp_path: Path) -> None:
    """YAML loader rejects duplicate mapping keys and ExperimentMatrix rejects duplicate normalized split keys."""
    yaml_text = (REPO_ROOT / "configs" / "experiment_matrix.yaml").read_text(encoding="utf-8")
    dup_yaml = tmp_path / "dup_matrix.yaml"
    dup_yaml.write_text(
        yaml_text + '\ndefault_pinned_sha: "0000000000000000000000000000000000000000"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML mapping key"):
        load_experiment_matrix(dup_yaml)

    raw_matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH).model_dump()
    raw_matrix["expected_split_sha256"] = {
        "val": VAL_SPLIT_SHA,
        " val ": TEST_SPLIT_SHA,
    }
    with pytest.raises(ValidationError, match="Duplicate normalized split key"):
        ExperimentMatrix.model_validate(raw_matrix)


def test_validator_regression_overflow_split_sha_cap_and_per_image_counts() -> None:
    """Validator enforces expected_split, split-keyed SHAs, non-smoke e2e 300-cap, overflow, and per_image_counts."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    expected_shas = resolve_expected_split_shas(matrix)
    d2_spec = matrix.get_experiment("d2_640")
    d2_test_spec = matrix.get_experiment("d2_test_eval")
    d3_spec = matrix.get_experiment("d3_640")
    smoke_spec = matrix.get_experiment("d3_smoke")

    # 310-digit int overflow guard in both _require_finite_float and uploaded JSON
    with pytest.raises(ManifestValidationError, match="convertible finite float"):
        _require_finite_float(10**310, field_name="mae")

    overflow_bytes = _make_manifest_bytes(count_mae=10**310)
    with pytest.raises(ManifestValidationError):
        validate_uploaded_manifests(d2_spec, [("overflow.json", overflow_bytes)], expected_shas)

    # Reject split="test" uploaded to d2_640 (expected_split="val") even with valid test SHA
    test_for_val_bytes = _make_manifest_bytes(split="test", split_sha=TEST_SPLIT_SHA)
    with pytest.raises(ManifestValidationError, match="expects split 'val', got 'test'"):
        validate_uploaded_manifests(
            d2_spec, [("test_on_val.json", test_for_val_bytes)], expected_shas
        )

    # Reject split="val" uploaded to d2_test_eval (expected_split="test") even with valid val SHA
    val_for_test_bytes = _make_manifest_bytes(split="val", split_sha=VAL_SPLIT_SHA)
    with pytest.raises(ManifestValidationError, match="expects split 'test', got 'val'"):
        validate_uploaded_manifests(
            d2_test_spec, [("val_on_test.json", val_for_test_bytes)], expected_shas
        )

    # Cross-split SHA mismatch on matching split is rejected (split-keyed lookup)
    wrong_val_sha_bytes = _make_manifest_bytes(split="val", split_sha=TEST_SPLIT_SHA)
    with pytest.raises(ManifestValidationError, match="expected 'val' SHA"):
        validate_uploaded_manifests(
            d2_spec, [("wrong_val_sha.json", wrong_val_sha_bytes)], expected_shas
        )
    wrong_test_sha_bytes = _make_manifest_bytes(split="test", split_sha=VAL_SPLIT_SHA)
    with pytest.raises(ManifestValidationError, match="expected 'test' SHA"):
        validate_uploaded_manifests(
            d2_test_spec, [("wrong_test_sha.json", wrong_test_sha_bytes)], expected_shas
        )

    # Non-smoke d3_640 end2end_no_nms with max_det=1000 must also be rejected (300-box truncation proof)
    d3_nms_valid = _make_manifest_bytes(
        split="val",
        split_sha=VAL_SPLIT_SHA,
        nms_mode="nms_auto",
        max_det=1000,
        max_det_comparable_to_1000=True,
    )
    d3_e2e_bad_cap = _make_manifest_bytes(
        split="val",
        split_sha=VAL_SPLIT_SHA,
        nms_mode="end2end_no_nms",
        max_det=1000,
        max_det_comparable_to_1000=False,
    )
    with pytest.raises(ManifestValidationError, match="max_det=300"):
        validate_uploaded_manifests(
            d3_spec,
            [("d3_nms.json", d3_nms_valid), ("d3_e2e.json", d3_e2e_bad_cap)],
            expected_shas,
        )

    # d3_smoke end2end_no_nms with max_det=1000 and max_det_comparable_to_1000=False must be rejected
    smoke_nms = _make_manifest_bytes(
        split_sha="deadbeef", nms_mode="nms_auto", max_det=1000, max_det_comparable_to_1000=True
    )
    bad_e2e_cap = _make_manifest_bytes(
        split_sha="deadbeef",
        nms_mode="end2end_no_nms",
        max_det=1000,
        max_det_comparable_to_1000=False,
    )
    with pytest.raises(ManifestValidationError, match="max_det=300"):
        validate_uploaded_manifests(
            smoke_spec,
            [("smoke_nms.json", smoke_nms), ("smoke_e2e.json", bad_e2e_cap)],
            expected_shas,
        )

    # Missing per_image_counts rejected by _EvalManifestV2Payload
    missing_counts = _make_manifest_bytes(per_image_counts=None)
    with pytest.raises(ManifestValidationError, match="per_image_counts"):
        validate_uploaded_manifests(d2_spec, [("no_counts.json", missing_counts)], expected_shas)


def test_harvest_collision_free_filenames_and_custom_relpaths(tmp_path: Path) -> None:
    """Same remote filename across experiments does not collide; custom --evals-dir produces valid relative README links."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    store = MemoryBoardStore()
    head = store.get_head_revision()

    bytes_640 = _make_manifest_bytes(split_sha=VAL_SPLIT_SHA, map50=0.81, count_mae=15.0)
    bytes_1280 = _make_manifest_bytes(split_sha=VAL_SPLIT_SHA, map50=0.86, count_mae=11.0)

    state_640 = RunState(
        exp_id="d2_640",
        status="done",
        owner="Jyotiman",
        host="kaggle",
        pinned_sha=ACTIVE_GIT_SHA,
        run_url="https://www.kaggle.com/code/jyotiman/d2-640-run",
        hf_commit_sha=HF_WEIGHT_SHA,
        manifests=[
            SubmittedManifestSummary(
                mode="nms_auto",
                split="val",
                map50=0.81,
                map50_95=0.50,
                best_mae=15.0,
                best_rmse=21.0,
                split_manifest_sha256=VAL_SPLIT_SHA,
                max_det_comparable_to_1000=True,
                pred_hit_max_det_cap_images=0,
                filename="eval.json",
            )
        ],
    )
    head = store.save_run(
        state_640,
        expected_parent_sha=head,
        commit_message="submit d2_640",
        manifest_files=[("eval.json", bytes_640)],
    )

    state_1280 = RunState(
        exp_id="d2_1280",
        status="done",
        owner="Meher Karthik",
        host="lightning",
        pinned_sha=ACTIVE_GIT_SHA,
        run_url="https://lightning.ai/team/d2-1280-run",
        hf_commit_sha=HF_WEIGHT_SHA,
        manifests=[
            SubmittedManifestSummary(
                mode="nms_auto",
                split="val",
                map50=0.86,
                map50_95=0.55,
                best_mae=11.0,
                best_rmse=17.0,
                split_manifest_sha256=VAL_SPLIT_SHA,
                max_det_comparable_to_1000=True,
                pred_hit_max_det_cap_images=0,
                filename="eval.json",
            )
        ],
    )
    store.save_run(
        state_1280,
        expected_parent_sha=head,
        commit_message="submit d2_1280",
        manifest_files=[("eval.json", bytes_1280)],
    )

    custom_evals_dir = tmp_path / "custom_evals"
    custom_readme = tmp_path / "docs" / "README.md"
    custom_readme.parent.mkdir(parents=True, exist_ok=True)
    custom_readme.write_text(
        (REPO_ROOT / "notebooks" / "kaggle" / "README.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    result = harvest_from_store(
        matrix, store, evals_dir=custom_evals_dir, readme_path=custom_readme
    )
    dest_640 = custom_evals_dir / "d2_640__eval.json"
    dest_1280 = custom_evals_dir / "d2_1280__eval.json"
    assert dest_640 in result.downloaded_paths
    assert dest_1280 in result.downloaded_paths
    assert dest_640.read_bytes() == bytes_640
    assert dest_1280.read_bytes() == bytes_1280

    readme_text = custom_readme.read_text(encoding="utf-8")
    assert "(../custom_evals/d2_1280__eval.json)" in readme_text
    assert (
        custom_readme.parent / "../custom_evals/d2_1280__eval.json"
    ).resolve() == dest_1280.resolve()


def test_hf_store_compat_404_and_missing_remote_entry_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HFHubBoardStore handles EntryNotFoundError, 404 HfHubHTTPError, and huggingface_hub<1.0 without RemoteEntryNotFoundError."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    hf_errors = pytest.importorskip("huggingface_hub.errors")
    HfHubHTTPError = hf_errors.HfHubHTTPError
    EntryNotFoundError = hf_errors.EntryNotFoundError

    if hasattr(hf_errors, "RemoteEntryNotFoundError"):
        monkeypatch.delattr(hf_errors, "RemoteEntryNotFoundError")

    class _FakeHfApi404:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def repo_info(self, *, repo_id: str, repo_type: str, token: str | None = None) -> object:
            return SimpleNamespace(sha="3" * 40)

        def list_repo_files(
            self, *, repo_id: str, revision: str, repo_type: str, token: str | None = None
        ) -> list[str]:
            return ["ops/runs/d3_smoke.json", "ops/runs/d2_640.json", "ops/config.json"]

    def _fake_download_not_found(
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        revision: str,
        force_download: bool,
        token: str | None = None,
    ) -> str:
        if filename == "ops/runs/d3_smoke.json":
            raise EntryNotFoundError("not found")
        raise HfHubHTTPError(
            "404 Not Found",
            response=SimpleNamespace(status_code=404, headers={}, request=None),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi404)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download_not_found)

    store = HFHubBoardStore(repo_id="nous-engine/retail-cv-bi-artifacts", token="fake-token")
    head_sha, runs, cfg = store.load_snapshot(["d3_smoke", "d2_640"])
    assert head_sha == "3" * 40
    assert runs["d3_smoke"].status == "not_started"
    assert runs["d2_640"].status == "not_started"
    assert cfg.active_pinned_sha is None


def test_summarize_mission_and_hosts_recommendations() -> None:
    """summarize_mission_and_hosts prioritizes mandatory runs, skips discouraged hosts, and tracks busy state."""
    assert "streamlit" not in sys.modules
    assert HOST_ORDER == ("kaggle", "colab", "lightning")
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)

    # 1. All not_started: only d3_smoke is ready (mandatory, kaggle-only).
    initial_states = {exp.exp_id: RunState(exp_id=exp.exp_id) for exp in matrix.experiments}
    summary_0 = summarize_mission_and_hosts(matrix, initial_states)
    assert summary_0.running_count == 0
    assert summary_0.claimed_count == 0
    assert summary_0.mandatory_open_ready == 1
    assert summary_0.optional_open_ready == 0
    assert summary_0.done_count == 0
    assert summary_0.blocked_count == 10
    assert summary_0.failed_count == 0
    assert summary_0.hosts["kaggle"].status_label == "Free / Idle"
    assert summary_0.hosts["kaggle"].recommended_exp_id == "d3_smoke"
    assert summary_0.hosts["colab"].recommended_exp_id is None
    assert summary_0.hosts["lightning"].recommended_exp_id is None

    # 2. d3_smoke & d2_1280 done, d3_640 running on kaggle, d2_tiled claimed on colab:
    #    d2_test_eval remains gated by blocked_reason, so optional_open_ready == 0.
    mixed_states = {
        **initial_states,
        "d3_smoke": RunState(exp_id="d3_smoke", status="done"),
        "d2_1280": RunState(exp_id="d2_1280", status="done"),
        "d3_640": RunState(exp_id="d3_640", status="running", owner="Akshat", host="kaggle"),
        "d2_tiled": RunState(exp_id="d2_tiled", status="claimed", owner="Rajesh", host="colab"),
    }
    summary_1 = summarize_mission_and_hosts(matrix, mixed_states)
    assert summary_1.done_count == 2
    assert summary_1.running_count == 1
    assert summary_1.claimed_count == 1
    assert summary_1.mandatory_open_ready == 3  # d2_640, d3_1280, d3_tiled
    assert summary_1.optional_open_ready == 0
    assert summary_1.blocked_count == 4  # d4_640, d4_1280, d2_test_eval, d3_test_eval
    assert summary_1.failed_count == 0
    assert summary_1.hosts["kaggle"].status_label == "Busy"
    assert summary_1.hosts["kaggle"].active_runs == ["d3_640"]
    assert summary_1.hosts["kaggle"].recommended_exp_id == "d2_640"
    assert "d2_640" in summary_1.hosts["kaggle"].recommendation_text
    assert summary_1.hosts["colab"].status_label == "Busy"
    assert summary_1.hosts["colab"].recommended_exp_id == "d3_tiled"
    assert summary_1.hosts["lightning"].status_label == "Free / Idle"
    assert summary_1.hosts["lightning"].recommended_exp_id == "d3_1280"

    # 3. With d2_test_eval unblocked in a synthetic copy and all mandatory runs done/running,
    #    colab skips discouraged 1280px optional d2_test_eval while kaggle & lightning recommend it.
    unblocked_experiments = [
        exp.model_copy(update={"blocked_reason": None}) if exp.exp_id == "d2_test_eval" else exp
        for exp in matrix.experiments
    ]
    unblocked_matrix = matrix.model_copy(update={"experiments": unblocked_experiments})
    mostly_done_states = {
        **initial_states,
        "d3_smoke": RunState(exp_id="d3_smoke", status="done"),
        "d2_640": RunState(exp_id="d2_640", status="done"),
        "d3_640": RunState(exp_id="d3_640", status="done"),
        "d2_1280": RunState(exp_id="d2_1280", status="done"),
        "d3_1280": RunState(exp_id="d3_1280", status="running", owner="Jyotiman", host="lightning"),
        "d2_tiled": RunState(exp_id="d2_tiled", status="done"),
        "d3_tiled": RunState(exp_id="d3_tiled", status="done"),
    }
    summary_2 = summarize_mission_and_hosts(unblocked_matrix, mostly_done_states)
    assert summary_2.mandatory_open_ready == 0
    assert summary_2.optional_open_ready == 1
    assert summary_2.hosts["kaggle"].status_label == "Free / Idle"
    assert summary_2.hosts["kaggle"].recommended_exp_id == "d2_test_eval"
    assert "(Optional)" in summary_2.hosts["kaggle"].recommendation_text
    assert summary_2.hosts["lightning"].status_label == "Busy"
    assert summary_2.hosts["lightning"].recommended_exp_id == "d2_test_eval"
    assert summary_2.hosts["colab"].status_label == "Free / Idle"
    assert summary_2.hosts["colab"].recommended_exp_id is None


def test_summarize_mission_failed_accounting_and_retry_recommendations() -> None:
    """Failed runs increment failed_count without inflating open_ready, and recommend retries last."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    base_states = {exp.exp_id: RunState(exp_id=exp.exp_id) for exp in matrix.experiments}

    # d2_640 failed while d3_640..d3_tiled are still fresh open: failed_count=1, open_ready=5,
    # and fresh open runs outrank the failed retry candidate.
    mixed_failed = {
        **base_states,
        "d3_smoke": RunState(exp_id="d3_smoke", status="done"),
        "d2_640": RunState(exp_id="d2_640", status="failed", owner="Akshat", error_note="OOM"),
    }
    summary_fresh_wins = summarize_mission_and_hosts(matrix, mixed_failed)
    assert summary_fresh_wins.failed_count == 1
    assert summary_fresh_wins.mandatory_open_ready == 5
    assert summary_fresh_wins.optional_open_ready == 0
    assert summary_fresh_wins.hosts["kaggle"].recommended_exp_id == "d3_640"
    assert "(Retry)" not in summary_fresh_wins.hosts["kaggle"].recommendation_text

    # When no fresh open run is eligible, ready failed d2_640 is recommended as a (Retry).
    only_failed_left = {
        **base_states,
        "d3_smoke": RunState(exp_id="d3_smoke", status="done"),
        "d2_640": RunState(exp_id="d2_640", status="failed", owner="Akshat", error_note="OOM"),
        "d3_640": RunState(exp_id="d3_640", status="done"),
        "d2_1280": RunState(exp_id="d2_1280", status="done"),
        "d3_1280": RunState(exp_id="d3_1280", status="done"),
        "d2_tiled": RunState(exp_id="d2_tiled", status="done"),
        "d3_tiled": RunState(exp_id="d3_tiled", status="done"),
    }
    summary_retry = summarize_mission_and_hosts(matrix, only_failed_left)
    assert summary_retry.failed_count == 1
    assert summary_retry.mandatory_open_ready == 0
    assert summary_retry.optional_open_ready == 0
    assert summary_retry.hosts["kaggle"].recommended_exp_id == "d2_640"
    assert "(Retry)" in summary_retry.hosts["kaggle"].recommendation_text


def test_build_host_run_guide_structured_steps() -> None:
    """Structured guides produce click-by-click steps, Kaggle runtime fixes, and 3 Lightning blocks."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)

    # Kaggle d3_smoke: omits HF_TOKEN secret step & code, includes rglob, /tmp/retail_bootstrap, PYTHONUNBUFFERED,
    # instructs GPU T4 x2 (never P100 or TPU v5e-8)
    smoke_spec = matrix.get_experiment("d3_smoke")
    kaggle_smoke_guide = build_host_run_guide(matrix, smoke_spec, "kaggle", ACTIVE_GIT_SHA)
    assert kaggle_smoke_guide.host == "kaggle"
    assert all("HF_TOKEN" not in step.instruction for step in kaggle_smoke_guide.steps)
    kaggle_instructions = " ".join(step.instruction for step in kaggle_smoke_guide.steps)
    assert "P100" not in kaggle_instructions
    assert "GPU T4 x2" in kaggle_instructions
    assert "TPU v5e-8" in kaggle_instructions
    assert "Internet → ON" in kaggle_instructions
    kaggle_smoke_code_steps = [step for step in kaggle_smoke_guide.steps if step.code]
    assert len(kaggle_smoke_code_steps) == 1
    smoke_code = kaggle_smoke_code_steps[0].code or ""
    assert 'rglob("sku110k.yaml")' in smoke_code
    assert 'rglob("val")' in smoke_code
    assert 'p.parent.name == "images"' in smoke_code
    assert "/tmp/retail_bootstrap" in smoke_code
    assert '"PYTHONUNBUFFERED": "1"' in smoke_code
    assert '"SKU110K_DIR": str(dataset_root)' in smoke_code
    assert "HF_TOKEN" not in smoke_code
    assert _SECRET_LITERAL_RE.search(smoke_code) is None

    # Kaggle d2_1280: includes HF_TOKEN secret step & auto-summary print, never P100
    d2_1280 = matrix.get_experiment("d2_1280")
    kaggle_1280_guide = build_host_run_guide(matrix, d2_1280, "kaggle", ACTIVE_GIT_SHA)
    assert any("HF_TOKEN" in step.instruction for step in kaggle_1280_guide.steps)
    assert all("P100" not in step.instruction for step in kaggle_1280_guide.steps)
    d2_code = next(step.code for step in kaggle_1280_guide.steps if step.code)
    assert 'rglob("sku110k.yaml")' in d2_code
    assert 'rglob("val")' in d2_code
    assert 'p.parent.name == "images"' in d2_code
    assert '"SKU110K_DIR": str(dataset_root)' in d2_code
    assert "/tmp/retail_bootstrap" in d2_code
    assert '"PYTHONUNBUFFERED": "1"' in d2_code
    assert "[MANIFEST]" in d2_code

    # Colab d2_640: includes auto-download via google.colab.files.download
    colab_guide = build_host_run_guide(
        matrix, matrix.get_experiment("d2_640"), "colab", ACTIVE_GIT_SHA
    )
    colab_code_steps = [step for step in colab_guide.steps if step.code]
    assert len(colab_code_steps) == 1
    assert "google.colab" in (colab_code_steps[0].code or "")
    assert "files.download" in (colab_code_steps[0].code or "")

    # Lightning d3_1280: Block 1 clones ~/retail_project on CPU (no /tmp dataset download),
    # Block 2 opens tmux, Block 3 uses set -euo pipefail + /tmp dataset + fail-safe cleanup
    lightning_guide = build_host_run_guide(
        matrix, matrix.get_experiment("d3_1280"), "lightning", ACTIVE_GIT_SHA
    )
    assert [step.step_number for step in lightning_guide.steps] == list(
        range(1, len(lightning_guide.steps) + 1)
    )
    lightning_code_steps = [step for step in lightning_guide.steps if step.code]
    assert len(lightning_code_steps) == 3
    assert all(step.code_language == "bash" for step in lightning_code_steps)
    block_1, block_2, block_3 = (step.code or "" for step in lightning_code_steps)
    assert "~/retail_project" in block_1
    assert "--upgrade" in block_1
    assert "kagglehub.dataset_download" not in block_1
    assert "/tmp/kagglehub_cache" not in block_1
    assert "wipes `/tmp`" in lightning_guide.steps[2].instruction
    assert block_2.strip() == "tmux new -s d3_1280"
    assert block_3.startswith("set -euo pipefail")
    assert "export KAGGLEHUB_CACHE=/tmp/kagglehub_cache" in block_3
    assert "kagglehub.dataset_download" in block_3
    assert "--splits-csv ~/retail_project/data/manifests/splits.csv" in block_3
    assert 'read -r -s -p "HF_TOKEN: " HF_TOKEN && echo && export HF_TOKEN' in block_3
    assert "cp /tmp/outputs/*.json ~/manifests/" in block_3
    assert "rm -rf /tmp/runs/d3_1280" in block_3
    assert (
        re.search(r"rm\s+-rf\s+[^\n]*(?:/tmp/runs(?:\s|$)|/tmp/kagglehub_cache)", block_3) is None
    )
    assert block_3.index("cp /tmp/outputs/*.json ~/manifests/") < block_3.index(
        "rm -rf /tmp/runs/d3_1280"
    )
    assert _SECRET_LITERAL_RE.search(block_1 + block_2 + block_3) is None


def test_describe_action_button_help_tooltips() -> None:
    """Action button tooltips explain button purpose and exact disabled reasons."""
    matrix = load_experiment_matrix(DEFAULT_MATRIX_PATH)
    d2_640 = matrix.get_experiment("d2_640")
    d3_smoke = matrix.get_experiment("d3_smoke")

    # Locked passcode
    locked_help = describe_action_button_help(
        state=RunState(exp_id="d2_640", status="not_started"),
        write_unlocked=False,
        is_ready=True,
        blocked_reasons=[],
        selected_host="kaggle",
        spec=d2_640,
        can_release_or_fail=True,
    )
    assert set(locked_help) == {"claim", "running", "release", "failed"}
    for msg in locked_help.values():
        assert "TEAM_PASSCODE" in msg
        assert "Disabled:" in msg

    # Unmet dependency + disallowed host
    blocked_help = describe_action_button_help(
        state=RunState(exp_id="d3_smoke", status="not_started"),
        write_unlocked=True,
        is_ready=False,
        blocked_reasons=["Requires 'prereq' status == 'done'"],
        selected_host="colab",
        spec=d3_smoke,
        can_release_or_fail=True,
    )
    assert "Unmet dependency" in blocked_help["claim"]
    assert "not allowed" in blocked_help["claim"]
    assert "Unmet dependency" in blocked_help["running"]

    # Claimed by another teammate without admin override
    claimed_other_help = describe_action_button_help(
        state=RunState(exp_id="d2_640", status="claimed", owner="Jyotiman", host="kaggle"),
        write_unlocked=True,
        is_ready=True,
        blocked_reasons=[],
        selected_host="kaggle",
        spec=d2_640,
        can_release_or_fail=False,
    )
    assert "Already claimed by Jyotiman" in claimed_other_help["claim"]
    assert "Ready to mark running" in claimed_other_help["running"]
    assert "Admin override" in claimed_other_help["release"]
    assert "Admin override" in claimed_other_help["failed"]

    # Ready to claim
    ready_help = describe_action_button_help(
        state=RunState(exp_id="d2_640", status="not_started"),
        write_unlocked=True,
        is_ready=True,
        blocked_reasons=[],
        selected_host="kaggle",
        spec=d2_640,
        can_release_or_fail=True,
    )
    assert "Ready to claim on kaggle" in ready_help["claim"]
    assert "Claim Run" in ready_help["running"]

    # Failed ready wording references failure note inside this expander
    failed_ready_help = describe_action_button_help(
        state=RunState(exp_id="d2_640", status="failed", owner="Akshat", error_note="OOM"),
        write_unlocked=True,
        is_ready=True,
        blocked_reasons=[],
        selected_host="kaggle",
        spec=d2_640,
        can_release_or_fail=True,
    )
    assert (
        "Enter a failure note in the box inside this expander to enable."
        in failed_ready_help["failed"]
    )


def test_describe_next_step_callout_all_statuses() -> None:
    """describe_next_step_callout returns tailored guidance across all 5 RunStatus values."""
    not_started = RunState(exp_id="d2_640", status="not_started")
    assert (
        "passcode"
        in describe_next_step_callout(not_started, write_unlocked=False, is_ready=True).lower()
    )
    assert (
        "blocking dependency"
        in describe_next_step_callout(not_started, write_unlocked=True, is_ready=False).lower()
    )
    assert "Claim Run" in describe_next_step_callout(
        not_started, write_unlocked=True, is_ready=True
    )

    claimed = RunState(exp_id="d2_640", status="claimed")
    assert "Mark Running" in describe_next_step_callout(claimed, write_unlocked=True, is_ready=True)

    running = RunState(exp_id="d2_640", status="running")
    assert "Tab 3" in describe_next_step_callout(running, write_unlocked=True, is_ready=True)

    failed = RunState(exp_id="d2_640", status="failed")
    assert (
        "failure note"
        in describe_next_step_callout(failed, write_unlocked=True, is_ready=True).lower()
    )

    done = RunState(exp_id="d2_640", status="done")
    assert (
        "complete" in describe_next_step_callout(done, write_unlocked=True, is_ready=True).lower()
    )
