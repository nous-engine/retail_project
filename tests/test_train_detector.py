"""Offline unit tests for detector config validation and training pipeline."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from src.evaluation.detection_eval import (
    BoxXYXY,
    EvalManifest,
    GroundTruthImage,
    ImagePrediction,
    PredictedBox,
)
from src.training.config import DetectorTrainConfig, load_train_config
from src.training.train_detector import (
    DFineBackend,
    TrainArtifacts,
    UltralyticsBackend,
    compute_split_manifest_sha256,
    load_dataset_split_from_yaml,
    main,
    run_training_pipeline,
    seed_everything,
)

FAKE_HF_SHA = "1234567890abcdef1234567890abcdef12345678"
VALID_SPLIT_SHA = "0123456789abcdef" * 4
OTHER_SPLIT_SHA = "fedcba9876543210" * 4


class _FakeDetectorBackend:
    """Offline fake detector backend emitting deterministic box predictions."""

    def __init__(self) -> None:
        self.predict_modes: list[str] = []

    def train(
        self,
        config: DetectorTrainConfig,
        data_yaml: Path,
        output_dir: Path,
    ) -> TrainArtifacts:
        del data_yaml
        ckpt = output_dir / config.run_id / "weights" / "best.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"fake-pt-checkpoint")
        return TrainArtifacts(checkpoint_path=ckpt, output_dir=output_dir / config.run_id)

    def predict(
        self,
        config: DetectorTrainConfig,
        artifacts: TrainArtifacts,
        image_paths: Mapping[str, Path],
        *,
        nms_mode: str = "nms_auto",
    ) -> list[ImagePrediction]:
        del config, artifacts
        self.predict_modes.append(nms_mode)
        preds: list[ImagePrediction] = []
        for image_id in sorted(image_paths):
            # Matches synthetic YOLO box (0.5, 0.5, 0.2, 0.4) in 100x100 -> (40, 30, 60, 70)
            preds.append(
                ImagePrediction(
                    image_id=image_id,
                    boxes=[
                        PredictedBox(
                            x1=40.0,
                            y1=30.0,
                            x2=60.0,
                            y2=70.0,
                            score=0.91,
                            class_id=0,
                        )
                    ],
                )
            )
        return preds


def _create_synthetic_yolo_dataset(root: Path) -> Path:
    img_dir = root / "images" / "val"
    lbl_dir = root / "labels" / "val"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / "shelf_001.jpg"
    Image.new("RGB", (100, 100), color=(200, 200, 200)).save(img_path)
    (lbl_dir / "shelf_001.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    data_yaml = root / "sku110k.yaml"
    data_yaml.write_text(
        f"path: {root}\ntrain: images/val\nval: images/val\nnc: 1\nnames:\n  0: product\n",
        encoding="utf-8",
    )
    return data_yaml


@pytest.mark.parametrize(
    ("config_path", "expected_backend", "expected_modes"),
    [
        (Path("configs/d2_yolo11s.yaml"), "ultralytics", ["nms_auto"]),
        (Path("configs/d3_yolo26s.yaml"), "ultralytics", ["nms_auto", "end2end_no_nms"]),
        (Path("configs/d4_dfine_s.yaml"), "dfine", ["nms_auto"]),
    ],
)
def test_load_and_validate_detector_configs(
    config_path: Path,
    expected_backend: str,
    expected_modes: list[str],
) -> None:
    """All committed D2/D3/D4 YAML configs pass strict Pydantic v2 validation."""
    cfg = load_train_config(config_path)
    assert cfg.backend == expected_backend
    if cfg.backend == "ultralytics":
        assert cfg.ultralytics.max_det == 1000
        assert cfg.ultralytics.nms_modes == expected_modes
    else:
        assert cfg.eval_sweep.iou_thresholds == [None]


def test_ultralytics_predict_kwargs_and_dfine_missing_repo() -> None:
    """Verify Ultralytics nms_auto vs. end2end_no_nms kwargs and DFineBackend error."""
    d3_cfg = load_train_config(Path("configs/d3_yolo26s.yaml"))
    kwargs_auto = UltralyticsBackend.build_predict_kwargs(d3_cfg, nms_mode="nms_auto")
    assert kwargs_auto["nms"] is None
    assert kwargs_auto["iou"] == pytest.approx(0.90)
    assert kwargs_auto["max_det"] == 1000

    kwargs_e2e = UltralyticsBackend.build_predict_kwargs(d3_cfg, nms_mode="end2end_no_nms")
    assert kwargs_e2e["nms"] is False
    assert kwargs_e2e["max_det"] == 300

    d4_cfg = load_train_config(Path("configs/d4_dfine_s.yaml"))
    with pytest.raises(FileNotFoundError, match="D-FINE repository path is missing"):
        DFineBackend().train(d4_cfg, Path("unused.yaml"), Path("unused_out"))


def test_run_training_pipeline_yolo26s_dual_head_with_mocked_hf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dual-head YOLO26s manifests and 40-char HF Hub SHA capture."""
    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")
    base_cfg = load_train_config(Path("configs/d3_yolo26s.yaml"))
    cfg = base_cfg.model_copy(
        update={"mlflow": base_cfg.mlflow.model_copy(update={"enabled": False})}
    )
    fake_backend = _FakeDetectorBackend()
    uploaded: list[str] = []

    def _fake_push_artifact(
        local_path: Path,
        path_in_repo: str,
        commit_message: str,
        repo_id: str | None = None,
        token: str | None = None,
    ) -> str:
        del commit_message, token
        assert local_path.is_file()
        uploaded.append(path_in_repo)
        return f"https://huggingface.co/{repo_id}/commit/{FAKE_HF_SHA}"

    monkeypatch.setattr("src.training.train_detector.push_artifact", _fake_push_artifact)

    manifest_out = tmp_path / "outputs" / "d3_yolo26s.json"
    manifests = run_training_pipeline(
        cfg,
        data_yaml=data_yaml,
        output_dir=tmp_path / "runs",
        manifest_out=manifest_out,
        push_hf=True,
        backend=fake_backend,
    )

    assert fake_backend.predict_modes == ["nms_auto", "end2end_no_nms"]
    assert len(manifests) == 2

    m_auto, m_e2e = manifests
    assert m_auto.run_id == "d3_yolo26s_nms_auto"
    assert m_auto.inference_params["max_det"] == 1000
    assert m_auto.inference_params["predict_nms_arg"] is None
    assert m_auto.inference_params["predict_conf_floor"] == pytest.approx(0.001)
    assert len(m_auto.inference_params["split_content_sha256"]) == 64
    assert m_e2e.run_id == "d3_yolo26s_end2end_no_nms"
    assert m_e2e.inference_params["max_det"] == 300
    assert m_e2e.inference_params["predict_nms_arg"] is False
    assert m_e2e.inference_params["headline_iou"] is None
    assert m_auto.hf_artifact_ref == (
        f"nous-engine/retail-cv-bi-artifacts@{FAKE_HF_SHA}:weights/detection/d3_yolo26s/best.pt"
    )
    assert m_auto.headline_metrics.map50 == pytest.approx(1.0)
    assert m_e2e.headline_metrics.count.mae == pytest.approx(0.0)

    auto_file = tmp_path / "outputs" / "d3_yolo26s_nms_auto.json"
    e2e_file = tmp_path / "outputs" / "d3_yolo26s_end2end_no_nms.json"
    assert auto_file.is_file()
    assert e2e_file.is_file()
    assert EvalManifest.model_validate_json(auto_file.read_text(encoding="utf-8")) == m_auto
    assert "weights/detection/d3_yolo26s/best.pt" in uploaded


def test_cli_dry_run_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --dry-run validates config and emits accurate resolved execution plans."""
    rc = main(["--config", "configs/d2_yolo11s.yaml", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert plan["dry_run"] is True
    assert plan["experiment_id"] == "D2"
    assert plan["max_det"] == 1000
    assert plan["nms_modes"] == ["nms_auto"]

    rc_d3 = main(["--config", "configs/d3_yolo26s.yaml", "--dry-run"])
    assert rc_d3 == 0
    plan_d3 = json.loads(capsys.readouterr().out)
    assert plan_d3["nms_modes"] == ["nms_auto", "end2end_no_nms"]
    assert plan_d3["eval_modes"] == [
        {
            "mode": "nms_auto",
            "max_det": 1000,
            "iou_thresholds": [0.45, 0.55, 0.65, 0.70],
            "headline_iou": 0.70,
        },
        {
            "mode": "end2end_no_nms",
            "max_det": 300,
            "iou_thresholds": [None],
            "headline_iou": None,
        },
    ]

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.training.train_detector",
            "--config",
            "configs/d4_dfine_s.yaml",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    plan_d4 = json.loads(proc.stdout)
    assert plan_d4["backend"] == "dfine"
    assert plan_d4["nms_modes"] == ["dfine_end2end"]
    assert plan_d4["eval_modes"] == [
        {
            "mode": "dfine_end2end",
            "max_det": 1000,
            "iou_thresholds": [None],
            "headline_iou": None,
        }
    ]
    assert plan_d4["goldman_sweep"]["iou_thresholds"] == [None]


def test_negative_config_validation() -> None:
    """Reject unknown keys, non-null dfine headline_iou, and conf_thresholds below floor."""
    with pytest.raises(ValidationError):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_extra",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "unexpected_key": True,
            }
        )

    with pytest.raises(ValidationError, match="headline_iou to be null"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D4",
                "run_id": "bad_dfine_iou",
                "backend": "dfine",
                "model_name": "dfine_s_obj2coco",
                "eval_sweep": {"headline_iou": 0.70},
            }
        )

    with pytest.raises(ValidationError, match="predict_conf_floor"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_conf_floor",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "ultralytics": {"predict_conf_floor": 0.20},
                "eval_sweep": {"conf_thresholds": [0.15, 0.25]},
            }
        )

    with pytest.raises(ValidationError, match="end2end_no_nms"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_e2e_model",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "ultralytics": {"nms_modes": ["end2end_no_nms"]},
            }
        )

    with pytest.raises(ValidationError, match="headline_conf"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_headline_conf",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "eval_sweep": {"conf_thresholds": [0.20, 0.30], "headline_conf": 0.25},
            }
        )

    with pytest.raises(ValidationError, match="duplicate entries"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D3",
                "run_id": "dup_nms_modes",
                "backend": "ultralytics",
                "model_name": "yolo26s.pt",
                "ultralytics": {"nms_modes": ["nms_auto", "nms_auto"]},
            }
        )

    with pytest.raises(ValidationError):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "seed_too_large",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "seed": 2**32,
            }
        )

    with pytest.raises(ValidationError, match="iou_thresholds"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D4",
                "run_id": "dfine_numeric_iou",
                "backend": "dfine",
                "model_name": "dfine_s_obj2coco",
                "eval_sweep": {"headline_iou": None, "iou_thresholds": [0.50]},
            }
        )

    with pytest.raises(ValidationError, match="owner/repo"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_hf_repo",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "hf_hub": {"repo_id": "   "},
            }
        )

    # TilingConfig negative validators and legacy nms_iou_threshold coercion
    with pytest.raises(ValidationError, match="boolean"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_tile_bool",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "tiling": {"tile_size": True},
            }
        )

    with pytest.raises(ValidationError, match=">= 128"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_tile_small",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "tiling": {"tile_size": [64, 640]},
            }
        )

    with pytest.raises(ValidationError, match="pair"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D2",
                "run_id": "bad_tile_3tuple",
                "backend": "ultralytics",
                "model_name": "yolo11s.pt",
                "tiling": {"tile_size": [640, 640, 3]},
            }
        )

    coerced_cfg = DetectorTrainConfig.model_validate(
        {
            "experiment_id": "D2",
            "run_id": "legacy_tile_iou",
            "backend": "ultralytics",
            "model_name": "yolo11s.pt",
            "tiling": {"enabled": True, "nms_iou_threshold": 0.75},
        }
    )
    assert coerced_cfg.tiling.merge_iou == pytest.approx(0.75)

    # Reject tiling.enabled=True on non-ultralytics backends (e.g. D-FINE)
    with pytest.raises(ValidationError, match="backend='ultralytics'"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D4",
                "run_id": "bad_dfine_tiling",
                "backend": "dfine",
                "model_name": "dfine_s_obj2coco",
                "eval_sweep": {"headline_iou": None, "iou_thresholds": [None]},
                "tiling": {"enabled": True},
            }
        )

    # Reject tiling.enabled=True combined with end2end_no_nms
    with pytest.raises(ValidationError, match="cross-tile greedy NMS contradicts end2end_no_nms"):
        DetectorTrainConfig.model_validate(
            {
                "experiment_id": "D3",
                "run_id": "bad_tiled_e2e",
                "backend": "ultralytics",
                "model_name": "yolo26s.pt",
                "ultralytics": {"nms_modes": ["nms_auto", "end2end_no_nms"]},
                "tiling": {"enabled": True},
            }
        )


def test_end2end_no_nms_truncation_accounting_and_tiling_guard(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """D3 end2end_no_nms logs truncation on >300 shelves without crashing; tiling raises."""
    dense_boxes = [
        BoxXYXY(
            x1=10.0 + (idx % 25) * 20.0,
            y1=10.0 + (idx // 25) * 20.0,
            x2=25.0 + (idx % 25) * 20.0,
            y2=25.0 + (idx // 25) * 20.0,
        )
        for idx in range(350)
    ]

    class _DenseBackend(_FakeDetectorBackend):
        def predict(
            self,
            config: DetectorTrainConfig,
            artifacts: TrainArtifacts,
            image_paths: Mapping[str, Path],
            *,
            nms_mode: str = "nms_auto",
        ) -> list[ImagePrediction]:
            del config, artifacts
            limit = 300 if nms_mode == "end2end_no_nms" else 1000
            return [
                ImagePrediction(
                    image_id=img_id,
                    boxes=[
                        PredictedBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, score=0.90, class_id=0)
                        for b in dense_boxes[:limit]
                    ],
                )
                for img_id in sorted(image_paths)
            ]

    base_cfg = load_train_config(Path("configs/d3_yolo26s.yaml"))
    cfg = base_cfg.model_copy(
        update={"mlflow": base_cfg.mlflow.model_copy(update={"enabled": False})}
    )
    gts = [GroundTruthImage(image_id="dense_350", width=1000, height=1000, boxes=dense_boxes)]
    with caplog.at_level("WARNING"):
        m_auto, m_e2e = run_training_pipeline(
            cfg,
            data_yaml=tmp_path / "unused.yaml",
            output_dir=tmp_path / "runs",
            manifest_out=tmp_path / "out" / "d3.json",
            backend=_DenseBackend(),
            ground_truths=gts,
        )

    assert m_auto.inference_params["max_det_comparable_to_1000"] is True
    assert m_auto.inference_params["max_det_cap_truncation_images"] == 0
    assert m_auto.inference_params["effective_imgsz"] == 1280
    assert m_auto.inference_params["tiling_cross_tile_fusion"] is None
    assert m_auto.inference_params["is_strictly_nms_free"] is False
    assert m_e2e.inference_params["max_det_comparable_to_1000"] is False
    assert m_e2e.inference_params["max_det_cap_truncation_images"] == 1
    assert m_e2e.inference_params["pred_hit_max_det_cap_images"] == 1
    assert m_e2e.inference_params["effective_imgsz"] == 1280
    assert m_e2e.inference_params["tiling_cross_tile_fusion"] is None
    assert m_e2e.inference_params["is_strictly_nms_free"] is True
    assert (
        "prediction cap (max_det=300) binds on 1 shelf image(s) with >300 GT items" in caplog.text
    )

    tiling_cfg = cfg.model_copy(
        update={
            "tiling": cfg.tiling.model_copy(update={"enabled": True}),
            "ultralytics": cfg.ultralytics.model_copy(update={"nms_modes": ["nms_auto"]}),
        }
    )
    tiling_manifests = run_training_pipeline(
        tiling_cfg,
        data_yaml=tmp_path / "unused.yaml",
        output_dir=tmp_path / "runs_tile",
        manifest_out=tmp_path / "out" / "tile.json",
        backend=_DenseBackend(),
        ground_truths=gts,
    )
    assert len(tiling_manifests) == 1
    assert tiling_manifests[0].schema_version == "2.0.0"
    assert tiling_manifests[0].inference_params["tiling_enabled"] is True
    assert tiling_manifests[0].inference_params["tiling_input_mode"] == "static_photo"
    assert tiling_manifests[0].inference_params["tiling_tile_size"] == [640, 640]
    assert tiling_manifests[0].inference_params["tiling_merge_iou"] == pytest.approx(0.9)
    assert tiling_manifests[0].inference_params["effective_imgsz"] == [640, 640]
    assert tiling_manifests[0].inference_params["tiling_cross_tile_fusion"] == "greedy_nms@0.9"
    assert tiling_manifests[0].inference_params["is_strictly_nms_free"] is False
    assert (
        tmp_path / "runs_tile" / cfg.run_id / "predictions_nms_auto" / "dense_350.txt"
    ).is_file()


def test_mlflow_failure_resilience_and_split_sha_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MLflow outages warn instead of discarding manifests unless require_mlflow=True."""
    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")
    cfg = load_train_config(Path("configs/d2_yolo11s.yaml"))

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("mlflow tracking server unreachable")

    fake_mlflow = SimpleNamespace(
        set_tracking_uri=_boom,
        set_experiment=_boom,
        start_run=_boom,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    manifest_path = tmp_path / "out" / "d2.json"
    with caplog.at_level("WARNING"):
        manifests = run_training_pipeline(
            cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs",
            manifest_out=manifest_path,
            require_mlflow=False,
            backend=_FakeDetectorBackend(),
        )
    assert len(manifests) == 1
    assert manifest_path.is_file()
    assert "MLflow logging failed" in caplog.text

    with pytest.raises(RuntimeError, match="mlflow tracking server unreachable"):
        run_training_pipeline(
            cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs_req",
            manifest_out=tmp_path / "out" / "d2_req.json",
            require_mlflow=True,
            backend=_FakeDetectorBackend(),
        )

    custom_csv = tmp_path / "splits.csv"
    custom_csv.write_text(
        f"dataset,split,split_sha256\nsku110k,val,{VALID_SPLIT_SHA}\n",
        encoding="utf-8",
    )
    assert (
        compute_split_manifest_sha256(data_yaml, [], split="val", splits_csv_path=custom_csv)
        == VALID_SPLIT_SHA
    )
    missing_csv = tmp_path / "missing_splits.csv"
    fallback_sha = compute_split_manifest_sha256(
        data_yaml, [], split="val", splits_csv_path=missing_csv
    )
    assert len(fallback_sha) == 64
    assert fallback_sha != VALID_SPLIT_SHA

    disabled_mlflow_cfg = cfg.model_copy(
        update={"mlflow": cfg.mlflow.model_copy(update={"enabled": False})}
    )
    with pytest.raises(ValueError, match="--require-mlflow"):
        run_training_pipeline(
            disabled_mlflow_cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs_disabled_mlflow",
            manifest_out=tmp_path / "out" / "d2_disabled_mlflow.json",
            require_mlflow=True,
            backend=_FakeDetectorBackend(),
        )


def test_ultralytics_train_omits_fuse_and_failed_eval_skips_hf_push(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ultralytics train never passes fuse kwarg; failed eval never pushes weights to HF."""
    captured_kwargs: dict[str, object] = {}

    class _FakeYOLO:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def train(self, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)
            weights_dir = Path(str(kwargs["project"])) / str(kwargs["name"]) / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            (weights_dir / "best.pt").write_bytes(b"fake-unfused-pt")

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=_FakeYOLO))
    cfg = load_train_config(Path("configs/d2_yolo11s.yaml"))
    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")

    artifacts = UltralyticsBackend().train(cfg, data_yaml, tmp_path / "runs")
    assert artifacts.checkpoint_path.is_file()
    assert "fuse" not in captured_kwargs

    push_calls: list[str] = []

    def _recording_push(
        local_path: Path,
        path_in_repo: str,
        commit_message: str,
        repo_id: str | None = None,
        token: str | None = None,
    ) -> str:
        del local_path, commit_message, token
        push_calls.append(path_in_repo)
        return f"https://huggingface.co/{repo_id}/commit/{FAKE_HF_SHA}"

    class _FailingEvalBackend(_FakeDetectorBackend):
        def predict(
            self,
            config: DetectorTrainConfig,
            artifacts: TrainArtifacts,
            image_paths: Mapping[str, Path],
            *,
            nms_mode: str = "nms_auto",
        ) -> list[ImagePrediction]:
            del config, artifacts, image_paths, nms_mode
            raise RuntimeError("inference boom")

    monkeypatch.setattr("src.training.train_detector.push_artifact", _recording_push)
    with pytest.raises(RuntimeError, match="inference boom"):
        run_training_pipeline(
            cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs_fail",
            manifest_out=tmp_path / "out" / "fail.json",
            push_hf=True,
            backend=_FailingEvalBackend(),
        )
    assert push_calls == []


def test_split_sha_validates_image_count_and_hashes_box_coords(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mismatch with splits.csv image_count falls back to box-coordinate-sensitive content hash."""
    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")
    csv_path = tmp_path / "splits.csv"
    csv_path.write_text(
        f"dataset,split,image_count,valid_box_count,split_sha256\n"
        f"sku110k,val,2,2,{OTHER_SPLIT_SHA}\n",
        encoding="utf-8",
    )

    gt1 = GroundTruthImage(
        image_id="img_1",
        width=100,
        height=100,
        boxes=[BoxXYXY(x1=10.0, y1=10.0, x2=30.0, y2=30.0)],
    )
    gt2 = GroundTruthImage(
        image_id="img_2",
        width=100,
        height=100,
        boxes=[BoxXYXY(x1=40.0, y1=40.0, x2=60.0, y2=60.0)],
    )

    # Exact image_count and valid_box_count match returns official split_sha256
    assert (
        compute_split_manifest_sha256(data_yaml, [gt1, gt2], split="val", splits_csv_path=csv_path)
        == OTHER_SPLIT_SHA
    )

    # Subset count mismatch logs warning and falls back to content hash
    caplog.clear()
    with caplog.at_level("WARNING"):
        subset_sha = compute_split_manifest_sha256(
            data_yaml, [gt1], split="val", splits_csv_path=csv_path
        )
    assert subset_sha != OTHER_SPLIT_SHA
    assert len(subset_sha) == 64
    assert "falling back to content SHA-256" in caplog.text

    # Same image_count (2) but mismatched valid_box_count (1 != 2) triggers fallback
    gt2_empty = GroundTruthImage(image_id="img_2", width=100, height=100, boxes=[])
    caplog.clear()
    with caplog.at_level("WARNING"):
        box_mismatch_sha = compute_split_manifest_sha256(
            data_yaml, [gt1, gt2_empty], split="val", splits_csv_path=csv_path
        )
    assert box_mismatch_sha != OTHER_SPLIT_SHA
    assert "valid_box_count=1 vs 2" in caplog.text

    # Editing a single box coordinate changes the fallback SHA-256
    gt1_edited = GroundTruthImage(
        image_id="img_1",
        width=100,
        height=100,
        boxes=[BoxXYXY(x1=11.0, y1=10.0, x2=30.0, y2=30.0)],
    )
    edited_sha = compute_split_manifest_sha256(
        data_yaml, [gt1_edited], split="val", splits_csv_path=csv_path
    )
    assert edited_sha != subset_sha


def test_seed_everything_reproducibility_and_dfine_fail_closed(
    tmp_path: Path,
) -> None:
    """seed_everything yields deterministic RNG streams; DFineBackend fails closed until #18."""
    seed_everything(123)
    py_draw_a = [random.random() for _ in range(4)]
    np_draw_a = np.random.rand(4).tolist()

    seed_everything(123)
    py_draw_b = [random.random() for _ in range(4)]
    np_draw_b = np.random.rand(4).tolist()
    assert py_draw_a == py_draw_b
    assert np_draw_a == np_draw_b

    repo_dir = tmp_path / "dfine_repo"
    train_script = repo_dir / "tools" / "train.py"
    infer_script = repo_dir / "tools" / "inference" / "torch_inf.py"
    train_script.parent.mkdir(parents=True, exist_ok=True)
    infer_script.parent.mkdir(parents=True, exist_ok=True)
    train_script.write_text("# stub\n", encoding="utf-8")
    infer_script.write_text("# stub\n", encoding="utf-8")
    cfg_file = repo_dir / "configs" / "dfine.yml"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("model: dfine\n", encoding="utf-8")

    img_path = tmp_path / "shelf_dfine.jpg"
    Image.new("RGB", (200, 100), color=(255, 255, 255)).save(img_path)

    base_cfg = load_train_config(Path("configs/d4_dfine_s.yaml"))
    dfine_cfg = base_cfg.model_copy(
        update={
            "dfine": base_cfg.dfine.model_copy(
                update={"repo_dir": str(repo_dir), "config_path": "configs/dfine.yml"}
            )
        }
    )
    run_dir = tmp_path / "dfine_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best_stg2.pth"
    ckpt.write_bytes(b"fake-dfine")

    with pytest.raises(NotImplementedError, match="CP2-2"):
        DFineBackend().train(dfine_cfg, tmp_path / "unused.yaml", tmp_path / "dfine_out")

    with pytest.raises(NotImplementedError, match="CP2-2"):
        DFineBackend().predict(
            dfine_cfg,
            TrainArtifacts(checkpoint_path=ckpt, output_dir=run_dir),
            {"shelf_dfine": img_path},
        )
    assert any(p.is_dir() and p.name.startswith("predictions_") for p in run_dir.iterdir())


def test_relative_data_yaml_duplicate_stems_max_det_1500_and_ultralytics_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify relative data_yaml, duplicate stem rejection, max_det=1500, and YOLO26 version guard."""
    # Relative data_yaml without `path:` resolves relative to yaml_path.parent exactly once
    rel_root = tmp_path / "rel_ds"
    (rel_root / "images" / "val").mkdir(parents=True)
    (rel_root / "labels" / "val").mkdir(parents=True)
    Image.new("RGB", (100, 100)).save(rel_root / "images" / "val" / "shelf_001.jpg")
    (rel_root / "labels" / "val" / "shelf_001.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (rel_root / "sku110k.yaml").write_text("val: images/val\nnc: 1\n", encoding="utf-8")

    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        gts, image_paths = load_dataset_split_from_yaml(Path("rel_ds/sku110k.yaml"), "val")
        assert len(gts) == 1
        assert set(image_paths) == {"shelf_001"}

        # Duplicate image stems (shelf_001.jpg + shelf_001.png) raise ValueError
        Image.new("RGB", (100, 100)).save(rel_root / "images" / "val" / "shelf_001.png")
        with pytest.raises(ValueError, match="Duplicate image stem"):
            load_dataset_split_from_yaml(Path("rel_ds/sku110k.yaml"), "val")

    # max_det=1500 sets max_det_comparable_to_1000=False
    base_d2 = load_train_config(Path("configs/d2_yolo11s.yaml"))
    cfg_1500 = base_d2.model_copy(
        update={
            "ultralytics": base_d2.ultralytics.model_copy(update={"max_det": 1500}),
            "eval_sweep": base_d2.eval_sweep.model_copy(update={"max_det": 1500}),
            "mlflow": base_d2.mlflow.model_copy(update={"enabled": False}),
        }
    )
    manifests_1500 = run_training_pipeline(
        cfg_1500,
        data_yaml=rel_root / "sku110k.yaml",
        output_dir=tmp_path / "runs_1500",
        manifest_out=tmp_path / "out" / "d2_1500.json",
        backend=_FakeDetectorBackend(),
        ground_truths=gts,
    )
    assert manifests_1500[0].inference_params["max_det"] == 1500
    assert manifests_1500[0].inference_params["max_det_comparable_to_1000"] is False

    # Ultralytics version check rejects 8.4.8 and accepts 8.4.225 for end2end_no_nms
    with pytest.raises(RuntimeError, match="8.4.225"):
        UltralyticsBackend._check_ultralytics_version_for_dual_head("8.4.8")
    UltralyticsBackend._check_ultralytics_version_for_dual_head("8.4.225")

    # Bounded chunking in UltralyticsBackend.predict
    predict_calls: list[list[str]] = []

    class _ChunkFakeYOLO:
        def __init__(self, ckpt_path: str) -> None:
            del ckpt_path

        def predict(
            self, source: list[str], stream: bool = False, **kwargs: object
        ) -> list[object]:
            assert stream is True
            del kwargs
            predict_calls.append(list(source))
            return [SimpleNamespace(boxes=None) for _ in source]

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=_ChunkFakeYOLO, __version__="8.4.225"),
    )
    d3_cfg = load_train_config(Path("configs/d3_yolo26s.yaml")).model_copy(update={"batch": 2})
    many_images = {f"img_{idx:02d}": Path(f"img_{idx:02d}.jpg") for idx in range(5)}
    preds = UltralyticsBackend().predict(
        d3_cfg,
        TrainArtifacts(checkpoint_path=tmp_path / "best.pt", output_dir=tmp_path),
        many_images,
        nms_mode="end2end_no_nms",
    )
    assert len(preds) == 5
    assert [len(call) for call in predict_calls] == [2, 2, 1]


class _FakeTensor:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> list[Any]:
        return self._rows


class _FakeBoxes:
    def __init__(self, xyxy: list[list[float]], conf: list[float], cls: list[float]) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.conf._rows)


def test_ultralytics_tiled_predict_wiring_and_label_sha_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify mocked Ultralytics tiled prediction wiring, 6-field export, and label SHA checks."""
    ds_root = tmp_path / "tiled_ds"
    (ds_root / "images" / "val").mkdir(parents=True)
    (ds_root / "labels" / "val").mkdir(parents=True)
    # 1000x800 image -> 4 tiles of 640x640
    Image.new("RGB", (1000, 800), color=(210, 210, 210)).save(
        ds_root / "images" / "val" / "shelf_hi.jpg"
    )
    (ds_root / "labels" / "val" / "shelf_hi.txt").write_text(
        "0 0.050000 0.062500 0.040000 0.050000\n", encoding="utf-8"
    )
    data_yaml = ds_root / "sku110k.yaml"
    data_yaml.write_text(
        f"path: {ds_root}\ntrain: images/val\nval: images/val\nnc: 1\nnames: ['product']\n",
        encoding="utf-8",
    )

    observed_predict_kwargs: list[dict[str, object]] = []

    class _TiledFakeYOLO:
        def __init__(self, model_ref: str) -> None:
            del model_ref

        def train(self, **kwargs: object) -> None:
            weights_dir = Path(str(kwargs["project"])) / str(kwargs["name"]) / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            (weights_dir / "best.pt").write_bytes(b"fake-pt")

        def predict(
            self,
            source: list[np.ndarray],
            stream: bool = False,
            **kwargs: object,
        ) -> list[object]:
            assert stream is True
            observed_predict_kwargs.append(dict(kwargs))
            batch_idx = len(observed_predict_kwargs) - 1
            out: list[object] = []
            for idx, tile in enumerate(source):
                assert tile.shape == (640, 640, 3)
                if batch_idx == 0 and idx == 0:
                    # Low-conf box at 0.002 (>= predict_conf_floor=0.001) + exact GT match
                    out.append(
                        SimpleNamespace(
                            boxes=_FakeBoxes(
                                xyxy=[[30.0, 30.0, 70.0, 70.0], [100.0, 100.0, 140.0, 140.0]],
                                conf=[0.92, 0.002],
                                cls=[0.0, 0.0],
                            )
                        )
                    )
                else:
                    out.append(SimpleNamespace(boxes=None))
            return out

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=_TiledFakeYOLO, __version__="8.4.225"),
    )

    base_d3 = load_train_config(Path("configs/d3_yolo26s.yaml"))
    tiled_cfg = base_d3.model_copy(
        update={
            "imgsz": 1280,
            "batch": 2,
            "ultralytics": base_d3.ultralytics.model_copy(update={"nms_modes": ["nms_auto"]}),
            "tiling": base_d3.tiling.model_copy(update={"enabled": True}),
            "mlflow": base_d3.mlflow.model_copy(update={"enabled": False}),
        }
    )

    manifests = run_training_pipeline(
        tiled_cfg,
        data_yaml=data_yaml,
        output_dir=tmp_path / "runs_tiled_ultralytics",
        manifest_out=tmp_path / "out" / "d3_tiled.json",
    )
    assert len(manifests) == 1
    assert observed_predict_kwargs
    assert all(kw["imgsz"] == 640 for kw in observed_predict_kwargs)
    assert all(kw["conf"] == pytest.approx(0.001) for kw in observed_predict_kwargs)

    # 6-field YOLO prediction file preserves boxes down to predict_conf_floor=0.001
    pred_txt = (
        tmp_path / "runs_tiled_ultralytics" / "d3_yolo26s" / "predictions_nms_auto" / "shelf_hi.txt"
    )
    lines = [ln for ln in pred_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert all(len(ln.split()) == 6 for ln in lines)
    assert manifests[0].headline_metrics.map50 == pytest.approx(1.0)
    assert manifests[0].inference_params["tiling_enabled"] is True

    # Tampered label_sha256 in splits.csv logs warning and falls back to content hash
    bad_csv = tmp_path / "bad_label_sha_splits.csv"
    bad_csv.write_text(
        f"dataset,split,image_count,valid_box_count,label_sha256,split_sha256\n"
        f"sku110k,val,1,1,{'0' * 64},{OTHER_SPLIT_SHA}\n",
        encoding="utf-8",
    )
    gts, _ = load_dataset_split_from_yaml(data_yaml, "val")
    caplog.clear()
    with caplog.at_level("WARNING"):
        resolved_sha = compute_split_manifest_sha256(
            data_yaml, gts, split="val", splits_csv_path=bad_csv
        )
    assert resolved_sha != OTHER_SPLIT_SHA
    assert "label_sha256=" in caplog.text


def test_strict_splits_wiring_and_lenient_label_sha_error_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """strict_splits=True fails closed on mismatch; _resolve_split_shas warns on missing split dirs."""
    from src.data.audit_sku110k import compute_labels_dir_sha256
    from src.training.train_detector import validate_splits_manifest_entry

    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")
    gts, _ = load_dataset_split_from_yaml(data_yaml, "val")
    label_sha = compute_labels_dir_sha256(tmp_path / "dataset" / "labels" / "val")

    valid_csv = tmp_path / "valid_splits.csv"
    valid_csv.write_text(
        "dataset,split,image_count,valid_box_count,clipped_box_count,label_sha256,split_sha256\n"
        f"sku110k,val,1,1,0,{label_sha},{VALID_SPLIT_SHA}\n",
        encoding="utf-8",
    )
    base_cfg = load_train_config(Path("configs/d2_yolo11s.yaml"))
    cfg = base_cfg.model_copy(
        update={"mlflow": base_cfg.mlflow.model_copy(update={"enabled": False})}
    )
    manifests = run_training_pipeline(
        cfg,
        data_yaml=data_yaml,
        output_dir=tmp_path / "runs_strict_ok",
        manifest_out=tmp_path / "out" / "strict_ok.json",
        strict_splits=True,
        splits_csv_path=valid_csv,
        backend=_FakeDetectorBackend(),
    )
    assert len(manifests) == 1
    assert manifests[0].split_manifest_sha256 == VALID_SPLIT_SHA

    bad_count_csv = tmp_path / "bad_count_splits.csv"
    bad_count_csv.write_text(
        "dataset,split,image_count,valid_box_count,clipped_box_count,label_sha256,split_sha256\n"
        f"sku110k,val,99,1,0,{label_sha},{VALID_SPLIT_SHA}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="image_count mismatch"):
        run_training_pipeline(
            cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs_strict_fail",
            manifest_out=tmp_path / "out" / "strict_fail.json",
            strict_splits=True,
            splits_csv_path=bad_count_csv,
            backend=_FakeDetectorBackend(),
        )

    bad_int_csv = tmp_path / "bad_int_splits.csv"
    bad_int_csv.write_text(
        "dataset,split,image_count,valid_box_count,clipped_box_count,label_sha256,split_sha256\n"
        f"sku110k,val,abc,1,0,{label_sha},{VALID_SPLIT_SHA}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="image_count") as exc_info:
        validate_splits_manifest_entry(data_yaml, gts, split="val", splits_csv_path=bad_int_csv)
    assert "val" in str(exc_info.value)
    assert str(bad_int_csv) in str(exc_info.value)

    # _resolve_split_shas stays lenient when data_yaml lacks the split key/dirs
    incomplete_yaml = tmp_path / "incomplete.yaml"
    incomplete_yaml.write_text("nc: 1\n", encoding="utf-8")
    caplog.clear()
    with caplog.at_level("WARNING"):
        fallback_sha = compute_split_manifest_sha256(
            incomplete_yaml, gts, split="val", splits_csv_path=valid_csv
        )
    assert fallback_sha != VALID_SPLIT_SHA
    assert "falling back to content SHA-256" in caplog.text


@pytest.mark.parametrize("tiling_enabled", [False, True])
def test_ultralytics_predict_drops_degenerate_boxes_and_warns_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tiling_enabled: bool,
) -> None:
    """Filter zero-height, zero-width, and NaN raw boxes in standard and tiled predict paths."""
    img_a = tmp_path / "img_a.jpg"
    img_b = tmp_path / "img_b.jpg"
    Image.new("RGB", (640, 640), color=(180, 180, 180)).save(img_a)
    Image.new("RGB", (640, 640), color=(180, 180, 180)).save(img_b)

    raw_xyxy = [
        [6.89, 0.0, 20.0, 0.0],  # zero-height border-clipped box
        [10.0, 5.0, 10.0, 15.0],  # zero-width box
        [float("nan"), 10.0, 30.0, 40.0],  # NaN coordinate box
        [10.0, 10.0, 50.0, 60.0],  # valid box
    ]
    raw_conf = [0.0012, 0.0020, 0.0030, 0.88]
    raw_cls = [0.0, 0.0, 0.0, 0.0]

    class _DegenerateFakeYOLO:
        def __init__(self, ckpt_path: str) -> None:
            del ckpt_path
            self._seen = 0

        def predict(
            self,
            source: list[Any],
            stream: bool = False,
            **kwargs: object,
        ) -> list[object]:
            assert stream is True
            del kwargs
            out: list[object] = []
            for _ in source:
                if self._seen == 0:
                    out.append(
                        SimpleNamespace(boxes=_FakeBoxes(xyxy=raw_xyxy, conf=raw_conf, cls=raw_cls))
                    )
                else:
                    out.append(
                        SimpleNamespace(
                            boxes=_FakeBoxes(
                                xyxy=[[6.89, 0.0, 20.0, 0.0]],
                                conf=[0.0015],
                                cls=[0.0],
                            )
                        )
                    )
                self._seen += 1
            return out

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=_DegenerateFakeYOLO, __version__="8.4.236"),
    )

    base_d3 = load_train_config(Path("configs/d3_yolo26s.yaml"))
    cfg = base_d3.model_copy(
        update={
            "tiling": base_d3.tiling.model_copy(update={"enabled": tiling_enabled}),
            "mlflow": base_d3.mlflow.model_copy(update={"enabled": False}),
        }
    )
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"fake-pt")
    artifacts = TrainArtifacts(checkpoint_path=ckpt, output_dir=tmp_path)

    caplog.clear()
    with caplog.at_level("WARNING", logger="src.training.train_detector"):
        predictions = UltralyticsBackend().predict(
            cfg,
            artifacts,
            {"img_a": img_a, "img_b": img_b},
            nms_mode="nms_auto",
        )

    assert len(predictions) == 2
    assert predictions[0].image_id == "img_a"
    assert predictions[0].boxes == [
        PredictedBox(x1=10.0, y1=10.0, x2=50.0, y2=60.0, score=0.88, class_id=0)
    ]
    assert predictions[1].image_id == "img_b"
    assert predictions[1].boxes == []

    warnings = [rec for rec in caplog.records if rec.levelname == "WARNING"]
    assert len(warnings) == 1
    msg = warnings[0].getMessage().lower()
    assert "dropped 4 degenerate" in msg


def test_push_hf_rejects_unknown_git_sha_and_tiled_export_skips_6dec_zero_boxes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """push_hf=True fails closed on git_sha='unknown'; sub-5e-7 boxes are omitted from YOLO txt without dropping in-memory eval."""
    from src.inference.tiling import export_yolo_predictions_dir

    # 1. export_yolo_predictions_dir skips sub-5e-7 normalized boxes that would round to 0.000000
    preds_dir = tmp_path / "preds"
    export_yolo_predictions_dir(
        [
            ImagePrediction(
                image_id="tiny",
                boxes=[
                    PredictedBox(x1=10.0, y1=10.0, x2=10.0001, y2=20.0, score=0.9, class_id=0),
                    PredictedBox(x1=20.0, y1=20.0, x2=60.0, y2=60.0, score=0.85, class_id=0),
                ],
            )
        ],
        {"tiny": (1000, 1000)},
        preds_dir,
    )
    txt_lines = [
        ln for ln in (preds_dir / "tiny.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(txt_lines) == 1
    assert txt_lines[0].startswith("0 0.040000 0.040000 0.040000 0.040000")

    # 2. run_training_pipeline refuses push_hf=True when repo_dir resolves git_sha='unknown'
    non_git_dir = tmp_path / "no_git"
    non_git_dir.mkdir()
    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")
    base_cfg = load_train_config(Path("configs/d2_yolo11s.yaml"))
    cfg = base_cfg.model_copy(
        update={"mlflow": base_cfg.mlflow.model_copy(update={"enabled": False})}
    )

    push_calls: list[str] = []
    monkeypatch.setattr(
        "src.training.train_detector.push_artifact",
        lambda *args, **kwargs: push_calls.append("called") or "",
    )
    with pytest.raises(RuntimeError, match="git_sha='unknown'"):
        run_training_pipeline(
            cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs",
            manifest_out=tmp_path / "out" / "d2.json",
            push_hf=True,
            repo_dir=non_git_dir,
            backend=_FakeDetectorBackend(),
        )
    assert push_calls == []


def test_tiled_predict_rejects_non_benchmark_dataset_before_loading_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UltralyticsBackend.predict rejects tiled non-benchmark dataset_name before loading images."""

    def _forbid_image_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("load_static_image_bgr must not be called for non-benchmark datasets")

    monkeypatch.setattr("src.training.train_detector.load_static_image_bgr", _forbid_image_load)

    base_d2 = load_train_config(Path("configs/d2_yolo11s.yaml"))
    non_benchmark_cfg = base_d2.model_copy(
        update={
            "dataset_name": "indian_store",
            "tiling": base_d2.tiling.model_copy(update={"enabled": True}),
        }
    )
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"fake-pt")

    with pytest.raises(ValueError, match="FacePrivacyFilter"):
        UltralyticsBackend().predict(
            non_benchmark_cfg,
            TrainArtifacts(checkpoint_path=ckpt, output_dir=tmp_path),
            {"private_shelf": tmp_path / "private_shelf.jpg"},
            nms_mode="nms_auto",
        )


def test_hoisted_git_sha_guard_stage_banners_and_eval_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify git_sha guard fails before train(), and [STAGE 1/5]..[STAGE 5/5] + [EVAL ...] emit."""
    from src.training.train_detector import preflight_training

    data_yaml = _create_synthetic_yolo_dataset(tmp_path / "dataset")
    base_cfg = load_train_config(Path("configs/d2_yolo11s.yaml"))
    cfg = base_cfg.model_copy(
        update={"mlflow": base_cfg.mlflow.model_copy(update={"enabled": False})}
    )

    # 1. Hoisted git_sha guard raises before active_backend.train is ever invoked
    non_git_dir = tmp_path / "no_git"
    non_git_dir.mkdir()
    train_called = False

    class _SpyBackend(_FakeDetectorBackend):
        def train(
            self,
            config: DetectorTrainConfig,
            data_yaml: Path,
            output_dir: Path,
        ) -> TrainArtifacts:
            nonlocal train_called
            train_called = True
            return super().train(config, data_yaml, output_dir)

    with pytest.raises(RuntimeError, match="git_sha='unknown'"):
        run_training_pipeline(
            cfg,
            data_yaml=data_yaml,
            output_dir=tmp_path / "runs_fail_sha",
            manifest_out=tmp_path / "out" / "fail_sha.json",
            push_hf=True,
            repo_dir=non_git_dir,
            backend=_SpyBackend(),
        )
    assert train_called is False

    # 2. Preflight rejects missing/empty val dirs and unavailable CUDA when torch is loaded
    empty_ds = tmp_path / "empty_ds"
    (empty_ds / "images" / "val").mkdir(parents=True)
    (empty_ds / "labels" / "val").mkdir(parents=True)
    empty_yaml = empty_ds / "sku110k.yaml"
    empty_yaml.write_text(f"path: {empty_ds}\nval: images/val\nnc: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        preflight_training(cfg, data_yaml=empty_yaml)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        preflight_training(cfg, data_yaml=data_yaml)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    # 3. Full pipeline emits [STAGE 1/5]..[STAGE 5/5] and UltralyticsBackend.predict emits [EVAL ...]
    class _ProgressFakeYOLO:
        def __init__(self, model_ref: str) -> None:
            del model_ref

        def train(self, **kwargs: object) -> None:
            weights_dir = Path(str(kwargs["project"])) / str(kwargs["name"]) / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            (weights_dir / "best.pt").write_bytes(b"fake-pt")

        def predict(
            self,
            source: list[Any],
            stream: bool = False,
            **kwargs: object,
        ) -> list[object]:
            assert stream is True
            del kwargs
            return [SimpleNamespace(boxes=None) for _ in source]

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=_ProgressFakeYOLO, __version__="8.4.225"),
    )

    capsys.readouterr()
    manifests = run_training_pipeline(
        cfg,
        data_yaml=data_yaml,
        output_dir=tmp_path / "runs_ok",
        manifest_out=tmp_path / "out" / "d2_ok.json",
        push_hf=False,
    )
    assert len(manifests) == 1
    out = capsys.readouterr().out
    assert "[PREFLIGHT] run_id=" in out
    for stage_idx in range(1, 6):
        assert f"[STAGE {stage_idx}/5]" in out
    assert "[EVAL nms_auto] 1/1 images (100.0%) | elapsed=" in out
    assert " | eta=0.0s" in out

    # Also verify tiled predict loop emits [EVAL ...]
    tiled_cfg = cfg.model_copy(update={"tiling": cfg.tiling.model_copy(update={"enabled": True})})
    ckpt = tmp_path / "runs_ok" / cfg.run_id / "weights" / "best.pt"
    val_img = tmp_path / "dataset" / "images" / "val" / "shelf_001.jpg"
    capsys.readouterr()
    tiled_preds = UltralyticsBackend().predict(
        tiled_cfg,
        TrainArtifacts(checkpoint_path=ckpt, output_dir=tmp_path / "runs_ok" / cfg.run_id),
        {"shelf_001": val_img},
        nms_mode="nms_auto",
    )
    assert len(tiled_preds) == 1
    tiled_out = capsys.readouterr().out
    assert "[EVAL nms_auto] 1/1 images (100.0%) | elapsed=" in tiled_out

    # Verify throttling: 30 images in chunks of 5 emits at 25/30 and 30/30 only
    batch5_cfg = cfg.model_copy(update={"batch": 5})
    many_imgs = {f"img_{idx:02d}": val_img for idx in range(30)}
    capsys.readouterr()
    batch5_preds = UltralyticsBackend().predict(
        batch5_cfg,
        TrainArtifacts(checkpoint_path=ckpt, output_dir=tmp_path / "runs_ok" / cfg.run_id),
        many_imgs,
        nms_mode="nms_auto",
    )
    assert len(batch5_preds) == 30
    eval_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[EVAL ")]
    assert len(eval_lines) == 2
    assert "[EVAL nms_auto] 25/30 images (83.3%)" in eval_lines[0]
    assert "[EVAL nms_auto] 30/30 images (100.0%)" in eval_lines[1]
