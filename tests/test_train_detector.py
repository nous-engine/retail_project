"""Offline unit tests for detector config validation and training pipeline."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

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
    assert m_e2e.inference_params["max_det_comparable_to_1000"] is False
    assert m_e2e.inference_params["max_det_cap_truncation_images"] == 1
    assert m_e2e.inference_params["pred_hit_max_det_cap_images"] == 1
    assert (
        "prediction cap (max_det=300) binds on 1 shelf image(s) with >300 GT items" in caplog.text
    )

    tiling_cfg = cfg.model_copy(update={"tiling": cfg.tiling.model_copy(update={"enabled": True})})
    with pytest.raises(NotImplementedError, match="CP2-2"):
        run_training_pipeline(
            tiling_cfg,
            data_yaml=tmp_path / "unused.yaml",
            output_dir=tmp_path / "runs_tile",
            manifest_out=tmp_path / "out" / "tile.json",
            backend=_DenseBackend(),
            ground_truths=gts,
        )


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
