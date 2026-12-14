"""Offline validation tests for thin Kaggle script launchers and index."""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from src.evaluation.detection_eval import (
    BoxXYXY,
    EvalManifest,
    GroundTruthImage,
    ImagePrediction,
    PredictedBox,
    evaluate_detections,
    run_goldman_sweep,
    write_eval_manifest,
)
from src.training.config import load_train_config
from src.training.train_detector import get_git_sha

CP1_HF_SHA = "1b1449d76141035377280448292818c0be15fc26"
_SECRET_LITERAL_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_PRIVATE_DATASET_KEYWORDS = ("indian", "store", "i2", "private", "shopper", "custom")
_PUBLIC_BENCHMARK_SLUG_RE = re.compile(
    r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]*(?:sku110k|rpc)[A-Za-z0-9_.-]*$",
    re.IGNORECASE,
)


def test_kaggle_kernel_metadata_json() -> None:
    """Validate Kaggle script kernel metadata for D2 SKU-110K."""
    meta_path = Path("notebooks/kaggle/d2_sku110k/kernel-metadata.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["code_file"] == "train_d2.py"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert isinstance(meta["dataset_sources"], list)
    for slug in meta["dataset_sources"]:
        assert isinstance(slug, str)
        lowered = slug.lower()
        for keyword in _PRIVATE_DATASET_KEYWORDS:
            assert keyword not in lowered
        assert _PUBLIC_BENCHMARK_SLUG_RE.fullmatch(slug) is not None


def test_kaggle_readme_experiment_index_and_cp1_sha() -> None:
    """Verify notebooks/kaggle/README.md includes the experiment index and CP1 SHA."""
    readme_path = Path("notebooks/kaggle/README.md")
    text = readme_path.read_text(encoding="utf-8")
    assert "Exp ID | Model | Config | Kaggle Viewer URL" in text
    assert CP1_HF_SHA in text
    assert "team29-cp1-visual-demo" in text
    for exp_id in ("`D2`", "`D3`", "`D4`", "`R2`", "`R6`"):
        assert exp_id in text


def test_train_d2_ast_and_no_hardcoded_secrets() -> None:
    """AST-parse train_d2.py and assert thin launcher + zero hardcoded tokens."""
    script_path = Path("notebooks/kaggle/d2_sku110k/train_d2.py")
    source = script_path.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 160
    assert _SECRET_LITERAL_RE.search(source) is None

    tree = ast.parse(source, filename=str(script_path))
    func_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "main" in func_names
    assert 'if __name__ == "__main__":' in source


def test_d3_config_tiling_defaults_kernel_metadata_and_cli_parsing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify D3 config tiling defaults, kernel-metadata.json, and train_d3 CLI flags."""
    d3_cfg = load_train_config(Path("configs/d3_yolo26s.yaml"))
    assert d3_cfg.tiling.enabled is False
    assert d3_cfg.tiling.tile_size == (640, 640)
    assert d3_cfg.tiling.overlap_ratio == pytest.approx(0.2)
    assert d3_cfg.tiling.merge_iou == pytest.approx(0.9)

    meta_path = Path("notebooks/kaggle/d3_sku110k/kernel-metadata.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["code_file"] == "train_d3.py"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["dataset_sources"] == []

    script_path = Path("notebooks/kaggle/d3_sku110k/train_d3.py")
    source = script_path.read_text(encoding="utf-8")
    assert _SECRET_LITERAL_RE.search(source) is None
    ast.parse(source, filename=str(script_path))

    # Load train_d3 module without GPU or Kaggle environment
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_d3", script_path)
    assert spec is not None and spec.loader is not None
    train_d3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_d3)

    # Version guard rejects 8.4.8 and accepts 8.4.225
    with pytest.raises(RuntimeError, match="8.4.225"):
        train_d3.assert_ultralytics_dual_head_version("8.4.8")
    assert train_d3.assert_ultralytics_dual_head_version("8.4.225") == (8, 4, 225)

    parsed = train_d3.parse_args(["--smoke-dual-head", "--tiling", "--dry-run"])
    assert parsed.smoke_dual_head is True
    assert parsed.tiling is True
    assert parsed.dry_run is True

    rc = train_d3.main(["--smoke-dual-head", "--tiling", "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["smoke_dual_head"] is True
    assert plan["imgsz"] == 640
    assert plan["effective_imgsz"] == [640, 640]
    assert plan["epochs"] == 1
    assert plan["tiling"]["enabled"] is True
    assert plan["tiling"]["tile_size"] == [640, 640]
    assert plan["tiling_cross_tile_fusion"] == "greedy_nms@0.9"
    assert plan["is_strictly_nms_free"] is False
    assert plan["strict_splits"] is False
    assert plan["nms_modes"] == ["nms_auto"]

    # Without --tiling, D3 keeps both dual-head modes; combining --tiling with end2end_no_nms fails closed
    assert train_d3.main(["--smoke-dual-head", "--dry-run"]) == 0
    smoke_plan = json.loads(capsys.readouterr().out)
    assert smoke_plan["nms_modes"] == ["nms_auto", "end2end_no_nms"]
    assert smoke_plan["strict_splits"] is False

    with pytest.raises(ValidationError, match="cross-tile greedy NMS contradicts end2end_no_nms"):
        train_d3.main(["--tiling", "--nms-modes", "nms_auto", "end2end_no_nms", "--dry-run"])

    assert train_d3.main(["--tiling", "--nms-modes", "nms_auto", "--dry-run"]) == 0
    tiled_plan = json.loads(capsys.readouterr().out)
    assert tiled_plan["nms_modes"] == ["nms_auto"]
    assert tiled_plan["strict_splits"] is True

    with pytest.raises(ValueError, match="cannot be combined"):
        train_d3.main(["--smoke-dual-head", "--push-hf"])

    readme_text = Path("notebooks/kaggle/README.md").read_text(encoding="utf-8")
    for label in (
        "`D2` (`640`)",
        "`D2` (`1280`)",
        "`D2` (`tiled`)",
        "`D3` (`smoke`)",
        "`D4` (`640`)",
    ):
        assert label in readme_text


def test_train_d3_shallow_kaggle_import_and_disjoint_smoke_splits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """train_d3 imports cleanly at /kaggle/working/train_d3.py and builds disjoint smoke splits."""
    import importlib.util

    from PIL import Image

    script_src = Path("notebooks/kaggle/d3_sku110k/train_d3.py").read_text(encoding="utf-8")

    # Shallow path (/kaggle/working/train_d3.py has only 3 parents) must not crash with IndexError
    shallow_ns: dict[str, object] = {
        "__file__": "/kaggle/working/train_d3.py",
        "__name__": "train_d3_shallow",
    }
    exec(compile(script_src, "/kaggle/working/train_d3.py", "exec"), shallow_ns)
    shallow_main = shallow_ns["main"]
    assert callable(shallow_main)
    assert shallow_main(["--dry-run"]) == 0
    shallow_plan = json.loads(capsys.readouterr().out)
    assert shallow_plan["strict_splits"] is True
    assert shallow_plan["nms_modes"] == ["nms_auto", "end2end_no_nms"]

    # Also test copied file via importlib and _prepare_dense_smoke_data_yaml disjointness
    copied_script = tmp_path / "train_d3.py"
    copied_script.write_text(script_src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("train_d3_copy", copied_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ds_root = tmp_path / "sku_ds"
    (ds_root / "images" / "val").mkdir(parents=True)
    (ds_root / "labels" / "val").mkdir(parents=True)
    box_lines = "\n".join(f"0 0.{(i % 9) + 1} 0.{(i // 9) % 9 + 1} 0.05 0.05" for i in range(305))
    for idx in range(4):
        stem = f"dense_{idx}"
        Image.new("RGB", (200, 200), color=(200, 200, 200)).save(
            ds_root / "images" / "val" / f"{stem}.jpg"
        )
        (ds_root / "labels" / "val" / f"{stem}.txt").write_text(box_lines + "\n", encoding="utf-8")
    base_yaml = ds_root / "sku110k.yaml"
    base_yaml.write_text("val: images/val\nnc: 1\nnames: ['product']\n", encoding="utf-8")

    smoke_root = tmp_path / "smoke_out"
    smoke_yaml = mod._prepare_dense_smoke_data_yaml(Path.cwd(), base_yaml, smoke_root, max_images=4)
    assert smoke_yaml.is_file()
    train_files = {p.name for p in (smoke_root / "images" / "train").iterdir()}
    val_files = {p.name for p in (smoke_root / "images" / "val").iterdir()}
    assert len(train_files) == 2
    assert len(val_files) == 2
    assert train_files.isdisjoint(val_files)


def test_train_d2_cli_parsing_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify D2 launcher CLI flags (--imgsz, --tiling, --strict-splits, --dry-run)."""
    import importlib.util

    script_path = Path("notebooks/kaggle/d2_sku110k/train_d2.py")
    spec = importlib.util.spec_from_file_location("train_d2", script_path)
    assert spec is not None and spec.loader is not None
    train_d2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_d2)

    parsed = train_d2.parse_args(["--imgsz", "640", "--tiling", "--dry-run"])
    assert parsed.imgsz == 640
    assert parsed.tiling is True
    assert parsed.dry_run is True
    assert parsed.push_hf is True
    assert parsed.strict_splits is True

    assert train_d2.main(["--imgsz", "640", "--tiling", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["experiment_id"] == "D2"
    assert plan["run_id"] == "d2_yolo11s_640_tiled"
    assert plan["imgsz"] == 640
    assert plan["effective_imgsz"] == [640, 640]
    assert plan["tiling"]["enabled"] is True
    assert plan["tiling"]["merge_iou"] == pytest.approx(0.9)
    assert plan["tiling_cross_tile_fusion"] == "greedy_nms@0.9"
    assert plan["is_strictly_nms_free"] is False
    assert plan["strict_splits"] is True
    assert plan["push_hf"] is True

    assert (
        train_d2.main(["--imgsz", "1280", "--no-push-hf", "--no-strict-splits", "--dry-run"]) == 0
    )
    plan_1280 = json.loads(capsys.readouterr().out)
    assert plan_1280["run_id"] == "d2_yolo11s"
    assert plan_1280["imgsz"] == 1280
    assert plan_1280["effective_imgsz"] == 1280
    assert plan_1280["push_hf"] is False
    assert plan_1280["strict_splits"] is False


def test_train_d2_render_plots_and_git_sha_from_kaggle_working(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_d2._render_plots writes both PNGs without TypeError; get_git_sha works outside repo cwd."""
    script_path = Path("notebooks/kaggle/d2_sku110k/train_d2.py").resolve()
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_d2_plots", script_path)
    assert spec is not None and spec.loader is not None
    train_d2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_d2)

    gts = [
        GroundTruthImage(
            image_id="shelf_1",
            width=200,
            height=200,
            boxes=[BoxXYXY(x1=10.0, y1=10.0, x2=50.0, y2=50.0)],
        )
    ]
    preds = [
        ImagePrediction(
            image_id="shelf_1",
            boxes=[PredictedBox(x1=10.0, y1=10.0, x2=50.0, y2=50.0, score=0.9, class_id=0)],
        )
    ]
    sweep = run_goldman_sweep(gts, preds, conf_thresholds=[0.25, 0.5], iou_thresholds=[0.7])
    metrics, counts = evaluate_detections(gts, preds, conf_threshold=0.25, iou_threshold=0.7)
    manifest = EvalManifest(
        run_id="d2_yolo11s_640",
        experiment_id="D2",
        created_at_utc="2026-12-14T00:00:00+00:00",
        git_sha="a" * 40,
        dataset_name="sku110k",
        split="val",
        split_manifest_sha256="b" * 64,
        model_family="yolo11s.pt",
        inference_params={"nms_mode": "nms_auto", "max_det": 1000},
        headline_metrics=metrics,
        goldman_sweep=sweep,
        per_image_counts=counts,
    )
    manifest_path = tmp_path / "d2_yolo11s_640.json"
    write_eval_manifest(manifest, manifest_path)

    outputs_dir = tmp_path / "outputs"
    monkeypatch.setattr(train_d2, "OUTPUTS_DIR", outputs_dir)
    train_d2._render_plots(manifest_path, "d2_yolo11s_640")
    assert (outputs_dir / "d2_yolo11s_640_goldman.png").is_file()
    assert (outputs_dir / "d2_yolo11s_640_res.png").is_file()

    # Simulate /kaggle/working cwd outside git repo
    monkeypatch.chdir(tmp_path)
    sha_explicit = get_git_sha(repo_dir=repo_root)
    assert re.fullmatch(r"[0-9a-f]{40}", sha_explicit) is not None
    sha_fallback = get_git_sha()
    assert sha_fallback == sha_explicit


def test_train_d3_unfused_fail_closed_and_mode_keyed_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_checkpoint_unfused fails closed without is_fused(); comparison keys by nms_mode."""
    script_path = Path("notebooks/kaggle/d3_sku110k/train_d3.py")
    spec = importlib.util.spec_from_file_location("train_d3_guards", script_path)
    assert spec is not None and spec.loader is not None
    train_d3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_d3)

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"fake-pt")

    class _MissingIsFusedYOLO:
        def __init__(self, path: str) -> None:
            del path
            self.model = SimpleNamespace()

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=_MissingIsFusedYOLO))
    with pytest.raises(RuntimeError, match="is_fused"):
        train_d3.verify_checkpoint_unfused(ckpt)

    gts = [
        GroundTruthImage(
            image_id="shelf_1",
            width=200,
            height=200,
            boxes=[BoxXYXY(x1=10.0, y1=10.0, x2=50.0, y2=50.0)],
        )
    ]
    preds = [
        ImagePrediction(
            image_id="shelf_1",
            boxes=[PredictedBox(x1=10.0, y1=10.0, x2=50.0, y2=50.0, score=0.9, class_id=0)],
        )
    ]
    sweep = run_goldman_sweep(gts, preds, conf_thresholds=[0.25], iou_thresholds=[0.7])
    metrics, counts = evaluate_detections(gts, preds, conf_threshold=0.25, iou_threshold=0.7)
    m_auto = EvalManifest(
        run_id="d3_auto",
        experiment_id="D3",
        created_at_utc="2026-12-14T00:00:00+00:00",
        git_sha="a" * 40,
        dataset_name="sku110k",
        split="val",
        split_manifest_sha256="b" * 64,
        model_family="yolo26s.pt",
        inference_params={
            "nms_mode": "nms_auto",
            "predict_nms_arg": None,
            "max_det": 1000,
            "max_det_comparable_to_1000": True,
        },
        headline_metrics=metrics,
        goldman_sweep=sweep,
        per_image_counts=counts,
    )
    m_e2e = EvalManifest(
        run_id="d3_e2e",
        experiment_id="D3",
        created_at_utc="2026-12-14T00:00:00+00:00",
        git_sha="a" * 40,
        dataset_name="sku110k",
        split="val",
        split_manifest_sha256="b" * 64,
        model_family="yolo26s.pt",
        inference_params={
            "nms_mode": "end2end_no_nms",
            "predict_nms_arg": False,
            "max_det": 300,
            "max_det_comparable_to_1000": False,
            "max_det_cap_truncation_images": 0,
            "pred_hit_max_det_cap_images": 0,
        },
        headline_metrics=metrics,
        goldman_sweep=sweep,
        per_image_counts=counts,
    )
    # Pass in reversed order to verify nms_mode-keyed lookup
    summary = train_d3.compare_dual_head_manifests(m_e2e, m_auto, unfused_verified=True)
    assert summary["nms_auto"]["run_id"] == "d3_auto"
    assert summary["end2end_no_nms"]["run_id"] == "d3_e2e"


def test_prepare_dense_smoke_data_yaml_no_image_decode_and_dense_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """_prepare_dense_smoke_data_yaml ranks by label lines without decoding images."""
    import src.training.train_detector as train_detector

    script_path = Path("notebooks/kaggle/d3_sku110k/train_d3.py")
    spec = importlib.util.spec_from_file_location("train_d3_fast_smoke", script_path)
    assert spec is not None and spec.loader is not None
    train_d3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_d3)

    def _forbid_split_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("load_dataset_split_from_yaml must not be called")

    monkeypatch.setattr(train_detector, "load_dataset_split_from_yaml", _forbid_split_load)

    ds_root = tmp_path / "sku_ds"
    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True)
        (ds_root / "labels" / split).mkdir(parents=True)

    dummy_jpg = b"not-a-valid-jpeg-header"
    # Train: colliding stem aaa_collide, empty label train_0, missing label train_1, valid train_2..train_4
    (ds_root / "images" / "train" / "aaa_collide.jpg").write_bytes(dummy_jpg)
    (ds_root / "labels" / "train" / "aaa_collide.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
    )
    (ds_root / "images" / "train" / "train_0.jpg").write_bytes(dummy_jpg)
    (ds_root / "labels" / "train" / "train_0.txt").write_text("\n   \n", encoding="utf-8")
    (ds_root / "images" / "train" / "train_1.jpg").write_bytes(dummy_jpg)
    for stem in ("train_2", "train_3", "train_4"):
        (ds_root / "images" / "train" / f"{stem}.jpg").write_bytes(dummy_jpg)
        (ds_root / "labels" / "train" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )

    # Val: varying line counts with blank lines included
    val_counts = {
        "aaa_collide": 500,
        "val_low": 10,
        "val_mid": 305,
        "val_high": 420,
        "val_med": 350,
    }
    for stem, count in val_counts.items():
        (ds_root / "images" / "val" / f"{stem}.jpg").write_bytes(dummy_jpg)
        lines = ["0 0.5 0.5 0.05 0.05" for _ in range(count)]
        lines.insert(1, "")
        (ds_root / "labels" / "val" / f"{stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    base_yaml = ds_root / "sku110k.yaml"
    base_yaml.write_text(
        "train: images/train\nval: images/val\nnc: 1\nnames: ['product']\n",
        encoding="utf-8",
    )

    smoke_root = tmp_path / "smoke_out"
    with caplog.at_level(logging.INFO, logger="kaggle_d3"):
        smoke_yaml = train_d3._prepare_dense_smoke_data_yaml(
            Path.cwd(), base_yaml, smoke_root, max_images=3
        )

    assert smoke_yaml.is_file()
    train_stems = {p.stem for p in (smoke_root / "images" / "train").iterdir()}
    val_stems = {p.stem for p in (smoke_root / "images" / "val").iterdir()}
    assert train_stems == {"train_2", "train_3"}
    assert val_stems == {"aaa_collide", "val_high", "val_med"}
    assert train_stems.isdisjoint(val_stems)
    assert "Prepared dense smoke subset: 2 train, 3 val (max_boxes=500) in " in caplog.text

    # Missing train directory in YAML warns and falls back cleanly to val-only disjoint split
    missing_train_root = tmp_path / "missing_train_ds"
    (missing_train_root / "images" / "val").mkdir(parents=True)
    (missing_train_root / "labels" / "val").mkdir(parents=True)
    for stem in ("v1", "v2", "v3"):
        (missing_train_root / "images" / "val" / f"{stem}.jpg").write_bytes(dummy_jpg)
        (missing_train_root / "labels" / "val" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )
    missing_train_yaml = missing_train_root / "sku110k.yaml"
    missing_train_yaml.write_text(
        "train: images/train\nval: images/val\nnc: 1\nnames: ['product']\n",
        encoding="utf-8",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kaggle_d3"):
        fallback_yaml = train_d3._prepare_dense_smoke_data_yaml(
            Path.cwd(), missing_train_yaml, tmp_path / "smoke_missing_train", max_images=3
        )
    assert fallback_yaml.is_file()
    assert "Train split directory missing" in caplog.text
    fb_train = {p.stem for p in (tmp_path / "smoke_missing_train" / "images" / "train").iterdir()}
    fb_val = {p.stem for p in (tmp_path / "smoke_missing_train" / "images" / "val").iterdir()}
    assert fb_train and fb_val and fb_train.isdisjoint(fb_val)


def test_train_d3_smoke_dual_head_overrides_strict_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """--smoke-dual-head forces strict_splits=False even when --strict-splits is passed."""
    import src.training.train_detector as train_detector

    script_path = Path("notebooks/kaggle/d3_sku110k/train_d3.py")
    spec = importlib.util.spec_from_file_location("train_d3_strict_override", script_path)
    assert spec is not None and spec.loader is not None
    train_d3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_d3)

    with caplog.at_level(logging.INFO, logger="kaggle_d3"):
        rc = train_d3.main(["--smoke-dual-head", "--strict-splits", "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["smoke_dual_head"] is True
    assert plan["strict_splits"] is False
    assert "splits.csv" in caplog.text

    # Also verify non-dry-run passes strict_splits=False to run_training_pipeline
    ds_root = tmp_path / "sku_ds"
    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True)
        (ds_root / "labels" / split).mkdir(parents=True)
    for stem in ("tr_1", "tr_2"):
        (ds_root / "images" / "train" / f"{stem}.jpg").write_bytes(b"dummy")
        (ds_root / "labels" / "train" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )
    dense_txt = "\n".join("0 0.5 0.5 0.05 0.05" for _ in range(305)) + "\n"
    for stem in ("va_1", "va_2"):
        (ds_root / "images" / "val" / f"{stem}.jpg").write_bytes(b"dummy")
        (ds_root / "labels" / "val" / f"{stem}.txt").write_text(dense_txt, encoding="utf-8")
    base_yaml = ds_root / "sku110k.yaml"
    base_yaml.write_text(
        "train: images/train\nval: images/val\nnc: 1\nnames: ['product']\n",
        encoding="utf-8",
    )

    captured_calls: list[dict[str, object]] = []

    def _fake_run_training_pipeline(*args: object, **kwargs: object) -> list[object]:
        captured_calls.append({"args": args, "kwargs": kwargs})
        return []

    monkeypatch.setattr(train_d3, "WORKING_DIR", tmp_path / "missing_kaggle_working")
    monkeypatch.setattr(train_d3, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(train_d3, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train_d3, "assert_ultralytics_dual_head_version", lambda: (8, 4, 225))
    monkeypatch.setattr(train_d3, "verify_checkpoint_unfused", lambda _path: True)
    monkeypatch.setattr(train_detector, "run_training_pipeline", _fake_run_training_pipeline)

    rc_pipeline = train_d3.main(
        ["--smoke-dual-head", "--strict-splits", "--data-yaml", str(base_yaml)]
    )
    assert rc_pipeline == 0
    assert len(captured_calls) == 1
    assert captured_calls[0]["kwargs"]["strict_splits"] is False
    assert captured_calls[0]["kwargs"]["push_hf"] is False
