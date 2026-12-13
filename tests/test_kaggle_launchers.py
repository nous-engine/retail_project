"""Offline validation tests for thin Kaggle script launchers and index."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
from src.training.config import load_train_config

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

    # Without --tiling, D3 keeps both dual-head modes; explicit --nms-modes overrides --tiling default
    assert train_d3.main(["--smoke-dual-head", "--dry-run"]) == 0
    smoke_plan = json.loads(capsys.readouterr().out)
    assert smoke_plan["nms_modes"] == ["nms_auto", "end2end_no_nms"]
    assert smoke_plan["strict_splits"] is False

    assert (
        train_d3.main(["--tiling", "--nms-modes", "nms_auto", "end2end_no_nms", "--dry-run"]) == 0
    )
    override_plan = json.loads(capsys.readouterr().out)
    assert override_plan["nms_modes"] == ["nms_auto", "end2end_no_nms"]
    assert override_plan["strict_splits"] is True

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
