"""Thin Kaggle GPU script launcher for Experiment D2 (YOLO11s on SKU-110K)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("kaggle_d2")

REPO_URL = "https://github.com/nous-engine/retail_project.git"
WORKING_DIR = Path("/kaggle/working")
RUNS_DIR = WORKING_DIR / "runs" / "d2"
OUTPUTS_DIR = WORKING_DIR / "outputs"
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_DEPS = "ultralytics>=8.4.225 mlflow>=3.17.0 huggingface_hub pydantic pyyaml matplotlib"


def _resolve_hf_token() -> str:
    try:
        from kaggle_secrets import UserSecretsClient

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret and secret.strip():
            return str(secret).strip()
    except Exception:
        logger.info("kaggle_secrets unavailable; falling back to HF_TOKEN env var")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN missing from Kaggle User Secrets and environment.")
    return token


def _resolve_repo_root(git_ref: str | None = None) -> Path:
    parents = Path(__file__).resolve().parents
    local = parents[3] if len(parents) > 3 else Path.cwd()
    if git_ref is None:
        return local if (local / "src").is_dir() else Path.cwd()
    if (local / "src" / "training" / "train_detector.py").is_file() and not WORKING_DIR.is_dir():
        return local
    if not _GIT_SHA_RE.fullmatch(git_ref):
        logger.warning("GIT_REF=%r is not a 40-char SHA; pin a SHA for final runs.", git_ref)
    repo_dir = WORKING_DIR / "retail_project"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    subprocess.run(["git", "clone", REPO_URL, str(repo_dir)], check=True)
    subprocess.run(["git", "checkout", git_ref], cwd=repo_dir, check=True)
    return repo_dir


def _write_sku110k_yaml(dest_yaml: Path, ds_root: Path) -> Path:
    import yaml

    req = ("images/train", "images/val", "labels/train", "labels/val")
    missing = [rel for rel in req if not (ds_root / rel).is_dir()]
    if missing:
        raise FileNotFoundError(f"SKU-110K dirs missing under {ds_root}: {missing}.")
    payload = {"path": str(ds_root), "train": "images/train", "val": "images/val", "nc": 1}
    payload.update({"test": "images/test", "names": {0: "product"}})
    dest_yaml.parent.mkdir(parents=True, exist_ok=True)
    dest_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return dest_yaml


def _build_resolved_config_dict(cfg_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    raw.setdefault("run_id", f"d2_{Path(cfg_path).stem}")
    if args.imgsz is not None:
        imgsz = int(args.imgsz)
        if imgsz != int(raw.get("imgsz", 1280)):
            raw["run_id"] = f"{raw['run_id']}_{imgsz}"
        raw["imgsz"] = imgsz
    if args.epochs is not None:
        raw["epochs"] = int(args.epochs)
    if args.tiling:
        tiling = {"tile_size": [640, 640], "overlap_ratio": 0.2, "merge_iou": 0.9}
        raw["tiling"] = {**tiling, **dict(raw.get("tiling") or {}), "enabled": True}
        raw["run_id"] = f"{raw['run_id']}_tiled"
    return raw


def _render_plots(manifest_path: Path, run_id: str) -> None:
    from src.evaluation.detection_eval import EvalManifest
    from src.evaluation.plots import plot_count_residuals, plot_goldman_tradeoff

    m = EvalManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    g_out, r_out = OUTPUTS_DIR / f"{run_id}_goldman.png", OUTPUTS_DIR / f"{run_id}_res.png"
    plot_goldman_tradeoff(m.goldman_sweep, title=f"D2 ({run_id})", output_path=g_out)
    plot_count_residuals(m.per_image_counts, title=f"D2 ({run_id})", output_path=r_out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for train_d2.py."""
    p = argparse.ArgumentParser(prog="train_d2.py", description="Experiment D2 Kaggle Launcher.")
    p.add_argument("--config", type=Path, default=None, help="Override D2 YAML path.")
    p.add_argument("--data-yaml", type=Path, default=None, help="Override YOLO data YAML path.")
    p.add_argument("--imgsz", type=int, default=None, help="Override imgsz (640 or 1280).")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    p.add_argument("--tiling", action="store_true", help="Enable 640x640 static tiling ablation.")
    p.add_argument("--push-hf", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--strict-splits", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry-run", action="store_true", help="Print plan without training.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run D2 training and evaluation or --dry-run."""
    args = parse_args(argv)
    git_ref = os.environ.get("GIT_REF", "main").strip() or "main"
    repo_root = _resolve_repo_root(None if args.dry_run else git_ref)
    sys.path.insert(0, str(repo_root))
    if not args.dry_run and WORKING_DIR.is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_DEPS.split()], check=True)

    from src.training.config import DetectorTrainConfig
    from src.training.train_detector import build_execution_plan, get_git_sha, run_training_pipeline

    cfg_path = args.config if args.config is not None else repo_root / "configs/d2_yolo11s.yaml"
    config = DetectorTrainConfig.model_validate(_build_resolved_config_dict(cfg_path, args))
    manifest_path = OUTPUTS_DIR / f"{config.run_id}.json"
    common: dict[str, Any] = {
        "output_dir": RUNS_DIR,
        "manifest_out": manifest_path,
        "push_hf": bool(args.push_hf),
        "strict_splits": bool(args.strict_splits),
    }
    if args.dry_run:
        plan = build_execution_plan(config, data_yaml=args.data_yaml, **common)
        print(json.dumps(plan, indent=2))
        return 0
    if args.push_hf:
        if get_git_sha(repo_dir=repo_root) == "unknown":
            raise RuntimeError(f"git_sha='unknown' for {repo_root}; cannot push to HF Hub.")
        os.environ["HF_TOKEN"] = _resolve_hf_token()
    ds_root = Path(os.environ.get("SKU110K_DIR", "/kaggle/input/sku110k"))
    data_yaml = args.data_yaml or _write_sku110k_yaml(WORKING_DIR / "sku110k.yaml", ds_root)
    base = args.data_yaml.parent if args.data_yaml is not None else ds_root
    splits_csv = base / "splits.csv" if (base / "splits.csv").is_file() else None
    kw = {"data_yaml": data_yaml, "splits_csv_path": splits_csv, "repo_dir": repo_root, **common}
    run_training_pipeline(config, verify_cuda=WORKING_DIR.is_dir(), **kw)
    _render_plots(manifest_path, config.run_id)
    print(f"[D2] Training and evaluation complete -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
