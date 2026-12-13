"""Thin Kaggle GPU script launcher for Experiment D2 (YOLO11s on SKU-110K)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("kaggle_d2")

REPO_URL = "https://github.com/nous-engine/retail_project.git"
WORKING_DIR = Path("/kaggle/working")
REPO_DIR = WORKING_DIR / "retail_project"
DATA_YAML_PATH = WORKING_DIR / "sku110k.yaml"
RUNS_DIR = WORKING_DIR / "runs" / "d2"
OUTPUTS_DIR = WORKING_DIR / "outputs"
MANIFEST_PATH = OUTPUTS_DIR / "d2_yolo11s.json"
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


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


def _clone_repo(git_ref: str) -> None:
    if not _GIT_SHA_RE.fullmatch(git_ref):
        logger.warning("GIT_REF=%r is not a 40-char commit SHA; pin a SHA for final runs.", git_ref)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
    subprocess.run(["git", "checkout", git_ref], cwd=REPO_DIR, check=True)


def _install_runtime_deps() -> None:
    deps = [
        "ultralytics>=8.4.225",
        "mlflow>=3.17.0",
        "huggingface_hub",
        "pydantic",
        "pyyaml",
        "matplotlib",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], check=True)


def _write_sku110k_yaml() -> None:
    import yaml

    dataset_root = Path(os.environ.get("SKU110K_DIR", "/kaggle/input/sku110k"))
    required_dirs = ("images/train", "images/val", "labels/train", "labels/val")
    missing = [rel for rel in required_dirs if not (dataset_root / rel).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"SKU-110K YOLO directories missing under {dataset_root}: {missing}. "
            "Ensure SKU110K_DIR points to the layout prepared by src/data/audit_sku110k.py."
        )
    payload = {
        "path": str(dataset_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "product"},
    }
    DATA_YAML_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_YAML_PATH.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _render_plots() -> None:
    sys.path.insert(0, str(REPO_DIR))
    from src.evaluation.detection_eval import EvalManifest
    from src.evaluation.plots import plot_count_residuals, plot_goldman_tradeoff

    manifest = EvalManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_goldman_tradeoff(
        manifest.goldman_sweep,
        title="D2 YOLO11s — Goldman AP vs. Count MAE",
        output_path=OUTPUTS_DIR / "d2_goldman_tradeoff.png",
    )
    plot_count_residuals(
        manifest.per_image_counts,
        title="D2 YOLO11s — Shelf Count Residuals",
        output_path=OUTPUTS_DIR / "d2_count_residuals.png",
    )


def main() -> None:
    git_ref = os.environ.get("GIT_REF", "main").strip() or "main"
    hf_token = _resolve_hf_token()
    _clone_repo(git_ref)
    _install_runtime_deps()
    _write_sku110k_yaml()

    cmd = [
        sys.executable,
        "-m",
        "src.training.train_detector",
        "--config",
        "configs/d2_yolo11s.yaml",
        "--data-yaml",
        str(DATA_YAML_PATH),
        "--output-dir",
        str(RUNS_DIR),
        "--manifest-out",
        str(MANIFEST_PATH),
        "--push-hf",
    ]
    subprocess.run(cmd, cwd=REPO_DIR, env={**os.environ, "HF_TOKEN": hf_token}, check=True)
    _render_plots()
    logger.info("D2 training and evaluation complete -> %s", MANIFEST_PATH)


if __name__ == "__main__":
    main()
