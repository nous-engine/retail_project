"""Thin Kaggle GPU script launcher for Experiment D3 (YOLO26s Dual-Head on SKU-110K)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("kaggle_d3")

REPO_URL = "https://github.com/nous-engine/retail_project.git"
WORKING_DIR = Path("/kaggle/working")
REPO_DIR = WORKING_DIR / "retail_project"
DATA_YAML_PATH = WORKING_DIR / "sku110k.yaml"
RUNS_DIR = WORKING_DIR / "runs" / "d3"
OUTPUTS_DIR = WORKING_DIR / "outputs"
DEFAULT_CONFIG_REL = Path("configs/d3_yolo26s.yaml")
MIN_DUAL_HEAD_ULTRALYTICS = (8, 4, 225)
_VALID_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)\.(\d+)")


def assert_ultralytics_dual_head_version(version_str: str | None = None) -> tuple[int, int, int]:
    """Fail loudly unless ultralytics >= 8.4.225 is installed (required for YOLO26 nms=)."""
    if version_str is None:
        try:
            import ultralytics
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics>=8.4.225 is required for Experiment D3 dual-head evaluation."
            ) from exc
        version_str = str(getattr(ultralytics, "__version__", ""))

    match = _VERSION_RE.match(version_str)
    if match is None:
        raise RuntimeError(
            f"Unable to parse ultralytics version {version_str!r}; "
            "Experiment D3 requires ultralytics>=8.4.225."
        )
    parsed = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if parsed < MIN_DUAL_HEAD_ULTRALYTICS:
        raise RuntimeError(
            f"ultralytics {version_str!r} is < 8.4.225; "
            "8.4.8 ignores `nms` on YOLO26 checkpoints. Upgrade to ultralytics>=8.4.225."
        )
    return parsed


def verify_checkpoint_unfused(checkpoint_path: Path) -> bool:
    """Assert a saved Ultralytics .pt checkpoint has not been layer-fused."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for unfused check: {checkpoint_path}")
    from ultralytics import YOLO

    model = YOLO(str(checkpoint_path))
    nn_model = getattr(model, "model", None)
    is_fused_fn = getattr(nn_model, "is_fused", None)
    if not callable(is_fused_fn):
        raise RuntimeError(
            f"Loaded model for {checkpoint_path} lacks a callable model.is_fused() method; "
            "cannot verify D3 checkpoint is unfused."
        )
    if bool(is_fused_fn()):
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} is fused; D3 dual-head weights must remain unfused."
        )
    return True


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


def _local_repo_root() -> Path:
    parents = Path(__file__).resolve().parents
    return parents[3] if len(parents) > 3 else Path.cwd()


def _resolve_repo_root(git_ref: str) -> Path:
    local_repo_root = _local_repo_root()
    if (
        local_repo_root / "src" / "training" / "train_detector.py"
    ).is_file() and not WORKING_DIR.is_dir():
        return local_repo_root
    if not _GIT_SHA_RE.fullmatch(git_ref):
        logger.warning("GIT_REF=%r is not a 40-char commit SHA; pin a SHA for final runs.", git_ref)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
    subprocess.run(["git", "checkout", git_ref], cwd=REPO_DIR, check=True)
    return REPO_DIR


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


def _write_sku110k_yaml(dest_yaml: Path) -> Path:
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
    dest_yaml.parent.mkdir(parents=True, exist_ok=True)
    dest_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return dest_yaml


def _count_non_empty_lines(label_path: Path) -> int:
    with label_path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _find_matching_image(img_dir: Path, stem: str) -> Path | None:
    for ext in _VALID_IMAGE_SUFFIXES:
        candidate = img_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _index_images_by_stem(img_dir: Path) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() in _VALID_IMAGE_SUFFIXES and img_path.is_file():
            by_stem.setdefault(img_path.stem, img_path)
    return by_stem


def _prepare_dense_smoke_data_yaml(
    repo_root: Path,
    base_data_yaml: Path,
    smoke_root: Path,
    *,
    max_images: int = 16,
) -> Path:
    import yaml

    t0 = time.monotonic()
    sys.path.insert(0, str(repo_root))
    from src.training.train_detector import _resolve_split_dirs

    val_img_dir, val_lbl_dir = _resolve_split_dirs(base_data_yaml, "val")
    lbl_candidates: list[tuple[int, str, Path]] = []
    for lbl_path in sorted(val_lbl_dir.iterdir()):
        if lbl_path.suffix.lower() != ".txt" or not lbl_path.is_file():
            continue
        lbl_candidates.append((_count_non_empty_lines(lbl_path), lbl_path.stem, lbl_path))

    # Prefer >300-box dense shelves; (-box_count, stem) ranks densest shelves first deterministically.
    lbl_candidates.sort(key=lambda item: (-item[0], item[1]))

    val_fallback_by_stem: dict[str, Path] | None = None
    matched_val: list[tuple[int, Path, Path]] = []
    target_val_pool = max(1, max_images) + 2
    for box_count, stem, lbl_path in lbl_candidates:
        src_img = _find_matching_image(val_img_dir, stem)
        if src_img is None:
            if val_fallback_by_stem is None:
                val_fallback_by_stem = _index_images_by_stem(val_img_dir)
            src_img = val_fallback_by_stem.get(stem)
        if src_img is None:
            continue
        matched_val.append((box_count, src_img, lbl_path))
        if len(matched_val) >= target_val_pool:
            break

    if not matched_val:
        raise RuntimeError(
            f"No matched SKU-110K validation image/label pairs found in {val_img_dir} and {val_lbl_dir}."
        )

    selected_val = matched_val[:max_images]
    val_items: list[tuple[Path, Path]] = [
        (src_img, src_lbl) for _, src_img, src_lbl in selected_val
    ]
    val_stems = {src_img.stem for src_img, _ in val_items}
    max_boxes = max(box_count for box_count, _, _ in selected_val)
    if max_boxes <= 300:
        logger.warning(
            "No SKU-110K validation images with >300 boxes found (max_boxes=%d); using densest available.",
            max_boxes,
        )

    base_cfg = yaml.safe_load(base_data_yaml.read_text(encoding="utf-8"))
    train_items: list[tuple[Path, Path]] = []

    if isinstance(base_cfg, dict) and "train" in base_cfg:
        try:
            train_img_dir, train_lbl_dir = _resolve_split_dirs(base_data_yaml, "train")
        except FileNotFoundError as exc:
            logger.warning(
                "Train split directory missing (%s); falling back to val-only disjoint smoke split.",
                exc,
            )
        else:
            if train_img_dir != val_img_dir:
                for src_img in sorted(train_img_dir.iterdir()):
                    if src_img.suffix.lower() not in _VALID_IMAGE_SUFFIXES or not src_img.is_file():
                        continue
                    if src_img.stem in val_stems:
                        continue
                    src_lbl = train_lbl_dir / f"{src_img.stem}.txt"
                    if not src_lbl.is_file() or _count_non_empty_lines(src_lbl) <= 0:
                        continue
                    train_items.append((src_img, src_lbl))
                    if len(train_items) >= 2:
                        break

    if not train_items:
        extra_pool = [
            (box_count, src_img, src_lbl)
            for box_count, src_img, src_lbl in matched_val[max_images:]
            if src_img.stem not in val_stems
        ]
        if extra_pool:
            train_items = [(src_img, src_lbl) for _, src_img, src_lbl in extra_pool[:2]]
        else:
            if len(selected_val) < 2:
                raise RuntimeError(
                    "Need at least 2 images to construct disjoint smoke train and val splits."
                )
            train_count = min(2, len(selected_val) - 1)
            train_part = selected_val[-train_count:]
            val_part = selected_val[:-train_count]
            train_items = [(src_img, src_lbl) for _, src_img, src_lbl in train_part]
            val_items = [(src_img, src_lbl) for _, src_img, src_lbl in val_part]
            max_boxes = max(box_count for box_count, _, _ in val_part)

    train_stems = {src_img.stem for src_img, _ in train_items}
    val_stems = {src_img.stem for src_img, _ in val_items}
    if not train_items or not val_items or not train_stems.isdisjoint(val_stems):
        raise RuntimeError("Smoke train and val splits must both be non-empty and disjoint.")

    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    for split in ("train", "val"):
        (smoke_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (smoke_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    for src_img, src_lbl in train_items:
        shutil.copy2(src_img, smoke_root / "images" / "train" / src_img.name)
        shutil.copy2(src_lbl, smoke_root / "labels" / "train" / src_lbl.name)
    for src_img, src_lbl in val_items:
        shutil.copy2(src_img, smoke_root / "images" / "val" / src_img.name)
        shutil.copy2(src_lbl, smoke_root / "labels" / "val" / src_lbl.name)

    smoke_yaml = smoke_root / "smoke_sku110k.yaml"
    smoke_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(smoke_root),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": ["product"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Prepared dense smoke subset: %d train, %d val (max_boxes=%d) in %.1fs",
        len(train_items),
        len(val_items),
        max_boxes,
        time.monotonic() - t0,
    )
    return smoke_yaml


def compare_dual_head_manifests(
    auto_manifest: Any,
    e2e_manifest: Any,
    *,
    unfused_verified: bool,
) -> dict[str, Any]:
    """Validate and summarize D3 nms_auto (max_det=1000) vs end2end_no_nms (300 cap)."""
    by_mode = {m.inference_params.get("nms_mode"): m for m in (auto_manifest, e2e_manifest)}
    resolved_auto = by_mode.get("nms_auto")
    resolved_e2e = by_mode.get("end2end_no_nms")
    if resolved_auto is None or resolved_e2e is None:
        raise RuntimeError(
            "D3 dual-head comparison requires both 'nms_auto' and 'end2end_no_nms' manifests; "
            f"got modes {sorted(str(k) for k in by_mode)!r}."
        )
    auto_manifest = resolved_auto
    e2e_manifest = resolved_e2e

    if auto_manifest.inference_params.get("predict_nms_arg") is not None:
        raise RuntimeError("D3 nms_auto manifest expected predict_nms_arg=None")
    if auto_manifest.inference_params.get("max_det") != 1000:
        raise RuntimeError(
            f"D3 nms_auto expected max_det=1000, got {auto_manifest.inference_params.get('max_det')}"
        )
    if auto_manifest.inference_params.get("max_det_comparable_to_1000") is not True:
        raise RuntimeError("D3 nms_auto expected max_det_comparable_to_1000=True")

    if e2e_manifest.inference_params.get("predict_nms_arg") is not False:
        raise RuntimeError("D3 end2end_no_nms manifest expected predict_nms_arg=False")
    if e2e_manifest.inference_params.get("max_det_comparable_to_1000") is not False:
        raise RuntimeError("D3 end2end_no_nms expected max_det_comparable_to_1000=False")

    auto_max_pred = max((r.pred_count for r in auto_manifest.per_image_counts), default=0)
    e2e_max_pred = max((r.pred_count for r in e2e_manifest.per_image_counts), default=0)
    if e2e_max_pred > 300:
        raise RuntimeError(
            f"end2end_no_nms unexpectedly exceeded 300 predictions: max={e2e_max_pred}"
        )

    return {
        "unfused_verified": unfused_verified,
        "nms_auto": {
            "run_id": auto_manifest.run_id,
            "max_det": auto_manifest.inference_params.get("max_det"),
            "max_pred_count": auto_max_pred,
            "gt_300_observed": auto_max_pred > 300,
            "map50": auto_manifest.headline_metrics.map50,
            "count_mae": auto_manifest.headline_metrics.count.mae,
        },
        "end2end_no_nms": {
            "run_id": e2e_manifest.run_id,
            "max_det": e2e_manifest.inference_params.get("max_det"),
            "max_pred_count": e2e_max_pred,
            "max_det_comparable_to_1000": e2e_manifest.inference_params.get(
                "max_det_comparable_to_1000"
            ),
            "max_det_cap_truncation_images": e2e_manifest.inference_params.get(
                "max_det_cap_truncation_images"
            ),
            "pred_hit_max_det_cap_images": e2e_manifest.inference_params.get(
                "pred_hit_max_det_cap_images"
            ),
            "map50": e2e_manifest.headline_metrics.map50,
            "count_mae": e2e_manifest.headline_metrics.count.mae,
        },
    }


def _build_resolved_config_dict(
    base_config_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {base_config_path}")

    if args.imgsz is not None:
        raw["imgsz"] = int(args.imgsz)
    elif args.smoke_dual_head:
        raw["imgsz"] = 640

    if args.epochs is not None:
        raw["epochs"] = int(args.epochs)
    elif args.smoke_dual_head:
        raw["epochs"] = max(1, int(args.smoke_epochs))

    if args.smoke_dual_head:
        raw["run_id"] = "d3_yolo26s_smoke"
        mlflow_cfg = dict(raw.get("mlflow") or {})
        mlflow_cfg["enabled"] = False
        raw["mlflow"] = mlflow_cfg

    if args.tiling:
        tiling_cfg = dict(raw.get("tiling") or {})
        tiling_cfg["enabled"] = True
        tiling_cfg.setdefault("tile_size", [640, 640])
        tiling_cfg.setdefault("overlap_ratio", 0.2)
        tiling_cfg.setdefault("merge_iou", 0.9)
        raw["tiling"] = tiling_cfg
        raw["run_id"] = f"{raw['run_id']}_tiled"

    nms_override = getattr(args, "nms_modes", None)
    if nms_override is not None:
        ultralytics_cfg = dict(raw.get("ultralytics") or {})
        ultralytics_cfg["nms_modes"] = list(nms_override)
        raw["ultralytics"] = ultralytics_cfg
    elif args.tiling:
        # Static tiling requires cross-tile greedy NMS, which contradicts end2end_no_nms.
        ultralytics_cfg = dict(raw.get("ultralytics") or {})
        ultralytics_cfg["nms_modes"] = ["nms_auto"]
        raw["ultralytics"] = ultralytics_cfg

    return raw


def _render_plots(repo_root: Path, manifest_path: Path, label: str) -> None:
    sys.path.insert(0, str(repo_root))
    from src.evaluation.detection_eval import EvalManifest
    from src.evaluation.plots import plot_count_residuals, plot_goldman_tradeoff

    manifest = EvalManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_goldman_tradeoff(
        manifest.goldman_sweep,
        title=f"D3 YOLO26s ({label}) — Goldman AP vs. Count MAE",
        output_path=OUTPUTS_DIR / f"d3_{label}_goldman_tradeoff.png",
    )
    plot_count_residuals(
        manifest.per_image_counts,
        title=f"D3 YOLO26s ({label}) — Shelf Count Residuals",
        output_path=OUTPUTS_DIR / f"d3_{label}_count_residuals.png",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for D3 YOLO26s dual-head Kaggle launcher."""
    parser = argparse.ArgumentParser(
        prog="train_d3.py",
        description="Experiment D3 (YOLO26s Dual-Head) Kaggle Launcher & Smoke Check.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override path to D3 config YAML (default: configs/d3_yolo26s.yaml).",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Optional YOLO data YAML path (defaults to /kaggle/working/sku110k.yaml).",
    )
    parser.add_argument(
        "--smoke-dual-head",
        action="store_true",
        help="Run fast dual-head verification on dense (>300 GT) SKU-110K val shelves.",
    )
    parser.add_argument(
        "--tiling",
        action="store_true",
        help="Enable static-photo 640x640 tiling ablation during evaluation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate resolved config and print execution plan without GPU or training.",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Optional imgsz override.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epochs override.")
    parser.add_argument("--smoke-epochs", type=int, default=1, help="Epochs for --smoke-dual-head.")
    parser.add_argument(
        "--smoke-max-images",
        type=int,
        default=16,
        help="Max >300-GT validation images in --smoke-dual-head.",
    )
    parser.add_argument(
        "--push-hf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload weights & manifests to private HF Hub (default: True full run, False smoke).",
    )
    parser.add_argument(
        "--strict-splits",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Strictly validate splits.csv counts and label_sha256 (default: True full run, False smoke).",
    )
    parser.add_argument(
        "--nms-modes",
        nargs="+",
        choices=["nms_auto", "end2end_no_nms"],
        default=None,
        help="Optional explicit override for ultralytics.nms_modes.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for train_d3.py."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run D3 training, dual-head smoke verification, or --dry-run."""
    import yaml

    args = parse_args(argv)
    if args.smoke_dual_head and args.push_hf is True:
        raise ValueError("--smoke-dual-head cannot be combined with --push-hf.")
    push_hf = (not args.smoke_dual_head) if args.push_hf is None else bool(args.push_hf)
    if args.smoke_dual_head:
        if args.strict_splits is True:
            logger.info(
                "Skipping strict 588-image splits.csv enforcement for synthetic dense smoke subset "
                "(--smoke-dual-head overrides --strict-splits to strict_splits=False)."
            )
        else:
            logger.info(
                "Skipping strict 588-image splits.csv enforcement for synthetic dense smoke subset "
                "(strict_splits=False)."
            )
        strict_splits = False
    else:
        strict_splits = True if args.strict_splits is None else bool(args.strict_splits)

    if args.dry_run:
        local_repo_root = _local_repo_root()
        repo_root = local_repo_root if (local_repo_root / "src").is_dir() else Path.cwd()
        sys.path.insert(0, str(repo_root))
        from src.training.config import DetectorTrainConfig
        from src.training.train_detector import build_execution_plan

        cfg_path = args.config if args.config is not None else repo_root / DEFAULT_CONFIG_REL
        resolved_dict = _build_resolved_config_dict(cfg_path, args)
        config = DetectorTrainConfig.model_validate(resolved_dict)
        plan = build_execution_plan(
            config,
            data_yaml=args.data_yaml,
            output_dir=RUNS_DIR,
            manifest_out=OUTPUTS_DIR / f"{config.run_id}.json",
            push_hf=push_hf,
            strict_splits=strict_splits,
        )
        plan["smoke_dual_head"] = bool(args.smoke_dual_head)
        plan["requires_ultralytics_min"] = "8.4.225"
        print(json.dumps(plan, indent=2))
        return 0

    git_ref = os.environ.get("GIT_REF", "main").strip() or "main"
    hf_token = _resolve_hf_token() if push_hf else os.environ.get("HF_TOKEN", "").strip()
    repo_root = _resolve_repo_root(git_ref)
    if WORKING_DIR.is_dir():
        _install_runtime_deps()
    assert_ultralytics_dual_head_version()

    sys.path.insert(0, str(repo_root))
    from src.training.config import DetectorTrainConfig
    from src.training.train_detector import get_git_sha, run_training_pipeline

    if push_hf and get_git_sha(repo_dir=repo_root) == "unknown":
        raise RuntimeError(
            f"Cannot push D3 artifacts to HF Hub with git_sha='unknown' (repo_dir={repo_root})."
        )

    cfg_path = args.config if args.config is not None else repo_root / DEFAULT_CONFIG_REL
    resolved_dict = _build_resolved_config_dict(cfg_path, args)
    config = DetectorTrainConfig.model_validate(resolved_dict)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_cfg_path = OUTPUTS_DIR / f"{config.run_id}_resolved_config.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(resolved_dict, sort_keys=False), encoding="utf-8")

    data_yaml = (
        args.data_yaml if args.data_yaml is not None else _write_sku110k_yaml(DATA_YAML_PATH)
    )
    splits_csv_path: Path | None = None
    if args.smoke_dual_head:
        data_yaml = _prepare_dense_smoke_data_yaml(
            repo_root,
            data_yaml,
            WORKING_DIR / "smoke_sku110k",
            max_images=args.smoke_max_images,
        )
    else:
        candidate_base = (
            args.data_yaml.parent
            if args.data_yaml is not None
            else Path(os.environ.get("SKU110K_DIR", "/kaggle/input/sku110k"))
        )
        if (candidate_base / "splits.csv").is_file():
            splits_csv_path = candidate_base / "splits.csv"

    manifest_base = OUTPUTS_DIR / f"{config.run_id}.json"
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    manifests = run_training_pipeline(
        config,
        data_yaml=data_yaml,
        output_dir=RUNS_DIR,
        manifest_out=manifest_base,
        push_hf=push_hf,
        strict_splits=strict_splits,
        splits_csv_path=splits_csv_path,
        repo_dir=repo_root,
        verify_cuda=WORKING_DIR.is_dir(),
    )
    ckpt_path = RUNS_DIR / config.run_id / "weights" / "best.pt"
    if not ckpt_path.is_file():
        ckpt_path = RUNS_DIR / config.run_id / "weights" / "last.pt"
    print(f"[D3] Verifying unfused checkpoint -> {ckpt_path}", flush=True)
    unfused_ok = verify_checkpoint_unfused(ckpt_path)

    if len(manifests) == 2:
        summary = compare_dual_head_manifests(
            manifests[0],
            manifests[1],
            unfused_verified=unfused_ok,
        )
        summary_path = OUTPUTS_DIR / f"{config.run_id}_dual_head_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[D3] Dual-head comparison -> {summary_path}", flush=True)
        logger.info("D3 dual-head comparison -> %s", json.dumps(summary))

    if len(manifests) == 1:
        mode_name = str(manifests[0].inference_params.get("nms_mode") or "nms_auto")
        if manifest_base.is_file():
            print(f"[D3] Rendering evaluation plots ({mode_name}) -> {OUTPUTS_DIR}", flush=True)
            _render_plots(repo_root, manifest_base, mode_name)
        else:
            logger.warning("Expected manifest missing for plotting: %s", manifest_base)
    else:
        for manifest in manifests:
            mode_name = str(manifest.inference_params.get("nms_mode") or "unknown")
            mode_manifest = manifest_base.with_name(f"{manifest_base.stem}_{mode_name}.json")
            if mode_manifest.is_file():
                print(
                    f"[D3] Rendering evaluation plots ({mode_name}) -> {OUTPUTS_DIR}",
                    flush=True,
                )
                _render_plots(repo_root, mode_manifest, mode_name)
            else:
                logger.warning("Expected manifest missing for plotting: %s", mode_manifest)

    print(f"[D3] Training and evaluation complete -> {OUTPUTS_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
