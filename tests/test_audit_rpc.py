"""Unit tests for Experiment R1 — RPC Audit & Train-Only Catalog Prep."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from src.data.audit_rpc import audit_and_prepare_rpc

from tests.conftest import make_synthetic_shelf_bgr, save_synthetic_jpg


def _build_mock_rpc(raw_dir: Path, *, root_level_annotations: bool = False) -> None:
    """Create a synthetic imbalanced RPC COCO dataset across train and val splits."""
    img_root = raw_dir / "images"
    ann_root = raw_dir if root_level_annotations else raw_dir / "annotations"
    ann_root.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": 10, "name": "Cola Can", "supercategory": "drink"},
        {"id": 42, "name": "Biscuit Pack", "supercategory": "snack"},
    ]

    # Train split: 4 instances of class 10 (frequent), 1 instance of class 42 (rare) + 1 invalid OOB
    train_images = []
    train_anns = []
    ann_id = 1
    for img_idx in range(1, 5):
        fname = f"train_{img_idx}.jpg"
        save_synthetic_jpg(
            img_root / "train" / fname,
            make_synthetic_shelf_bgr(160, 120, seed=img_idx),
        )
        train_images.append({"id": img_idx, "file_name": fname, "width": 160, "height": 120})
        train_anns.append(
            {"id": ann_id, "image_id": img_idx, "category_id": 10, "bbox": [10, 10, 40, 50]}
        )
        ann_id += 1

    # Add 1 rare class 42 instance and 1 out-of-bounds box on image 1
    train_anns.append({"id": ann_id, "image_id": 1, "category_id": 42, "bbox": [60, 20, 40, 40]})
    ann_id += 1
    train_anns.append({"id": ann_id, "image_id": 1, "category_id": 42, "bbox": [140, 20, 50, 40]})

    (ann_root / "instances_train2019.json").write_text(
        json.dumps({"images": train_images, "annotations": train_anns, "categories": categories}),
        encoding="utf-8",
    )

    # Val split: MUST NEVER enter processed/recognition/catalog/
    val_fname = "val_checkout_1.jpg"
    save_synthetic_jpg(img_root / "val" / val_fname, make_synthetic_shelf_bgr(160, 120, seed=77))
    val_coco = {
        "images": [{"id": 900, "file_name": val_fname, "width": 160, "height": 120}],
        "annotations": [{"id": 9001, "image_id": 900, "category_id": 42, "bbox": [20, 20, 50, 50]}],
        "categories": categories,
    }
    (ann_root / "instances_val2019.json").write_text(json.dumps(val_coco), encoding="utf-8")


def test_r1_deterministic_mapping_imbalance_weights_and_no_eval_leakage(tmp_path: Path) -> None:
    """Verify deterministic 0..N-1 mapping, inverse-frequency weights, and train-only catalog."""
    raw_dir = tmp_path / "raw" / "rpc"
    processed_dir = tmp_path / "processed" / "recognition"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"

    _build_mock_rpc(raw_dir)

    result = audit_and_prepare_rpc(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        qa_dir=qa_dir,
        seed=42,
    )

    assert result.num_categories == 2
    assert result.train_catalog_crops == 5  # 4 frequent + 1 rare
    assert result.eval_crops_by_split == {"val": 1}
    assert result.invalid_annotations == 1  # out-of-bounds box logged
    assert result.qa_sheets_rendered >= 1

    # Verify deterministic 0..1 mapping & inverse-frequency upweighting of rare class
    with result.catalog_manifest_path.open("r", encoding="utf-8") as fh:
        catalog_rows = list(csv.DictReader(fh))
    assert [int(r["canonical_class_id"]) for r in catalog_rows] == [0, 1]
    assert [int(r["source_category_id"]) for r in catalog_rows] == [10, 42]

    freq_weight = float(catalog_rows[0]["normalized_weight"])
    rare_weight = float(catalog_rows[1]["normalized_weight"])
    assert rare_weight > freq_weight * 3.5  # 4x imbalance -> 4x weight ratio

    # Hard leakage assertion: ZERO val image IDs (900) inside catalog/
    catalog_files = list((processed_dir / "catalog").rglob("*.jpg"))
    assert len(catalog_files) == 5
    assert all("img900" not in p.name for p in catalog_files)

    # Val crop isolated strictly in eval_crops/val/
    eval_files = list((processed_dir / "eval_crops" / "val").rglob("*.jpg"))
    assert len(eval_files) == 1
    assert "img900" in eval_files[0].name


def test_r1_root_level_annotation_json_discovery(tmp_path: Path) -> None:
    """Verify COCO annotation JSONs placed directly under raw_dir are discovered."""
    raw_dir = tmp_path / "raw" / "rpc"
    processed_dir = tmp_path / "processed" / "recognition"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"

    _build_mock_rpc(raw_dir, root_level_annotations=True)
    assert not (raw_dir / "annotations").exists()
    assert (raw_dir / "instances_train2019.json").is_file()
    assert (raw_dir / "instances_val2019.json").is_file()

    result = audit_and_prepare_rpc(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        qa_dir=qa_dir,
        seed=42,
    )

    assert result.num_categories == 2
    assert result.train_catalog_crops == 5
    assert result.eval_crops_by_split == {"val": 1}
    assert result.invalid_annotations == 1


def test_r1_eval_manifest_uses_relative_crop_paths_and_clears_stale_files(tmp_path: Path) -> None:
    """Verify rpc_eval_manifest.csv stores paths relative to processed_dir and clears stale dirs."""
    raw_dir = tmp_path / "raw" / "rpc"
    processed_dir = tmp_path / "processed" / "recognition"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"

    _build_mock_rpc(raw_dir)

    stale_catalog = processed_dir / "catalog" / "999_stale" / "stale.jpg"
    stale_eval = processed_dir / "eval_crops" / "val" / "stale.jpg"
    stale_catalog.parent.mkdir(parents=True, exist_ok=True)
    stale_eval.parent.mkdir(parents=True, exist_ok=True)
    stale_catalog.write_bytes(b"stale")
    stale_eval.write_bytes(b"stale")

    result = audit_and_prepare_rpc(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        qa_dir=qa_dir,
        seed=42,
    )

    assert not stale_catalog.exists()
    assert not stale_eval.exists()

    with result.eval_manifest_path.open("r", encoding="utf-8") as fh:
        eval_rows = list(csv.DictReader(fh))
    assert len(eval_rows) == 1
    crop_rel = eval_rows[0]["crop_path"]
    assert not Path(crop_rel).is_absolute()
    assert crop_rel.startswith("eval_crops/val/")
    assert (processed_dir / crop_rel).is_file()


def test_r1_rejects_val_category_missing_from_train(tmp_path: Path) -> None:
    """Category IDs in val/test not present in train must fail fast with ValueError."""
    raw_dir = tmp_path / "raw" / "rpc"
    processed_dir = tmp_path / "processed" / "recognition"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"

    _build_mock_rpc(raw_dir)
    val_json_path = raw_dir / "annotations" / "instances_val2019.json"
    val_coco = json.loads(val_json_path.read_text(encoding="utf-8"))
    val_coco["categories"].append({"id": 999, "name": "Unseen Val SKU", "supercategory": "snack"})
    val_json_path.write_text(json.dumps(val_coco), encoding="utf-8")

    existing_catalog = processed_dir / "catalog" / "000_existing" / "keep.jpg"
    existing_eval = processed_dir / "eval_crops" / "val" / "keep.jpg"
    existing_catalog.parent.mkdir(parents=True, exist_ok=True)
    existing_eval.parent.mkdir(parents=True, exist_ok=True)
    existing_catalog.write_bytes(b"keep")
    existing_eval.write_bytes(b"keep")

    with pytest.raises(ValueError, match="not present in train split"):
        audit_and_prepare_rpc(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            manifests_dir=manifests_dir,
            reports_dir=reports_dir,
            qa_dir=qa_dir,
            seed=42,
        )

    assert existing_catalog.is_file()
    assert existing_eval.is_file()
