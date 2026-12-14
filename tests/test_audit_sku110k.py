"""Unit tests for Experiment D1 — SKU-110K Audit & YOLO Converter."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml
from src.data.audit_sku110k import (
    MAX_ROUNDTRIP_ERROR_PX,
    SKU110K_CANONICAL_CLASS_ID,
    audit_and_convert_sku110k,
    compute_labels_dir_sha256,
    verify_yolo_export,
)
from src.data.audit_sku110k import (
    main as audit_main,
)
from src.training.train_detector import (
    load_dataset_split_from_yaml,
    validate_splits_manifest_entry,
)

from tests.conftest import make_synthetic_shelf_bgr, save_synthetic_jpg


def _build_mock_sku110k(raw_dir: Path) -> None:
    """Create a tiny synthetic SKU-110K mirror with valid, invalid, corrupt & duplicate cases."""
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Identical image placed in both train and val to trigger cross-split duplicate detection
    shared_img = make_synthetic_shelf_bgr(width=200, height=150, seed=1)
    save_synthetic_jpg(img_dir / "train_0.jpg", shared_img)
    save_synthetic_jpg(img_dir / "val_dup.jpg", shared_img)
    save_synthetic_jpg(
        img_dir / "test_0.jpg",
        make_synthetic_shelf_bgr(width=200, height=150, seed=99),
    )

    # Corrupt JPEG in train
    (img_dir / "train_corrupt.jpg").write_bytes(b"not-a-valid-jpeg-stream")

    # Train CSV: 1 valid box, 1 out-of-bounds box, 1 inverted box, 1 corrupt image box
    (ann_dir / "annotations_train.csv").write_text(
        "\n".join(
            [
                "train_0.jpg,10,20,90,110,object,200,150",
                "train_0.jpg,-5,10,50,60,object,200,150",
                "train_0.jpg,80,80,40,90,object,200,150",
                "train_corrupt.jpg,10,10,50,50,object,200,150",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ann_dir / "annotations_val.csv").write_text(
        "val_dup.jpg,15,25,100,120,object,200,150\n",
        encoding="utf-8",
    )
    (ann_dir / "annotations_test.csv").write_text(
        "test_0.jpg,5,5,195,145,object,200,150\n",
        encoding="utf-8",
    )


def test_d1_audit_quarantine_roundtrip_duplicates_and_qa(tmp_path: Path) -> None:
    """Verify end-to-end D1 audit invariants on synthetic SKU-110K fixture."""
    raw_dir = tmp_path / "raw" / "sku110k"
    processed_dir = tmp_path / "processed" / "detector"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"

    _build_mock_sku110k(raw_dir)

    result = audit_and_convert_sku110k(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        qa_dir=qa_dir,
        qa_samples_per_split=20,
        seed=42,
    )

    # Split accounting & official split preservation
    assert result.splits["train"].image_count == 1
    assert result.splits["train"].corrupt_image_count == 1
    assert result.splits["train"].valid_box_count == 1
    assert result.splits["train"].invalid_box_count == 3  # oob + inverted + corrupt img row
    assert result.splits["val"].image_count == 1
    assert result.splits["test"].image_count == 1

    # Round-trip coordinate error <= 1.0 px across all splits
    for summary in result.splits.values():
        assert summary.max_roundtrip_error_px <= MAX_ROUNDTRIP_ERROR_PX
        assert len(summary.split_sha256) == 64

    # 1-class YOLO label (`product = 0`)
    lbl_text = (processed_dir / "labels" / "train" / "train_0.txt").read_text(encoding="utf-8")
    lines = [ln for ln in lbl_text.splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0].startswith(f"{SKU110K_CANONICAL_CLASS_ID} ")

    # Invalid boxes logged to invalid_boxes.csv before clipping
    with result.invalid_boxes_report_path.open("r", encoding="utf-8") as fh:
        invalid_rows = list(csv.DictReader(fh))
    reasons = {r["reason"] for r in invalid_rows}
    assert {"out_of_bounds", "inverted_or_zero_span", "corrupt_jpeg_decode"} <= reasons

    # Cross-split perceptual duplicate flagged in duplicates.csv
    assert result.duplicate_pairs >= 1
    with result.duplicates_report_path.open("r", encoding="utf-8") as fh:
        dup_rows = list(csv.DictReader(fh))
    assert any(r["cross_split"] == "True" for r in dup_rows)

    # QA overlay rendered per split
    assert (qa_dir / "train" / "qa_train_0.jpg").is_file()
    assert (qa_dir / "val" / "qa_val_dup.jpg").is_file()
    assert (qa_dir / "test" / "qa_test_0.jpg").is_file()


def test_d1_source_class_clipping_quarantine_and_label_sha(tmp_path: Path) -> None:
    """Verify source_class validation, clipped_box_count, all-invalid quarantine, and label SHA."""
    raw_dir = tmp_path / "raw" / "sku110k"
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    save_synthetic_jpg(img_dir / "img_good.jpg", make_synthetic_shelf_bgr(200, 150, seed=10))
    save_synthetic_jpg(img_dir / "img_all_bad.jpg", make_synthetic_shelf_bgr(200, 150, seed=20))

    # img_good has: 1 'product' valid box, 1 OOB clippable 'object' box, 1 unexpected source_class
    # img_all_bad has: 1 inverted box only -> all rows invalid -> quarantined, no empty .txt
    (ann_dir / "annotations_train.csv").write_text(
        "\n".join(
            [
                "img_good.jpg,10,10,80,80,product,200,150",
                "img_good.jpg,-10,20,60,90,object,200,150",
                "img_good.jpg,20,20,70,70,person,200,150",
                "img_all_bad.jpg,90,90,30,100,object,200,150",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    processed_a = tmp_path / "proc_a"
    res_a = audit_and_convert_sku110k(
        raw_dir=raw_dir,
        processed_dir=processed_a,
        manifests_dir=tmp_path / "man_a",
        reports_dir=tmp_path / "rep_a",
        qa_dir=tmp_path / "qa_a",
        splits=("train",),
        allow_clip_oob=True,
        qa_samples_per_split=5,
    )

    train_sum = res_a.splits["train"]
    assert train_sum.image_count == 1
    assert train_sum.valid_box_count == 2  # valid 'product' + clipped 'object'
    assert train_sum.clipped_box_count == 1
    assert (
        train_sum.invalid_box_count == 2
    )  # 'person' source_class + inverted box (no double-count)

    # Quarantined image must not emit an image or empty .txt label
    assert (processed_a / "labels" / "train" / "img_good.txt").is_file()
    assert not (processed_a / "labels" / "train" / "img_all_bad.txt").exists()
    assert not (processed_a / "images" / "train" / "img_all_bad.jpg").exists()

    with res_a.quarantined_images_report_path.open("r", encoding="utf-8") as fh:
        q_rows = list(csv.DictReader(fh))
    assert any(
        r["image_name"] == "img_all_bad.jpg" and r["reason"] == "all_boxes_invalid" for r in q_rows
    )

    with res_a.invalid_boxes_report_path.open("r", encoding="utf-8") as fh:
        inv_rows = list(csv.DictReader(fh))
    assert any(
        r["reason"] == "invalid_source_class" and r["action"] == "quarantined" for r in inv_rows
    )

    # Disabling OOB clipping changes generated .txt label content -> split_sha256 must change
    res_b = audit_and_convert_sku110k(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "proc_b",
        manifests_dir=tmp_path / "man_b",
        reports_dir=tmp_path / "rep_b",
        qa_dir=tmp_path / "qa_b",
        splits=("train",),
        allow_clip_oob=False,
        qa_samples_per_split=5,
    )
    assert res_b.splits["train"].clipped_box_count == 0
    assert res_b.splits["train"].split_sha256 != train_sum.split_sha256


def test_d1_quarantined_image_still_checked_for_cross_split_duplicates(tmp_path: Path) -> None:
    """Verify images quarantined for all-invalid boxes are still dHash-checked across splits."""
    raw_dir = tmp_path / "raw" / "sku110k"
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    shared_img = make_synthetic_shelf_bgr(width=200, height=150, seed=7)
    save_synthetic_jpg(img_dir / "train_quarantined.jpg", shared_img)
    save_synthetic_jpg(img_dir / "val_valid.jpg", shared_img)

    # Train image has only invalid boxes -> quarantined, but must still appear in duplicates.csv
    (ann_dir / "annotations_train.csv").write_text(
        "train_quarantined.jpg,90,90,30,100,object,200,150\n",
        encoding="utf-8",
    )
    (ann_dir / "annotations_val.csv").write_text(
        "val_valid.jpg,10,10,100,100,object,200,150\n",
        encoding="utf-8",
    )

    result = audit_and_convert_sku110k(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "processed",
        manifests_dir=tmp_path / "manifests",
        reports_dir=tmp_path / "reports",
        qa_dir=tmp_path / "qa",
        splits=("train", "val"),
        qa_samples_per_split=5,
    )

    assert result.splits["train"].image_count == 0
    assert result.duplicate_pairs >= 1
    with result.duplicates_report_path.open("r", encoding="utf-8") as fh:
        dup_rows = list(csv.DictReader(fh))
    assert any(
        r["cross_split"] == "True"
        and {r["image_a"], r["image_b"]} == {"train_quarantined.jpg", "val_valid.jpg"}
        for r in dup_rows
    )


def test_splits_csv_label_sha_export_yolo_and_validator_failures(tmp_path: Path) -> None:
    """Verify upgraded splits.csv, --export-yolo-dir layout, and strict validator checks."""
    raw_dir = tmp_path / "raw" / "sku110k"
    processed_dir = tmp_path / "processed" / "detector"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"
    export_dir = tmp_path / "kaggle_export"

    _build_mock_sku110k(raw_dir)

    rc = audit_main(
        [
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
            "--manifests-dir",
            str(manifests_dir),
            "--reports-dir",
            str(reports_dir),
            "--qa-dir",
            str(qa_dir),
            "--qa-samples",
            "5",
            "--allow-clip-oob",
            "--export-yolo-dir",
            str(export_dir),
        ]
    )
    assert rc == 0

    # Exported Kaggle YOLO directory layout & relocatable sku110k.yaml (path omitted)
    data_yaml = export_dir / "sku110k.yaml"
    assert data_yaml.is_file()
    yaml_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert "path" not in yaml_cfg
    assert yaml_cfg == {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["product"],
    }

    # Quarantined corrupt JPEG is excluded from export
    assert (export_dir / "images" / "train" / "train_0.jpg").is_file()
    assert not (export_dir / "images" / "train" / "train_corrupt.jpg").exists()
    assert not (export_dir / "labels" / "train" / "train_corrupt.txt").exists()

    # splits.csv carries clipped_box_count and deterministic 64-char label_sha256
    exported_splits = export_dir / "splits.csv"
    with exported_splits.open("r", encoding="utf-8") as fh:
        rows = {r["split"]: r for r in csv.DictReader(fh)}
    assert int(rows["train"]["clipped_box_count"]) == 1
    assert int(rows["train"]["valid_box_count"]) == 2
    assert len(rows["train"]["label_sha256"]) == 64
    assert rows["train"]["label_sha256"] == compute_labels_dir_sha256(
        export_dir / "labels" / "train"
    )

    verified = verify_yolo_export(export_dir)
    assert verified["train"]["image_count"] == 1
    assert verified["train"]["valid_box_count"] == 2
    assert verified["train"]["clipped_box_count"] == 1

    train_gts, _ = load_dataset_split_from_yaml(data_yaml, "train")
    assert (
        validate_splits_manifest_entry(
            data_yaml,
            train_gts,
            split="train",
            splits_csv_path=exported_splits,
        )
        == rows["train"]["split_sha256"]
    )

    # Tampered box count fails both verify_yolo_export and validate_splits_manifest_entry
    with exported_splits.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        all_rows = list(reader)
    tampered_box_rows = [
        {**r, "valid_box_count": "99"} if r["split"] == "train" else r for r in all_rows
    ]
    tampered_box_csv = tmp_path / "tampered_box_splits.csv"
    with tampered_box_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tampered_box_rows)
    with pytest.raises(ValueError, match="valid_box_count mismatch"):
        validate_splits_manifest_entry(
            data_yaml,
            train_gts,
            split="train",
            splits_csv_path=tampered_box_csv,
        )

    # Tampered label_sha256 fails both validators
    tampered_sha_csv = tmp_path / "tampered_sha_splits.csv"
    tampered_sha_csv.write_text(
        exported_splits.read_text(encoding="utf-8").replace(
            rows["train"]["label_sha256"], "f" * 64
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="label_sha256 mismatch"):
        validate_splits_manifest_entry(
            data_yaml,
            train_gts,
            split="train",
            splits_csv_path=tampered_sha_csv,
        )

    exported_splits.write_text(
        tampered_sha_csv.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="label_sha256 mismatch"):
        verify_yolo_export(export_dir)

    # Missing/empty label_sha256 fails clearly stating the manifest must be regenerated
    missing_lbl_sha_rows = [
        {**r, "label_sha256": ""} if r["split"] == "train" else r for r in all_rows
    ]
    with exported_splits.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(missing_lbl_sha_rows)
    with pytest.raises(ValueError, match="predates label_sha256"):
        verify_yolo_export(export_dir)


def test_d1_audit_purges_stale_files_on_rerun(tmp_path: Path) -> None:
    """Re-running audit_and_convert_sku110k purges stale processed files before writing."""
    raw_dir = tmp_path / "raw" / "sku110k"
    processed_dir = tmp_path / "processed" / "detector"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    qa_dir = tmp_path / "qa"
    export_dir = tmp_path / "kaggle_export"

    _build_mock_sku110k(raw_dir)
    stale_lbl = processed_dir / "labels" / "train" / "stale_orphan.txt"
    stale_img = processed_dir / "images" / "train" / "stale_orphan.jpg"
    stale_lbl.parent.mkdir(parents=True, exist_ok=True)
    stale_img.parent.mkdir(parents=True, exist_ok=True)
    stale_lbl.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    stale_img.write_bytes(b"stale")

    audit_and_convert_sku110k(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        qa_dir=qa_dir,
        qa_samples_per_split=5,
        export_yolo_dir=export_dir,
    )

    assert not stale_lbl.exists()
    assert not stale_img.exists()
    assert not (export_dir / "labels" / "train" / "stale_orphan.txt").exists()
    verified = verify_yolo_export(export_dir)
    assert verified["train"]["image_count"] == 1


def test_d1_refuses_overlapping_processed_dir_filters_non_images_and_rejects_zero_wh(
    tmp_path: Path,
) -> None:
    """audit_and_convert_sku110k refuses processed_dir inside raw_dir; export filters non-images and verify rejects zero w/h."""
    from src.data.audit_sku110k import export_yolo_dataset

    raw_dir = tmp_path / "raw" / "sku110k"
    _build_mock_sku110k(raw_dir)

    with pytest.raises(ValueError, match="raw_dir"):
        audit_and_convert_sku110k(
            raw_dir=raw_dir,
            processed_dir=raw_dir / "processed",
            manifests_dir=tmp_path / "manifests",
            reports_dir=tmp_path / "reports",
            qa_dir=tmp_path / "qa",
        )

    processed_dir = tmp_path / "processed" / "detector"
    manifests_dir = tmp_path / "manifests"
    result = audit_and_convert_sku110k(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        reports_dir=tmp_path / "reports",
        qa_dir=tmp_path / "qa",
        qa_samples_per_split=1,
    )

    # Non-image stray file in processed_dir/images/train is skipped by export_yolo_dataset
    (processed_dir / "images" / "train" / ".DS_Store").write_bytes(b"junk")
    export_dir = tmp_path / "export_clean"
    export_yolo_dataset(processed_dir, result.splits_manifest_path, export_dir)
    assert not (export_dir / "images" / "train" / ".DS_Store").exists()

    # Exporting over processed_dir itself refuses to delete source
    with pytest.raises(ValueError, match="overlaps protected source"):
        export_yolo_dataset(processed_dir, result.splits_manifest_path, processed_dir)

    # Zero width/height in exported label fails verify_yolo_export
    lbl_file = export_dir / "labels" / "train" / "train_0.txt"
    lbl_file.write_text("0 0.500000 0.500000 0.000000 0.500000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-positive YOLO width/height"):
        verify_yolo_export(export_dir)
