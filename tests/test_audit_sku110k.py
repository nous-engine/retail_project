"""Unit tests for Experiment D1 — SKU-110K Audit & YOLO Converter."""

from __future__ import annotations

import csv
from pathlib import Path

from src.data.audit_sku110k import (
    MAX_ROUNDTRIP_ERROR_PX,
    SKU110K_CANONICAL_CLASS_ID,
    audit_and_convert_sku110k,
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
