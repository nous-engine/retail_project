"""Experiment D1 — SKU-110K Annotation Audit & 1-Class YOLO Converter.

Enforces strict Team 29 v8 dataset hygiene:
1. Decodes every image to catch and quarantine corrupt/missing JPEGs.
2. Validates bounding boxes (`0 <= x1 < x2 <= W`, `0 <= y1 < y2 <= H`, non-zero area)
   and logs anomalies to `data/reports/invalid_boxes.csv` BEFORE any clipping.
3. Preserves official store-isolated splits (`train`, `val`, `test`) without re-splitting.
4. Converts validated boxes to 1-class YOLO format (`product = 0`) with an automated
   `<= 1.0 px` round-trip coordinate reconstruction assertion.
5. Runs cross-split 64-bit perceptual hashing (dHash) to `data/reports/duplicates.csv`.
6. Writes deterministic SHA-256 split checksums to `data/manifests/splits.csv`.
7. Renders 20+ visual QA overlay images per split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import math
import os
import random
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

SKU110K_CANONICAL_CLASS_ID = 0
SKU110K_CANONICAL_CLASS_NAME = "product"
ALLOWED_SOURCE_CLASSES: frozenset[str] = frozenset({"object", "product"})
OFFICIAL_SPLITS: tuple[str, ...] = ("train", "val", "test")
MAX_ROUNDTRIP_ERROR_PX = 1.0
_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


@dataclass(frozen=True, slots=True)
class RawSkuBox:
    """Single row parsed from a SKU-110K CSV annotation file."""

    image_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    source_class: str
    csv_width: int | None
    csv_height: int | None
    row_index: int


@dataclass(frozen=True, slots=True)
class ValidatedBox:
    """Validated xyxy pixel box bound to decoded image dimensions."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class SplitAuditSummary:
    """Per-split D1 audit metrics written to data/manifests/splits.csv."""

    split: str
    image_count: int
    valid_box_count: int
    invalid_box_count: int
    clipped_box_count: int
    corrupt_image_count: int
    max_roundtrip_error_px: float
    label_sha256: str
    split_sha256: str
    qa_images_rendered: int


@dataclass(frozen=True, slots=True)
class D1AuditResult:
    """Aggregate return object for Experiment D1."""

    splits: dict[str, SplitAuditSummary]
    duplicate_pairs: int
    splits_manifest_path: Path
    invalid_boxes_report_path: Path
    quarantined_images_report_path: Path
    duplicates_report_path: Path


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_label_text_sha256(text: str) -> str:
    """Return deterministic SHA-256 hex digest of canonical UTF-8 YOLO label text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    canonical = ("\n".join(lines) + "\n") if lines else ""
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_split_label_sha256(label_hashes: Sequence[tuple[str, str]]) -> str:
    """Compute deterministic split-level SHA-256 over sorted (label_filename, label_sha256)."""
    digest = hashlib.sha256()
    for fname, lbl_sha in sorted(label_hashes):
        digest.update(f"{fname}:{lbl_sha}\n".encode())
    return digest.hexdigest()


def compute_labels_dir_sha256(labels_dir: Path) -> str:
    """Compute deterministic split-level SHA-256 directly from a YOLO labels directory."""
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    hashes: list[tuple[str, str]] = []
    for txt_path in sorted(labels_dir.glob("*.txt"), key=lambda p: p.name):
        lbl_sha = compute_label_text_sha256(txt_path.read_text(encoding="utf-8"))
        hashes.append((txt_path.name, lbl_sha))
    return compute_split_label_sha256(hashes)


def compute_dhash64(image_bgr: NDArray[np.uint8]) -> int:
    """Compute a 64-bit horizontal difference hash (dHash) using OpenCV/NumPy."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance64(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (hash_a ^ hash_b).bit_count()


def xyxy_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert absolute pixel xyxy box to clamped normalized YOLO (xc, yc, w, h)."""
    xc = min(1.0, max(0.0, ((x1 + x2) / 2.0) / float(width)))
    yc = min(1.0, max(0.0, ((y1 + y2) / 2.0) / float(height)))
    bw = min(1.0, max(0.0, (x2 - x1) / float(width)))
    bh = min(1.0, max(0.0, (y2 - y1) / float(height)))
    return xc, yc, bw, bh


def yolo_to_xyxy(
    xc: float,
    yc: float,
    bw: float,
    bh: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Reconstruct absolute pixel xyxy coordinates from normalized YOLO values."""
    abs_xc = xc * float(width)
    abs_yc = yc * float(height)
    abs_w = bw * float(width)
    abs_h = bh * float(height)
    return (
        abs_xc - abs_w / 2.0,
        abs_yc - abs_h / 2.0,
        abs_xc + abs_w / 2.0,
        abs_yc + abs_h / 2.0,
    )


def format_and_verify_yolo_line(
    box: ValidatedBox,
    width: int,
    height: int,
    max_error_px: float = MAX_ROUNDTRIP_ERROR_PX,
) -> tuple[str, float]:
    """Format a 1-class YOLO label line and assert <= max_error_px round-trip error."""
    xc, yc, bw, bh = xyxy_to_yolo(box.x1, box.y1, box.x2, box.y2, width, height)
    line = f"{SKU110K_CANONICAL_CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
    parts = line.split()
    rx1, ry1, rx2, ry2 = yolo_to_xyxy(
        float(parts[1]),
        float(parts[2]),
        float(parts[3]),
        float(parts[4]),
        width,
        height,
    )
    err_px = max(
        abs(box.x1 - rx1),
        abs(box.y1 - ry1),
        abs(box.x2 - rx2),
        abs(box.y2 - ry2),
    )
    if err_px > max_error_px:
        raise AssertionError(
            f"YOLO round-trip error {err_px:.4f} px exceeds {max_error_px:.4f} px "
            f"for box={box} on ({width}x{height})"
        )
    return line, err_px


def parse_sku110k_csv(csv_path: Path) -> list[RawSkuBox]:
    """Parse standard SKU-110K CSV (with or without header row)."""
    rows: list[RawSkuBox] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for idx, parts in enumerate(reader, start=1):
            if not parts or all(not c.strip() for c in parts):
                continue
            # Detect optional header row
            if idx == 1 and parts[0].strip().lower() in {"image_name", "filename", "image"}:
                continue
            if len(parts) < 6:
                raise ValueError(f"Malformed SKU-110K row {idx} in {csv_path}: {parts}")
            image_name = parts[0].strip()
            try:
                x1 = float(parts[1])
                y1 = float(parts[2])
                x2 = float(parts[3])
                y2 = float(parts[4])
            except ValueError:
                x1 = float("nan")
                y1 = float("nan")
                x2 = float("nan")
                y2 = float("nan")
            source_class = parts[5].strip()
            csv_w = _safe_int(parts[6]) if len(parts) > 6 else None
            csv_h = _safe_int(parts[7]) if len(parts) > 7 else None
            rows.append(
                RawSkuBox(
                    image_name=image_name,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    source_class=source_class,
                    csv_width=csv_w,
                    csv_height=csv_h,
                    row_index=idx,
                )
            )
    return rows


def _safe_int(raw: str) -> int | None:
    try:
        return int(round(float(raw.strip())))
    except ValueError:
        return None


def validate_box(
    box: RawSkuBox,
    width: int,
    height: int,
    min_area_px: float = 1.0,
    allow_clip_oob: bool = False,
) -> tuple[ValidatedBox | None, str | None, str]:
    """Validate a raw box against decoded image dimensions.

    Returns (validated_box_or_none, reason_or_none, action_taken).
    Anomalies are ALWAYS reported BEFORE any optional clipping.
    """
    if box.source_class not in ALLOWED_SOURCE_CLASSES:
        return None, "invalid_source_class", "quarantined"

    coords = (box.x1, box.y1, box.x2, box.y2)
    if not all(math.isfinite(v) for v in coords):
        return None, "non_finite_coordinates", "quarantined"

    if box.x2 <= box.x1 or box.y2 <= box.y1:
        return None, "inverted_or_zero_span", "quarantined"

    out_of_bounds = box.x1 < 0.0 or box.y1 < 0.0 or box.x2 > float(width) or box.y2 > float(height)
    if out_of_bounds:
        if not allow_clip_oob:
            return None, "out_of_bounds", "quarantined"
        cx1 = max(0.0, min(float(width), box.x1))
        cy1 = max(0.0, min(float(height), box.y1))
        cx2 = max(0.0, min(float(width), box.x2))
        cy2 = max(0.0, min(float(height), box.y2))
        if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < min_area_px:
            return None, "out_of_bounds_empty_after_clip", "quarantined"
        return ValidatedBox(cx1, cy1, cx2, cy2), "out_of_bounds", "clipped"

    area = (box.x2 - box.x1) * (box.y2 - box.y1)
    if area < min_area_px:
        return None, "below_min_area", "quarantined"

    return ValidatedBox(box.x1, box.y1, box.x2, box.y2), None, "accepted"


def _render_qa_overlay(
    image_bgr: NDArray[np.uint8],
    boxes: list[ValidatedBox],
    split: str,
    image_name: str,
    out_path: Path,
) -> None:
    """Draw validated green boxes and a count banner for visual QA inspection."""
    canvas = image_bgr.copy()
    for b in boxes:
        cv2.rectangle(
            canvas,
            (int(round(b.x1)), int(round(b.y1))),
            (int(round(b.x2)), int(round(b.y2))),
            (0, 220, 0),
            2,
        )
    banner = f"D1 QA | {split} | {image_name} | boxes={len(boxes)}"
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 680), 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _safe_rmtree(
    target: Path,
    *,
    source_roots: Sequence[Path],
    protected_exact: Sequence[Path] = (),
) -> None:
    """Safely remove target directory after verifying it never overlaps protected/source dirs."""
    resolved_target = target.resolve()
    if resolved_target == Path("/"):
        raise ValueError(f"Refusing to delete filesystem root: {target}")
    for protected in protected_exact:
        resolved_protected = protected.resolve()
        if resolved_target == resolved_protected:
            raise ValueError(
                f"Refusing to delete protected directory {resolved_target} "
                f"(matches {resolved_protected})."
            )
    for source in source_roots:
        resolved_source = source.resolve()
        if (
            resolved_target == resolved_source
            or resolved_target.is_relative_to(resolved_source)
            or resolved_source.is_relative_to(resolved_target)
        ):
            raise ValueError(
                f"Refusing to delete {resolved_target}: overlaps protected source directory "
                f"{resolved_source}."
            )
    if target.exists():
        shutil.rmtree(target)


def _link_or_copy(src: Path, dst: Path, use_symlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlink:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def _hardlink_or_copy(src: Path, dst: Path, prefer_hardlink: bool = True) -> None:
    """Create a hardlink (resolving symlinks) or fall back to shutil.copy2 across filesystems."""
    resolved_src = src.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if prefer_hardlink:
        try:
            os.link(resolved_src, dst)
            return
        except OSError:
            pass
    shutil.copy2(resolved_src, dst)


def audit_and_convert_sku110k(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    reports_dir: Path,
    qa_dir: Path,
    splits: tuple[str, ...] = OFFICIAL_SPLITS,
    min_area_px: float = 1.0,
    allow_clip_oob: bool = False,
    duplicate_hamming_threshold: int = 4,
    qa_samples_per_split: int = 20,
    seed: int = 42,
    symlink_images: bool = False,
    export_yolo_dir: Path | None = None,
    hardlink_export: bool = True,
) -> D1AuditResult:
    """Execute full Experiment D1 audit, conversion, hashing, and QA rendering."""
    resolved_raw = raw_dir.resolve()
    resolved_processed = processed_dir.resolve()
    if resolved_processed == resolved_raw or resolved_processed.is_relative_to(resolved_raw):
        raise ValueError(
            f"processed_dir ({resolved_processed}) must not resolve equal to or inside "
            f"raw_dir ({resolved_raw})."
        )
    images_root = raw_dir / "images"
    ann_root = raw_dir / "annotations"

    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    invalid_box_records: list[dict[str, object]] = []
    quarantined_image_records: list[dict[str, object]] = []
    hashed_images: list[tuple[str, str, int]] = []  # (split, image_name, dhash64)
    split_summaries: dict[str, SplitAuditSummary] = {}

    rng = random.Random(seed)

    for split in splits:
        csv_path = ann_root / f"annotations_{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing SKU-110K annotation file: {csv_path}")

        raw_rows = parse_sku110k_csv(csv_path)
        by_image: dict[str, list[RawSkuBox]] = defaultdict(list)
        for row in raw_rows:
            by_image[row.image_name].append(row)

        out_img_dir = processed_dir / "images" / split
        out_lbl_dir = processed_dir / "labels" / split
        _safe_rmtree(out_img_dir, source_roots=(raw_dir,), protected_exact=(processed_dir,))
        _safe_rmtree(out_lbl_dir, source_roots=(raw_dir,), protected_exact=(processed_dir,))
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        valid_images_for_qa: list[tuple[str, Path, list[ValidatedBox]]] = []
        split_file_hashes: list[tuple[str, str, str]] = []
        split_label_hashes: list[tuple[str, str]] = []
        valid_box_count = 0
        invalid_box_count = 0
        clipped_box_count = 0
        corrupt_image_count = 0
        max_err_px = 0.0

        for image_name in sorted(by_image.keys()):
            img_path = images_root / image_name
            boxes_for_img = by_image[image_name]

            if not img_path.is_file() or img_path.stat().st_size == 0:
                corrupt_image_count += 1
                img_reason = "missing_image" if not img_path.is_file() else "empty_image_file"
                quarantined_image_records.append(
                    {"split": split, "image_name": image_name, "reason": img_reason}
                )
                for b in boxes_for_img:
                    invalid_box_count += 1
                    invalid_box_records.append(
                        {
                            "split": split,
                            "image_name": image_name,
                            "row_index": b.row_index,
                            "x1": b.x1,
                            "y1": b.y1,
                            "x2": b.x2,
                            "y2": b.y2,
                            "decoded_width": 0,
                            "decoded_height": 0,
                            "reason": img_reason,
                            "action": "quarantined",
                        }
                    )
                continue

            decoded = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if decoded is None or decoded.size == 0:
                corrupt_image_count += 1
                quarantined_image_records.append(
                    {"split": split, "image_name": image_name, "reason": "corrupt_jpeg_decode"}
                )
                for b in boxes_for_img:
                    invalid_box_count += 1
                    invalid_box_records.append(
                        {
                            "split": split,
                            "image_name": image_name,
                            "row_index": b.row_index,
                            "x1": b.x1,
                            "y1": b.y1,
                            "x2": b.x2,
                            "y2": b.y2,
                            "decoded_width": 0,
                            "decoded_height": 0,
                            "reason": "corrupt_jpeg_decode",
                            "action": "quarantined",
                        }
                    )
                continue

            dec_h, dec_w = decoded.shape[:2]
            validated_boxes: list[ValidatedBox] = []
            yolo_lines: list[str] = []

            for b in boxes_for_img:
                if (
                    b.csv_width is not None
                    and b.csv_height is not None
                    and (b.csv_width != dec_w or b.csv_height != dec_h)
                ):
                    invalid_box_records.append(
                        {
                            "split": split,
                            "image_name": image_name,
                            "row_index": b.row_index,
                            "x1": b.x1,
                            "y1": b.y1,
                            "x2": b.x2,
                            "y2": b.y2,
                            "decoded_width": dec_w,
                            "decoded_height": dec_h,
                            "reason": f"metadata_dim_mismatch({b.csv_width}x{b.csv_height})",
                            "action": "logged_using_decoded_dims",
                        }
                    )

                vbox, reason, action = validate_box(
                    b,
                    width=dec_w,
                    height=dec_h,
                    min_area_px=min_area_px,
                    allow_clip_oob=allow_clip_oob,
                )
                if reason is not None:
                    if action == "clipped":
                        clipped_box_count += 1
                    else:
                        invalid_box_count += 1
                    invalid_box_records.append(
                        {
                            "split": split,
                            "image_name": image_name,
                            "row_index": b.row_index,
                            "x1": b.x1,
                            "y1": b.y1,
                            "x2": b.x2,
                            "y2": b.y2,
                            "decoded_width": dec_w,
                            "decoded_height": dec_h,
                            "reason": reason,
                            "action": action,
                        }
                    )

                if vbox is not None:
                    line, err_px = format_and_verify_yolo_line(vbox, dec_w, dec_h)
                    max_err_px = max(max_err_px, err_px)
                    yolo_lines.append(line)
                    validated_boxes.append(vbox)
                    valid_box_count += 1

            hashed_images.append(
                (split, image_name, compute_dhash64(np.asarray(decoded, dtype=np.uint8)))
            )

            label_stem = Path(image_name).stem
            out_img_path = out_img_dir / image_name
            out_lbl_path = out_lbl_dir / f"{label_stem}.txt"
            if not yolo_lines:
                quarantined_image_records.append(
                    {"split": split, "image_name": image_name, "reason": "all_boxes_invalid"}
                )
                out_img_path.unlink(missing_ok=True)
                out_lbl_path.unlink(missing_ok=True)
                (qa_dir / split / f"qa_{label_stem}.jpg").unlink(missing_ok=True)
                continue

            _link_or_copy(img_path, out_img_path, use_symlink=symlink_images)
            label_text = "\n".join(yolo_lines) + "\n"
            out_lbl_path.write_text(label_text, encoding="utf-8")
            file_sha = compute_file_sha256(img_path)
            label_sha = compute_label_text_sha256(label_text)
            split_file_hashes.append((image_name, file_sha, label_sha))
            split_label_hashes.append((f"{label_stem}.txt", label_sha))
            valid_images_for_qa.append((image_name, img_path, validated_boxes))

        # Deterministic SHA-256 over sorted (filename, image_sha256, label_sha256) tuples
        split_digest = hashlib.sha256()
        for fname, img_sha, lbl_sha in sorted(split_file_hashes):
            split_digest.update(f"{fname}:{img_sha}:{lbl_sha}\n".encode())
        split_sha256 = split_digest.hexdigest()
        label_sha256 = compute_split_label_sha256(split_label_hashes)

        # Render visual QA overlays (>=20 per split when available)
        sample_count = min(qa_samples_per_split, len(valid_images_for_qa))
        sampled_qa = rng.sample(valid_images_for_qa, k=sample_count) if sample_count > 0 else []
        for img_name, img_path, vboxes in sampled_qa:
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                _render_qa_overlay(
                    np.asarray(img_bgr, dtype=np.uint8),
                    vboxes,
                    split=split,
                    image_name=img_name,
                    out_path=qa_dir / split / f"qa_{Path(img_name).stem}.jpg",
                )

        split_summaries[split] = SplitAuditSummary(
            split=split,
            image_count=len(split_file_hashes),
            valid_box_count=valid_box_count,
            invalid_box_count=invalid_box_count,
            clipped_box_count=clipped_box_count,
            corrupt_image_count=corrupt_image_count,
            max_roundtrip_error_px=max_err_px,
            label_sha256=label_sha256,
            split_sha256=split_sha256,
            qa_images_rendered=len(sampled_qa),
        )

    # Cross-split and within-split perceptual duplicate detection
    duplicate_records: list[dict[str, object]] = []
    n_imgs = len(hashed_images)
    for i in range(n_imgs):
        split_a, name_a, hash_a = hashed_images[i]
        for j in range(i + 1, n_imgs):
            split_b, name_b, hash_b = hashed_images[j]
            dist = hamming_distance64(hash_a, hash_b)
            if dist <= duplicate_hamming_threshold:
                duplicate_records.append(
                    {
                        "split_a": split_a,
                        "image_a": name_a,
                        "split_b": split_b,
                        "image_b": name_b,
                        "cross_split": split_a != split_b,
                        "hamming_distance": dist,
                        "dhash_a": f"{hash_a:016x}",
                        "dhash_b": f"{hash_b:016x}",
                    }
                )

    # Persist reports and split manifest
    invalid_boxes_path = reports_dir / "invalid_boxes.csv"
    _write_csv(
        invalid_boxes_path,
        fieldnames=[
            "split",
            "image_name",
            "row_index",
            "x1",
            "y1",
            "x2",
            "y2",
            "decoded_width",
            "decoded_height",
            "reason",
            "action",
        ],
        rows=invalid_box_records,
    )

    quarantined_path = reports_dir / "quarantined_images.csv"
    _write_csv(
        quarantined_path,
        fieldnames=["split", "image_name", "reason"],
        rows=quarantined_image_records,
    )

    duplicates_path = reports_dir / "duplicates.csv"
    _write_csv(
        duplicates_path,
        fieldnames=[
            "split_a",
            "image_a",
            "split_b",
            "image_b",
            "cross_split",
            "hamming_distance",
            "dhash_a",
            "dhash_b",
        ],
        rows=duplicate_records,
    )

    created_at = datetime.now(UTC).isoformat()
    splits_manifest_path = manifests_dir / "splits.csv"
    _write_csv(
        splits_manifest_path,
        fieldnames=[
            "dataset",
            "split",
            "canonical_class_id",
            "canonical_class_name",
            "image_count",
            "valid_box_count",
            "invalid_box_count",
            "clipped_box_count",
            "corrupt_image_count",
            "max_roundtrip_error_px",
            "label_sha256",
            "split_sha256",
            "created_at_utc",
        ],
        rows=[
            {
                "dataset": "sku110k",
                "split": s.split,
                "canonical_class_id": SKU110K_CANONICAL_CLASS_ID,
                "canonical_class_name": SKU110K_CANONICAL_CLASS_NAME,
                "image_count": s.image_count,
                "valid_box_count": s.valid_box_count,
                "invalid_box_count": s.invalid_box_count,
                "clipped_box_count": s.clipped_box_count,
                "corrupt_image_count": s.corrupt_image_count,
                "max_roundtrip_error_px": f"{s.max_roundtrip_error_px:.6f}",
                "label_sha256": s.label_sha256,
                "split_sha256": s.split_sha256,
                "created_at_utc": created_at,
            }
            for s in split_summaries.values()
        ],
    )

    if export_yolo_dir is not None:
        export_yolo_dataset(
            processed_dir=processed_dir,
            splits_csv_path=splits_manifest_path,
            export_dir=export_yolo_dir,
            splits=splits,
            hardlink_images=hardlink_export,
        )

    return D1AuditResult(
        splits=split_summaries,
        duplicate_pairs=len(duplicate_records),
        splits_manifest_path=splits_manifest_path,
        invalid_boxes_report_path=invalid_boxes_path,
        quarantined_images_report_path=quarantined_path,
        duplicates_report_path=duplicates_path,
    )


def export_yolo_dataset(
    processed_dir: Path,
    splits_csv_path: Path,
    export_dir: Path,
    *,
    splits: tuple[str, ...] = OFFICIAL_SPLITS,
    hardlink_images: bool = True,
) -> Path:
    """Export a self-contained Kaggle-uploadable YOLO dataset and verify its integrity."""
    if not splits_csv_path.is_file():
        raise FileNotFoundError(f"splits.csv not found: {splits_csv_path}")

    export_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        src_img_dir = processed_dir / "images" / split
        src_lbl_dir = processed_dir / "labels" / split
        if not src_img_dir.is_dir():
            raise FileNotFoundError(f"Processed split images directory not found: {src_img_dir}")
        if not src_lbl_dir.is_dir():
            raise FileNotFoundError(f"Processed split labels directory not found: {src_lbl_dir}")

        dst_img_dir = export_dir / "images" / split
        dst_lbl_dir = export_dir / "labels" / split
        _safe_rmtree(
            dst_img_dir,
            source_roots=(processed_dir, src_img_dir, src_lbl_dir),
            protected_exact=(export_dir,),
        )
        _safe_rmtree(
            dst_lbl_dir,
            source_roots=(processed_dir, src_img_dir, src_lbl_dir),
            protected_exact=(export_dir,),
        )
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            _hardlink_or_copy(
                img_path, dst_img_dir / img_path.name, prefer_hardlink=hardlink_images
            )

        for lbl_path in sorted(src_lbl_dir.glob("*.txt")):
            shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)

    yaml_payload = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": [SKU110K_CANONICAL_CLASS_NAME],
    }
    (export_dir / "sku110k.yaml").write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False),
        encoding="utf-8",
    )
    shutil.copy2(splits_csv_path, export_dir / "splits.csv")
    verify_yolo_export(export_dir, expected_splits=splits)
    return export_dir


def _parse_export_int(row: dict[str, str], col: str, split: str, *, default: str = "") -> int:
    """Parse an integer column from an exported splits.csv row with contextual error reporting."""
    raw = (row.get(col) or default).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Exported split {split!r}: invalid {col}={raw!r}") from exc


def verify_yolo_export(
    export_dir: Path,
    *,
    expected_splits: tuple[str, ...] = OFFICIAL_SPLITS,
) -> dict[str, dict[str, object]]:
    """Verify exported YOLO images, labels, sku110k.yaml, and splits.csv match strictly."""
    yaml_path = export_dir / "sku110k.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Exported sku110k.yaml missing: {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("nc") != 1 or cfg.get("names") != ["product"]:
        raise ValueError(f"Invalid sku110k.yaml schema in {yaml_path}: {cfg!r}")

    raw_path = cfg.get("path")
    if raw_path is None or str(raw_path).strip() == "":
        base_dir = yaml_path.parent.resolve()
    else:
        candidate = Path(str(raw_path))
        base_dir = (
            candidate.resolve()
            if candidate.is_absolute()
            else (yaml_path.parent / candidate).resolve()
        )

    splits_csv = export_dir / "splits.csv"
    if not splits_csv.is_file():
        raise FileNotFoundError(f"Exported splits.csv missing: {splits_csv}")

    with splits_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows_by_split = {(r.get("split") or "").strip(): r for r in rows}

    verified: dict[str, dict[str, object]] = {}
    for split in expected_splits:
        if split not in rows_by_split:
            raise ValueError(f"Split {split!r} missing from exported {splits_csv}")
        if split not in cfg:
            raise ValueError(f"Split {split!r} missing from exported {yaml_path}")
        row = rows_by_split[split]
        split_entry = Path(str(cfg[split]))
        img_dir = split_entry if split_entry.is_absolute() else (base_dir / split_entry).resolve()
        if img_dir.parent.name == "images":
            lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        else:
            lbl_dir = img_dir.parent / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(f"Missing exported images/labels dirs for split {split!r}")

        img_files = sorted(p for p in img_dir.iterdir() if p.is_file() and not p.is_symlink())
        lbl_files = sorted(lbl_dir.glob("*.txt"))

        img_stems = {p.stem: p for p in img_files}
        lbl_stems = {p.stem: p for p in lbl_files}
        if set(img_stems) != set(lbl_stems):
            raise ValueError(
                f"Exported split {split!r} image/label stem mismatch: "
                f"imgs_only={sorted(set(img_stems) - set(lbl_stems))[:5]}, "
                f"lbls_only={sorted(set(lbl_stems) - set(img_stems))[:5]}"
            )

        expected_img_count = _parse_export_int(row, "image_count", split)
        if len(img_files) != expected_img_count:
            raise ValueError(
                f"Exported split {split!r} image_count mismatch: "
                f"actual={len(img_files)} vs manifest={expected_img_count}"
            )

        expected_box_count = _parse_export_int(row, "valid_box_count", split)
        clipped_box_count = _parse_export_int(row, "clipped_box_count", split, default="0")
        if clipped_box_count < 0 or clipped_box_count > expected_box_count:
            raise ValueError(
                f"Exported split {split!r} invalid clipped_box_count={clipped_box_count} "
                f"(valid_box_count={expected_box_count})"
            )

        total_boxes = 0
        file_hashes: list[tuple[str, str, str]] = []
        for stem in sorted(img_stems):
            img_path = img_stems[stem]
            lbl_path = lbl_stems[stem]
            lbl_text = lbl_path.read_text(encoding="utf-8")
            lines = [ln.strip() for ln in lbl_text.splitlines() if ln.strip()]
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5 or parts[0] != str(SKU110K_CANONICAL_CLASS_ID):
                    raise ValueError(f"Invalid YOLO label line in {lbl_path}: {ln!r}")
                coords = [float(v) for v in parts[1:]]
                if not all(0.0 <= v <= 1.0 for v in coords):
                    raise ValueError(f"Out-of-range YOLO coords in {lbl_path}: {ln!r}")
                if coords[2] <= 0.0 or coords[3] <= 0.0:
                    raise ValueError(f"Non-positive YOLO width/height in {lbl_path}: {ln!r}")
            total_boxes += len(lines)
            file_hashes.append(
                (
                    img_path.name,
                    compute_file_sha256(img_path),
                    compute_label_text_sha256(lbl_text),
                )
            )

        if total_boxes != expected_box_count:
            raise ValueError(
                f"Exported split {split!r} valid_box_count mismatch: "
                f"actual={total_boxes} vs manifest={expected_box_count}"
            )

        expected_label_sha = (row.get("label_sha256") or "").strip()
        if not expected_label_sha:
            raise ValueError(
                f"Exported split {split!r} in {splits_csv} is missing 'label_sha256'; "
                "this manifest predates label_sha256 and must be regenerated via "
                "python -m src.data.audit_sku110k."
            )
        actual_label_sha = compute_labels_dir_sha256(lbl_dir)
        if actual_label_sha != expected_label_sha:
            raise ValueError(
                f"Exported split {split!r} label_sha256 mismatch: "
                f"actual={actual_label_sha} vs manifest={expected_label_sha}"
            )

        split_digest = hashlib.sha256()
        for fname, img_sha, lbl_sha in sorted(file_hashes):
            split_digest.update(f"{fname}:{img_sha}:{lbl_sha}\n".encode())
        actual_split_sha = split_digest.hexdigest()
        expected_split_sha = (row.get("split_sha256") or "").strip()
        if actual_split_sha != expected_split_sha:
            raise ValueError(
                f"Exported split {split!r} split_sha256 mismatch: "
                f"actual={actual_split_sha} vs manifest={expected_split_sha}"
            )

        verified[split] = {
            "image_count": len(img_files),
            "valid_box_count": total_boxes,
            "clipped_box_count": clipped_box_count,
            "label_sha256": actual_label_sha,
            "split_sha256": actual_split_sha,
        }
    return verified


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.audit_sku110k",
        description="Experiment D1 — SKU-110K Audit & 1-Class YOLO Converter.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/sku110k"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/detector"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--reports-dir", type=Path, default=Path("data/reports"))
    parser.add_argument("--qa-dir", type=Path, default=Path("results/qualitative/d1_qa"))
    parser.add_argument("--qa-samples", type=int, default=20)
    parser.add_argument("--dup-hamming", type=int, default=4)
    parser.add_argument("--min-area-px", type=float, default=1.0)
    parser.add_argument("--allow-clip-oob", action="store_true")
    parser.add_argument("--symlink-images", action="store_true")
    parser.add_argument(
        "--export-yolo-dir",
        type=Path,
        default=None,
        help="Optional output directory for a verified Kaggle-uploadable YOLO dataset.",
    )
    parser.add_argument(
        "--hardlink-export",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use hardlinks (with copy2 fallback) when populating --export-yolo-dir.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Experiment D1."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    result = audit_and_convert_sku110k(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        manifests_dir=args.manifests_dir,
        reports_dir=args.reports_dir,
        qa_dir=args.qa_dir,
        min_area_px=args.min_area_px,
        allow_clip_oob=args.allow_clip_oob,
        duplicate_hamming_threshold=args.dup_hamming,
        qa_samples_per_split=args.qa_samples,
        seed=args.seed,
        symlink_images=args.symlink_images,
        export_yolo_dir=args.export_yolo_dir,
        hardlink_export=bool(args.hardlink_export),
    )
    for split, summary in result.splits.items():
        logger.info(
            "D1 [%s] imgs=%d valid_boxes=%d clipped=%d invalid=%d corrupt=%d max_err=%.4fpx lbl_sha=%s sha256=%s",
            split,
            summary.image_count,
            summary.valid_box_count,
            summary.clipped_box_count,
            summary.invalid_box_count,
            summary.corrupt_image_count,
            summary.max_roundtrip_error_px,
            summary.label_sha256[:12],
            summary.split_sha256[:12],
        )
    logger.info("D1 duplicate pairs detected: %d", result.duplicate_pairs)
    if args.export_yolo_dir is not None:
        logger.info("D1 exported verified YOLO dataset -> %s", args.export_yolo_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
