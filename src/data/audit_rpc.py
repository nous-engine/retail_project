"""Experiment R1 — RPC Label Audit, Deterministic 0..199 Mapping & Catalog Prep.

Enforces strict Team 29 v8 boundaries:
1. Inspects COCO-style JSON annotations across splits (`train`, `val`, `test`).
2. Builds a deterministic contiguous `0..N-1` (`0..199` on full RPC) category
   mapping written to `data/manifests/catalog.csv`, verifying cross-split consistency.
3. Validates image decoding and COCO `[x, y, w, h]` boxes (`0 <= x1 < x2 <= W`,
   `0 <= y1 < y2 <= H`, area >= min_area_px), logging anomalies to
   `data/reports/rpc_invalid_boxes.csv`.
4. Computes inverse-frequency class sampling weights (`normalized_weight` with
   mean 1.0 + `sqrt_inverse_weight`) to address RPC's 3-5x class imbalance.
5. Extracts valid crops STRICTLY for the `train` split into
   `data/processed/recognition/catalog/` (evaluation splits are NEVER indexed
   into `catalog/`; they go to isolated `eval_crops/{split}/`).
6. Renders visual class QA contact sheets in `results/qualitative/r1_qa/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

DEFAULT_SPLIT_JSONS: dict[str, str] = {
    "train": "instances_train2019.json",
    "val": "instances_val2019.json",
    "test": "instances_test2019.json",
}


@dataclass(frozen=True, slots=True)
class CategoryRecord:
    """Canonical RPC category entry."""

    canonical_class_id: int
    source_category_id: int
    category_name: str
    supercategory: str
    train_count: int
    val_count: int
    test_count: int
    inverse_freq_weight: float
    normalized_weight: float
    sqrt_inverse_weight: float


@dataclass(frozen=True, slots=True)
class R1AuditResult:
    """Aggregate summary returned by Experiment R1."""

    num_categories: int
    train_catalog_crops: int
    eval_crops_by_split: dict[str, int]
    invalid_annotations: int
    catalog_manifest_path: Path
    eval_manifest_path: Path
    invalid_boxes_report_path: Path
    qa_sheets_rendered: int


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "unnamed"


def _load_coco_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    for required_key in ("images", "annotations", "categories"):
        if required_key not in data:
            raise ValueError(f"COCO file {path} missing required key '{required_key}'")
    return data


def _resolve_annotation_path(raw_dir: Path, ann_root: Path, filename: str) -> Path:
    """Check `annotations/<filename>` first, falling back to `<raw_dir>/<filename>`."""
    candidates = [
        ann_root / filename,
        raw_dir / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _resolve_image_path(images_root: Path, split: str, file_name: str) -> Path:
    """Support flat `images/<file>` or split-nested `images/<split>/<file>` layouts."""
    candidates = [
        images_root / split / file_name,
        images_root / f"{split}2019" / file_name,
        images_root / file_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def compute_inverse_frequency_weights(
    train_counts: dict[int, int],
) -> dict[int, tuple[float, float, float]]:
    """Compute (inverse_freq, mean_normalized_weight, sqrt_inverse) per canonical class.

    Classes with zero training samples receive weight 0.0 (and are flagged).
    """
    non_zero = [c for c in train_counts.values() if c > 0]
    if not non_zero:
        return {cid: (0.0, 0.0, 0.0) for cid in train_counts}

    total = float(sum(non_zero))
    num_present = float(len(non_zero))
    raw_inv: dict[int, float] = {
        cid: (total / (num_present * float(cnt))) if cnt > 0 else 0.0
        for cid, cnt in train_counts.items()
    }
    raw_sqrt: dict[int, float] = {
        cid: math.sqrt(w) if w > 0.0 else 0.0 for cid, w in raw_inv.items()
    }

    mean_inv = sum(w for w in raw_inv.values() if w > 0.0) / num_present
    mean_sqrt = sum(w for w in raw_sqrt.values() if w > 0.0) / num_present

    result: dict[int, tuple[float, float, float]] = {}
    for cid in train_counts:
        inv_w = raw_inv[cid]
        norm_w = inv_w / mean_inv if mean_inv > 0.0 else 0.0
        sqrt_w = raw_sqrt[cid] / mean_sqrt if mean_sqrt > 0.0 else 0.0
        result[cid] = (inv_w, norm_w, sqrt_w)
    return result


def pad_to_square_crop(
    crop_bgr: NDArray[np.uint8],
    target_size: int | None = None,
) -> NDArray[np.uint8]:
    """Square-pad a crop without distorting product aspect ratio."""
    h, w = crop_bgr.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    padded_raw = cv2.copyMakeBorder(
        crop_bgr,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    padded: NDArray[np.uint8] = np.asarray(padded_raw, dtype=np.uint8)
    if target_size is not None and side != target_size:
        padded = np.asarray(
            cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
    return padded


def _render_class_qa_sheets(
    catalog_crops_by_class: dict[int, list[Path]],
    categories: dict[int, CategoryRecord],
    qa_dir: Path,
    max_classes_to_render: int = 24,
    crops_per_class: int = 4,
    tile_size: int = 128,
    seed: int = 42,
) -> int:
    """Render visual QA grids displaying sampled train exemplars per class."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    eligible = sorted(cid for cid, paths in catalog_crops_by_class.items() if paths)
    if not eligible:
        return 0

    selected = eligible[:max_classes_to_render]
    rows_per_sheet = 6
    sheets_rendered = 0

    for sheet_idx in range(0, len(selected), rows_per_sheet):
        batch = selected[sheet_idx : sheet_idx + rows_per_sheet]
        label_col_w = 240
        grid_w = label_col_w + crops_per_class * tile_size
        grid_h = len(batch) * tile_size
        canvas = np.full((grid_h, grid_w, 3), 30, dtype=np.uint8)

        for row_idx, cid in enumerate(batch):
            y0 = row_idx * tile_size
            cat = categories[cid]
            cv2.putText(
                canvas,
                f"id={cat.canonical_class_id:03d} (src={cat.source_category_id})",
                (8, y0 + 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                cat.category_name[:24],
                (8, y0 + 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (160, 240, 160),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"n={cat.train_count} w={cat.normalized_weight:.2f}",
                (8, y0 + 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 200, 255),
                1,
                cv2.LINE_AA,
            )

            crop_paths = catalog_crops_by_class[cid]
            chosen = rng.sample(crop_paths, k=min(crops_per_class, len(crop_paths)))
            for col_idx, crop_path in enumerate(chosen):
                crop_img = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
                if crop_img is None:
                    continue
                tile = pad_to_square_crop(
                    np.asarray(crop_img, dtype=np.uint8), target_size=tile_size
                )
                x0 = label_col_w + col_idx * tile_size
                canvas[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile

        out_path = qa_dir / f"r1_class_qa_sheet_{sheet_idx // rows_per_sheet + 1:02d}.jpg"
        if not cv2.imwrite(str(out_path), canvas):
            raise OSError(f"Failed to write QA sheet image: {out_path}")
        sheets_rendered += 1

    return sheets_rendered


def audit_and_prepare_rpc(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    reports_dir: Path,
    qa_dir: Path,
    split_files: dict[str, str] | None = None,
    min_area_px: float = 16.0,
    extract_eval_crops: bool = True,
    pad_crops_square: bool = True,
    seed: int = 42,
) -> R1AuditResult:
    """Execute Experiment R1: audit COCO JSONs, build 0..N-1 catalog & extract train crops."""
    mapping_files = split_files or DEFAULT_SPLIT_JSONS
    images_root = raw_dir / "images"
    ann_root = raw_dir / "annotations"

    catalog_root = processed_dir / "catalog"
    eval_crops_root = processed_dir / "eval_crops"

    # Step 1: Load available splits & derive canonical 0..N-1 mapping strictly from train
    loaded_splits: dict[str, dict[str, Any]] = {}
    for split, filename in mapping_files.items():
        json_path = _resolve_annotation_path(raw_dir=raw_dir, ann_root=ann_root, filename=filename)
        if not json_path.is_file():
            if split == "train":
                raise FileNotFoundError(f"Required RPC train annotation missing: {json_path}")
            logger.warning("Optional RPC split file not found, skipping: %s", json_path)
            continue
        loaded_splits[split] = _load_coco_json(json_path)

    if "train" not in loaded_splits:
        raise FileNotFoundError("Required RPC 'train' split missing from split_files.")

    source_categories: dict[int, tuple[str, str]] = {}
    for cat in loaded_splits["train"]["categories"]:
        src_id = int(cat["id"])
        name = str(cat["name"]).strip()
        supercat = str(cat.get("supercategory", "unknown")).strip()
        if src_id in source_categories:
            prev_name, _ = source_categories[src_id]
            if prev_name != name:
                raise ValueError(
                    f"Category ID collision in train for source_id={src_id}: '{prev_name}' vs '{name}'"
                )
        else:
            source_categories[src_id] = (name, supercat)

    for split, coco in loaded_splits.items():
        if split == "train":
            continue
        for cat in coco["categories"]:
            src_id = int(cat["id"])
            name = str(cat["name"]).strip()
            if src_id not in source_categories:
                raise ValueError(
                    f"Split '{split}' contains category id={src_id} ('{name}') not present in train split."
                )
            prev_name, _ = source_categories[src_id]
            if prev_name != name:
                raise ValueError(
                    f"Category ID collision in '{split}' for source_id={src_id}: '{prev_name}' vs '{name}'"
                )

    # Deterministic 0..N-1 mapping sorted by source_category_id
    sorted_source_ids = sorted(source_categories.keys())
    src_to_canonical: dict[int, int] = {src_id: idx for idx, src_id in enumerate(sorted_source_ids)}

    # Create/validate manifest & report output directories before deleting stale crop trees
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale crops only after Step 1 split & category validation succeeds
    if catalog_root.exists():
        shutil.rmtree(catalog_root)
    if eval_crops_root.exists():
        shutil.rmtree(eval_crops_root)
    catalog_root.mkdir(parents=True, exist_ok=True)
    eval_crops_root.mkdir(parents=True, exist_ok=True)

    # Step 2: Validate images & annotations per split, extracting train catalog crops ONLY for train
    counts_by_split: dict[str, dict[int, int]] = {
        split: defaultdict(int) for split in loaded_splits
    }
    invalid_records: list[dict[str, object]] = []
    eval_manifest_rows: list[dict[str, object]] = []
    catalog_crops_by_class: dict[int, list[Path]] = defaultdict(list)
    train_catalog_crops = 0
    eval_crops_by_split: dict[str, int] = {}

    for split, coco in loaded_splits.items():
        img_meta_by_id: dict[int, dict[str, Any]] = {int(img["id"]): img for img in coco["images"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_img[int(ann["image_id"])].append(ann)

        split_eval_count = 0

        for img_id in sorted(img_meta_by_id.keys()):
            meta = img_meta_by_id[img_id]
            file_name = str(meta["file_name"])
            img_path = _resolve_image_path(images_root, split, file_name)
            anns = anns_by_img.get(img_id, [])

            if not img_path.is_file() or img_path.stat().st_size == 0:
                for ann in anns:
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann.get("id"),
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": ann.get("category_id"),
                            "reason": "missing_or_empty_image",
                        }
                    )
                continue

            decoded = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if decoded is None or decoded.size == 0:
                for ann in anns:
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann.get("id"),
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": ann.get("category_id"),
                            "reason": "corrupt_image_decode",
                        }
                    )
                continue

            dec_h, dec_w = decoded.shape[:2]
            for ann in anns:
                ann_id = int(ann["id"])
                src_cat_id = int(ann["category_id"])
                if src_cat_id not in src_to_canonical:
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann_id,
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": src_cat_id,
                            "reason": "unknown_category_id",
                        }
                    )
                    continue

                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann_id,
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": src_cat_id,
                            "reason": "malformed_bbox",
                        }
                    )
                    continue

                x, y, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                if not all(math.isfinite(v) for v in (x, y, bw, bh)):
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann_id,
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": src_cat_id,
                            "reason": "non_finite_bbox",
                        }
                    )
                    continue

                x1, y1, x2, y2 = x, y, x + bw, y + bh
                if bw <= 0 or bh <= 0 or x1 < 0 or y1 < 0 or x2 > float(dec_w) or y2 > float(dec_h):
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann_id,
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": src_cat_id,
                            "reason": "out_of_bounds_or_non_positive",
                        }
                    )
                    continue

                if bw * bh < min_area_px:
                    invalid_records.append(
                        {
                            "split": split,
                            "annotation_id": ann_id,
                            "image_id": img_id,
                            "file_name": file_name,
                            "source_category_id": src_cat_id,
                            "reason": "below_min_area",
                        }
                    )
                    continue

                canonical_id = src_to_canonical[src_cat_id]

                ix1, iy1 = int(math.floor(x1)), int(math.floor(y1))
                ix2, iy2 = int(math.ceil(x2)), int(math.ceil(y2))
                crop: NDArray[np.uint8] = np.asarray(decoded[iy1:iy2, ix1:ix2], dtype=np.uint8)
                if crop.size == 0:
                    continue
                counts_by_split[split][canonical_id] += 1
                if pad_crops_square:
                    crop = pad_to_square_crop(crop)

                cat_name, _ = source_categories[src_cat_id]
                if split == "train":
                    # Hard leakage boundary: ONLY train split writes to catalog/
                    class_dir = catalog_root / f"{canonical_id:03d}_{_slugify(cat_name)}"
                    class_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = class_dir / f"img{img_id}_ann{ann_id}.jpg"
                    if not cv2.imwrite(str(crop_path), crop):
                        raise OSError(f"Failed to write train catalog crop: {crop_path}")
                    catalog_crops_by_class[canonical_id].append(crop_path)
                    train_catalog_crops += 1
                else:
                    # Evaluation crops are strictly isolated from catalog/
                    crop_rel = ""
                    if extract_eval_crops:
                        split_eval_dir = eval_crops_root / split
                        split_eval_dir.mkdir(parents=True, exist_ok=True)
                        eval_crop_path = (
                            split_eval_dir / f"cls{canonical_id:03d}_img{img_id}_ann{ann_id}.jpg"
                        )
                        if not cv2.imwrite(str(eval_crop_path), crop):
                            raise OSError(f"Failed to write eval crop: {eval_crop_path}")
                        crop_rel = eval_crop_path.relative_to(processed_dir).as_posix()
                        split_eval_count += 1
                    eval_manifest_rows.append(
                        {
                            "split": split,
                            "image_id": img_id,
                            "annotation_id": ann_id,
                            "source_file": file_name,
                            "canonical_class_id": canonical_id,
                            "source_category_id": src_cat_id,
                            "x1": f"{x1:.2f}",
                            "y1": f"{y1:.2f}",
                            "x2": f"{x2:.2f}",
                            "y2": f"{y2:.2f}",
                            "crop_path": crop_rel,
                        }
                    )

        if split != "train":
            eval_crops_by_split[split] = split_eval_count

    # Step 3: Compute inverse-frequency class weights from train distribution
    train_counts_complete = {
        canonical_id: counts_by_split["train"].get(canonical_id, 0)
        for canonical_id in range(len(sorted_source_ids))
    }
    weights_by_class = compute_inverse_frequency_weights(train_counts_complete)

    category_records: dict[int, CategoryRecord] = {}
    for canonical_id, src_id in enumerate(sorted_source_ids):
        cat_name, supercat = source_categories[src_id]
        inv_w, norm_w, sqrt_w = weights_by_class[canonical_id]
        category_records[canonical_id] = CategoryRecord(
            canonical_class_id=canonical_id,
            source_category_id=src_id,
            category_name=cat_name,
            supercategory=supercat,
            train_count=counts_by_split["train"].get(canonical_id, 0),
            val_count=counts_by_split.get("val", {}).get(canonical_id, 0),
            test_count=counts_by_split.get("test", {}).get(canonical_id, 0),
            inverse_freq_weight=inv_w,
            normalized_weight=norm_w,
            sqrt_inverse_weight=sqrt_w,
        )

    # Step 4: Write catalog.csv, rpc_eval_manifest.csv, and rpc_invalid_boxes.csv
    catalog_manifest_path = manifests_dir / "catalog.csv"
    _write_csv(
        catalog_manifest_path,
        fieldnames=[
            "canonical_class_id",
            "source_category_id",
            "category_name",
            "supercategory",
            "train_count",
            "val_count",
            "test_count",
            "inverse_freq_weight",
            "normalized_weight",
            "sqrt_inverse_weight",
        ],
        rows=[
            {
                "canonical_class_id": rec.canonical_class_id,
                "source_category_id": rec.source_category_id,
                "category_name": rec.category_name,
                "supercategory": rec.supercategory,
                "train_count": rec.train_count,
                "val_count": rec.val_count,
                "test_count": rec.test_count,
                "inverse_freq_weight": f"{rec.inverse_freq_weight:.6f}",
                "normalized_weight": f"{rec.normalized_weight:.6f}",
                "sqrt_inverse_weight": f"{rec.sqrt_inverse_weight:.6f}",
            }
            for rec in category_records.values()
        ],
    )

    eval_manifest_path = manifests_dir / "rpc_eval_manifest.csv"
    _write_csv(
        eval_manifest_path,
        fieldnames=[
            "split",
            "image_id",
            "annotation_id",
            "source_file",
            "canonical_class_id",
            "source_category_id",
            "x1",
            "y1",
            "x2",
            "y2",
            "crop_path",
        ],
        rows=eval_manifest_rows,
    )

    invalid_report_path = reports_dir / "rpc_invalid_boxes.csv"
    _write_csv(
        invalid_report_path,
        fieldnames=[
            "split",
            "annotation_id",
            "image_id",
            "file_name",
            "source_category_id",
            "reason",
        ],
        rows=invalid_records,
    )

    qa_sheets = _render_class_qa_sheets(
        catalog_crops_by_class=catalog_crops_by_class,
        categories=category_records,
        qa_dir=qa_dir,
        seed=seed,
    )

    return R1AuditResult(
        num_categories=len(category_records),
        train_catalog_crops=train_catalog_crops,
        eval_crops_by_split=eval_crops_by_split,
        invalid_annotations=len(invalid_records),
        catalog_manifest_path=catalog_manifest_path,
        eval_manifest_path=eval_manifest_path,
        invalid_boxes_report_path=invalid_report_path,
        qa_sheets_rendered=qa_sheets,
    )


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
        prog="python -m src.data.audit_rpc",
        description="Experiment R1 — RPC Audit, Deterministic Mapping & Train-Only Catalog Prep.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/rpc"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/recognition"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--reports-dir", type=Path, default=Path("data/reports"))
    parser.add_argument("--qa-dir", type=Path, default=Path("results/qualitative/r1_qa"))
    parser.add_argument("--min-area-px", type=float, default=16.0)
    parser.add_argument("--no-eval-crops", action="store_true")
    parser.add_argument(
        "--no-pad-crops",
        action="store_true",
        help="Preserve original crop geometry for recognition crop-quality screening.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Experiment R1."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    result = audit_and_prepare_rpc(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        manifests_dir=args.manifests_dir,
        reports_dir=args.reports_dir,
        qa_dir=args.qa_dir,
        min_area_px=args.min_area_px,
        extract_eval_crops=not args.no_eval_crops,
        pad_crops_square=not args.no_pad_crops,
        seed=args.seed,
    )
    logger.info(
        "R1 complete: classes=%d train_catalog_crops=%d eval_crops=%s invalid=%d qa_sheets=%d",
        result.num_categories,
        result.train_catalog_crops,
        result.eval_crops_by_split,
        result.invalid_annotations,
        result.qa_sheets_rendered,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
