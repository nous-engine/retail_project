import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from src.training import benchmark_recognition
from src.training.benchmark_recognition import load_rpc_crops


def test_rpc_crop_loader_respects_split_paths(tmp_path: Path) -> None:
    train = tmp_path / "catalog" / "000_example" / "train.jpg"
    val = tmp_path / "eval_crops" / "val" / "val.jpg"
    for path in (train, val):
        path.parent.mkdir(parents=True)
        cv2.imwrite(str(path), np.zeros((20, 40, 3), dtype=np.uint8))
    manifest = tmp_path / "eval.csv"

    def write_manifest(path: Path) -> None:
        with manifest.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["split", "canonical_class_id", "crop_path"])
            writer.writeheader()
            writer.writerow({"split": "val", "canonical_class_id": 0, "crop_path": path})

    write_manifest(val.relative_to(tmp_path))
    records = load_rpc_crops(tmp_path, manifest)
    assert records["train"][0].path == train
    assert records["val"][0].path == val
    write_manifest(train.relative_to(tmp_path))
    with pytest.raises(ValueError, match="escapes"):
        load_rpc_crops(tmp_path, manifest)


def test_benchmark_cli_runs_with_synthetic_encoder(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("faiss")
    root = tmp_path / "crops"
    rng = np.random.default_rng(42)
    rows = []
    for label in range(3):
        image = rng.integers(0, 50, (30, 30, 3), dtype=np.uint8)
        image[:, :, label] += 150
        for split in ("train", "val", "test"):
            directory = (
                root / "catalog" / f"{label:03d}_example"
                if split == "train"
                else root / "eval_crops" / split
            )
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{label}.jpg"
            cv2.imwrite(str(path), image)
            if split != "train":
                rows.append(
                    {
                        "split": split,
                        "canonical_class_id": label,
                        "crop_path": path.relative_to(root),
                    }
                )
    manifest = tmp_path / "eval.csv"
    with manifest.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "canonical_class_id", "crop_path"])
        writer.writeheader()
        writer.writerows(rows)

    class SyntheticEncoder:
        def __init__(self, *args):
            pass

        def encode(self, images):
            return np.asarray([image.mean(axis=(0, 1)) for image in images], dtype=np.float32)

    monkeypatch.setattr(benchmark_recognition, "ClipEncoder", SyntheticEncoder)
    out = tmp_path / "output"
    assert (
        benchmark_recognition.main(
            [
                "--crop-root",
                str(root),
                "--eval-manifest",
                str(manifest),
                "--output-dir",
                str(out),
                "--unknown-classes",
                "2",
                "--device",
                "cpu",
                "--evaluate-test",
            ]
        )
        == 0
    )
    assert (out / "rpc.faiss").is_file()
    assert (out / "report.json").is_file()
