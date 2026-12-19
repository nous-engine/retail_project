"""R3–R6 RPC embedding retrieval benchmark using R1's isolated crop directories."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.evaluation.recognition_eval import (
    RecognitionPredictions,
    calibrate_rejection_threshold,
    evaluate_recognition,
    save_reliability_plot,
)
from src.inference.crop_quality import CropQualityConfig, screen_crop
from src.inference.rpc_retrieval import RpcFaissIndex, normalize_embeddings


@dataclass(frozen=True, slots=True)
class CropRecord:
    path: Path
    label: int
    split: str


def load_rpc_crops(root: Path, manifest: Path) -> dict[str, list[CropRecord]]:
    """Read R1 exports; resolve paths within their declared split boundaries."""
    root = root.resolve()
    catalog = root / "catalog"
    if catalog.resolve() != catalog:
        raise ValueError("Training catalog must not alias another directory")
    records: dict[str, list[CropRecord]] = {"train": [], "val": [], "test": []}
    for class_dir in sorted(catalog.iterdir()):
        if not class_dir.is_dir():
            continue
        if class_dir.resolve() != class_dir:
            raise ValueError("Training class directory must not alias another directory")
        label = int(class_dir.name.split("_", 1)[0])
        if not 0 <= label < 200:
            raise ValueError(f"Invalid RPC category: {label}")
        for path in sorted(class_dir.glob("*.jpg")):
            if path.resolve() != path:
                raise ValueError("Training crop escapes the catalog directory")
            records["train"].append(CropRecord(path, label, "train"))
    with manifest.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            split = row["split"]
            if split not in ("val", "test"):
                raise ValueError(f"Unexpected evaluation split: {split}")
            label = int(row["canonical_class_id"])
            if not 0 <= label < 200:
                raise ValueError(f"Invalid RPC category: {label}")
            path = root / row["crop_path"]
            expected_dir = root / "eval_crops" / split
            if not path.resolve().is_relative_to(expected_dir):
                raise ValueError("Evaluation crop escapes its declared split directory")
            if not path.is_file():
                raise FileNotFoundError(path)
            records[split].append(CropRecord(path, label, split))
    if not records["train"] or not records["val"]:
        raise ValueError("Train and validation crops are required")
    return records


class CropEncoder(Protocol):
    def encode(self, images: list[NDArray[np.uint8]]) -> NDArray[np.float32]: ...


class ClipEncoder:
    def __init__(self, model_name: str, pretrained: str, device: str) -> None:
        self.torch = importlib.import_module("torch")
        clip = importlib.import_module("open_clip")
        self.model, _, self.transform = clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model.eval()
        self.tokenizer = clip.get_tokenizer(model_name)
        self.device = device

    def encode(self, images: list[NDArray[np.uint8]]) -> NDArray[np.float32]:
        inputs = self.torch.stack(
            [
                self.transform(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                for image in images
            ]
        ).to(self.device)
        with self.torch.inference_mode():
            return np.asarray(
                self.model.encode_image(inputs).float().cpu().numpy(), dtype=np.float32
            )

    def encode_text(self, prompts: list[str]) -> NDArray[np.float32]:
        tokens = self.tokenizer(prompts).to(self.device)
        with self.torch.inference_mode():
            return np.asarray(
                self.model.encode_text(tokens).float().cpu().numpy(), dtype=np.float32
            )


class DinoEncoder:
    """Frozen DINOv2 ViT-B/14 or ViT-S/14 with 224-pixel inputs."""

    def __init__(self, model_name: str, device: str) -> None:
        self.torch = importlib.import_module("torch")
        timm = importlib.import_module("timm")
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224)
        self.model.to(device).eval()
        data_config = timm.data.resolve_model_data_config(
            self.model, args={"input_size": (3, 224, 224)}
        )
        self.transform = timm.data.create_transform(**data_config, is_training=False)
        self.device = device

    def encode(self, images: list[NDArray[np.uint8]]) -> NDArray[np.float32]:
        inputs = self.torch.stack(
            [
                self.transform(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                for image in images
            ]
        ).to(self.device)
        with self.torch.inference_mode():
            return np.asarray(self.model(inputs).float().cpu().numpy(), dtype=np.float32)


def encode_crops(
    records: list[CropRecord], encoder: CropEncoder, config: CropQualityConfig, batch_size: int
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Return embeddings and original row positions; skipped crops remain countable."""
    embeddings = []
    positions = []
    batch = []
    for position, record in enumerate(records):
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode RPC crop: {record.path}")
        screened = screen_crop(np.asarray(image, dtype=np.uint8), config)
        if screened.crop is None:
            continue
        batch.append(screened.crop)
        positions.append(position)
        if len(batch) == batch_size:
            embeddings.append(encoder.encode(batch))
            batch = []
    if batch:
        embeddings.append(encoder.encode(batch))
    if not embeddings:
        raise ValueError("No crops passed the quality gate")
    return np.concatenate(embeddings), np.asarray(positions, dtype=np.int64)


def predict_split(
    records: list[CropRecord],
    index: RpcFaissIndex,
    encoder: CropEncoder,
    config: CropQualityConfig,
    unknown: set[int],
    batch_size: int,
    top_m: int,
    score_mode: str,
    text_embeddings: NDArray[np.float32] | None = None,
    image_weight: float = 1.0,
) -> tuple[RecognitionPredictions, dict[str, float]]:
    vectors, positions = encode_crops(records, encoder, config, batch_size)
    text_scores = None
    if text_embeddings is not None:
        text_scores = normalize_embeddings(vectors) @ text_embeddings.T
    ranked = index.search(
        vectors, top_k=5, top_m=top_m, class_text_scores=text_scores, image_weight=image_weight
    )
    labels = np.asarray(
        [record.label if record.label not in unknown else -1 for record in records], dtype=np.int64
    )
    predicted = np.full(len(records), -1, dtype=np.int64)
    confidence = np.zeros(len(records), dtype=np.float64)
    predicted[positions] = ranked.labels[:, 0]
    # Cosine similarity mapped to [0, 1]. This is an uncalibrated score;
    # ECE measures its reliability before any probability calibration.
    if score_mode == "margin":
        confidence[positions] = np.clip(ranked.margin / 2, 0, 1)
    else:
        confidence[positions] = np.clip((ranked.similarities[:, 0] + 1) / 2, 0, 1)
    known_count = int((labels != -1).sum())
    if known_count == 0:
        raise ValueError("Evaluation split has no known classes")
    matches = ranked.labels == labels[positions, None]
    ranks = np.arange(1, ranked.labels.shape[1] + 1)
    retrieval_metrics = {
        "top5": int(matches.any(axis=1).sum()) / known_count,
        "mrr_at_5": float((matches / ranks).sum()) / known_count,
        "quality_accept_rate": len(positions) / len(records),
    }
    return RecognitionPredictions(labels, predicted, confidence), retrieval_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-root", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/recognizer.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unknown-classes", type=int, nargs="+", required=True)
    parser.add_argument("--backbone", choices=("clip", "dinov2", "siglip2"), default="clip")
    parser.add_argument("--model", help="Override the selected backbone's model name")
    parser.add_argument("--pretrained", help="Override the CLIP or SigLIP 2 weight tag")
    parser.add_argument("--catalog-manifest", type=Path, default=Path("data/manifests/catalog.csv"))
    parser.add_argument("--image-weight", type=float, default=1.0, help="1=image only, 0=text only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-m", type=int, default=1)
    parser.add_argument("--score-mode", choices=("similarity", "margin"), default="similarity")
    parser.add_argument("--representation", choices=("exemplars", "centroid"), default="exemplars")
    parser.add_argument("--exemplars-per-class", type=int, default=0, help="0 uses all exemplars")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-unknown-accept-rate", type=float, default=0.05)
    parser.add_argument(
        "--evaluate-test", action="store_true", help="Score test only after model selection"
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.top_m < 1 or args.exemplars_per_class < 0:
        parser.error("Batch size and top-m must be positive; exemplar limit must be nonnegative")
    if not 0 <= args.image_weight <= 1 or (args.backbone == "dinov2" and args.image_weight != 1):
        parser.error("Image weight must be in [0, 1]; DINOv2 supports image retrieval only")
    records = load_rpc_crops(args.crop_root, args.eval_manifest)
    unknown = set(args.unknown_classes)
    train_classes = {record.label for record in records["train"]}
    if not unknown <= train_classes or len(train_classes - unknown) < 2:
        parser.error("Unknown classes must belong to RPC and leave at least two known classes")
    train = [record for record in records["train"] if record.label not in unknown]
    config = CropQualityConfig.from_yaml(args.config)
    encoder: CropEncoder
    if args.backbone == "dinov2":
        model_name = args.model or "vit_base_patch14_dinov2.lvd142m"
        pretrained = model_name
        encoder = DinoEncoder(model_name, args.device)
    else:
        model_name = args.model or (
            "ViT-B-16-SigLIP2" if args.backbone == "siglip2" else "ViT-B-32"
        )
        pretrained = args.pretrained or ("webli" if args.backbone == "siglip2" else "openai")
        encoder = ClipEncoder(model_name, pretrained, args.device)
    vectors, positions = encode_crops(train, encoder, config, args.batch_size)
    gallery_labels = np.asarray([train[position].label for position in positions])
    if args.exemplars_per_class:
        rng = np.random.default_rng(args.seed)
        selected = np.concatenate(
            [
                rng.choice(indices, size=min(len(indices), args.exemplars_per_class), replace=False)
                for label in np.unique(gallery_labels)
                for indices in [np.flatnonzero(gallery_labels == label)]
            ]
        )
        vectors, gallery_labels = vectors[selected], gallery_labels[selected]
    index = RpcFaissIndex(
        vectors,
        gallery_labels,
        splits=np.asarray(["train"] * len(gallery_labels)),
        representation=args.representation,
    )
    if set(index.classes) != train_classes - unknown:
        raise ValueError("Crop gate removed all exemplars for at least one known class")
    text_embeddings = None
    if args.image_weight < 1:
        # RPC labels contain numeric IDs and coarse product types, not genuine
        # product names. Use only the available coarse text for this ablation.
        with args.catalog_manifest.open(encoding="utf-8", newline="") as file:
            categories = {
                int(row["canonical_class_id"]): row["supercategory"].replace("_", " ")
                for row in csv.DictReader(file)
            }
        prompts = [
            f"a photo of a retail product, {categories[int(label)]}" for label in index.classes
        ]
        if not isinstance(encoder, ClipEncoder):
            raise ValueError("Text fusion requires a contrastive encoder")
        text_embeddings = normalize_embeddings(encoder.encode_text(prompts))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "rpc.faiss"
    index.save(index_path, args.output_dir / "labels.npy")
    val, val_retrieval = predict_split(
        records["val"],
        index,
        encoder,
        config,
        unknown,
        args.batch_size,
        args.top_m,
        args.score_mode,
        text_embeddings,
        args.image_weight,
    )
    threshold = calibrate_rejection_threshold(
        val, split="val", max_unknown_accept_rate=args.max_unknown_accept_rate
    )
    save_reliability_plot(val, args.output_dir / "val_reliability.png")
    with index_path.open("rb") as file:
        index_sha = hashlib.file_digest(file, "sha256").hexdigest()
    report: dict[str, object] = {
        "backbone": args.backbone,
        "model": model_name,
        "pretrained": pretrained,
        "unknown_classes": sorted(unknown),
        "gallery_count": len(gallery_labels),
        "index_sha256": index_sha,
        "score_mode": args.score_mode,
        "representation": args.representation,
        "seed": args.seed,
        "top_m": args.top_m,
        "image_weight": args.image_weight,
        "score_threshold": threshold,
        "val": {**asdict(evaluate_recognition(val)), **val_retrieval},
    }
    if args.evaluate_test:
        if not records["test"]:
            raise ValueError("Test evaluation requested but no test crops are available")
        test, test_retrieval = predict_split(
            records["test"],
            index,
            encoder,
            config,
            unknown,
            args.batch_size,
            args.top_m,
            args.score_mode,
            text_embeddings,
            args.image_weight,
        )
        report["test"] = {**asdict(evaluate_recognition(test)), **test_retrieval}
        save_reliability_plot(test, args.output_dir / "test_reliability.png")
        accepted = (test.predicted != -1) & (test.confidence >= threshold)
        report["test_unknown_accept_rate"] = float(accepted[test.labels == -1].mean())
        report["test_known_correct_accept_rate"] = float(
            (accepted & (test.predicted == test.labels))[test.labels != -1].mean()
        )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
