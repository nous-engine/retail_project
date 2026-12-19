"""R2 supervised ResNet-50 baseline on the isolated RPC train catalog."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.inference.crop_quality import CropQualityConfig, screen_crop
from src.training.benchmark_recognition import CropRecord, load_rpc_crops


class RpcDataset:
    """Load quality-screened RPC crop records using a backbone transform."""

    def __init__(
        self, records: list[CropRecord], config: CropQualityConfig, transform: Any
    ) -> None:
        self.records = records
        self.config = config
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        record = self.records[index]
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode RPC crop: {record.path}")
        screened = screen_crop(np.asarray(image, dtype=np.uint8), self.config)
        if screened.crop is None:
            raise ValueError(
                f"Previously accepted crop no longer passes quality gate: {record.path}"
            )
        rgb = cv2.cvtColor(screened.crop, cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb)), record.label


def filter_crops(records: list[CropRecord], config: CropQualityConfig) -> list[CropRecord]:
    accepted = []
    for record in records:
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode RPC crop: {record.path}")
        if screen_crop(np.asarray(image, dtype=np.uint8), config).accepted:
            accepted.append(record)
    return accepted


def evaluate(
    model: Any, loader: Any, torch: Any, device: str, all_records: list[CropRecord]
) -> dict[str, Any]:
    """Count quality-rejected samples as incorrect, including per-class recall."""
    model.eval()
    confusion = np.zeros((200, 200), dtype=np.int64)
    top5 = 0
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            ranked = logits.topk(5, dim=1).indices.cpu().numpy()
            truth = labels.numpy()
            np.add.at(confusion, (truth, ranked[:, 0]), 1)
            top5 += int((ranked == truth[:, None]).any(axis=1).sum())
    support = np.bincount([record.label for record in all_records], minlength=200)
    diagonal = confusion.diagonal()
    denominator = support + confusion.sum(axis=0)
    present = support > 0
    return {
        "top1": int(diagonal.sum()) / int(support.sum()),
        "top5": top5 / int(support.sum()),
        "macro_f1": float(np.mean(2 * diagonal[present] / denominator[present])),
        "confusion": confusion.tolist(),
        "quality_rejected_by_class": (support - confusion.sum(axis=1)).tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-root", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/recognizer.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive")

    records = load_rpc_crops(args.crop_root, args.eval_manifest)
    config = CropQualityConfig.from_yaml(args.config)
    train = filter_crops(records["train"], config)
    val = filter_crops(records["val"], config)
    counts = np.bincount([record.label for record in train], minlength=200)
    if not (counts > 0).all():
        raise ValueError("R2 requires at least one accepted train exemplar for all 200 RPC classes")

    torch = importlib.import_module("torch")
    models = importlib.import_module("torchvision.models")
    torch.manual_seed(args.seed)
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 200)
    model.to(args.device)
    transform = weights.transforms()
    sampler = torch.utils.data.WeightedRandomSampler(
        [1.0 / counts[record.label] for record in train],
        num_samples=len(train),
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = torch.utils.data.DataLoader(
        RpcDataset(train, config, transform), batch_size=args.batch_size, sampler=sampler
    )
    val_loader = torch.utils.data.DataLoader(
        RpcDataset(val, config, transform), batch_size=args.batch_size
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "best.pt"
    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            optimizer.step()
        metrics = evaluate(model, val_loader, torch, args.device, records["val"])
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = {"epoch": epoch + 1, **metrics}
            torch.save(model.state_dict(), checkpoint)
        print(
            f"epoch={epoch + 1} val_top1={metrics['top1']:.4f} val_macro_f1={metrics['macro_f1']:.4f}",
            flush=True,
        )

    report: dict[str, Any] = {
        "experiment_id": "R2",
        "model": "resnet50",
        "seed": args.seed,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "val": best_metrics,
    }
    if args.evaluate_test:
        if not records["test"]:
            raise ValueError("Test evaluation requested but no test crops are available")
        model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
        test = filter_crops(records["test"], config)
        test_loader = torch.utils.data.DataLoader(
            RpcDataset(test, config, transform), batch_size=args.batch_size
        )
        report["test"] = evaluate(model, test_loader, torch, args.device, records["test"])
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
