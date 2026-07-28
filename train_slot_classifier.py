"""Train a MobileNetV3-small parking-slot classifier from labelled crops."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms

CLASS_NAMES = ["occupied", "unknown", "vacant"]


class ManifestDataset(Dataset):
    def __init__(
        self, root: Path, rows: list[dict], transform, class_names=CLASS_NAMES
    ):
        self.root = root
        self.rows = rows
        self.transform = transform
        self.class_names = class_names

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self.root / row["image"]).convert("RGB")
        return self.transform(image), self.class_names.index(row["label"])


def split_by_frame(rows: list[dict], validation_fraction: float, seed: int):
    frames = sorted({row["frame_number"] for row in rows})
    random.Random(seed).shuffle(frames)
    validation_count = max(1, round(len(frames) * validation_fraction))
    validation_frames = set(frames[:validation_count])
    training = [row for row in rows if row["frame_number"] not in validation_frames]
    validation = [row for row in rows if row["frame_number"] in validation_frames]
    return training, validation


def build_model(pretrained: bool = True, class_count: int = len(CLASS_NAMES)):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, class_count)
    return model


def cache_backbone_features(model, loader, device):
    features = []
    labels = []
    model.eval()
    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(device)
            values = model.features(images)
            values = model.avgpool(values)
            features.append(torch.flatten(values, 1).cpu())
            labels.append(batch_labels.cpu())
    return TensorDataset(torch.cat(features), torch.cat(labels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/slot_dataset")
    parser.add_argument("--output", default="models/slot_mobilenet_v3.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=100000,
        help="Train only the classifier for these initial epochs",
    )
    args = parser.parse_args()

    root = Path(args.dataset)
    with (root / "manifest.csv").open("r", newline="", encoding="utf-8") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if row["label"] in CLASS_NAMES and (root / row["image"]).exists()
        ]
    if len(rows) < 30:
        raise SystemExit("At least 30 labelled crops are required")
    class_names = sorted({row["label"] for row in rows})
    if not {"occupied", "vacant"}.issubset(class_names):
        raise SystemExit("Both occupied and vacant labels are required")
    training_rows, validation_rows = split_by_frame(
        rows, args.validation_fraction, args.seed
    )
    if not training_rows or not validation_rows:
        raise SystemExit("Label crops from at least two sampled video frames")

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.25),
            transforms.RandomApply(
                [transforms.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.25
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    validation_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_loader = DataLoader(
        ManifestDataset(root, training_rows, train_transform, class_names),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        ManifestDataset(root, validation_rows, validation_transform, class_names),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(not args.no_pretrained, len(class_names)).to(device)
    if args.freeze_backbone_epochs > 0:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    training_counts = Counter(row["label"] for row in training_rows)
    class_weights = torch.tensor(
        [
            len(training_rows) / (len(class_names) * training_counts[name])
            for name in class_names
        ],
        dtype=torch.float32,
        device=device,
    )
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    best_score = 0.0
    best_accuracy = 0.0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cached_features = args.freeze_backbone_epochs >= args.epochs
    if cached_features:
        print("Caching MobileNetV3 backbone features once...", flush=True)
        train_loader = DataLoader(
            cache_backbone_features(model, train_loader, device),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
        )
        validation_loader = DataLoader(
            cache_backbone_features(model, validation_loader, device),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        print("Backbone features cached", flush=True)
    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1:
            for parameter in model.features.parameters():
                parameter.requires_grad = True
            print("Unfroze MobileNetV3 backbone for fine-tuning", flush=True)
        model.classifier.train() if cached_features else model.train()
        training_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            predictions = model.classifier(images) if cached_features else model(images)
            loss = loss_function(predictions, labels)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * len(labels)

        model.classifier.eval() if cached_features else model.eval()
        correct = total = 0
        class_correct = [0] * len(class_names)
        class_total = [0] * len(class_names)
        with torch.no_grad():
            for images, labels in validation_loader:
                images, labels = images.to(device), labels.to(device)
                predictions = (
                    model.classifier(images) if cached_features else model(images)
                ).argmax(dim=1)
                correct += int((predictions == labels).sum())
                total += len(labels)
                for class_index in range(len(class_names)):
                    selected = labels == class_index
                    class_total[class_index] += int(selected.sum())
                    class_correct[class_index] += int(
                        ((predictions == labels) & selected).sum()
                    )
        accuracy = correct / max(total, 1)
        balanced_accuracy = sum(
            class_correct[index] / max(class_total[index], 1)
            for index in range(len(class_names))
        ) / len(class_names)
        print(
            f"Epoch {epoch:02d}: loss={training_loss / len(training_rows):.4f} "
            f"validation_accuracy={accuracy:.4f} "
            f"balanced_accuracy={balanced_accuracy:.4f}",
            flush=True,
        )
        if balanced_accuracy >= best_score:
            best_score = balanced_accuracy
            best_accuracy = accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "input_size": 224,
                    "validation_accuracy": accuracy,
                    "balanced_accuracy": balanced_accuracy,
                },
                output,
            )
    print(
        f"Saved best checkpoint to {output} "
        f"(accuracy={best_accuracy:.4f}, balanced_accuracy={best_score:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
