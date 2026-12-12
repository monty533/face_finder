"""Train the versioned glasses classifier used by FaceFinder.

The exported model preserves ``backend/facefinder/glasses.py``'s contract:

* input: float32 ``[N, 3, 112, 112]`` RGB ImageNet-normalized tensors
* output: one float32 logit per item, ``[N]``
* sigmoid(output) is the glasses probability

MeGlass contains cropped faces. The training crop mirrors the backend's
centered eye ROI so the model learns the same visual region it will receive at
runtime. Identity groups are kept together when splitting the data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


INPUT_SIZE = 112
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


@dataclass(frozen=True)
class GlassesRecord:
    path: Path
    label: int
    identity: str


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_records(data_root: Path) -> list[GlassesRecord]:
    image_root = data_root / "extracted" / "MeGlass_120x120"
    labels_path = data_root / "meta.txt"
    if not image_root.is_dir() or not labels_path.is_file():
        raise FileNotFoundError(
            f"Expected {image_root} and {labels_path}; download/extract MeGlass first."
        )

    records: list[GlassesRecord] = []
    for line in labels_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        filename, raw_label = parts[0], parts[1]
        path = image_root / filename
        if not path.is_file():
            continue
        try:
            label = int(raw_label)
        except ValueError:
            continue
        if label not in (0, 1):
            continue
        # The identity is the portion before the second '@', as documented by
        # the MeGlass repository. This prevents identity leakage between splits.
        identity = "@".join(filename.split("@")[:2])
        records.append(GlassesRecord(path, label, identity))
    if not records:
        raise RuntimeError("No labeled glasses images were found.")
    return records


def split_records(records: list[GlassesRecord], seed: int) -> tuple[list[GlassesRecord], list[GlassesRecord], list[GlassesRecord]]:
    groups: dict[str, list[GlassesRecord]] = defaultdict(list)
    for record in records:
        groups[record.identity].append(record)
    names = list(groups)
    random.Random(seed).shuffle(names)
    train_target = round(len(records) * 0.80)
    validation_target = round(len(records) * 0.10)
    buckets: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    counts = {key: 0 for key in buckets}
    for identity in names:
        candidates = [key for key in buckets if key != "test" or counts["train"] + counts["validation"] >= train_target + validation_target]
        split = min(
            candidates,
            key=lambda key: (
                counts[key] >= (train_target if key == "train" else validation_target if key == "validation" else len(records)),
                counts[key],
            ),
        )
        buckets[split].append(identity)
        counts[split] += len(groups[identity])

    def flatten(names_for_split: list[str]) -> list[GlassesRecord]:
        return [record for name in names_for_split for record in groups[name]]

    return flatten(buckets["train"]), flatten(buckets["validation"]), flatten(buckets["test"])


def eye_crop(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    base_side = min(width, height) * 0.65
    base_top = (height - base_side) / 2
    side = max(32, int(round(base_side * 0.58)))
    center_x = width / 2
    center_y = base_top + (base_side * 0.34)
    x0 = max(0, min(width - side, int(round(center_x - side / 2))))
    y0 = max(0, min(height - side, int(round(center_y - side / 2))))
    crop = image[y0:y0 + side, x0:x0 + side]
    return crop if crop.size else image


class GlassesDataset(Dataset):
    def __init__(self, records: list[GlassesRecord], training: bool, seed: int) -> None:
        self.records = records
        self.training = training
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unable to read {record.path}")
        crop = cv2.resize(eye_crop(image), (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        rng = random.Random(self.seed + index * 7919)
        if self.training:
            if rng.random() < 0.5:
                crop = crop[:, ::-1].copy()
            if rng.random() < 0.25:
                crop = cv2.convertScaleAbs(crop, alpha=rng.uniform(0.88, 1.12), beta=rng.uniform(-10, 10))
            if rng.random() < 0.10:
                crop = cv2.GaussianBlur(crop, (3, 3), 0)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - MEAN) / STD
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).float()
        return tensor, torch.tensor(float(record.label), dtype=torch.float32)


class GlassesNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        input_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(input_features, 1)

    def embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features(inputs)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        features = self.backbone.classifier[0](features)
        return self.backbone.classifier[1](features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone.classifier[-1](self.embedding(inputs)).squeeze(1)


def extract_embeddings(model: GlassesNet, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    embeddings: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, batch_labels in loader:
            embeddings.append(model.embedding(inputs.to(device)).cpu())
            labels.append(batch_labels.cpu())
    return torch.cat(embeddings), torch.cat(labels)


def evaluate_embeddings(
    head: nn.Module,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    threshold: float = 0.60,
) -> dict[str, object]:
    head.eval()
    confusion = np.zeros((2, 2), dtype=np.int64)
    with torch.inference_mode():
        probabilities = torch.sigmoid(head(embeddings.to(device)).squeeze(1)).cpu().numpy()
        predictions = (probabilities >= threshold).astype(np.int64)
        actual = labels.numpy().astype(np.int64)
        for truth, prediction in zip(actual, predictions):
            confusion[truth, prediction] += 1
    per_class = np.diag(confusion) / np.maximum(1, confusion.sum(axis=1))
    return {
        "accuracy": float(np.trace(confusion) / max(1, confusion.sum())),
        "balanced_accuracy": float(per_class.mean()),
        "no_glasses_recall": float(per_class[0]),
        "glasses_recall": float(per_class[1]),
        "confusion_matrix": confusion.tolist(),
    }


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    data_root = Path(args.data_root).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = parse_records(data_root)
    train_records, validation_records, test_records = split_records(records, args.seed)
    for name, subset in (("train", train_records), ("validation", validation_records), ("test", test_records)):
        print(name, len(subset), dict(Counter(record.label for record in subset)), flush=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Training device: {device}", flush=True)
    # The backbone is pretrained and frozen. Extracting embeddings once keeps
    # CPU training practical for this 47k-image dataset while retaining the
    # same MobileNetV3 architecture for the exported ONNX model.
    train_loader = DataLoader(GlassesDataset(train_records, False, args.seed), batch_size=args.batch_size, shuffle=False, num_workers=0)
    validation_loader = DataLoader(GlassesDataset(validation_records, False, args.seed + 1), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(GlassesDataset(test_records, False, args.seed + 2), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = GlassesNet().to(device)
    print("Extracting pretrained eye-ROI features...", flush=True)
    train_embeddings, train_labels = extract_embeddings(model, train_loader, device)
    validation_embeddings, validation_labels = extract_embeddings(model, validation_loader, device)
    test_embeddings, test_labels = extract_embeddings(model, test_loader, device)
    print(f"Embedding shape: {tuple(train_embeddings.shape)}", flush=True)

    positive_count = sum(record.label for record in train_records)
    negative_count = len(train_records) - positive_count
    pos_weight = torch.tensor([negative_count / max(1, positive_count)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    head = model.backbone.classifier[-1]
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    embedding_loader = DataLoader(TensorDataset(train_embeddings, train_labels), batch_size=args.batch_size, shuffle=True, num_workers=0)

    best_score = -math.inf
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, args.epochs + 1):
        head.train()
        loss_total = 0.0
        sample_total = 0
        for inputs, labels in embedding_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(inputs).squeeze(1), labels)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item()) * len(labels)
            sample_total += len(labels)
        scheduler.step()
        metrics = evaluate_embeddings(head, validation_embeddings, validation_labels, device)
        score = float(metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={loss_total / max(1, sample_total):.4f} "
            f"val_acc={metrics['accuracy']:.3f} val_balanced={score:.3f}",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a model state.")
    head.load_state_dict(best_state)
    test_metrics = evaluate_embeddings(head, test_embeddings, test_labels, device)
    print(f"test: {json.dumps(test_metrics, sort_keys=True)}", flush=True)

    model.eval().cpu()
    dummy = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["logit"],
        dynamic_axes={"input": {0: "N"}, "logit": {0: "N"}},
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported {output_path}", flush=True)
    if args.write_metadata:
        output_path.with_suffix(".json").write_text(json.dumps({"test": test_metrics}, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="training_data/glasses_v1/raw")
    parser.add_argument("--output", default="backend/facefinder/models/trained/glasses_v1.onnx")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="")
    parser.add_argument("--write-metadata", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
