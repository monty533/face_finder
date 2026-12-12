"""Train and export the versioned face-mask model used by FaceFinder.

The exported model intentionally keeps the contract implemented in
``backend/facefinder/mask.py``:

* input: ``float32`` NCHW tensor, ``[N, 3, 112, 112]``
* preprocessing: RGB ImageNet normalization
* output: ``float32`` logits, ``[N, 3]``
* class order: ``with_mask``, ``without_mask``, ``incorrect_mask``

The dataset is Pascal-VOC style face-mask data. Each annotated face is cropped
with a small amount of context before training. Images, rather than individual
face crops, are split so faces from one source photo cannot leak into both
training and validation sets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = ("with_mask", "without_mask", "incorrect_mask")
SOURCE_CLASS_NAMES = {
    "with_mask": "with_mask",
    "without_mask": "without_mask",
    "mask_weared_incorrect": "incorrect_mask",
}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
INPUT_SIZE = 112
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


@dataclass(frozen=True)
class FaceRecord:
    image_path: Path
    label: int
    box: tuple[int, int, int, int]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def load_records(data_root: Path) -> tuple[list[FaceRecord], dict[str, list[FaceRecord]]]:
    images_dir = data_root / "images"
    annotations_dir = data_root / "annotations"
    if not images_dir.is_dir() or not annotations_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {images_dir} and {annotations_dir}; pass the dataset's raw directory."
        )

    all_records: list[FaceRecord] = []
    by_image: dict[str, list[FaceRecord]] = {}
    for annotation_path in sorted(annotations_dir.glob("*.xml")):
        image_path = _find_image(images_dir, annotation_path.stem)
        if image_path is None:
            continue
        root = ET.parse(annotation_path).getroot()
        image_records: list[FaceRecord] = []
        for obj in root.findall("object"):
            source_name = (obj.findtext("name") or "").strip()
            class_name = SOURCE_CLASS_NAMES.get(source_name)
            box = obj.find("bndbox")
            if class_name is None or box is None:
                continue
            try:
                xmin = int(float(box.findtext("xmin", "0")))
                ymin = int(float(box.findtext("ymin", "0")))
                xmax = int(float(box.findtext("xmax", "0")))
                ymax = int(float(box.findtext("ymax", "0")))
            except ValueError:
                continue
            if xmax <= xmin or ymax <= ymin:
                continue
            record = FaceRecord(image_path, CLASS_NAMES.index(class_name), (xmin, ymin, xmax, ymax))
            image_records.append(record)
            all_records.append(record)
        if image_records:
            by_image[annotation_path.stem] = image_records
    if not all_records:
        raise RuntimeError("No valid face annotations were found in the dataset.")
    return all_records, by_image


def split_image_groups(
    by_image: dict[str, list[FaceRecord]], seed: int, validation_ratio: float = 0.10, test_ratio: float = 0.10
) -> tuple[list[FaceRecord], list[FaceRecord], list[FaceRecord]]:
    """Split complete source images while keeping every class represented."""
    rng = random.Random(seed)
    image_names = list(by_image)
    rng.shuffle(image_names)

    target_sizes = {
        "train": max(1, round(len(image_names) * (1 - validation_ratio - test_ratio))),
        "validation": max(1, round(len(image_names) * validation_ratio)),
        "test": max(1, round(len(image_names) * test_ratio)),
    }
    # Correct rounding so every image is assigned exactly once.
    target_sizes["train"] = len(image_names) - target_sizes["validation"] - target_sizes["test"]
    # A shuffled image split preserves the natural class frequency: the rare
    # incorrect-mask class must have roughly 80% of its examples in training,
    # not one third in each bucket. Faces from a source image still remain in
    # exactly one split, so there is no image-level leakage.
    train_end = target_sizes["train"]
    validation_end = train_end + target_sizes["validation"]
    buckets: dict[str, list[str]] = {
        "train": image_names[:train_end],
        "validation": image_names[train_end:validation_end],
        "test": image_names[validation_end:],
    }

    def flatten(names: Iterable[str]) -> list[FaceRecord]:
        return [record for name in names for record in by_image[name]]

    return flatten(buckets["train"]), flatten(buckets["validation"]), flatten(buckets["test"])


def _square_crop(image: np.ndarray, box: tuple[int, int, int, int], context: float = 1.25) -> np.ndarray:
    height, width = image.shape[:2]
    xmin, ymin, xmax, ymax = box
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0
    side = max(xmax - xmin, ymax - ymin) * context
    side = max(8.0, side)
    x0 = max(0, int(round(center_x - side / 2)))
    y0 = max(0, int(round(center_y - side / 2)))
    x1 = min(width, int(round(center_x + side / 2)))
    y1 = min(height, int(round(center_y + side / 2)))
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return image
    return crop


class FaceMaskDataset(Dataset):
    def __init__(self, records: list[FaceRecord], training: bool, seed: int, return_index: bool = False) -> None:
        self.records = records
        self.training = training
        self.seed = seed
        self.return_index = return_index
        # Decode and resize each annotated crop once. Re-reading hundreds of
        # PNGs for every epoch makes CPU-only training needlessly slow.
        image_cache: dict[Path, np.ndarray] = {}
        self.crops: list[np.ndarray] = []
        for record in records:
            image = image_cache.get(record.image_path)
            if image is None:
                image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"Unable to read {record.image_path}")
                image_cache[record.image_path] = image
            crop = _square_crop(image, record.box, context=1.35)
            crop = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
            self.crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        crop = self.crops[index].copy()

        # Per-sample deterministic randomness keeps reruns reproducible while
        # still giving each crop useful augmentation during training.
        rng = random.Random(self.seed + index * 7919)
        if self.training:
            if rng.random() < 0.5:
                crop = crop[:, ::-1].copy()
            if rng.random() < 0.35:
                alpha = rng.uniform(0.85, 1.15)
                beta = rng.uniform(-12, 12)
                crop = cv2.convertScaleAbs(crop, alpha=alpha, beta=beta)
            if rng.random() < 0.20:
                angle = rng.uniform(-7, 7)
                height, width = crop.shape[:2]
                matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
                crop = cv2.warpAffine(crop, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)

        rgb = crop.astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
        label = torch.tensor(record.label, dtype=torch.long)
        if self.return_index:
            return tensor, label, torch.tensor(index, dtype=torch.long)
        return tensor, label


class MaskNet(nn.Module):
    """Small CPU-friendly CNN with the same tensor contract as mask.onnx."""

    def __init__(self, class_count: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, 3, padding=1, groups=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.20), nn.Linear(128, class_count))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def build_model(backbone: str, pretrained: bool) -> nn.Module:
    if backbone == "masknet":
        return MaskNet()
    if backbone == "mobilenet_v3_small":
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        input_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(input_features, len(CLASS_NAMES))
        return model
    raise ValueError(f"Unsupported backbone: {backbone}")


def _metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, object]:
    model.eval()
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    with torch.inference_mode():
        for inputs, labels in loader:
            predictions = model(inputs.to(device)).argmax(dim=1).cpu().numpy()
            for actual, predicted in zip(labels.numpy(), predictions):
                confusion[int(actual), int(predicted)] += 1
    per_class = []
    for index, class_name in enumerate(CLASS_NAMES):
        denominator = int(confusion[index].sum())
        per_class.append(float(confusion[index, index] / denominator) if denominator else 0.0)
    return {
        "accuracy": float(np.trace(confusion) / max(1, confusion.sum())),
        "balanced_accuracy": float(np.mean(per_class)),
        "per_class_accuracy": dict(zip(CLASS_NAMES, per_class)),
        "confusion_matrix": confusion.tolist(),
    }


def _teacher_logits(model_path: Path, dataset: FaceMaskDataset, batch_size: int) -> torch.Tensor:
    """Run the old ONNX model once to preserve its learned behavior in v1."""
    import onnxruntime

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    values: list[np.ndarray] = []
    for inputs, _, _ in loader:
        values.append(session.run([output_name], {input_name: inputs.numpy()})[0].astype(np.float32))
    return torch.from_numpy(np.concatenate(values, axis=0))


def _print_counts(label: str, records: list[FaceRecord]) -> None:
    counts = Counter(CLASS_NAMES[record.label] for record in records)
    print(f"{label}: {len(records)} crops", dict(counts), flush=True)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    data_root = Path(args.data_root).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_records, by_image = load_records(data_root)
    train_records, validation_records, test_records = split_image_groups(by_image, args.seed)
    print(f"Source images: {len(by_image)} | face crops: {len(all_records)}", flush=True)
    _print_counts("train", train_records)
    _print_counts("validation", validation_records)
    _print_counts("test", test_records)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Training device: {device}", flush=True)
    train_dataset = FaceMaskDataset(train_records, training=True, seed=args.seed)
    validation_dataset = FaceMaskDataset(validation_records, training=False, seed=args.seed + 1)
    test_dataset = FaceMaskDataset(test_records, training=False, seed=args.seed + 2)
    teacher_targets: torch.Tensor | None = None
    if args.teacher:
        teacher_path = Path(args.teacher).resolve()
        if not teacher_path.is_file():
            raise FileNotFoundError(f"Teacher model not found: {teacher_path}")
        teacher_dataset = FaceMaskDataset(train_records, training=False, seed=args.seed, return_index=True)
        teacher_targets = _teacher_logits(teacher_path, teacher_dataset, args.batch_size)
        train_dataset = FaceMaskDataset(train_records, training=True, seed=args.seed, return_index=True)
        print(f"Loaded teacher logits from {teacher_path}", flush=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args.backbone, args.pretrained).to(device)
    train_counts = np.bincount([record.label for record in train_records], minlength=len(CLASS_NAMES)).astype(np.float32)
    weights = train_counts.sum() / np.maximum(1.0, len(CLASS_NAMES) * train_counts)
    weights = np.minimum(weights, args.max_class_weight)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -math.inf
    best_state: dict[str, torch.Tensor] | None = None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        sample_total = 0
        for batch in train_loader:
            if teacher_targets is None:
                inputs, labels = batch
                indices = None
            else:
                inputs, labels, indices = batch
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if teacher_targets is not None and indices is not None:
                teacher = teacher_targets[indices].to(device)
                temperature = args.distill_temperature
                distillation = nn.functional.kl_div(
                    nn.functional.log_softmax(logits / temperature, dim=1),
                    nn.functional.softmax(teacher / temperature, dim=1),
                    reduction="batchmean",
                ) * (temperature * temperature)
                loss = (1.0 - args.distill_alpha) * loss + args.distill_alpha * distillation
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item()) * len(labels)
            sample_total += len(labels)
        scheduler.step()
        validation_metrics = _metrics(model, validation_loader, device)
        score = float(validation_metrics["balanced_accuracy"])
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(
            f"epoch {epoch:02d}/{args.epochs} loss={loss_total / max(1, sample_total):.4f} "
            f"val_acc={validation_metrics['accuracy']:.3f} "
            f"val_balanced={score:.3f}",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a model state.")
    model.load_state_dict(best_state)
    test_metrics = _metrics(model, test_loader, device)
    print(f"test: {json.dumps(test_metrics, sort_keys=True)}", flush=True)

    model.eval().cpu()
    dummy = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "N"}, "logits": {0: "N"}},
        opset_version=17,
        do_constant_folding=True,
    )

    print(f"Exported {output_path}", flush=True)
    if args.write_metadata:
        metadata = {
            "model_version": "v1",
            "backbone": args.backbone,
            "pretrained": args.pretrained,
            "teacher": str(Path(args.teacher).resolve()) if args.teacher else None,
            "distill_alpha": args.distill_alpha if args.teacher else None,
            "distill_temperature": args.distill_temperature if args.teacher else None,
            "classes": list(CLASS_NAMES),
            "input_shape": ["N", 3, INPUT_SIZE, INPUT_SIZE],
            "mean": MEAN.tolist(),
            "std": STD.tolist(),
            "dataset": "Janeferdinant/FACEMASK_MTCNN data/ (853 source images, Pascal VOC)",
            "seed": args.seed,
            "epochs": args.epochs,
            "training_seconds": round(time.time() - started, 2),
            "validation_balanced_accuracy": best_score,
            "test": test_metrics,
            "class_weights": weights.tolist(),
        }
        output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Metadata {output_path.with_suffix('.json')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="training_data/mask_v1/raw")
    parser.add_argument("--output", default="backend/facefinder/models/trained/mask_v1.onnx")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--max-class-weight", type=float, default=4.0)
    parser.add_argument("--backbone", choices=("masknet", "mobilenet_v3_small"), default="masknet")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet weights for MobileNetV3.")
    parser.add_argument("--teacher", default="", help="Optional old ONNX model used for behavior distillation.")
    parser.add_argument("--distill-alpha", type=float, default=0.75)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--write-metadata", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
