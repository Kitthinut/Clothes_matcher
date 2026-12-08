#!/usr/bin/env python3
"""Train a masked multi-head garment-crop attribute classifier."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

DEFAULT_DATASET = ROOT / "multi-models" / "dataset_attr"
DEFAULT_OUT = ROOT / "multi-models"
LOCAL_HEADS = {"neck", "sleeve_left", "sleeve_right"}


def _classification_metrics(records: list[dict], classes: dict):
    test_models = ROOT / "test_models"
    if str(test_models) not in sys.path:
        sys.path.insert(0, str(test_models))
    import tester
    return tester._classification_report(records, classes)


def masked_multhead_loss(outputs, targets, class_weights=None,
                         label_smoothing: float = 0.1):
    """Sum cross-entropies only for target indices >= 0."""
    import torch.nn.functional as functional

    total = None
    for head, logits in outputs.items():
        target = targets[head].long()
        mask = target >= 0
        if not bool(mask.any()):
            continue
        weight = (class_weights or {}).get(head)
        loss = functional.cross_entropy(
            logits[mask], target[mask],
            weight=weight,
            label_smoothing=label_smoothing,
        )
        total = loss if total is None else total + loss
    if total is None:
        first = next(iter(outputs.values()))
        return first.sum() * 0.0
    return total


def _torch_components():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms
    return torch, nn, DataLoader, Dataset, models, transforms


def _image_transforms(training: bool = False):
    torch, _nn, _loader, _dataset, _models, transforms = _torch_components()
    operations = []
    if training:
        operations.extend([
            transforms.ColorJitter(brightness=0.12, contrast=0.12,
                                   saturation=0.10, hue=0.02),
            transforms.RandomAffine(degrees=5, translate=(0.02, 0.02),
                                    scale=(0.95, 1.05)),
        ])
    operations.extend([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])
    return transforms.Compose(operations)


def _build_model(classes: dict[str, list[str]], pretrained: bool = False):
    _torch, nn, _loader, _dataset, models, _transforms = _torch_components()
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    backbone = models.mobilenet_v3_small(weights=weights)
    feature_count = backbone.classifier[0].in_features
    backbone.classifier = nn.Identity()

    class MultiHeadClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.heads = nn.ModuleDict({
                head: nn.Sequential(
                    nn.Dropout(p=0.2),
                    nn.Linear(feature_count, len(values)),
                )
                for head, values in classes.items()
            })

        def forward(self, full_crop, upper_crop):
            full_features = self.backbone(full_crop)
            upper_features = self.backbone(upper_crop)
            return {
                head: self.heads[head](
                    upper_features if head in LOCAL_HEADS else full_features)
                for head in self.heads
            }

    return MultiHeadClassifier()


def load_attribute_model(weights_path: Path, meta_path: Path | None = None,
                         device_name: str | None = None):
    import torch

    weights_path = Path(weights_path).resolve()
    metadata_path = Path(meta_path) if meta_path else weights_path.with_suffix(".meta.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Attribute model metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes = metadata.get("classes")
    if not isinstance(classes, dict) or not classes:
        raise ValueError(f"Invalid attribute class mapping: {metadata_path}")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = _build_model(classes, pretrained=False).to(device)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Attribute weights not found: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, metadata, classes, device, _image_transforms()


def classify_crops(model, full_crop, upper_crop, classes: dict, device,
                   transform) -> dict:
    import torch

    full_tensor = transform(full_crop.convert("RGB")).unsqueeze(0).to(device)
    upper_tensor = transform(upper_crop.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(full_tensor, upper_tensor)
        return {
            head: [
                {"class": classes[head][index], "confidence": float(probability)}
                for index, probability in sorted(
                    enumerate(torch.softmax(logits[0], dim=0).cpu().tolist()),
                    key=lambda pair: pair[1], reverse=True,
                )[:2]
            ]
            for head, logits in outputs.items()
        }


def _load_rows(dataset_dir: Path) -> tuple[list[dict], dict]:
    report_path = dataset_dir / "attr_report.json"
    labels_path = dataset_dir / "labels.csv"
    if not report_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            f"Attribute dataset incomplete: expected {report_path} and {labels_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    classes = report.get("classes")
    if not isinstance(classes, dict) or not classes:
        raise ValueError(f"Invalid head class mapping in {report_path}")
    with labels_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row.get("split") not in {"train", "val", "test"}:
            raise ValueError(f"Invalid or missing split in {labels_path}")
    return rows, {head: [str(value) for value in values]
                  for head, values in classes.items()}


def _target_indices(row: dict, classes: dict[str, list[str]]) -> dict[str, int]:
    indices = {}
    for head, values in classes.items():
        value = row.get(f"target_{head}", "-1")
        try:
            indices[head] = values.index(value)
        except ValueError:
            indices[head] = -1
    return indices


def _dataset(dataset_dir: Path, rows: list[dict], classes: dict,
             training: bool = False):
    torch, _nn, _loader, Dataset, _models, _transforms = _torch_components()
    transform = _image_transforms(training)

    class CropRows(Dataset):
        def __init__(self):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            from PIL import Image

            row = self.rows[index]
            with Image.open(dataset_dir / row["crop_path"]) as image:
                full_crop = transform(image.convert("RGB"))
            with Image.open(dataset_dir / row["upper_crop_path"]) as image:
                upper_crop = transform(image.convert("RGB"))
            targets = {
                head: torch.tensor(index_value, dtype=torch.long)
                for head, index_value in _target_indices(row, classes).items()
            }
            metadata = {
                "garment_type": row.get("garment_type", ""),
                "worn": row.get("worn", ""),
            }
            return full_crop, upper_crop, targets, metadata

    return CropRows()


def _class_weights(rows: list[dict], classes: dict[str, list[str]], device):
    torch, _nn, _loader, _dataset, _models, _transforms = _torch_components()
    weights = {}
    for head, values in classes.items():
        counts = Counter()
        for row in rows:
            target = _target_indices(row, classes)[head]
            if target >= 0:
                counts[target] += 1
        total = sum(counts.values())
        raw = [total / (len(values) * counts[index]) if counts[index] else 0.0
               for index in range(len(values))]
        positive = [value for value in raw if value > 0]
        scale = sum(positive) / len(positive) if positive else 1.0
        weights[head] = torch.tensor(
            [value / scale for value in raw], dtype=torch.float32, device=device
        )
    return weights


def _confidence_thresholds(records: list[dict], classes: dict) -> dict:
    thresholds = {}
    for head, values in classes.items():
        thresholds[head] = {}
        examples = []
        for row in records:
            true_value = (row.get("targets") or {}).get(head)
            if true_value is None:
                continue
            examples.append((true_value, (row.get("probabilities") or {}).get(head, {})))
        for value in values:
            if not any(true == value for true, _probabilities in examples):
                thresholds[head][value] = 0.5
                continue
            scores = sorted({
                float(probabilities.get(value, 0.0))
                for _true, probabilities in examples
            })
            best_threshold, best_f1 = 0.5, -1.0
            for threshold in scores or [0.5]:
                tp = sum(true == value and probs.get(value, 0.0) >= threshold
                         for true, probs in examples)
                fp = sum(true != value and probs.get(value, 0.0) >= threshold
                         for true, probs in examples)
                fn = sum(true == value and probs.get(value, 0.0) < threshold
                         for true, probs in examples)
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                if f1 > best_f1:
                    best_threshold, best_f1 = threshold, f1
            thresholds[head][value] = round(float(best_threshold), 6)
    return thresholds


def _evaluate_with_probabilities(model, loader, classes, device):
    import torch
    import torch.nn.functional as functional

    model.eval()
    records = []
    total_loss, batches = 0.0, 0
    with torch.no_grad():
        for full_crop, upper_crop, targets, metadata in loader:
            full_crop, upper_crop = full_crop.to(device), upper_crop.to(device)
            targets = {head: values.to(device) for head, values in targets.items()}
            outputs = model(full_crop, upper_crop)
            losses = []
            for head, logits in outputs.items():
                mask = targets[head] >= 0
                if bool(mask.any()):
                    losses.append(functional.cross_entropy(logits[mask], targets[head][mask]))
            if losses:
                total_loss += float(torch.stack(losses).mean().item())
                batches += 1
            probabilities = {head: torch.softmax(logits, dim=1)
                             for head, logits in outputs.items()}
            for index in range(full_crop.shape[0]):
                row = {
                    "garment_type": metadata["garment_type"][index],
                    "worn": metadata["worn"][index],
                    "targets": {},
                    "predictions": {},
                    "probabilities": {},
                }
                for head in classes:
                    target = int(targets[head][index].item())
                    head_probs = probabilities[head][index].cpu().tolist()
                    pred_idx = max(range(len(head_probs)), key=head_probs.__getitem__)
                    row["predictions"][head] = classes[head][pred_idx]
                    row["probabilities"][head] = dict(zip(classes[head], head_probs))
                    if target >= 0:
                        row["targets"][head] = classes[head][target]
                records.append(row)
    return (
        total_loss / batches if batches else 0.0,
        _classification_metrics(records, classes),
        records,
    )


def _train_fold(dataset_dir: Path, train_rows: list[dict], val_rows: list[dict],
                classes: dict, *, epochs: int, batch_size: int, patience: int,
                learning_rate: float, device, seed: int, pretrained: bool) -> dict:
    torch, _nn, DataLoader, _Dataset, _models, _transforms = _torch_components()
    random.seed(seed)
    torch.manual_seed(seed)
    training_loader = DataLoader(
        _dataset(dataset_dir, train_rows, classes, training=True),
        batch_size=batch_size, shuffle=True, num_workers=0,
    )
    validation_loader = DataLoader(
        _dataset(dataset_dir, val_rows, classes),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model = _build_model(classes, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    weights = _class_weights(train_rows, classes, device)
    best_score, best_loss, best_state, best_records = -1.0, float("inf"), None, []
    stale_epochs = 0
    for epoch in range(epochs):
        model.train()
        for full_crop, upper_crop, targets, _metadata in training_loader:
            full_crop = full_crop.to(device)
            upper_crop = upper_crop.to(device)
            targets = {head: values.to(device) for head, values in targets.items()}
            outputs = model(full_crop, upper_crop)
            loss = masked_multhead_loss(outputs, targets, weights)
            if not loss.requires_grad or not torch.isfinite(loss):
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        val_loss, metrics, records = _evaluate_with_probabilities(
            model, validation_loader, classes, device)
        per_head = metrics.get("per_head") or {}
        supported = [float(item["macro_f1"]) for item in per_head.values()
                     if int(item.get("support", 0)) > 0]
        score = sum(supported) / len(supported) if supported else -val_loss
        print(f"  epoch {epoch + 1}/{epochs}: val_loss={val_loss:.4f} "
              f"macro_f1={score:.4f}")
        if score > best_score or (score == best_score and val_loss < best_loss):
            best_score, best_loss = score, val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_records = records
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training produced no valid checkpoint")
    model.load_state_dict(best_state)
    return {
        "state_dict": best_state,
        "validation": _evaluate_with_probabilities(
            model, validation_loader, classes, device)[1],
        "validation_records": best_records,
        "validation_loss": best_loss,
        "epochs": epoch + 1,
    }


def _folds(rows: list[dict], count: int) -> list[tuple[list[dict], list[dict]]]:
    partitions = [[] for _ in range(count)]
    worn_groups: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        worn = str(row.get("worn") or "<missing>")
        source = str(row.get("source_json") or row.get("crop_path") or "")
        worn_groups.setdefault(worn, {}).setdefault(source, []).append(row)
    for group in worn_groups.values():
        ordered = sorted(
            group.items(),
            key=lambda item: hashlib.sha1(item[0].encode()).hexdigest(),
        )
        for index, (_source, source_rows) in enumerate(ordered):
            partitions[index % count].extend(source_rows)
    return [
        ([row for fold_index, part in enumerate(partitions) if fold_index != index
          for row in part], partitions[index])
        for index in range(count)
    ]


def _next_version(out: Path) -> int:
    numbers = []
    for path in out.glob("attr_v*.pt"):
        try:
            numbers.append(int(path.stem.removeprefix("attr_v")))
        except ValueError:
            continue
    return max(numbers, default=-1) + 1


def train_attr(dataset_dir: Path, out: Path, *, epochs: int = 50,
               batch_size: int = 16, patience: int = 8, learning_rate: float = 1e-3,
               device_name: str | None = None, seed: int = 0, kfold: int = 0,
               pretrained: bool = True) -> dict:
    torch, _nn, DataLoader, _Dataset, _models, _transforms = _torch_components()
    dataset_dir, out = Path(dataset_dir).resolve(), Path(out).resolve()
    rows, classes = _load_rows(dataset_dir)
    if epochs <= 0 or batch_size <= 0 or patience <= 0:
        raise ValueError("epochs, batch size, and patience must be positive")
    if kfold < 0:
        raise ValueError("--kfold must be zero or at least 2")
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not train_rows:
        raise ValueError("No training crops found in the train split")
    if kfold and (kfold < 2 or kfold > len(train_rows)):
        raise ValueError(f"--kfold must be 0 or between 2 and {len(train_rows)}")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    version = _next_version(out)
    tag = f"attr_v{version}"
    out.mkdir(parents=True, exist_ok=True)

    if kfold:
        folds = _folds(train_rows, kfold)
    else:
        folds = [(train_rows, val_rows)]
    best_fold = None
    fold_reports = []
    for fold_index, (fold_train, fold_val) in enumerate(folds):
        print(f"Training {tag}, fold {fold_index + 1}/{len(folds)} "
              f"({len(fold_train)} train / {len(fold_val)} validation crops)")
        fold = _train_fold(
            dataset_dir, fold_train, fold_val or val_rows, classes,
            epochs=epochs, batch_size=batch_size, patience=patience,
            learning_rate=learning_rate, device=device, seed=seed + fold_index,
            pretrained=pretrained,
        )
        fold_reports.append({
            "fold": fold_index + 1,
            "epochs": fold["epochs"],
            "validation_loss": fold["validation_loss"],
            "validation": fold["validation"],
        })
        fold_score = sum(
            float(metric["macro_f1"])
            for metric in (fold["validation"].get("per_head") or {}).values()
            if int(metric.get("support", 0)) > 0
        )
        supported_heads = sum(
            1 for metric in (fold["validation"].get("per_head") or {}).values()
            if int(metric.get("support", 0)) > 0
        )
        fold_score /= max(1, supported_heads)
        if best_fold is None or fold_score > best_fold["score"]:
            best_fold = {**fold, "score": fold_score, "fold_index": fold_index}

    if best_fold is None:
        raise RuntimeError("No attribute-training fold completed")
    weights_path = out / f"{tag}.pt"
    torch.save(best_fold["state_dict"], weights_path)

    validation_records = best_fold["validation_records"]
    thresholds = _confidence_thresholds(validation_records, classes)
    test_metrics = None
    if test_rows:
        test_loader = DataLoader(
            _dataset(dataset_dir, test_rows, classes),
            batch_size=batch_size, shuffle=False, num_workers=0,
        )
        model = _build_model(classes, pretrained=False).to(device)
        model.load_state_dict(best_fold["state_dict"])
        _loss, test_metrics, _records = _evaluate_with_probabilities(
            model, test_loader, classes, device)
    meta = {
        "version": version,
        "weights": weights_path.name,
        "classes": classes,
        "heads": list(classes),
        "counts": json.loads((dataset_dir / "attr_report.json").read_text(
            encoding="utf-8")).get("counts", {}),
        "thresholds": thresholds,
        "validation": best_fold["validation"],
        "test": test_metrics,
        "folds": fold_reports if kfold else [],
        "kfold": kfold,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "backbone": "mobilenet_v3_small",
        "device": str(device),
        "epochs": epochs,
        "early_stopping_patience": patience,
        "label_smoothing": 0.1,
        "local_crop_heads": sorted(LOCAL_HEADS),
    }
    meta_path = out / f"{tag}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {weights_path}")
    print(f"Metadata: {meta_path}")
    print("  per-head validation: " + json.dumps(
        best_fold["validation"].get("per_head", {}), ensure_ascii=False))
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the masked multi-head attribute classifier."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kfold", type=int, default=0,
                        help="cross-validate train crops across N folds (0 disables)")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    train_attr(
        args.dataset, args.out, epochs=args.epochs, batch_size=args.batch,
        patience=args.patience, learning_rate=args.lr, device_name=args.device,
        seed=args.seed, kfold=args.kfold, pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
