#!/usr/bin/env python3
"""Build and train an image-level on-body vs flat/hanging classifier."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

from build_dataset import SPLITS
from build_garment_dataset import DEFAULT_DATA, DEFAULT_SOURCE

DEFAULT_MODELS = ROOT / "multi-models"
DEFAULT_DATASET = DEFAULT_MODELS / "dataset_worn"
ALLOWED_WORN = {"on_body", "flat", "hanging", "flat_hanging", "flat/hanging"}
WORN_CLASS = {
    "on_body": "on_body",
    "flat": "flat_hanging",
    "hanging": "flat_hanging",
    "flat_hanging": "flat_hanging",
    "flat/hanging": "flat_hanging",
}
VERSION_RE = re.compile(r"^worn_v(\d+)\.pt$")


def build_worn_dataset(data_dir: Path, source_dataset: Path, out: Path) -> dict:
    data_dir, source_dataset, out = (
        Path(data_dir).resolve(), Path(source_dataset).resolve(), Path(out).resolve()
    )
    status_path = source_dataset / "head_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"head status not found: {status_path}")
    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    records = status_data.get("images") if isinstance(status_data, dict) else None
    if not isinstance(records, dict):
        raise ValueError(f"invalid head status file: {status_path}")

    raw_counts = Counter(
        str(record.get("worn")) if record.get("worn") is not None else "<missing>"
        for record in records.values()
    )
    print("Exact worn strings found: " + json.dumps(dict(sorted(raw_counts.items()))))
    unexpected = sorted(
        value for value in raw_counts if value not in ALLOWED_WORN
    )
    if unexpected:
        raise ValueError(
            "Unexpected or missing worn values: " + ", ".join(unexpected)
            + ". Expected exact values: " + ", ".join(sorted(ALLOWED_WORN))
        )

    for split in SPLITS:
        split_dir = out / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for class_name in ("on_body", "flat_hanging"):
            (split_dir / class_name).mkdir(parents=True, exist_ok=True)

    counts = {split: Counter() for split in SPLITS}
    for source_json, record in sorted(records.items()):
        raw_worn = str(record["worn"])
        label = WORN_CLASS[raw_worn]
        split = record.get("split")
        if split not in SPLITS:
            raise ValueError(f"invalid split {split!r} in head status for {source_json}")
        source_image = data_dir / str(record["image"])
        if not source_image.is_file():
            raise FileNotFoundError(f"source image missing for {source_json}: {source_image}")
        destination = out / split / label / (
            str(record["image_id"]) + source_image.suffix.lower()
        )
        shutil.copy2(source_image, destination)
        counts[split][label] += 1

    report = {
        "classes": ["on_body", "flat_hanging"],
        "raw_worn_values": dict(sorted(raw_counts.items())),
        "images": {
            split: dict(counts[split]) for split in SPLITS
        },
        "split_source": str(status_path),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Worn dataset -> {out}")
    for split in SPLITS:
        print(f"  {split}: on_body={counts[split]['on_body']} "
              f"flat/hanging={counts[split]['flat_hanging']}")
    return report


def _next_version(out: Path) -> int:
    numbers = [
        int(match.group(1))
        for path in out.glob("worn_v*.pt")
        if (match := VERSION_RE.match(path.name))
    ]
    return max(numbers, default=-1) + 1


def train_worn(dataset: Path, out: Path, *, epochs: int = 50, imgsz: int = 800,
               batch: int = 16, patience: int = 10, device: str | None = None,
               seed: int = 0, model_name: str = "yolo11n-cls.pt") -> Path:
    from ultralytics import YOLO

    dataset, out = Path(dataset).resolve(), Path(out).resolve()
    report_path = dataset / "dataset_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Worn dataset report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("classes") != ["on_body", "flat_hanging"]:
        raise ValueError(f"Invalid worn class contract in {report_path}")
    version = _next_version(out)
    tag = f"worn_v{version}"
    model = YOLO(model_name)
    options = {
        "data": str(dataset),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "project": str(out / "worn_runs"),
        "name": tag,
        "exist_ok": True,
        "seed": seed,
    }
    if device:
        options["device"] = device
    model.train(**options)
    best = out / "worn_runs" / tag / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training completed without best weights: {best}")
    weights = out / f"{tag}.pt"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, weights)
    meta = {
        "version": version,
        "weights": weights.name,
        "classes": ["on_body", "flat_hanging"],
        "raw_worn_values": report.get("raw_worn_values", {}),
        "dataset": str(dataset),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "base_model": model_name,
        "params": {
            "epochs": epochs, "imgsz": imgsz, "batch": batch,
            "patience": patience, "seed": seed, "device": device or "",
        },
    }
    (out / f"{tag}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "worn_latest.json").write_text(
        json.dumps({"latest": tag}, indent=2), encoding="utf-8"
    )
    print(f"Saved worn classifier: {weights}")
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and train the on-body vs flat/hanging classifier."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--model", default="yolo11n-cls.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-build", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if not args.skip_build:
        build_worn_dataset(args.data, args.source_dataset, args.dataset)
    train_worn(
        args.dataset, args.out, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, patience=args.patience, device=args.device,
        seed=args.seed, model_name=args.model,
    )


if __name__ == "__main__":
    main()
