#!/usr/bin/env python3
"""Train versioned YOLO top/bottom garment detection weights."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

from build_garment_dataset import (
    DEFAULT_DATA, DEFAULT_OUT as DEFAULT_DATASET, DEFAULT_SOURCE,
    build_garment_dataset,
)

DEFAULT_MODELS = ROOT / "multi-models"
VERSION_RE = re.compile(r"^garment_v(\d+)\.pt$")


def _next_version(out: Path) -> int:
    versions = [
        int(match.group(1))
        for path in out.glob("garment_v*.pt")
        if (match := VERSION_RE.match(path.name))
    ]
    return max(versions, default=-1) + 1


def train_garment(dataset_dir: Path, out: Path, *, epochs: int = 100,
                  imgsz: int = 800, batch: int = 16, patience: int = 30,
                  device: str | None = None, seed: int = 0,
                  model_name: str = "yolo11n.pt") -> Path:
    from ultralytics import YOLO

    dataset_dir, out = Path(dataset_dir).resolve(), Path(out).resolve()
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Garment dataset data.yaml not found: {data_yaml}")
    version = _next_version(out)
    tag = f"garment_v{version}"
    model = YOLO(model_name)
    options = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "rect": False,
        "project": str(out / "garment_runs"),
        "name": tag,
        "exist_ok": True,
        "seed": seed,
    }
    if device:
        options["device"] = device
    print(f"Training {tag}: {data_yaml}")
    model.train(**options)
    best = out / "garment_runs" / tag / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training completed without best weights: {best}")
    weights = out / f"{tag}.pt"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, weights)
    meta = {
        "version": version,
        "weights": weights.name,
        "classes": ["top", "bottom"],
        "dataset": str(dataset_dir),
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
    (out / "garment_latest.json").write_text(
        json.dumps({"latest": tag}, indent=2), encoding="utf-8"
    )
    print(f"Saved garment detector: {weights}")
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and train the top/bottom garment detector."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--flip", action="store_true",
                        help="include horizontally flipped twins in the source split")
    parser.add_argument("--greyscale", action="store_true",
                        help="include greyscale twins in the source split")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if not args.skip_build:
        build_garment_dataset(
            args.data, args.source_dataset, args.dataset,
            flip=args.flip, greyscale=args.greyscale,
        )
    train_garment(
        args.dataset, args.out, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, patience=args.patience, device=args.device,
        seed=args.seed, model_name=args.model,
    )


if __name__ == "__main__":
    main()
