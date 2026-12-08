#!/usr/bin/env python3
"""Build a two-class garment detector dataset from shared head-status records."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageOps

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

from build_dataset import SPLITS

PROJECT_ROOT = ROOT.parent
DEFAULT_DATA = PROJECT_ROOT / "data"
DEFAULT_SOURCE = ROOT / "multi-models" / "dataset"
DEFAULT_OUT = ROOT / "multi-models" / "dataset_garment"
GARMENT_IDS = {"top": 0, "bottom": 1}


def build_garment_dataset(data_dir: Path, source_dataset: Path, out: Path, *,
                          flip: bool = False, greyscale: bool = False) -> dict:
    data_dir, source_dataset, out = (
        Path(data_dir).resolve(), Path(source_dataset).resolve(), Path(out).resolve()
    )
    if out in (data_dir, source_dataset):
        raise ValueError("--out must be separate from the source data and dataset")
    status_path = source_dataset / "head_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"head status not found: {status_path}")
    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    records = status_data.get("images") if isinstance(status_data, dict) else None
    if not isinstance(records, dict):
        raise ValueError(f"invalid head status file: {status_path}")

    for split in SPLITS:
        image_dir = out / "images" / split
        label_dir = out / "labels" / split
        if image_dir.exists():
            shutil.rmtree(image_dir)
        if label_dir.exists():
            shutil.rmtree(label_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

    image_counts = Counter()
    garment_counts = Counter()
    worn_counts = {split: Counter() for split in SPLITS}
    variant_counts = Counter()
    skipped_no_garments = 0
    for source_json, record in sorted(records.items()):
        garments = record.get("garments") or []
        if not garments:
            skipped_no_garments += 1
            continue
        split = record.get("split")
        if split not in SPLITS:
            raise ValueError(f"invalid split {split!r} in head status for {source_json}")
        source_image = data_dir / str(record["image"])
        if not source_image.is_file():
            raise FileNotFoundError(f"source image missing for {source_json}: {source_image}")
        image_id = str(record["image_id"])
        labels = []
        for garment in garments:
            garment_type = str(garment.get("cls") or "")
            if garment_type not in GARMENT_IDS:
                raise ValueError(f"unsupported garment class {garment_type!r}")
            cx, cy, width, height = garment["box"]
            labels.append((GARMENT_IDS[garment_type], cx, cy, width, height))

        variants = [("original", None)]
        if flip:
            variants.append(("flip", "flip"))
        if greyscale:
            variants.append(("greyscale", "greyscale"))
        with Image.open(source_image) as opened:
            original = opened.convert("RGB")
            for variant, transform in variants:
                suffix = "" if variant == "original" else f"__{variant}"
                destination_image = out / "images" / split / (
                    image_id + suffix + source_image.suffix.lower()
                )
                if variant == "original":
                    shutil.copy2(source_image, destination_image)
                elif transform == "flip":
                    ImageOps.mirror(original).save(destination_image)
                else:
                    ImageOps.grayscale(original).convert("RGB").save(destination_image)

                label_lines = []
                for class_id, cx, cy, width, height in labels:
                    if transform == "flip":
                        cx = 1.0 - cx
                    label_lines.append(
                        f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"
                    )
                (out / "labels" / split / f"{image_id}{suffix}.txt").write_text(
                    "\n".join(label_lines) + "\n", encoding="utf-8"
                )
                image_counts[split] += 1
                variant_counts[variant] += 1
                for garment_type, class_id in GARMENT_IDS.items():
                    garment_counts[garment_type] += sum(
                        label[0] == class_id for label in labels
                    )
                worn_counts[split][str(record.get("worn") or "<missing>")] += 1

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({
            "path": str(out),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": GARMENT_IDS,
        }, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    report = {
        "classes": ["top", "bottom"],
        "images": {split: image_counts[split] for split in SPLITS},
        "garments": dict(garment_counts),
        "worn_by_split": {
            split: dict(worn_counts[split]) for split in SPLITS
        },
        "skipped_no_garments": skipped_no_garments,
        "augmentation": {
            "flip": flip,
            "greyscale": greyscale,
            "images_by_variant": dict(variant_counts),
        },
        "split_source": str(status_path),
    }
    (out / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Garment dataset -> {out}")
    print("  images: " + ", ".join(
        f"{split}={image_counts[split]}" for split in SPLITS))
    print("  boxes : " + ", ".join(
        f"{name}={garment_counts[name]}" for name in GARMENT_IDS))
    print(f"  skipped photos without garment boxes: {skipped_no_garments}")
    if flip or greyscale:
        print("  augmentation: " + json.dumps(report["augmentation"]))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a YOLO top/bottom garment detection dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--flip", action="store_true",
                        help="include horizontally flipped twins in the source split")
    parser.add_argument("--greyscale", action="store_true",
                        help="include greyscale twins in the source split")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    build_garment_dataset(
        args.data, args.source_dataset, args.out,
        flip=args.flip, greyscale=args.greyscale,
    )


if __name__ == "__main__":
    main()
