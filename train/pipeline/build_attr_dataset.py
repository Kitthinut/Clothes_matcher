#!/usr/bin/env python3
"""Build padded per-garment crops and masked multi-head targets."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

from build_dataset import (
    SPLITS, attribute_for_region, load_schema, merged_attribute_value,
)

PROJECT_ROOT = ROOT.parent
DEFAULT_DATA = PROJECT_ROOT / "data"
DEFAULT_SOURCE = ROOT / "multi-models" / "dataset"
DEFAULT_OUT = ROOT / "multi-models" / "dataset_attr"
TARGET_HEADS = ("length", "fit", "pattern", "neck", "sleeve_left", "sleeve_right")
NA_VALUE = "N/A"


def _read_records(source_dataset: Path) -> dict:
    status_path = source_dataset / "head_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"head status not found: {status_path}")
    data = json.loads(status_path.read_text(encoding="utf-8"))
    records = data.get("images") if isinstance(data, dict) else None
    if not isinstance(records, dict):
        raise ValueError(f"invalid head status file: {status_path}")
    return records


def _crop_bounds(box: list[float], image_size: tuple[int, int], padding: int) -> tuple:
    width, height = image_size
    cx, cy, box_width, box_height = box
    left = max(0, math.floor((cx - box_width / 2) * width) - padding)
    top = max(0, math.floor((cy - box_height / 2) * height) - padding)
    right = min(width, math.ceil((cx + box_width / 2) * width) + padding)
    bottom = min(height, math.ceil((cy + box_height / 2) * height) + padding)
    if left >= right or top >= bottom:
        raise ValueError(f"invalid crop bounds from normalized box {box}")
    return left, top, right, bottom


def _head_classes(schema: dict) -> dict[str, list[str]]:
    classes = {head: set() for head in TARGET_HEADS}
    for garment in schema.get("classes", []):
        for region in schema.get("regions", {}).get(garment, []):
            if region not in classes:
                continue
            attribute = attribute_for_region(region)
            for value in schema.get("attributes", {}).get(garment, {}).get(attribute, []):
                classes[region].add(
                    merged_attribute_value(schema, garment, attribute, str(value))
                )
    return {
        head: sorted(values | {NA_VALUE})
        for head, values in classes.items() if values
    }


def _valid_heads(schema: dict, garment_type: str) -> set[str]:
    return {
        region for region in schema.get("regions", {}).get(garment_type, [])
        if region in TARGET_HEADS
    }


def build_attr_dataset(data_dir: Path, source_dataset: Path, out: Path,
                       schema: dict | None = None, padding: int = 5) -> dict:
    data_dir, source_dataset, out = (
        Path(data_dir).resolve(), Path(source_dataset).resolve(), Path(out).resolve()
    )
    if out in (data_dir, source_dataset):
        raise ValueError("--out must be separate from the source data and dataset")
    if padding < 0:
        raise ValueError("padding must be non-negative")
    schema = schema or load_schema()
    records = _read_records(source_dataset)
    classes = _head_classes(schema)
    crops_root = out / "crops"
    if crops_root.exists():
        shutil.rmtree(crops_root)
    for split in SPLITS:
        (crops_root / split).mkdir(parents=True, exist_ok=True)

    fields = [
        "crop_path", "upper_crop_path", "split", "source_json", "source_image",
        "image_id", "garment_id", "garment_type", "worn",
        *(f"target_{head}" for head in TARGET_HEADS),
    ]
    rows = []
    skipped = Counter()
    counts = {head: Counter() for head in TARGET_HEADS}
    for source_json, record in sorted(records.items()):
        garments = record.get("garments") or []
        if not garments:
            skipped["no garments"] += 1
            continue
        split = record.get("split")
        if split not in SPLITS:
            raise ValueError(f"invalid split {split!r} in head status for {source_json}")
        source_image = data_dir / str(record["image"])
        if not source_image.is_file():
            raise FileNotFoundError(f"source image missing for {source_json}: {source_image}")
        with Image.open(source_image) as opened:
            image = opened.convert("RGB")
            for garment in garments:
                garment_type = str(garment.get("cls") or "")
                garment_heads = garment.get("heads") or {}
                image_id = str(record["image_id"])
                garment_id = str(garment.get("id", len(rows)))
                stem = f"{image_id}_g{garment_id}"
                bounds = _crop_bounds(garment["box"], image.size, padding)
                crop_path = crops_root / split / f"{stem}.jpg"
                image.crop(bounds).save(crop_path, quality=95)
                if garment_type == "top":
                    left, top, right, bottom = bounds
                    upper_bottom = min(bottom, top + max(1, round((bottom - top) * 0.55)))
                    upper_path = crops_root / split / f"{stem}_upper.jpg"
                    image.crop((left, top, right, upper_bottom)).save(
                        upper_path, quality=95
                    )
                else:
                    upper_path = crop_path

                row = {
                    "crop_path": crop_path.relative_to(out).as_posix(),
                    "upper_crop_path": upper_path.relative_to(out).as_posix(),
                    "split": split,
                    "source_json": source_json,
                    "source_image": str(record["image"]),
                    "image_id": image_id,
                    "garment_id": garment_id,
                    "garment_type": garment_type,
                    "worn": str(record.get("worn") or ""),
                }
                valid_for_garment = _valid_heads(schema, garment_type)
                for head in TARGET_HEADS:
                    if head not in classes or head not in valid_for_garment:
                        target = "-1"
                        counts[head]["invalid"] += 1
                    else:
                        state = garment_heads.get(head) or {"status": "unknown"}
                        status = state.get("status")
                        if status == "labelled":
                            target = str(state.get("value"))
                        elif status == "na":
                            target = NA_VALUE
                        else:
                            target = "-1"
                        if target == "-1":
                            counts[head]["unknown"] += 1
                        else:
                            counts[head][target] += 1
                    row[f"target_{head}"] = target
                rows.append(row)

    out.mkdir(parents=True, exist_ok=True)
    labels_path = out / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "heads": list(classes),
        "classes": classes,
        "counts": {head: dict(counts[head]) for head in TARGET_HEADS},
        "images": {
            split: sum(row["crop_path"].startswith(f"crops/{split}/") for row in rows)
            for split in SPLITS
        },
        "crops": len(rows),
        "unknown_targets": {
            head: counts[head]["unknown"] + counts[head]["invalid"]
            for head in TARGET_HEADS
        },
        "padding_pixels": padding,
        "upper_crop_heads": ["neck", "sleeve_left", "sleeve_right"],
        "source": str(source_dataset / "head_status.json"),
    }
    (out / "attr_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Attribute dataset -> {out}")
    print(f"  crops: {len(rows)}   split crops: " + ", ".join(
        f"{split}={report['images'][split]}" for split in SPLITS))
    for head in classes:
        values = counts[head]
        labelled = sum(
            n for key, n in values.items() if key not in {"unknown", "invalid"}
        )
        print(f"  {head}: labelled={labelled} "
              f"unknown/-1={values['unknown'] + values['invalid']} "
              f"(invalid for type={values['invalid']})")
    print(f"  labels: {labels_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build per-garment crops and masked attribute targets."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--padding", type=int, default=5,
                        help="pixels of garment-crop padding")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    build_attr_dataset(args.data, args.source_dataset, args.out, padding=args.padding)


if __name__ == "__main__":
    main()
