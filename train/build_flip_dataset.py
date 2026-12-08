#!/usr/bin/env python3
"""Build horizontally flipped twins of the built YOLO dataset (no training).

    python build_flip_dataset.py
    python build_flip_dataset.py --cli

Each twin remains in its source image's existing split. Boxes are mirrored and
left/right sleeve class names are swapped; the source dataset and annotations
are never modified.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_SOURCE = "train/multi-models/dataset"
DEFAULT_OUT = "train/multi-models/dataset_flip"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SPLITS = ("train", "val", "test")
NOTE = "horizontal flip augmentation"


def resolve_path(value: str, default: str) -> Path:
    """Resolve CLI paths against cwd; shipped defaults against project root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if value == default:
        return (PROJECT_ROOT / path).resolve()
    return (Path.cwd() / path).resolve()


def image_files(split_dir: Path) -> list[Path]:
    if not split_dir.is_dir():
        return []
    return sorted(path for path in split_dir.iterdir()
                  if path.is_file() and path.suffix.lower() in IMG_EXT)


def unique_stem(stem: str, used: set[str]) -> str:
    if stem not in used:
        used.add(stem)
        return stem
    index = 2
    while f"{stem}_{index}" in used:
        index += 1
    result = f"{stem}_{index}"
    used.add(result)
    return result


def read_class_names(data_yaml: Path) -> list[str]:
    if not data_yaml.is_file():
        sys.exit(f"Source data.yaml not found: {data_yaml}")
    try:
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        sys.exit(f"Could not read {data_yaml}: {exc}")
    if not isinstance(data, dict):
        sys.exit(f"Invalid data.yaml (expected a mapping): {data_yaml}")
    raw_names = data.get("names")
    if isinstance(raw_names, list):
        names = [str(name) for name in raw_names]
    elif isinstance(raw_names, dict):
        try:
            indexed = {int(index): str(name) for index, name in raw_names.items()}
        except (TypeError, ValueError):
            sys.exit(f"Invalid class indices in {data_yaml}")
        if set(indexed) != set(range(len(indexed))):
            sys.exit(f"Class indices in {data_yaml} must be contiguous from zero")
        names = [indexed[index] for index in range(len(indexed))]
    else:
        sys.exit(f"Invalid or missing names in {data_yaml}")
    if not names or len(set(names)) != len(names):
        sys.exit(f"Class names in {data_yaml} must be non-empty and unique")
    return names


def flipped_class_name(name: str) -> str:
    """Return the opposite-side sleeve class, or the unchanged class name."""
    for left, right in (
        ("sleeve_left_", "sleeve_right_"),
        ("sleeve_right_", "sleeve_left_"),
        ("bottom_sleeve_left_", "bottom_sleeve_right_"),
        ("bottom_sleeve_right_", "bottom_sleeve_left_"),
    ):
        if name.startswith(left):
            return right + name[len(left):]
    return name


def flipped_label_text(text: str, class_names: list[str]) -> tuple[str, int]:
    """Mirror YOLO x-centres and swap sleeve sides; return text and swap count."""
    name_to_id = {name: index for index, name in enumerate(class_names)}
    rows = []
    swapped = 0
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"label line {line_no} must contain exactly 5 fields")
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"invalid label line {line_no}: {line}") from exc
        if class_id < 0 or class_id >= len(class_names):
            raise ValueError(f"class id out of range on label line {line_no}: {class_id}")
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"non-finite coordinate on label line {line_no}")
        if not 0 <= coordinates[0] <= 1:
            raise ValueError(f"x centre out of range on label line {line_no}")

        old_name = class_names[class_id]
        new_name = flipped_class_name(old_name)
        if new_name != old_name:
            if new_name not in name_to_id:
                raise ValueError(
                    f"missing mirrored class {new_name!r} for {old_name!r}"
                )
            class_id = name_to_id[new_name]
            swapped += 1
        coordinates[0] = 1.0 - coordinates[0]
        rows.append(
            f"{class_id} " + " ".join(f"{value:.6f}" for value in coordinates)
        )
    return "\n".join(rows) + ("\n" if rows else ""), swapped


def mirror_image(source: Path, destination: Path) -> None:
    from PIL import Image, ImageOps

    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        ImageOps.mirror(image).save(destination)


def write_data_yaml(source_yaml: Path, out: Path, class_names: list[str]) -> None:
    try:
        data = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        sys.exit(f"Could not read {source_yaml}: {exc}")
    if not isinstance(data, dict):
        sys.exit(f"Invalid data.yaml (expected a mapping): {source_yaml}")
    data["path"] = str(out.resolve())
    data["names"] = dict(enumerate(class_names))
    data.setdefault("train", "images/train")
    data.setdefault("val", "images/val")
    data.setdefault("test", "images/test")
    (out / "data.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def build_flip_dataset(source: Path, out: Path) -> dict:
    """Generate flipped twins in-place by source split and return a report."""
    if not source.is_dir():
        sys.exit(f"Source dataset not found: {source} (override with --source).")
    if out.resolve() == source.resolve():
        sys.exit("--out must be different from --source (refusing to overwrite it).")

    original_names = read_class_names(source / "data.yaml")
    class_names = list(original_names)
    for name in original_names:
        mirrored_name = flipped_class_name(name)
        if mirrored_name != name and mirrored_name not in class_names:
            class_names.append(mirrored_name)

    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: dict[str, dict[str, int]] = {}
    total_swapped = 0
    for split in SPLITS:
        used: set[str] = set()
        images = image_files(source / "images" / split)
        n_labels = 0
        for image in images:
            stem = unique_stem(image.stem, used)
            twin_stem = f"{stem}_flip"
            mirror_image(image, out / "images" / split / f"{twin_stem}{image.suffix.lower()}")
            label_src = source / "labels" / split / f"{image.stem}.txt"
            label_dest = out / "labels" / split / f"{twin_stem}.txt"
            if label_src.is_file():
                flipped_text, swaps = flipped_label_text(
                    label_src.read_text(encoding="utf-8"), class_names)
                label_dest.write_text(flipped_text, encoding="utf-8")
                total_swapped += swaps
                n_labels += 1
            else:
                label_dest.write_text("", encoding="utf-8")
                print(f"  warning: no label for {image} (wrote an empty flip label)")
        counts[split] = {"images": len(images), "labels": n_labels}

    write_data_yaml(source / "data.yaml", out, class_names)
    report = {
        "note": NOTE,
        "source": str(source),
        "images": {split: counts[split]["images"] for split in SPLITS},
        "labels": {split: counts[split]["labels"] for split in SPLITS},
        "counts": counts,
        "total_images": sum(counts[split]["images"] for split in SPLITS),
        "swapped_sleeve_labels": total_swapped,
        "names": class_names,
    }
    (out / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def summary_text(source: Path, out: Path, report: dict) -> str:
    images, labels = report["images"], report["labels"]
    return "\n".join([
        "Flip dataset complete",
        f"  source : {source}",
        f"  output : {out}",
        "  twins  : " + ", ".join(f"{split}={images[split]}" for split in SPLITS),
        "  labels : " + ", ".join(f"{split}={labels[split]}" for split in SPLITS),
        f"  sleeve labels swapped : {report['swapped_sleeve_labels']}",
        f"  classes : {len(report['names'])}",
        "",
        "Next step: python train.py --flip",
    ])


def summary_popup(text: str) -> None:
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as exc:
        print(f"Popup unavailable ({exc}).")
        return
    root.title("raja_fashion - Flip dataset")
    root.geometry("620x320")
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    box = tk.Text(frame, wrap="word", font=("Consolas", 10), height=12)
    box.pack(fill="both", expand=True)
    box.insert("1.0", text)
    box.config(state="disabled")
    ttk.Button(frame, text="OK", command=root.destroy).pack(pady=(8, 0))
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.bind("<Return>", lambda _event: root.destroy())
    root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build horizontally flipped twins of the built YOLO dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="built dataset to read (images/, labels/, data.yaml)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="separate folder for the flipped dataset")
    parser.add_argument("--cli", "--yes", action="store_true", dest="cli",
                        help="skip the summary popup (headless)")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    source = resolve_path(args.source, DEFAULT_SOURCE)
    out = resolve_path(args.out, DEFAULT_OUT)
    report = build_flip_dataset(source, out)
    text = summary_text(source, out, report)
    print("\n" + text)
    if not args.cli:
        summary_popup(text)


if __name__ == "__main__":
    main()
