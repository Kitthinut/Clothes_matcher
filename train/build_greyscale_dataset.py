#!/usr/bin/env python3
"""Build greyscale twins of the built YOLO dataset (no training).

    python build_greyscale_dataset.py            # build, then show a short popup
    python build_greyscale_dataset.py --cli      # headless (alias: --yes)

Reads the colour dataset at ``train/multi-models/dataset`` and writes a SEPARATE
dataset at ``train/multi-models/dataset_grey``. Every split (train/val/test)
gets same-size greyscale JPEGs saved as 3-channel RGB (Ultralytics expects three
channels), named ``<stem>_grey.jpg``, plus verbatim copies of the YOLO labels
named ``<stem>_grey.txt``. ``data.yaml`` is copied with unchanged class names
(only its ``path`` points at the new folder).

Nothing is trained here. Next step: ``python train.py --greyscale``, which mixes
the grey twins with the colour images for one versioned training run.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_SOURCE = "train/multi-models/dataset"
DEFAULT_OUT = "train/multi-models/dataset_grey"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SPLITS = ("train", "val", "test")
NOTE = "greyscale augmentation"


def resolve_path(value: str, default: str) -> Path:
    """Resolve CLI paths against the cwd; shipped defaults against project root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if value == default:
        return (PROJECT_ROOT / path).resolve()
    return (Path.cwd() / path).resolve()


def image_files(split_dir: Path) -> list[Path]:
    """Sorted images directly inside one split's ``images`` folder."""
    if not split_dir.is_dir():
        return []
    return sorted(p for p in split_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXT)


def unique_stem(stem: str, used: set[str]) -> str:
    """Keep output names unique if two source images share a stem."""
    if stem not in used:
        used.add(stem)
        return stem
    n = 2
    while f"{stem}_{n}" in used:
        n += 1
    used.add(f"{stem}_{n}")
    return f"{stem}_{n}"


def grey_rgb(src: Path, dest: Path) -> None:
    """Convert ``src`` to a same-size 3-channel greyscale JPEG at ``dest``."""
    from PIL import Image, ImageOps

    with Image.open(src) as image:
        grey = ImageOps.grayscale(image)          # 'L', handles RGBA/palette too
        rgb = Image.merge("RGB", (grey, grey, grey))
        dest.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dest, format="JPEG", quality=95, subsampling=0)


def copy_label(src: Path, dest: Path) -> bool:
    """Copy a YOLO label verbatim; empty if the source has none. Return found."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copy2(src, dest)
        return True
    dest.write_text("", encoding="utf-8")
    return False


def copy_data_yaml(source_yaml: Path, grey_ds: Path) -> dict:
    """Copy data.yaml with the same classes, repointing ``path`` at grey_ds."""
    if not source_yaml.is_file():
        sys.exit(f"Source data.yaml not found: {source_yaml}")
    try:
        data = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"Could not read {source_yaml}: {exc}")
    if not isinstance(data, dict):
        sys.exit(f"Invalid data.yaml (expected a mapping): {source_yaml}")
    data["path"] = str(grey_ds.resolve())
    data.setdefault("train", "images/train")
    data.setdefault("val", "images/val")
    data.setdefault("test", "images/test")
    (grey_ds / "data.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return data


def build_grey_dataset(source: Path, out: Path) -> dict:
    """Generate grey twins for all splits and return the report dict."""
    if not source.is_dir():
        sys.exit(f"Source dataset not found: {source} (override with --source).")
    if out.resolve() == source.resolve():
        sys.exit("--out must be different from --source (refusing to overwrite it).")
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        used: set[str] = set()
        images = image_files(source / "images" / split)
        n_labels = 0
        for image in images:
            stem = unique_stem(image.stem, used)
            grey_rgb(image, out / "images" / split / f"{stem}_grey.jpg")
            label_src = source / "labels" / split / f"{image.stem}.txt"
            if copy_label(label_src, out / "labels" / split / f"{stem}_grey.txt"):
                n_labels += 1
            else:
                print(f"  warning: no label for {image} (wrote an empty grey label)")
        counts[split] = {"images": len(images), "labels": n_labels}

    copy_data_yaml(source / "data.yaml", out)
    report = {
        "note": NOTE,
        "source": str(source),
        "images": {split: counts[split]["images"] for split in SPLITS},
        "labels": {split: counts[split]["labels"] for split in SPLITS},
        "counts": counts,
        "total_images": sum(counts[split]["images"] for split in SPLITS),
    }
    (out / "dataset_report.json").write_text(
        json_dumps(report), encoding="utf-8"
    )
    return report


def json_dumps(data) -> str:
    """Small JSON helper so report writing stays one line."""
    import json
    return json.dumps(data, indent=2, ensure_ascii=False)


def summary_text(source: Path, out: Path, report: dict) -> str:
    """Plain-text summary, also used as the popup body."""
    images, labels = report["images"], report["labels"]
    return "\n".join([
        "Greyscale dataset complete",
        f"  source : {source}",
        f"  output : {out}",
        "  images : " + ", ".join(f"{s}={images[s]}" for s in SPLITS),
        "  labels : " + ", ".join(f"{s}={labels[s]}" for s in SPLITS),
        f"  note   : {report['note']}",
        "",
        "Next step: python train.py --greyscale",
    ])


def summary_popup(text: str) -> None:
    """Show the short summary; OK / Escape / Return close it."""
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as exc:
        print(f"Popup unavailable ({exc}).")
        return
    root.title("raja_fashion - Greyscale dataset")
    root.geometry("620x320")
    root.configure(bg="#eef1f5")
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    box = tk.Text(frame, wrap="word", font=("Consolas", 10), bg="white",
                  relief="flat", highlightthickness=1, highlightbackground="#d9dfe8")
    box.pack(fill="both", expand=True)
    box.insert("1.0", text)
    box.config(state="disabled")
    ttk.Button(frame, text="OK", command=root.destroy).pack(pady=(8, 0))
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.bind("<Escape>", lambda _e: root.destroy())
    root.bind("<Return>", lambda _e: root.destroy())
    root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build 3-channel greyscale twins of the built YOLO dataset "
                    "(no training).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--source", default=DEFAULT_SOURCE,
                    help="built colour dataset to read (images/, labels/, data.yaml)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="separate folder for the greyscale dataset")
    ap.add_argument("--cli", "--yes", action="store_true", dest="cli",
                    help="skip the summary popup (headless)")
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    source = resolve_path(args.source, DEFAULT_SOURCE)
    out = resolve_path(args.out, DEFAULT_OUT)
    report = build_grey_dataset(source, out)
    text = summary_text(source, out, report)
    print("\n" + text)
    if not args.cli:
        summary_popup(text)


if __name__ == "__main__":
    main()
