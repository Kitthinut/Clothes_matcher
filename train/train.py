#!/usr/bin/env python3
"""Train ONE versioned multi-attribute YOLO detector.

    python train.py                       # review popup, then train
    python train.py --cli                 # headless: no popups
    python train.py --cli --epochs 50 --batch 8
    python train.py --fresh               # ignore old versions, start from yolo11n.pt
    python train.py --version model_v0    # continue from a specific version
    python train.py --greyscale           # mix in grey twins from dataset_grey
    python train.py --flip                # mix in mirrored twins from dataset_flip
    python train.py --cli --categories neck_crew,neck_v   # headless selection

Every successful run writes a new version under ``train/multi-models/``:

    model_vN.pt                versioned weights (N starts at 0)
    model_vN.meta.json         version + weights + classes + regions + fingerprint
                               + base_model + params + evaluation
    model_vN_run/              Ultralytics run directory (results.csv, best.pt, ...)
    latest.json                {"latest": "model_vN"}
    config.json                compatibility pointer to the latest version's metadata
                               (read by evaluate.py)
    multi.pt, best.pt          aliases of the latest version's weights


The FULL dataset is always rebuilt from ``data/**/*.json`` sidecars with the shared
70/15/15 hash split and lives at ``train/multi-models/dataset/``. Before training,
the user picks which categories (heads/values) to actually train: a Tk checkbox
popup shows the labelled-image count for every category and defaults to checked
when it has at least 70 images, but OK / Cancel is always required. Unticked
categories are dropped, and a filtered dataset with remapped class ids is written
to ``train/multi-models/dataset_selected/`` for training. When continuing from an
old version with a ``<version>.categories.json``, those old classes stay checked
and disabled; newly ticked ones are appended (incremental "added" classes).

Each successful run also writes ``model_vN.categories.json`` (model, classes,
trained_heads with counts, base, added) next to the weights for tester.py.
The only real training entry point is this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from build_dataset import (
    SCHEMA_PATH, TEST_PCT, TRAIN_PCT, VAL_PCT,
    build_multi_dataset, build_selected_dataset, class_head_value,
    dataset_class_counts, group_categories, validate_split,
)

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
BASE_MODEL = "yolo11n.pt"
FRESH = "fresh base"
VERSION_RE = re.compile(r"^model_v(\d+)\.pt$")
GREY_DATASET_NAME = "dataset_grey"
FLIP_DATASET_NAME = "dataset_flip"
MIXED_DATASET_NAME = "dataset_mixed"
SELECTED_DATASET_NAME = "dataset_selected"
DEFAULT_MIN_IMAGES = 70


# Dataset building lives exclusively in build_dataset.py (imported above).

def load_schema() -> dict:
    try:
        import yaml
    except ImportError as exc:
        sys.exit(f"PyYAML is required to read schema.yaml: {exc}\n"
                 "Install dependencies: pip install -r requirements.txt")
    if not SCHEMA_PATH.is_file():
        sys.exit(f"Schema not found: {SCHEMA_PATH}")
    return yaml.safe_load(SCHEMA_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Fingerprints / versions / metadata
# ---------------------------------------------------------------------------

def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def dataset_entries(ds: Path) -> list[list[str]]:
    """Sorted [[relative image path, sha256 of YOLO .txt label], ...]."""
    entries: list[list[str]] = []
    for split in SPLITS:
        img_dir = ds / "images" / split
        if not img_dir.is_dir():
            continue
        label_dir = ds / "labels" / split
        for img in sorted(img_dir.iterdir()):
            if not img.is_file():
                continue
            label = label_dir / (img.stem + ".txt")
            digest = (hashlib.sha256(label.read_bytes()).hexdigest()
                      if label.is_file() else "")
            entries.append([f"images/{split}/{img.name}", digest])
    return sorted(entries)


def fingerprint_of(entries) -> dict:
    payload = json.dumps(entries, separators=(",", ":"), ensure_ascii=True)
    return {
        "digest": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "files": len(entries),
    }


def fingerprint_text(fp) -> str:
    if not isinstance(fp, dict) or not fp.get("digest"):
        return "none"
    return f"{fp['digest'][:12]} ({fp.get('files', '?')} files)"


def changed_images(current, previous) -> tuple[list[str], list[str]]:
    """Return (new image paths, relabeled image paths) relative to the old set."""
    old = ({str(pair[0]): str(pair[1]) for pair in previous}
           if isinstance(previous, list) else {})
    new, relabeled = [], []
    for pair in current:
        path, digest = str(pair[0]), str(pair[1])
        if path not in old:
            new.append(path)
        elif old[path] != digest:
            relabeled.append(path)
    return new, relabeled


def normalize_entries(entries) -> list[list[str]]:
    if not isinstance(entries, list):
        return []
    return [[str(pair[0]), str(pair[1])]
            for pair in entries
            if isinstance(pair, (list, tuple)) and len(pair) >= 2]


def discover_versions(out: Path) -> list[dict]:
    """All model_vN.pt versions, oldest first, with their metadata."""
    found = []
    for path in out.glob("model_v*.pt"):
        m = VERSION_RE.match(path.name)
        if not m:
            continue
        version = int(m.group(1))
        meta_path = out / f"model_v{version}.meta.json"
        found.append({
            "version": version,
            "name": f"model_v{version}",
            "weights": path,
            "meta_path": meta_path,
            "meta": read_json(meta_path),
        })
    return sorted(found, key=lambda item: item["version"])


def latest_version(versions: list[dict]) -> dict | None:
    return versions[-1] if versions else None


def old_state(latest: dict | None, config: dict) -> tuple[list[list[str]], dict | None]:
    """Fingerprint entries from the latest version's meta (legacy config fallback)."""
    if latest:
        entries = normalize_entries(latest["meta"].get("fingerprint_entries"))
        if entries:
            return entries, latest["meta"].get("fingerprint")
    return normalize_entries(config.get("fingerprint_entries")), config.get("fingerprint")


def base_weights_value(model_arg: str):
    """Fresh base: local path when available, else the raw name for Ultralytics."""
    candidates = [Path(model_arg).expanduser()]
    if not candidates[0].is_absolute():
        candidates += [Path.cwd() / model_arg, ROOT.parent / model_arg, ROOT / model_arg]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return model_arg


def resolve_weights(value: str) -> Path | None:
    p = Path(value).expanduser()
    candidates = [p] if p.is_absolute() else [
        Path.cwd() / p, ROOT.parent / p, ROOT / p,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def compat_config(meta: dict) -> dict:
    """config.json = latest metadata + the flat keys evaluate.py looks for."""
    cfg = dict(meta)
    params = meta.get("params") or {}
    cfg.update({
        "mode": "detect",
        "model": meta.get("base_model", BASE_MODEL),
        "imgsz": params.get("imgsz", 800),
        "weights": meta.get("weights"),
    })
    return cfg


def sync_aliases(out: Path, weights: Path) -> None:
    """Keep select_models.py / evaluate.py standalone flows working."""
    for alias in (out / "multi.pt", out / "best.pt"):
        try:
            shutil.copy2(weights, alias)
        except OSError as exc:
            print(f"Warning: could not update alias {alias}: {exc}")


# ---------------------------------------------------------------------------
# Category selection (pure helpers shared by popup, CLI and tests)
# ---------------------------------------------------------------------------

def read_categories_config(out: Path, version: str | None) -> dict:
    """Old model's categories.json, if any (empty dict for a fresh start)."""
    if not version or version == FRESH:
        return {}
    return read_json(out / f"{version}.categories.json")


def category_defaults(groups: dict, min_images: int = DEFAULT_MIN_IMAGES) -> set[str]:
    """Classes checked by default: at least ``min_images`` labelled images."""
    return {
        item["class"]
        for group in groups.values() for item in group["items"]
        if int(item["count"]) >= min_images
    }


def merge_categories(old_classes, newly_selected, available) -> tuple[list[str], list[str]]:
    """Old classes keep their ids; newly added ones are appended in canonical order.

    Returns ``(active_classes, added_classes)``.  ``added`` is exactly the new
    selection minus the old model's classes, as required by the config contract.
    """
    old = [str(name) for name in (old_classes or [])]
    canonical = [str(name) for name in available]
    keep = set(canonical)
    old = [name for name in old if name in keep]
    additions = {str(name) for name in (newly_selected or [])} - set(old)
    added = [name for name in canonical if name in additions]
    return old + added, added


def selection_summary(groups: dict, chosen, old_classes=(),
                      min_images: int = DEFAULT_MIN_IMAGES) -> str:
    """Plain-text list of counts / checkboxes / total images for the selection."""
    selected = set(chosen)
    old = {str(name) for name in (old_classes or [])}
    lines = [
        "Categories to train (labelled images in the full dataset)",
        f"  Default = checked when >= {min_images} images; you must confirm with OK.",
        "  You can untick any category; unticked categories are NOT trained.",
    ]
    total = 0
    for head, group in groups.items():
        lines.append(f"  {group['label']} [{head}]:")
        for item in group["items"]:
            count = int(item["count"])
            if item["class"] in selected:
                total += count
            mark = "x" if item["class"] in selected else " "
            note = " (already trained - kept)" if item["class"] in old else (
                " (default)" if count >= min_images else "")
            lines.append(f"    [{mark}] {item['value']:<18} {count:>5} images{note}")
    lines.append(f"  Selected {len(selected)} categories / {total} labelled images "
                 "will be used in total.")
    return "\n".join(lines)


def categories_payload(model: str, classes, counts, base: str, added) -> dict:
    """Build the exact ``<version>.categories.json`` shape read by tester.py."""
    trained_heads: dict[str, dict] = {}
    for name in classes:
        head, value = class_head_value(name)
        info = trained_heads.setdefault(head, {"values": [], "counts": {}})
        if value and value not in info["values"]:
            info["values"].append(value)
        info["counts"][value] = int((counts or {}).get(name, 0))
    return {
        "model": str(model),
        "classes": [str(name) for name in classes],
        "trained_heads": trained_heads,
        "base": str(base),
        "added": [str(name) for name in (added or [])],
    }


def parse_categories_arg(text: str, available) -> list[str]:
    """Parse ``--categories neck_crew,neck_v`` (CLI mode, no popup)."""
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    unknown = [part for part in parts if part not in available]
    if unknown:
        sys.exit("Unknown --categories: " + ", ".join(unknown)
                 + "\nAvailable: " + ", ".join(available))
    if not parts:
        sys.exit("--categories needs at least one category name.")
    return parts


# ---------------------------------------------------------------------------
# Augmentation: merge colour data with requested grey / flip twins
# ---------------------------------------------------------------------------

def unique_filename(name: str, used: set[str]) -> str:
    """Return a filename not in ``used`` (all augmentation twins stay unique)."""
    if name not in used:
        used.add(name)
        return name
    stem, suffix = Path(name).stem, Path(name).suffix
    n = 2
    while f"{stem}_{n}{suffix}" in used:
        n += 1
    candidate = f"{stem}_{n}{suffix}"
    used.add(candidate)
    return candidate


def write_merged_yaml(source_yaml: Path, mixed: Path) -> Path:
    """Copy data.yaml (same classes) with ``path`` pointing at the merged set."""
    try:
        import yaml
    except ImportError as exc:
        sys.exit(f"PyYAML is required to copy data.yaml: {exc}")
    if not source_yaml.is_file():
        sys.exit(f"Dataset data.yaml not found: {source_yaml}")
    try:
        data = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"Could not read {source_yaml}: {exc}")
    if not isinstance(data, dict):
        sys.exit(f"Invalid data.yaml (expected a mapping): {source_yaml}")
    data["path"] = str(mixed.resolve())
    dest = mixed / "data.yaml"
    dest.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return dest


def merge_augmented_datasets(source_ds: Path, out: Path, *,
                             grey_ds: Path | None = None,
                             flip_ds: Path | None = None) -> Path:
    """Merge source images and requested twins with collision-safe filenames."""
    mixed = out / MIXED_DATASET_NAME
    if mixed.exists():
        shutil.rmtree(mixed)
    for split in SPLITS:
        img_dir = mixed / "images" / split
        label_dir = mixed / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        used: set[str] = set()
        roots = [(source_ds / "images" / split, source_ds / "labels" / split)]
        if grey_ds is not None:
            roots.append((grey_ds / "images" / split, grey_ds / "labels" / split))
        if flip_ds is not None:
            roots.append((flip_ds / "images" / split, flip_ds / "labels" / split))
        for images_root, labels_root in roots:
            if not images_root.is_dir():
                continue
            for image in sorted(images_root.iterdir()):
                if not image.is_file():
                    continue
                name = unique_filename(image.name, used)
                shutil.copy2(image, img_dir / name)
                label = labels_root / (image.stem + ".txt")
                if label.is_file():
                    shutil.copy2(label, label_dir / (Path(name).stem + ".txt"))
    class_source = flip_ds if flip_ds is not None else source_ds
    write_merged_yaml(class_source / "data.yaml", mixed)
    return mixed


def merge_grey_dataset(source_ds: Path, grey_ds: Path, out: Path) -> Path:
    """Compatibility wrapper for callers using the original grey-only helper."""
    return merge_augmented_datasets(source_ds, out, grey_ds=grey_ds)


# ---------------------------------------------------------------------------
# Evaluation: tester.py is the single evaluation entry point
# ---------------------------------------------------------------------------

def evaluate_weights(weights: Path, out: Path, *, tag: str | None = None,
                     data_dir: Path | None = None, meta: dict | None = None,
                     device: str | None = None, split: str = "test") -> dict:
    """Evaluate one of our versioned weights with tester.py; return a compact report.

    ``evaluate_for_training`` uses the dataset we just built and the metadata we
    pass here. No module constants are patched and no popup is opened, so the
    pre-training and post-training popups keep their existing content.
    """
    try:
        import train.test_models.tester as tester
    except ImportError:
        # When train.py is run as a script, this folder is sys.path[0] and the
        # name "train" can resolve to this file instead of the package folder.
        # Load the sibling tester.py directly in that case.
        import importlib.util
        tester_path = Path(__file__).resolve().parent / "test_models" / "tester.py"
        try:
            spec = importlib.util.spec_from_file_location("raja_tester", tester_path)
            tester = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tester)
        except Exception as exc:
            raise RuntimeError(f"tester.py could not be imported: {exc}") from exc
    return tester.evaluate_for_training(
        Path(weights), out, tag=tag, data_dir=data_dir, meta=meta,
        device=device, split=split,
    )


def evaluation_note(exc: Exception) -> dict:
    return {
        "verdict": "n/a", "overfit_verdict": "n/a",
        "note": f"Evaluation unavailable: {exc}"[:300],
        "source": "tester.py",
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_yolo_class():
    """Import Ultralytics lazily so --help and dataset-only runs stay light."""
    from ultralytics import YOLO
    return YOLO


def train_model(start_weights, data_yaml: Path, out: Path, tag: str,
                names: list[str], params: dict) -> Path:
    """Train from the selected weights and return the Ultralytics run directory."""
    YOLO = get_yolo_class()
    model = YOLO(str(start_weights))

    kw = dict(
        data=str(data_yaml),
        epochs=params["epochs"],
        imgsz=params["imgsz"],
        batch=params["batch"],
        patience=params["patience"],
        fliplr=params["fliplr"],
        rect=params["rect"],
        project=str(out),
        name=f"{tag}_run",
        exist_ok=True,
        seed=params["seed"],
    )
    if params.get("device"):
        kw["device"] = params["device"]

    print(f"\n{'=' * 56}")
    print("Training ONE versioned multi-attribute detector")
    print(f"  new version : {tag}")
    print(f"  start from  : {start_weights}")
    print(f"  data        : {data_yaml}")
    print(f"  classes     : {len(names)}")
    print(f"  imgsz       : {params['imgsz']}   rect = {params['rect']}"
          + ("   (4:3 letterbox ~%d px tall)" % int(params["imgsz"] * 4 / 3)
             if params["rect"] else ""))
    print(f"  fliplr      : {params['fliplr']}")
    print(f"  epochs      : {params['epochs']}  batch = {params['batch']}  "
          f"patience = {params['patience']}  seed = {params['seed']}")
    print("=" * 56)
    model.train(**kw)

    run_dir = out / f"{tag}_run"
    best = run_dir / "weights" / "best.pt"
    dest = out / f"{tag}.pt"
    if best.is_file():
        shutil.copy2(best, dest)
    else:
        model.save(dest)  # never fall back to a fresh pretrained model
        print(f"Warning: no best.pt in {run_dir}; saved in-memory model instead.")
    return run_dir


# ---------------------------------------------------------------------------
# Reports / popups
# ---------------------------------------------------------------------------

def build_plan_summary(names, regions, report, cur_fp, old_fp, new_paths,
                       relabeled_paths, old_name, old_eval, start_choice,
                       greyscale: bool = False, flip: bool = False) -> str:
    images = report.get("images") or {}
    verdict = (old_eval or {}).get("overfit_verdict", "n/a")
    raw = (old_eval or {}).get("verdict", "")
    lines = [
        "Current dataset (rebuilt from data/**/*.json)",
        f"  classes : {len(names)}   regions: {len(regions)}",
        f"  images  : train={images.get('train', 0)}  "
        f"val={images.get('val', 0)}  test={images.get('test', 0)}",
        f"  greyscale included : {'yes' if greyscale else 'no'}",
        f"  flip included      : {'yes' if flip else 'no'}",
        f"  split   : {report.get('split_percent', {})}",
        f"  fingerprint : {fingerprint_text(cur_fp)}",
        f"  previous    : {fingerprint_text(old_fp)}",
        f"  new images since previous : {len(new_paths)}",
        f"  relabeled images          : {len(relabeled_paths)}",
        "",
        f"Old model selected : {old_name}",
        f"Old model on current dataset : {verdict}"
        + (f"  [{raw}]" if raw and raw != verdict else ""),
    ]
    if old_eval and old_eval.get("map50_95") is not None:
        lines.append(
            f"  mAP50-95={old_eval.get('map50_95')}  "
            f"F1={old_eval.get('f1')}  consistency={old_eval.get('consistency')}"
        )
    if old_eval and old_eval.get("note"):
        lines.append(f"  note: {old_eval['note']}")
    lines += [
        "",
        f"Starting weights : {start_choice}",
        "Training always uses the full current dataset (no incremental-only path).",
    ]
    return "\n".join(lines)


def build_result_summary(tag: str, evaluation: dict | None, fp: dict,
                         weights: Path, meta_path: Path) -> str:
    ev = evaluation or {}
    lines = [
        f"Training finished: {tag}",
        f"  weights  : {weights}",
        f"  metadata : {meta_path}",
        f"  fingerprint : {fingerprint_text(fp)}",
        "",
        "Evaluation (evaluate.py, held-out split "
        f"{ev.get('split', 'test')})",
        f"  mAP50       : {ev.get('map50', 'n/a')}",
        f"  mAP50-95    : {ev.get('map50_95', 'n/a')}",
        f"  precision   : {ev.get('precision', 'n/a')}",
        f"  recall      : {ev.get('recall', 'n/a')}",
        f"  F1          : {ev.get('f1', 'n/a')}",
        f"  consistency : {ev.get('consistency', 'n/a')}",
        f"  verdict     : {ev.get('verdict', 'n/a')}"
        + (f"  ({ev.get('overfit_verdict')})" if ev.get("overfit_verdict") else ""),
    ]
    if ev.get("note"):
        lines.append(f"  note: {ev['note']}")
    for reason in ev.get("reasons") or []:
        lines.append(f"  - {reason}")
    return "\n".join(lines)


def plan_popup(summary: str, versions: list[str], default_version: str,
               params: dict):
    """Tk popup shown BEFORE training. Returns settings dict, None or 'cancelled'."""
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
        root = tk.Tk()
    except Exception as exc:
        print(f"Popup unavailable ({exc}); continuing headlessly.")
        return None

    result: dict = {"status": None, "values": None}

    def cancel():
        result["status"] = "cancelled"
        root.destroy()

    def confirm():
        try:
            values = {
                "epochs": int(epochs_var.get()),
                "batch": int(batch_var.get()),
                "imgsz": int(imgsz_var.get()),
                "patience": int(patience_var.get()),
                "seed": int(seed_var.get()),
                "device": device_var.get().strip(),
                "version": version_var.get(),
            }
            if min(values["epochs"], values["batch"], values["imgsz"]) <= 0:
                raise ValueError("epochs, batch and imgsz must be positive")
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid setting", str(exc), parent=root)
            return
        result["status"] = "ok"
        result["values"] = values
        root.destroy()

    root.title("raja_fashion - Review dataset and train new version")
    root.geometry("720x650")
    root.minsize(600, 520)
    root.configure(bg="#eef1f5")
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    head = ttk.Frame(root, padding=(16, 12, 16, 4))
    head.pack(fill="x")
    ttk.Label(head, text="Before training - dataset & old model report",
              font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(head, text="Review, adjust the settings below, then press Train.",
              foreground="#667085").pack(anchor="w", pady=(2, 0))

    text_frame = ttk.Frame(root, padding=(16, 4, 16, 8))
    text_frame.pack(fill="both", expand=True)
    text = tk.Text(text_frame, wrap="word", height=17, font=("Consolas", 10),
                   bg="white", relief="flat", highlightthickness=1,
                   highlightbackground="#d9dfe8")
    scroll = ttk.Scrollbar(text_frame, command=text.yview)
    text.config(yscrollcommand=scroll.set)
    text.pack(side="left", fill="both", expand=True)
    scroll.pack(side="left", fill="y")
    text.insert("1.0", summary)
    text.config(state="disabled")

    fields = ttk.LabelFrame(root, text="Training settings", padding=(16, 8))
    fields.pack(fill="x", padx=16, pady=(0, 8))
    epochs_var = tk.StringVar(value=str(params["epochs"]))
    batch_var = tk.StringVar(value=str(params["batch"]))
    imgsz_var = tk.StringVar(value=str(params["imgsz"]))
    patience_var = tk.StringVar(value=str(params["patience"]))
    seed_var = tk.StringVar(value=str(params["seed"]))
    device_var = tk.StringVar(value=params.get("device") or "")
    version_var = tk.StringVar(value=default_version)

    row = 0
    def add(label, var, width=10, column=1):
        nonlocal row
        ttk.Label(fields, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6))
        ttk.Entry(fields, textvariable=var, width=width).grid(row=row, column=column, sticky="w")
        row += 1

    add("epochs", epochs_var)
    add("batch", batch_var)
    add("imgsz", imgsz_var)
    add("patience", patience_var)
    add("seed", seed_var)
    add("device (blank = auto)", device_var)
    ttk.Label(fields, text="start from").grid(row=row, column=0, sticky="w", padx=(0, 6))
    ttk.Combobox(fields, textvariable=version_var, values=versions,
                 state="readonly", width=24).grid(row=row, column=1, sticky="w")

    footer = ttk.Frame(root, padding=(16, 4, 16, 14))
    footer.pack(fill="x")
    ttk.Button(footer, text="Cancel", command=cancel).pack(side="right")
    ttk.Button(footer, text="Train", command=confirm).pack(side="right", padx=(0, 8))

    root.protocol("WM_DELETE_WINDOW", cancel)
    root.bind("<Escape>", lambda _e: cancel())
    root.bind("<Return>", lambda _e: confirm())
    try:
        root.mainloop()
    except tk.TclError:
        return None
    if result["status"] == "cancelled":
        return "cancelled"
    return result["values"]


def category_popup(groups: dict, old_classes=(), min_images: int = DEFAULT_MIN_IMAGES) -> dict:
    """Tk checkbox popup for the categories to train.

    Returns ``{"status": "ok" | "cancelled" | None, "classes": [...]}``.
    ``None`` status means no display was available.  Old (already trained)
    categories are checked and disabled; new ones default to checked when they
    have at least ``min_images`` labelled images.  OK / Cancel is mandatory.
    """
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as exc:
        print(f"Category popup unavailable ({exc}); using the {min_images}-image defaults.")
        return {"status": None, "classes": None}

    old = {str(name) for name in (old_classes or [])}
    defaults = category_defaults(groups, min_images)
    result: dict = {"status": None, "classes": None}
    variables: dict[str, object] = {}

    def chosen_now() -> list[str]:
        chosen = []
        for group in groups.values():
            for item in group["items"]:
                name = item["class"]
                if variables[name].get():
                    chosen.append(name)
        return chosen

    def update_total():
        total = 0
        for group in groups.values():
            for item in group["items"]:
                if variables[item["class"]].get():
                    total += int(item["count"])
        total_var.set(f"Selected {len(chosen_now())} categories / {total} labelled images")

    def cancel():
        result["status"] = "cancelled"
        root.destroy()

    def confirm():
        result["status"] = "ok"
        result["classes"] = chosen_now()
        root.destroy()

    root.title("raja_fashion - Choose categories to train")
    root.geometry("720x620")
    root.minsize(560, 440)
    root.configure(bg="#eef1f5")
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    head = ttk.Frame(root, padding=(16, 12, 16, 4))
    head.pack(fill="x")
    ttk.Label(head, text="Which categories should this model learn?",
              font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(head, text=f"Checked by default when >= {min_images} labelled images. "
                         "Unticked categories are NOT trained. Press OK to confirm.",
              foreground="#667085").pack(anchor="w", pady=(2, 0))

    container = ttk.Frame(root, padding=(16, 4, 16, 4))
    container.pack(fill="both", expand=True)
    canvas = tk.Canvas(container, highlightthickness=0, bg="white")
    scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = ttk.Frame(canvas, padding=(6, 4))
    canvas.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))

    row = 0
    for head_key, group in groups.items():
        ttk.Label(inner, text=group["label"],
                  font=("Segoe UI", 11, "bold")).grid(row=row, column=0, sticky="w",
                                                      pady=(8, 2))
        row += 1
        for item in group["items"]:
            name = item["class"]
            var = tk.BooleanVar(value=(name in old or name in defaults))
            variables[name] = var
            text = f"{item['value']}  -  {item['count']} labelled images"
            if name in old:
                text += "  (already trained - kept)"
            cb = ttk.Checkbutton(inner, text=text, variable=var)
            if name in old:
                cb.config(state="disabled")
            cb.grid(row=row, column=0, sticky="w")
            row += 1
            var.trace_add("write", lambda *_args: update_total())

    footer = ttk.Frame(root, padding=(16, 4, 16, 12))
    footer.pack(fill="x")
    total_var = tk.StringVar(value="")
    ttk.Label(footer, textvariable=total_var, font=("Segoe UI", 10, "bold")).pack(
        side="left")
    update_total()
    ttk.Button(footer, text="Cancel", command=cancel).pack(side="right")
    ttk.Button(footer, text="OK - train selected", command=confirm).pack(
        side="right", padx=(0, 8))

    root.protocol("WM_DELETE_WINDOW", cancel)
    root.bind("<Escape>", lambda _e: cancel())
    root.bind("<Return>", lambda _e: confirm())
    try:
        root.mainloop()
    except tk.TclError:
        return {"status": None, "classes": None}
    return result


def result_popup(text: str) -> None:
    """Result popup after training; OK closes it."""
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as exc:
        print(f"Popup unavailable ({exc}).")
        return
    root.title("raja_fashion - New model evaluation")
    root.geometry("660x460")
    root.minsize(520, 320)
    root.configure(bg="#eef1f5")
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="New version - evaluation result",
              font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 8))
    box = tk.Text(frame, wrap="word", font=("Consolas", 10), bg="white",
                  relief="flat", highlightthickness=1, highlightbackground="#d9dfe8")
    scroll = ttk.Scrollbar(frame, command=box.yview)
    box.config(yscrollcommand=scroll.set)
    box.pack(side="left", fill="both", expand=True)
    scroll.pack(side="left", fill="y")
    box.insert("1.0", text)
    box.config(state="disabled")
    ttk.Button(frame, text="OK", command=root.destroy).pack(pady=(8, 0))
    root.bind("<Return>", lambda _e: root.destroy())
    root.mainloop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train one versioned multi-attribute YOLO detector "
                    "(single training entry point).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data", default=str(ROOT.parent / "data"),
                    help="folder with images + JSON sidecars (searched recursively)")
    ap.add_argument("--out", default=str(ROOT / "multi-models"),
                    help="output folder for dataset, versions and metadata")
    ap.add_argument("--val", type=int, default=VAL_PCT,
                    help=f"percent for validation (default split "
                         f"{TRAIN_PCT}/{VAL_PCT}/{TEST_PCT})")
    ap.add_argument("--test", type=int, default=TEST_PCT,
                    help="percent for test")
    ap.add_argument("--model", default=BASE_MODEL,
                    help="fresh base weights when no old version is selected")
    ap.add_argument("--version", help="old version to continue from, e.g. model_v0")
    ap.add_argument("--fresh", "--scratch", action="store_true",
                    help="ignore old versions and start from the fresh base")
    ap.add_argument("--init", metavar="PATH", help="start from this specific .pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--device", help="0 for first GPU, cpu, mps ... (blank = auto)")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    rect_group = ap.add_mutually_exclusive_group()
    rect_group.add_argument("--rect", dest="rect", action="store_true",
                            help="use rectangular training (default: square)")
    rect_group.add_argument("--square", dest="rect", action="store_false",
                            help="legacy flag; square training is already the default")
    ap.set_defaults(rect=False)
    ap.add_argument("--greyscale", action="store_true",
                    help=f"include grey twins from {GREY_DATASET_NAME} "
                         "(build them first with build_greyscale_dataset.py)")
    ap.add_argument("--flip", action="store_true",
                    help=f"include mirrored twins from {FLIP_DATASET_NAME} "
                         "(build them first with build_flip_dataset.py)")
    ap.add_argument("--split", choices=("test", "val"), default="test",
                    help="held-out split used by evaluate.py")
    ap.add_argument("--cli", "--yes", action="store_true", dest="cli",
                    help="skip both popups (headless)")
    ap.add_argument("--categories", metavar="LIST",
                    help="comma-separated classes to train in CLI mode, "
                         "e.g. neck_crew,neck_v (default: all with >=70 images)")
    ap.add_argument("--skip-old-eval", action="store_true",
                    help="skip the old-model evaluation in the pre-training report")
    ap.add_argument("--skip-eval", action="store_true",
                    help="skip the post-training evaluation")
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    try:
        validate_split(args.val, args.test)
    except ValueError as exc:
        sys.exit(f"Invalid split: {exc}")

    data_dir = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not data_dir.is_dir():
        sys.exit(f"Data folder not found: {data_dir} (override with --data).")

    greyscale = bool(args.greyscale)
    flip = bool(args.flip)
    grey_ds = out / GREY_DATASET_NAME
    flip_ds = out / FLIP_DATASET_NAME
    if greyscale and not grey_ds.is_dir():
        sys.exit(
            f"--greyscale requested but no greyscale dataset found at {grey_ds}.\n"
            "Run 'python build_greyscale_dataset.py' from train/ first, then "
            "re-run 'python train.py --greyscale'."
        )
    if flip and not flip_ds.is_dir():
        sys.exit(
            f"--flip requested but no flipped dataset found at {flip_ds}.\n"
            "Run 'python build_flip_dataset.py' from train/ first, then "
            "re-run 'python train.py --flip'."
        )

    base_value = base_weights_value(args.model)
    versions = discover_versions(out)
    latest = latest_version(versions)
    config_before = read_json(out / "config.json")

    # Capture the old fingerprint BEFORE build_multi_dataset() wipes dataset/.
    previous_entries, previous_fp = old_state(latest, config_before)

    # Always rebuild the FULL dataset first (70/15/15 hash split unchanged).
    names, regions, report = build_multi_dataset(
        data_dir, out, load_schema(), args.val, args.test
    )
    if not names:
        sys.exit("No usable labeled region boxes found. Check --data and schema.yaml.")

    source_ds = out / "dataset"
    if flip:
        flip_report = read_json(flip_ds / "dataset_report.json")
        flipped_names = flip_report.get("names")
        if not isinstance(flipped_names, list) or not flipped_names:
            sys.exit(
                f"Flip dataset report is missing class names: {flip_ds / 'dataset_report.json'}.\n"
                "Rebuild it with 'python build_flip_dataset.py'."
            )
        names = [str(name) for name in flipped_names]
    if greyscale or flip:
        source_ds = merge_augmented_datasets(
            source_ds, out,
            grey_ds=grey_ds if greyscale else None,
            flip_ds=flip_ds if flip else None,
        )
        included = ", ".join(
            name for enabled, name in ((greyscale, "greyscale"), (flip, "flip")) if enabled
        )
        print(f"Augmentations included ({included}) -> {source_ds}")

    source_entries = dataset_entries(source_ds)
    source_fp = fingerprint_of(source_entries)
    new_paths, relabeled_paths = changed_images(source_entries, previous_entries)
    counts = dataset_class_counts(source_ds)
    groups = group_categories(names, counts)

    params = {
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device or "",
        "patience": args.patience,
        "seed": args.seed,
        "rect": args.rect,
        "fliplr": 0.5,
        "val_pct": args.val,
        "test_pct": args.test,
    }

    start_choice = args.version or (latest["name"] if latest else FRESH)
    if args.fresh:
        start_choice = FRESH

    old_eval = None
    old_meta = latest["meta"] if latest else {}
    if not args.cli and not args.skip_old_eval and start_choice != FRESH:
        old_weights = out / f"{start_choice}.pt"
        if old_weights.is_file():
            try:
                old_eval = evaluate_weights(
                    old_weights, out, tag=start_choice, data_dir=data_dir,
                    meta=old_meta, device=args.device, split=args.split,
                )
            except Exception as exc:
                old_eval = evaluation_note(exc)

    old_label = start_choice if start_choice != FRESH else (
        f"none (fresh base: {args.model})")
    summary = build_plan_summary(
        names, regions, report, source_fp, previous_fp, new_paths, relabeled_paths,
        old_label, old_eval, start_choice, greyscale=greyscale, flip=flip,
    )
    summary += ("\n\nNext: choose categories to train (70-image default rule); "
                "unticked categories are excluded from training.")

    if not args.cli:
        choices = [FRESH] + [v["name"] for v in versions]
        answer = plan_popup(summary, choices, start_choice, params)
        if answer == "cancelled":
            sys.exit("Cancelled: no training performed.")
        if isinstance(answer, dict):
            for key in ("epochs", "batch", "imgsz", "patience", "seed", "device"):
                params[key] = answer[key]
            start_choice = answer["version"]
        else:
            print("No interactive display; using the settings below.")
    print("\n" + summary)

    if args.init:
        start_weights = resolve_weights(args.init)
        if start_weights is None:
            sys.exit(f"--init checkpoint not found: {args.init}")
        source = "init"
    elif start_choice == FRESH:
        start_weights = base_value
        source = FRESH
    else:
        start_weights = out / f"{start_choice}.pt"
        if not start_weights.is_file():
            sys.exit(f"Old version not found: {start_weights}")
        source = start_choice

    # Categories of the (possibly re-selected) base model.  Old classes keep
    # their ids; new ones are appended so the old detect head stays meaningful.
    old_config = {} if args.init else read_categories_config(out, start_choice)
    old_classes = [str(name) for name in (old_config.get("classes") or [])]
    base = start_choice if old_classes else "fresh"

    if args.cli:
        if args.categories is not None:
            picked = parse_categories_arg(args.categories, names)
        else:
            picked = sorted(category_defaults(groups))
        newly_picked = [name for name in picked if name not in old_classes]
        active, added = merge_categories(old_classes, newly_picked, names)
    else:
        answer = category_popup(groups, old_classes)
        if answer.get("status") == "cancelled":
            sys.exit("Cancelled: no training performed.")
        if answer.get("status") == "ok":
            active, added = merge_categories(old_classes, answer["classes"], names)
        else:
            # No silent auto-train: the 70-image rule is only a default.
            sys.exit("No interactive display for category selection. "
                     "Re-run with --cli --categories neck_crew,neck_v "
                     "(or --cli to use the >=70-image defaults).")

    # A fresh model starts from zero classes, so nothing was "added" to an
    # existing model; `added` only describes incremental versions.
    if base == "fresh":
        added = []

    print("\n" + selection_summary(groups, active, old_classes))
    if not active:
        sys.exit("No categories selected: nothing to train.")

    # Build a dataset containing ONLY the selected classes, with ids remapped
    # 0..N-1 in `active` order; train on that data.yaml.
    selected_ds = out / SELECTED_DATASET_NAME
    selected_info = build_selected_dataset(source_ds, selected_ds, active)
    ds = selected_ds
    print(f"Training images to use: {selected_info['images_total']} "
          f"({selected_info['boxes_total']} labelled boxes)")
    entries = dataset_entries(ds)
    fp = fingerprint_of(entries)
    selected_regions = sorted({class_head_value(name)[0] for name in active})

    version_no = latest["version"] + 1 if latest else 0
    tag = f"model_v{version_no}"
    meta_path = out / f"{tag}.meta.json"
    weights_path = out / f"{tag}.pt"
    cat_path = out / f"{tag}.categories.json"

    params["start_weights"] = str(start_weights)
    params["start_source"] = source
    params["base_model"] = args.model
    params["categories"] = {
        "selected": list(active), "added": list(added), "base": base,
        "min_images": DEFAULT_MIN_IMAGES,
    }

    # Written BEFORE training so tester.py can already read the class contract.
    cat_data = categories_payload(tag, active, counts, base, added)
    write_json(cat_path, cat_data)

    run_dir = train_model(start_weights, ds / "data.yaml", out, tag, active, params)

    meta = {
        "version": version_no,
        "weights": weights_path.name,
        "classes": list(active),
        "regions": selected_regions,
        "fingerprint": fp,
        "fingerprint_entries": entries,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.model,
        "greyscale": greyscale,
        "flip": flip,
        "dataset": str(ds),
        "categories_config": cat_path.name,
        "all_classes": names,
        "params": params,
        "confidence_thresholds": {},
        "evaluation": None,
    }
    # Written again after a successful training run.
    write_json(cat_path, cat_data)
    write_json(meta_path, meta)
    write_json(out / "latest.json", {"latest": tag})
    write_json(out / "config.json", compat_config(meta))
    sync_aliases(out, weights_path)
    print(f"\nSaved {weights_path}  (Ultralytics run: {run_dir})")
    print(f"Metadata: {meta_path}")
    print(f"Categories: {cat_path}")
    print(f"Compatibility pointers: latest.json, config.json, multi.pt")

    evaluation = None
    if not args.skip_eval:
        try:
            evaluation = evaluate_weights(
                weights_path, out, tag=tag, data_dir=data_dir, meta=meta,
                device=params.get("device") or None, split=args.split,
            )
            meta["evaluation"] = evaluation
            meta["confidence_thresholds"] = evaluation.get("confidence_thresholds") or {}
            write_json(meta_path, meta)
            write_json(out / "config.json", compat_config(meta))
        except Exception as exc:
            evaluation = evaluation_note(exc)
            print(f"Evaluation failed ({exc}); continuing with n/a.")

    result_text = build_result_summary(tag, evaluation, fp, weights_path, meta_path)
    print("\n" + result_text)
    if not args.cli:
        result_popup(result_text)


if __name__ == "__main__":
    main()
