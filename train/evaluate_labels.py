#!/usr/bin/env python3
"""
Label-only evaluation: how well does a model NAME the labels?

    python evaluate_labels.py                          # popup picker (TEST split, val fallback)
    python evaluate_labels.py --models model_v1,model_v0
    python evaluate_labels.py --all
    python evaluate_labels.py --cli                    # list available models, no GUI
    python evaluate_labels.py --split val --device 0
    python evaluate_labels.py --models model_v1 --min-head-acc 0.75
    python evaluate_labels.py --models model_v1 --no-popup

This is deliberately NOT evaluate.py. Boxes are used only to find the class id
and its confidence: coordinates are ignored, so there is no IoU, no mAP and no
spatial matching. Ground truth is the set/count of class names in the dataset's
label .txt files, also ignoring where the boxes are. All formulas are printed at
the top of report.md.

Outputs:
    train/runs/evaluation_labels/report.md
    train/runs/evaluation_labels/report.json

The Tk popup (unless --no-popup) uses plain words only; technical numbers stay
in the reports. No image pixels, full paths, tokens or secrets are written.
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml
from ultralytics import YOLO

# Reuse the shared helpers without changing evaluate.py itself.
from evaluate import (
    IMG_EXT,
    head_accuracies,
    kwargs_dev,
    load_min_head_accuracy,
    load_multi_config,
    load_version_meta,
    MULTI_DATASET,
    resolve_version_dataset,
    resolve_version_weights,
    version_cfg,
    version_report_names,
)
# Head grouping rules live in predict_image.py (single hard-coded mapping).
from predict_image import format_grouped_heads, group_predictions
from select_models import find_all_weights, is_version_name, model_label, pick_models, task_name

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "evaluation_labels"
LABEL_CONFIG = ROOT / "evaluate_labels_config.json"
DEFAULT_MIN_HEAD_ACC = 0.70

# Exactly what this evaluator measures (and what it deliberately does not).
FORMULAS = {
    "Label-only match": "class name only: no IoU, no mAP, no box coordinates are used",
    "TP / FP / FN (per image and class)": "tp = min(true_count, predicted_count); "
                                          "fp = max(0, predicted_count - true_count); "
                                          "fn = max(0, true_count - predicted_count)",
    "Precision": "TP / (TP + FP) over all images and classes",
    "Recall": "TP / (TP + FN) over all images and classes",
    "F1": "2 * Precision * Recall / (Precision + Recall)",
    "Per-head accuracy-like": "correct_predicted_class_count / max(1, predicted_count_of_that_class "
                              "or true_count)  ('or' = predicted count when non-zero, else true count)",
    "Per-image score": "M_i / max(1, M_i + FP_i + FN_i), where M_i = sum_c min(true_ic, pred_ic) "
                       "(name-only matches in that image)",
    "Overall label score": "sum_i M_i / sum_i max(1, M_i + FP_i + FN_i) over every evaluated image",
    "Support": "number of ground-truth labels of that class across the evaluated images",
    "Predicted count": "number of predicted boxes of that class across the evaluated images",
    "Confidence": "the model's own per-box confidence; it is displayed but never used for matching",
    "Box position": "NOT CHECKED - only class names and confidences count",
}

FORMULA_MD = """## Formulas - every number below is computed with these rules

```
Label-only match  = class name only; box coordinates are ignored (no IoU, no mAP)
Per image, class c:  t = true count, p = predicted count
    tp = min(t, p)        (name-only matches, no spatial matching)
    fp = max(0, p - t)    (extra prediction of that name)
    fn = max(0, t - p)    (missed label of that name)
Precision         = TP / (TP + FP)       summed over all images and classes
Recall            = TP / (TP + FN)       summed over all images and classes
F1                = 2 * Precision * Recall / (Precision + Recall)
Per-head accuracy-like = correct_predicted_class_count / max(1, predicted_count_of_that_class or true_count)
                         correct_predicted_class_count = sum over images of min(t, p) for that class
                         'or' means: use predicted count when it is non-zero, otherwise use true count
Per-image score   = M / max(1, M + FP + FN)   for that image, M = sum_c min(t_c, p_c)
Overall label score = sum(M) / sum(max(1, M + FP + FN)) over every evaluated image
Support           = ground-truth count of that class in the evaluated images
Predicted count   = predicted count of that class in the evaluated images
Confidence        = the model's per-box confidence; displayed, never used to match labels
Box position      = NOT CHECKED - this report says nothing about where boxes were placed
```

A prediction counts as correct when its **class name** is present in that image's
labels; the number of matches is capped by the smaller of the true and predicted
counts, so extra predictions become FP and missing labels become FN.

Note on the per-head accuracy-like score: when a class has predictions, its
denominator is that predicted count, so the score is precision-like and does NOT
punish missed labels. Read the recall (and the F1) column beside it.
"""


# ---- configuration -------------------------------------------------------------
def load_label_min_head_accuracy(path=None) -> float:
    """Minimum per-head accuracy-like score (0..1).

    Reads train/evaluate_labels_config.json when present; otherwise falls back to
    evaluate.py's loader (train/evaluate_config.json, then 0.70). Missing,
    malformed or out-of-range values fall back safely. A percent like 70 is
    accepted and converted to 0.70.
    """
    config_path = Path(path) if path is not None else LABEL_CONFIG
    value = None
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            value = cfg.get("min_head_accuracy")
    except (OSError, ValueError):
        pass
    if value is None:
        return load_min_head_accuracy()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return load_min_head_accuracy()
    if 1.0 < value <= 100.0:
        value /= 100.0
    return value if 0.0 < value <= 1.0 else load_min_head_accuracy()


def resolve_label_min_head_acc(override=None) -> float:
    """CLI override when sane, else the label config, else 0.70."""
    default = load_label_min_head_accuracy()
    if override is None:
        return default
    try:
        value = float(override)
    except (TypeError, ValueError):
        return default
    if 1.0 < value <= 100.0:
        value /= 100.0
    return value if 0.0 < value <= 1.0 else default


# ---- dataset helpers -----------------------------------------------------------
def read_data_yaml_names(dataset: Path) -> list[str]:
    """Class names in dataset order (0, 1, ...), from data.yaml or dataset_report."""
    names = []
    data_path = Path(dataset) / "data.yaml"
    try:
        data = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
        raw = data.get("names")
        if isinstance(raw, dict):
            pairs = []
            for key, value in raw.items():
                try:
                    pairs.append((int(key), str(value)))
                except (TypeError, ValueError):
                    continue
            names = [name for _, name in sorted(pairs)]
        elif isinstance(raw, (list, tuple)):
            names = [str(name) for name in raw]
    except (OSError, ValueError, yaml.YAMLError):
        names = []
    if not names:
        report = Path(dataset) / "dataset_report.json"
        try:
            rep = json.loads(report.read_text(encoding="utf-8"))
            raw = rep.get("names")
            if isinstance(raw, dict):
                pairs = []
                for key, value in raw.items():
                    try:
                        pairs.append((int(key), str(value)))
                    except (TypeError, ValueError):
                        continue
                names = [name for _, name in sorted(pairs)]
            elif isinstance(raw, (list, tuple)):
                names = [str(name) for name in raw]
        except (OSError, ValueError):
            pass
    return names


def split_images(dataset: Path, split: str) -> list[Path]:
    """Images in build_dataset.py's images/<split> layout (plain <split> too)."""
    dataset = Path(dataset)
    for folder in (dataset / "images" / split, dataset / split):
        if folder.is_dir():
            return sorted(p for p in folder.iterdir()
                          if p.is_file() and p.suffix.lower() in IMG_EXT)
    return []


def pick_split(dataset: Path, requested: str) -> str:
    """Test by default; fall back to val (and vice versa) when the folder is empty."""
    if split_images(dataset, requested):
        return requested
    other = "val" if requested == "test" else "test"
    if split_images(dataset, other):
        return other
    return requested


def label_file_for(dataset: Path, split: str, image: Path) -> Path:
    """Matching .txt label file for an image (YOLO dataset layout)."""
    candidates = [
        Path(dataset) / "labels" / split / f"{image.stem}.txt",
        Path(dataset) / "labels" / f"{split[0]}" / f"{image.stem}.txt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def true_label_counts(path: Path, names: list[str], warnings: list[str]) -> Counter:
    """Count class NAMES in a label file; coordinates are never read."""
    counts: Counter = Counter()
    if not path.is_file():
        return counts
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        warnings.append(f"could not read labels for {path.name}: {exc}")
        return counts
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        try:
            index = int(float(parts[0]))
        except ValueError:
            warnings.append(f"skipped an unreadable class id in {path.name}")
            continue
        if 0 <= index < len(names):
            counts[names[index]] += 1
        else:
            counts[f"class_{index}"] += 1
            warnings.append(f"{path.name} has class id {index} outside data.yaml names")
    return counts


def _numbers(value) -> list[float]:
    """Flatten tensor/list scalars into plain floats (works with torch tensors)."""
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [float(value)]

    def flatten(items):
        out = []
        for item in items:
            if isinstance(item, (list, tuple)):
                out.extend(flatten(item))
            else:
                try:
                    out.append(float(item))
                except (TypeError, ValueError):
                    pass
        return out

    return flatten(value) if isinstance(value, (list, tuple)) else []


def predicted_labels(prediction, pred_names: list[str]) -> list[dict]:
    """ONLY class names and confidences from a YOLO result (coordinates ignored)."""
    rows = []
    boxes = getattr(prediction, "boxes", None)
    classes = _numbers(getattr(boxes, "cls", None)) if boxes is not None else []
    confs = _numbers(getattr(boxes, "conf", None)) if boxes is not None else []
    for index, conf in zip(classes, confs):
        idx = int(index)
        name = pred_names[idx] if 0 <= idx < len(pred_names) else f"class_{idx}"
        rows.append({"label": name, "confidence": round(float(conf), 4)})
    if not rows:
        probs = getattr(prediction, "probs", None)
        if probs is not None:
            top = _numbers(getattr(probs, "top1", None))
            conf = _numbers(getattr(probs, "top1conf", None))
            if top:
                idx = int(top[0])
                name = pred_names[idx] if 0 <= idx < len(pred_names) else f"class_{idx}"
                rows.append({"label": name, "confidence": round(float(conf[0]), 4) if conf else 0.0})
    return rows


# ---- scoring -------------------------------------------------------------------
def score_records(records: list[dict]) -> dict:
    """Aggregate name-only matches into micro P/R/F1 and the two accuracy-like scores."""
    tp_total = fp_total = fn_total = matched_total = denom_total = 0
    for record in records:
        true, pred = Counter(record["true_counts"]), Counter(record["pred_counts"])
        matched = {name: min(true[name], pred[name]) for name in set(true) | set(pred)}
        missed = {name: true[name] - matched[name] for name in true if true[name] > matched[name]}
        extra = {name: pred[name] - matched[name] for name in pred if pred[name] > matched[name]}
        m = sum(matched.values())
        fp = sum(extra.values())
        fn = sum(missed.values())
        denom = max(1, m + fp + fn)
        record["matched_counts"] = dict(sorted(matched.items()))
        record["missed_counts"] = dict(sorted(missed.items()))
        record["extra_counts"] = dict(sorted(extra.items()))
        record["score"] = round(m / denom, 6)
        matched_total += m
        fp_total += fp
        fn_total += fn
        denom_total += denom
    tp_total = matched_total

    per_class = []
    all_classes = sorted({name for record in records
                          for name in (set(record["true_counts"]) | set(record["pred_counts"]))})
    for name in all_classes:
        support = sum(int(record["true_counts"].get(name, 0)) for record in records)
        predicted = sum(int(record["pred_counts"].get(name, 0)) for record in records)
        tp = sum(int(record["matched_counts"].get(name, 0)) for record in records)
        fp = max(0, predicted - tp)
        fn = max(0, support - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        acc_like = tp / max(1, predicted or support)
        per_class.append({
            "class": name, "support": support, "predicted_count": predicted,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 6), "recall": round(recall, 6),
            "f1": round(f1, 6), "accuracy_like": round(acc_like, 6),
        })

    precision = tp_total / (tp_total + fp_total) if tp_total + fp_total else 0.0
    recall = tp_total / (tp_total + fn_total) if tp_total + fn_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    overall = {
        "images": len(records),
        "true_labels": sum(sum(record["true_counts"].values()) for record in records),
        "predicted_labels": sum(sum(record["pred_counts"].values()) for record in records),
        "tp": tp_total, "fp": fp_total, "fn": fn_total,
        "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6),
        "overall_label_score": round(matched_total / denom_total, 6) if denom_total else 0.0,
        "mean_image_score": round(sum(r["score"] for r in records) / len(records), 6)
        if records else 0.0,
    }
    return {"overall": overall, "per_class": per_class}


def label_head_accuracies(result: dict) -> list[tuple[str, float]]:
    """Reuse evaluate.py's helper, then use our explicit accuracy-like value."""
    heads = dict(head_accuracies({**result, "mode": "cls"}))
    for row in result.get("per_class") or []:
        name = row.get("class")
        if name and row.get("accuracy_like") is not None:
            heads[str(name)] = float(row["accuracy_like"])
    return list(heads.items())


def grouped_label_heads(result: dict) -> dict[str, dict]:
    """Per-class label scores collapsed onto annotation heads (plain views)."""
    return group_predictions([
        {"label": name, "confidence": accuracy, "task": result.get("task")}
        for name, accuracy in label_head_accuracies(result)
    ])


def failing_heads(result: dict, min_acc: float) -> list[dict]:
    rows = []
    for name, acc in label_head_accuracies(result):
        if acc < min_acc:
            row = next((r for r in result.get("per_class") or [] if r.get("class") == name), {})
            rows.append({"class": name, "accuracy_like": round(acc, 6),
                         "support": row.get("support", 0),
                         "predicted_count": row.get("predicted_count", 0)})
    return rows


# ---- model / dataset resolution ------------------------------------------------
def resolve_context(weights) -> dict:
    """Resolve a weight path into (task, meta, cfg, dataset, imgsz).

    Versioned checkpoints use meta.json (classes + dataset), legacy multi.pt uses
    config.json through evaluate.py's loader, individual tasks use tasks.yaml.
    """
    weights = Path(weights)
    task = task_name(weights)
    meta: dict = {}
    if is_version_name(task):
        meta = load_version_meta(task) or {}
        if not meta:
            raise FileNotFoundError(f"missing metadata for {task} (.meta.json)")
        cfg = version_cfg(meta, task)
        dataset = resolve_version_dataset(meta)
        if not weights.is_file():
            weights = resolve_version_weights(task, meta)
    elif task == "multi":
        cfg = load_multi_config()
        dataset = MULTI_DATASET
    else:
        try:
            tasks_cfg = yaml.safe_load((ROOT / "tasks.yaml").read_text(encoding="utf-8")) or {}
        except (OSError, ValueError, yaml.YAMLError):
            tasks_cfg = {}
        cfg = tasks_cfg.get(task) or {}
        dataset = ROOT / "datasets" / task
    return {"task": task, "weights": weights, "meta": meta, "cfg": cfg,
            "dataset": Path(dataset), "imgsz": int(cfg.get("imgsz", 640) or 640)}


def evaluate_one(context: dict, *, split="test", device=None, model=None,
                 min_acc=DEFAULT_MIN_HEAD_ACC) -> dict:
    """Predict on every image of one split and score label names only."""
    task = str(context.get("task", "?"))
    dataset = Path(context["dataset"])
    weights = Path(context["weights"])
    meta = context.get("meta") or {}
    imgsz = int(context.get("imgsz", 640) or 640)
    warnings: list[str] = []

    names = read_data_yaml_names(dataset)
    if not names:
        names = version_report_names(meta, names)
    if not names:
        raise FileNotFoundError(f"no class names in {dataset / 'data.yaml'}")

    used_split = pick_split(dataset, split)
    if used_split != split:
        warnings.append(f"'{split}' folder was empty; used '{used_split}' instead")
    images = split_images(dataset, used_split)
    if not images:
        warnings.append(f"no images found in {dataset.name}/{used_split}")

    pred_names = list(names)
    if model is None:
        model = YOLO(str(weights))
    model_names = getattr(model, "names", None)
    if isinstance(model_names, dict) and model_names:
        try:
            pairs = sorted((int(k), str(v)) for k, v in model_names.items())
            pred_names = [name for _, name in pairs]
        except (TypeError, ValueError):
            pred_names = list(names)
    elif isinstance(model_names, (list, tuple)) and model_names:
        pred_names = [str(name) for name in model_names]
    elif isinstance(meta.get("classes"), list) and meta["classes"]:
        pred_names = [str(name) for name in meta["classes"]]

    records = []
    for image in images:
        true = true_label_counts(label_file_for(dataset, used_split, image), names, warnings)
        try:
            prediction = model.predict(str(image), imgsz=imgsz, verbose=False,
                                       **kwargs_dev(device))
            predictions = list(prediction) if isinstance(prediction, (list, tuple)) else [prediction]
            predicted = []
            for row in predictions:
                predicted.extend(predicted_labels(row, pred_names))
        except Exception as exc:
            warnings.append(f"prediction failed for {image.name}: {exc}")
            predicted = []
        records.append({
            "image": image.name,                    # filename only, never a full path or pixels
            "true_counts": dict(sorted(true.items())),
            "pred": predicted,
            "pred_counts": dict(sorted(Counter(p["label"] for p in predicted).items())),
        })

    scored = score_records(records)
    result = {
        "task": task,
        "weights": weights.name,                   # filename only
        "dataset": dataset.name,
        "split_requested": split,
        "split_used": used_split,
        "classes": names,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "formulas": FORMULAS,
        "note": "box position was NOT checked - only class names and confidences were counted",
        "min_head_accuracy": float(min_acc),
        **scored,
        "per_image": records,
        "warnings": warnings,
    }
    result["failing_heads"] = failing_heads(result, min_acc)
    # Grouped view for the plain popup / console; raw per-class counts stay above.
    result["grouped_heads"] = grouped_label_heads(result)
    return result


# ---- plain-language popup ------------------------------------------------------
def _pct(value) -> str:
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "n/a"


def plain_verdict(result: dict) -> str:
    overall = (result.get("overall") or {}).get("overall_label_score", 0.0) or 0.0
    if not (result.get("overall") or {}).get("images"):
        return "Not enough photos to tell yet."
    if overall >= 0.85:
        return "Very good at naming the labels."
    if overall >= float(result.get("min_head_accuracy", DEFAULT_MIN_HEAD_ACC)):
        return "Good at naming the labels."
    return "Needs more practice with these labels."


def build_plain_summary(results: list[dict], min_acc=None) -> str:
    """Pure function: scored results -> short, simple words for the popup."""
    results = [r for r in results or [] if isinstance(r, dict)]
    if not results:
        return "No results to summarize."
    min_acc = load_label_min_head_accuracy() if min_acc is None else float(min_acc)
    target = f"{min_acc * 100:.0f}%"
    lines = []
    for result in results:
        groups = result.get("grouped_heads") or grouped_label_heads(result)
        failing = [(label, group) for label, group in groups.items()
                   if group["confidence"] < min_acc]
        overall = result.get("overall") or {}
        lines += [f"--- {result.get('task', '?')} ---", plain_verdict(result)]
        lines.append("Overall label score: " + _pct(overall.get("overall_label_score", 0.0))
                     + f" (precision {_pct(overall.get('precision', 0.0))}, "
                       f"recall {_pct(overall.get('recall', 0.0))}, "
                       f"F1 {_pct(overall.get('f1', 0.0))})")
        lines.append("What the model saw (grouped by head): " + format_grouped_heads(groups))
        lines.append("Heads below the target of at least " + target + ": " + (
            ", ".join(f"{label} ({_pct(group['confidence'])}) - below target"
                      for label, group in failing)
            if failing else "none"))
        lines.append("What to do next & Why:")
        if failing:
            name = failing[0][0]
            lines.append(f"  - Add more photos of {name} - it is often missed or mixed up.")
        if (overall.get("recall", 0.0) or 0.0) < min_acc:
            lines.append("  - Check the labels: some items in the photos seem to have been missed.")
        if (overall.get("precision", 0.0) or 0.0) < min_acc:
            lines.append("  - Recheck labeling rules: some predicted names are not in the photos.")
        lines.append("  - Train again with more varied photos - variety helps every label.")
        lines.append("Why: these numbers count label names only.")
        lines.append("Note: box position was NOT checked.")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def show_result_popup(summary_text: str):
    """Best-effort Tk window. Never raises: reports are already on disk."""
    try:
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
    except Exception:
        return
    try:
        root.title("raja_fashion - Label-only evaluation")
        root.geometry("620x520")
        root.minsize(420, 360)
        root.configure(bg="#eef1f5")
        try:
            ttk.Style(root).theme_use("clam")
        except tk.TclError:
            pass
        header = ttk.Frame(root, padding=(18, 14, 18, 6))
        header.pack(fill="x")
        ttk.Label(header, text="How well did it name the labels?",
                  font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(header, text="Plain words only - full workings are in report.md",
                  foreground="#667085").pack(anchor="w", pady=(2, 0))
        body = ttk.Frame(root, padding=(18, 6, 18, 10))
        body.pack(fill="both", expand=True)
        text = tk.Text(body, wrap="word", font=("Segoe UI", 11), bg="white",
                       relief="flat", highlightthickness=1, highlightbackground="#d9dfe8",
                       padx=10, pady=8)
        scroll = ttk.Scrollbar(body, command=text.yview)
        text.config(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        text.insert("1.0", summary_text)
        text.config(state="disabled")
        footer = ttk.Frame(root, padding=(18, 6, 18, 14))
        footer.pack(fill="x")
        ttk.Button(footer, text="Close", command=root.destroy).pack(side="right")
        root.bind("<Escape>", lambda _event: root.destroy())
        root.mainloop()
    except Exception:
        try:
            root.destroy()
        except Exception:
            pass


# ---- reports -------------------------------------------------------------------
def _counts_text(counts: dict) -> str:
    return ", ".join(f"{name} x{n}" for name, n in (counts or {}).items() if n > 0) or "-"


def _pred_text(predictions: list[dict], limit=5) -> str:
    """Raw labels (kept in reports for reference; grouped view is separate)."""
    if not predictions:
        return "-"
    shown = predictions[:limit]
    text = ", ".join(f"{p['label']} {p['confidence']:.2f}" for p in shown)
    if len(predictions) > limit:
        text += f" (+{len(predictions) - limit} more)"
    return text


def _grouped_pred_text(predictions: list[dict]) -> str:
    """Per-image predictions shown once per head/value, with percentages."""
    groups = group_predictions(predictions or [])
    return format_grouped_heads(groups) if groups else "-"


def _p(value) -> str:
    return f"{float(value):.3f}"


def format_markdown(results: list[dict], failures: list[dict], min_acc: float) -> str:
    """Human-readable report: formulas, summary, per-head, per-image, warnings."""
    lines = [
        "# Label-only evaluation report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Target per-head accuracy-like score: {min_acc:.0%}",
        "",
        "**Only label names and confidences were measured. Box position was NOT checked "
        "(no IoU, no mAP, no spatial matching).**",
        "",
        FORMULA_MD,
        "## Summary table",
        "",
        "| Model | Split | Images | True labels | Predicted labels | Overall label score | "
        "Precision | Recall | F1 | Mean image score | Heads below target |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        o = result.get("overall") or {}
        lines.append(
            f"| {result.get('task', '?')} | {result.get('split_used', '?')} | "
            f"{o.get('images', 0)} | {o.get('true_labels', 0)} | {o.get('predicted_labels', 0)} | "
            f"{_p(o.get('overall_label_score', 0))} | {_p(o.get('precision', 0))} | "
            f"{_p(o.get('recall', 0))} | {_p(o.get('f1', 0))} | "
            f"{_p(o.get('mean_image_score', 0))} | {len(result.get('failing_heads') or [])} |"
        )

    lines += ["", "## Per-head table (label only)", ""]
    for result in results:
        lines += [f"### {result.get('task', '?')} - {result.get('split_used', '?')}", "",
                  "| Class / head | Support (true) | Predicted count | TP | FP | FN | "
                  "Precision | Recall | F1 | Accuracy-like | Below target? |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        failing = {row["class"] for row in result.get("failing_heads") or []}
        rows = result.get("per_class") or []
        if not rows:
            lines.append("| _no labels_ | 0 | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | - |")
        for row in rows:
            lines.append(
                f"| {row.get('class', '?')} | {row.get('support', 0)} | "
                f"{row.get('predicted_count', 0)} | {row.get('tp', 0)} | {row.get('fp', 0)} | "
                f"{row.get('fn', 0)} | {_p(row.get('precision', 0))} | "
                f"{_p(row.get('recall', 0))} | {_p(row.get('f1', 0))} | "
                f"{_p(row.get('accuracy_like', 0))} | "
                f"{'yes' if row.get('class') in failing else 'no'} |"
            )
        lines.append("")

    lines += ["## Grouped view - annotation heads", "",
              "One row per head (single-choice heads keep their best value; pattern keeps "
              "each distinct value once). Raw per-class counts remain in the table above.", ""]
    for result in results:
        groups = result.get("grouped_heads") or grouped_label_heads(result)
        lines += [f"### {result.get('task', '?')} - {result.get('split_used', '?')}", ""]
        if not groups:
            lines.append("- _no labels_")
        for label, group in groups.items():
            values = ", ".join(
                f"{item['display_value']} ({_pct(item['confidence'])})"
                for item in group["values"]
            )
            lines.append(f"- {label}: {values}")
        lines.append("")

    lines += ["## What the model saw - weight/confidence of ALL evaluated pictures", "",
              "Every image in the evaluated split, grouped by annotation head. Raw labels "
              "are kept in the next column; matched/missed counts use class names only.", ""]
    for result in results:
        lines += [f"### {result.get('task', '?')} - {result.get('split_used', '?')}", "",
                  "| Image (filename only) | Grouped heads (confidence) | Raw labels (top 5) | "
                  "True labels | Matched | Missed | Extra | Image score |",
                  "|---|---|---|---|---|---|---|---:|"]
        records = result.get("per_image") or []
        if not records:
            lines.append("| _no images_ | - | - | - | - | - | - | 0.000 |")
        for record in records:
            lines.append(
                f"| {record.get('image', '?')} | {_grouped_pred_text(record.get('pred') or [])} | "
                f"{_pred_text(record.get('pred') or [])} | "
                f"{_counts_text(record.get('true_counts'))} | "
                f"{_counts_text(record.get('matched_counts'))} | "
                f"{_counts_text(record.get('missed_counts'))} | "
                f"{_counts_text(record.get('extra_counts'))} | {_p(record.get('score', 0))} |"
            )
        lines.append("")

    lines += ["## Warnings", ""]
    warning_count = 0
    for result in results:
        for heading, rows in (("Head below target", result.get("failing_heads") or []), ):
            for row in rows:
                warning_count += 1
                lines.append(f"- {heading}: '{row.get('class')}' scored "
                             f"{float(row.get('accuracy_like', 0)):.0%} accuracy-like, below "
                             f"{min_acc:.0%} - add more photos of this label or recheck its labeling.")
        for warning in result.get("warnings") or []:
            warning_count += 1
            lines.append(f"- {result.get('task', '?')}: {warning}")
    for failure in failures:
        warning_count += 1
        lines.append(f"- Model not evaluated: {failure.get('task', '?')}: {failure.get('error', '?')}")
    if not warning_count:
        lines.append("- None")
    lines += ["", "Note: box position was NOT checked anywhere in this report.", ""]
    return "\n".join(lines)


def print_console_summary(results: list[dict], failing: list[dict]):
    """Short console summary: no image paths, no pixels, no confidences."""
    header = ("Model", "Split", "Images", "Overall", "P", "R", "F1", "Below target")
    rows = []
    for result in results:
        o = result.get("overall") or {}
        rows.append((str(result.get("task", "?")), str(result.get("split_used", "?")),
                     str(o.get("images", 0)), _p(o.get("overall_label_score", 0)),
                     _p(o.get("precision", 0)), _p(o.get("recall", 0)), _p(o.get("f1", 0)),
                     str(len(result.get("failing_heads") or []))))
    widths = [max([len(h)] + [len(row[i]) for row in rows]) for i, h in enumerate(header)]
    line = "-" * (sum(widths) + 3 * (len(header) - 1))
    render = lambda cells: "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells)).rstrip()
    print(f"\n{line}\n{render(header)}\n{line}")
    for row in rows:
        print(render(row))
    print(line)
    for result in results:
        groups = result.get("grouped_heads") or grouped_label_heads(result)
        if groups:
            print(f"  {result.get('task', '?')} - grouped heads: {format_grouped_heads(groups)}")
        min_acc = float(result.get("min_head_accuracy", DEFAULT_MIN_HEAD_ACC))
        failing_groups = [(label, group) for label, group in groups.items()
                          if group["confidence"] < min_acc]
        for label, group in failing_groups:
            print(f"  ! {result.get('task', '?')}: head '{label}' below target "
                  f"({group['confidence']:.0%})")
        for warning in result.get("warnings") or []:
            print(f"  ! {result.get('task', '?')}: {warning}")
    for failure in failing:
        print(f"  ! FAILED {failure.get('task', '?')}: {failure.get('error', '?')}")
    print("Note: box position was NOT checked (label names only).")


# ---- CLI -----------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Evaluate LABELS only (no IoU/mAP/box position) for selected Raja-Fashion models")
    ap.add_argument("--models", type=str, default=None,
                    help="Comma-separated task/version names, e.g. model_v1,model_v0")
    ap.add_argument("--all", action="store_true", help="Evaluate every trained model")
    ap.add_argument("--cli", action="store_true", help="List available models and exit (no GUI)")
    ap.add_argument("--split", default="test", choices=["val", "test"],
                    help="split to evaluate: test by default (falls back to val when empty)")
    ap.add_argument("--device", type=str, default=None, help="YOLO device, e.g. 0 or cpu")
    ap.add_argument("--min-head-acc", type=float, default=None,
                    help="minimum per-head accuracy-like score, e.g. 0.70 "
                         "(default: train/evaluate_labels_config.json, then 0.70)")
    ap.add_argument("--no-popup", action="store_true", help="Skip the plain-language result popup")
    args = ap.parse_args(argv)
    min_acc = resolve_label_min_head_acc(args.min_head_acc)

    found = find_all_weights()
    if args.cli:
        for weight in found:
            print(f"{model_label(weight):<28s} {weight}")
        return 0
    if not found:
        sys.exit("No weights found under train/runs/*/weights/best.pt, "
                 "train/multi-models/multi.pt or train/multi-models/model_v*.pt")

    if args.models:
        requested = [part.strip() for part in args.models.split(",") if part.strip()]
        selected = [w for w in found if task_name(w) in requested]
        for name in requested:
            if not any(task_name(w) == name for w in found):
                print(f"Skip {name}: no weights found")
    elif args.all:
        selected = found
    else:
        try:
            selected = pick_models(found, title="Select models to evaluate (labels only)")
        except Exception as exc:
            print(f"Popup unavailable ({exc}); evaluating all models")
            selected = found
    if not selected:
        sys.exit("No models selected")

    print(f"Label-only evaluation · split {args.split} (test falls back to val) · "
          f"{len(selected)} model(s) selected")
    results, failures = [], []
    for weights in selected:
        task = task_name(weights)
        print(f"Evaluating labels for {task} ...")
        try:
            context = resolve_context(weights)
            results.append(evaluate_one(context, split=args.split, device=args.device,
                                        min_acc=min_acc))
        except Exception as exc:
            print(f"FAILED {task}: {exc}")
            failures.append({"task": task, "error": str(exc)})
    if not results:
        sys.exit("No models could be evaluated")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "min_head_accuracy": min_acc,
        "formulas": FORMULAS,
        "note": "box position was NOT checked - only class names and confidences were counted",
        "models": results,
        "failures": failures,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    (OUT_DIR / "report.md").write_text(format_markdown(results, failures, min_acc), encoding="utf-8")
    print_console_summary(results, failures)
    print(f"\nWrote {OUT_DIR / 'report.md'} and {OUT_DIR / 'report.json'}\n")
    if not args.no_popup:
        show_result_popup(build_plain_summary(results, min_acc))
    return 0


if __name__ == "__main__":
    main()
