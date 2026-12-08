#!/usr/bin/env python3
"""Keeps every tester run: one folder per model, plus a compare folder.

Put next to tester.py (train/test_models/). After a run you get, inside the
output directory (default train/runs/tester/):

    <model>_<YYYY-MM-DD_HHMMSS>/          one folder per selected model, per run
        report.md / report.json           that model's report (links to every picture)
        meta.json                         settings used (conf, splits, imgsz, weights name...)
        data/    summary.csv per_head.csv per_class.csv per_image.csv confusions.csv
        graphs/  kpi_scores.png  heads_found_named_both.png  box_vs_label_map.png
                 split_metrics.png  train_test_drop.png  per_class_scores.png
                 confusion_<head>.png  confidence_hist.png  iou_hist.png
                 image_scores_hist.png  loss_curves.png  history_trend.png
        examples/ best_*.png worst_*.png contact_sheet.png   (boxes drawn on photos)
    compare_<YYYY-MM-DD_HHMMSS>/          only when 2+ models were tested
        compare.md / compare.csv / compare.json
        kpi_compare.png  heads_compare.png  gap_compare.png  compare_examples.png
    history.csv                           one row per model per run (for trend graphs)

Example photos are copies drawn from the dataset split folder with boxes on them.
Pass images=False (CLI --no-images) to skip every photo.

Graphs can be rebuilt from an existing run folder's CSV files without loading a
model or opening a window:  python tester.py --graphs-from <run folder>

LABEL-ONLY mode (CLI: --label-only) checks class NAMES only.  It never uses box
position, IoU, found% or mAP.  It writes its own clearly named report and four
label graphs into <model>_<stamp>_label_only/graphs/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

C_FOUND, C_NAMED, C_BOTH = "#4c78a8", "#f58518", "#54a24b"
C_GOOD, C_OK, C_BAD, C_GREY = "#1a7f4b", "#b7791f", "#c0392b", "#667085"
KPI_NAMES = ["mAP50", "mAP50-95", "Precision", "Recall", "F1", "Label score", "Consistency"]

# Label-only mode: names of the files that are ALWAYS written, so a run folder
# is self-describing and --graphs-from can rebuild the four label PNGs later.
LABEL_ONLY_MODE_NOTE = "LABEL-ONLY CHECK — box position was NOT used"
LABEL_ONLY_POPUP_NOTE = "LABEL-ONLY — box position was NOT checked"
LABEL_ONLY_CSVS = ("label_per_image.csv", "label_per_head.csv", "label_confusions.csv",
                   "label_summary.csv")
LABEL_ONLY_PNGS = ("label_scores.png", "label_head_accuracy.png",
                   "label_match_miss_extra.png", "label_confusions.png")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _slug(text) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "model"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _popup_mod():
    try:
        from train.test_models import tester_popup
        return tester_popup
    except Exception:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import tester_popup
        return tester_popup


def _colour(value, target) -> str:
    return C_GOOD if value >= max(target, 0.75) else C_OK if value >= target * 0.7 else C_BAD


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    _plt().close(fig)
    return path


def _csv(path: Path, header: list, rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def kpi_values(entry: dict) -> list[tuple[str, float]]:
    result = entry.get("result") or {}
    held = result.get("heldout") or {}
    label = ((entry.get("label_only") or {}).get("overall") or {}).get("overall_label_score", 0.0)
    cons = (result.get("consistency") or {}).get("agreement", 0.0)
    values = [held.get("map50"), held.get("map50_95"), held.get("precision"), held.get("recall"),
              held.get("f1"), label, cons]
    return [(n, float(v or 0.0)) for n, v in zip(KPI_NAMES, values)]


def _head_rows(entry: dict) -> list[dict]:
    diag = entry.get("diagnosis") or {}
    last = diag.get("last_split", "test")
    out = []
    for head in diag.get("heads", []):
        info = (diag.get("per_head") or {}).get(head, {})
        row = info.get(last) if isinstance(info.get(last), dict) else {}
        out.append({"head": head, "n": row.get("n", 0), "found": row.get("found_frac", 0.0),
                    "named": row.get("label_frac", 0.0), "both": row.get("e2e_frac", 0.0),
                    "drop": info.get("train_test_drop"), "problem": info.get("problem", "OK")})
    return out


# ---------------------------------------------------------------------------
# per-model graphs (each returns a Path or raises; caller records the failure)
# ---------------------------------------------------------------------------
def g_kpis(entry, min_acc, path):
    plt = _plt()
    vals = kpi_values(entry)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [n for n, _ in vals][::-1]
    nums = [v for _, v in vals][::-1]
    bars = ax.barh(names, [v * 100 for v in nums], color=[_colour(v, min_acc) for v in nums])
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in nums], padding=3)
    ax.axvline(min_acc * 100, color="#222", linestyle="--", label=f"target {min_acc:.0%}")
    ax.set_xlim(0, 105)
    ax.set_xlabel("score (%)")
    ax.set_title(f"{entry['model']} - scores on new photos")
    ax.legend(loc="lower right")
    return _save(fig, path)


def g_heads(entry, min_acc, path):
    plt = _plt()
    rows = sorted(_head_rows(entry), key=lambda r: r["both"])
    if not rows:
        raise ValueError("no heads")
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(rows) + 2), 5))
    w = 0.27
    for i, (key, col, lab) in enumerate((("found", C_FOUND, "found the spot"),
                                         ("named", C_NAMED, "named it right"),
                                         ("both", C_BOTH, "both right"))):
        ax.bar([p + (i - 1) * w for p in x], [r[key] * 100 for r in rows], w, color=col, label=lab)
    ax.axhline(min_acc * 100, color="#d62728", linestyle="--", label=f"target {min_acc:.0%}")
    ax.set_xticks(list(x))
    ax.set_xticklabels([r["head"].replace("_", "\n") for r in rows], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title(f"{entry['model']} - every head, weakest first")
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, path)


def g_box_vs_label(entry, min_acc, path):
    plt = _plt()
    rows = _head_rows(entry)
    if not rows:
        raise ValueError("no heads")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axvline(min_acc * 100, color="#888", linestyle="--")
    ax.axhline(min_acc * 100, color="#888", linestyle="--")
    for r in rows:
        ax.scatter(r["found"] * 100, r["named"] * 100, s=60 + 12 * r["n"],
                   color=_colour(r["both"], min_acc), alpha=0.75, edgecolor="white")
        ax.annotate(r["head"].replace("_", " "), (r["found"] * 100, r["named"] * 100),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(-3, 105)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("found the spot (box) %")
    ax.set_ylabel("named it right (label) %")
    ax.set_title("Box vs label: bottom-right = label problem, top-left = box problem\n"
                 "bottom-left = not enough data (bubble size = photos)", fontsize=10)
    return _save(fig, path)


def g_splits(entry, path):
    plt = _plt()
    data = entry.get("split_data") or {}
    splits = list(data)
    keys = [("map50", "mAP50"), ("map50_95", "mAP50-95"), ("precision", "precision"),
            ("recall", "recall"), ("f1", "F1")]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    w = 0.8 / max(1, len(splits))
    for i, sp in enumerate(splits):
        det = data[sp].get("detection") or {}
        vals = [float(det.get(k, 0.0) or 0.0) * 100 for k, _ in keys]
        bars = ax.bar([p + i * w for p in range(len(keys))], vals, w, label=sp)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], fontsize=7, padding=2)
    ax.set_xticks([p + w * (len(splits) - 1) / 2 for p in range(len(keys))])
    ax.set_xticklabels([n for _, n in keys])
    ax.set_ylim(0, 108)
    ax.set_ylabel("%")
    ax.set_title(f"{entry['model']} - practice vs new photos")
    ax.legend(title="split")
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, path)


def g_drop(entry, path):
    plt = _plt()
    rows = [r for r in _head_rows(entry) if r["drop"] is not None]
    if not rows:
        raise ValueError("no train split")
    rows.sort(key=lambda r: r["drop"], reverse=True)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * len(rows) + 1.5)))
    vals = [r["drop"] * 100 for r in rows][::-1]
    ax.barh([r["head"] for r in rows][::-1], vals, color=[C_BAD if v >= 15 else C_GOOD for v in vals])
    ax.axvline(15, color="#222", linestyle="--", label="warning 15 pts")
    ax.set_xlabel("train e2e% minus new-photo e2e% (points)")
    ax.set_title("Drop from practice to new photos (red = memorising)")
    ax.legend()
    return _save(fig, path)


def g_per_class(entry, path):
    plt = _plt()
    diag = entry.get("diagnosis") or {}
    det = ((entry.get("split_data") or {}).get(diag.get("last_split", "test")) or {}).get("detection") or {}
    rows = [r for r in det.get("per_class", []) if r.get("n")]
    if not rows:
        raise ValueError("no classes")
    rows.sort(key=lambda r: r["f1"])
    rows = rows[:25]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.38 * len(rows) + 1.5)))
    y = range(len(rows))
    ax.barh([p - 0.2 for p in y], [r["f1"] * 100 for r in rows], 0.4, color=C_NAMED, label="F1")
    ax.barh([p + 0.2 for p in y], [r["map50"] * 100 for r in rows], 0.4, color=C_FOUND, label="mAP50")
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{r['class']} (n={r['n']})" for r in rows], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("%")
    ax.set_title("Weakest classes (up to 25)")
    ax.legend()
    return _save(fig, path)


def _confusion_plot(items: list[dict], head: str, path: Path) -> Path:
    """Draw one true-vs-predicted matrix. Shared by normal runs and CSV rebuild."""
    plt = _plt()
    tally = {}
    for it in items:
        tally[it["true"]] = tally.get(it["true"], 0) + it["count"]
        tally[it["predicted"]] = tally.get(it["predicted"], 0) + it["count"]
    labels = [n for n, _ in sorted(tally.items(), key=lambda kv: -kv[1])[:12]]
    idx = {n: i for i, n in enumerate(labels)}
    mat = [[0] * len(labels) for _ in labels]
    for it in items:
        if it["true"] in idx and it["predicted"] in idx:
            mat[idx[it["true"]]][idx[it["predicted"]]] += it["count"]
    fig, ax = plt.subplots(figsize=(max(5, 0.8 * len(labels) + 2), max(4, 0.7 * len(labels) + 1.5)))
    im = ax.imshow(mat, cmap="Reds")
    short = [l[len(head) + 1:] if l.startswith(head + "_") else l for l in labels]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(short, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(short, fontsize=8)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8)
    ax.set_xlabel("predicted as")
    ax.set_ylabel("true value")
    ax.set_title(f"Mix-ups: {head}")
    fig.colorbar(im, ax=ax, fraction=0.04)
    return _save(fig, path)


def g_confusions(entry, folder: Path, notes: list):
    diag = entry.get("diagnosis") or {}
    conf = ((entry.get("split_data") or {}).get(diag.get("last_split", "test")) or {}).get("confusions") or {}
    made = []
    for head, items in sorted(conf.items(), key=lambda kv: -sum(i["count"] for i in kv[1]))[:8]:
        if not items:
            continue
        made.append(_confusion_plot(items, head, folder / f"confusion_{_slug(head)}.png"))
    return made


def g_conf_hist(viz, path):
    plt = _plt()
    confs = [c for r in viz["det_records"] for _n, c, _b in r["preds"]]
    if not confs:
        raise ValueError("no predictions")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(confs, bins=20, range=(0, 1), color=C_FOUND)
    ax.set_xlabel("model confidence")
    ax.set_ylabel("predictions")
    ax.set_title("How sure the model was")
    return _save(fig, path)


def g_iou_hist(viz, path):
    plt = _plt()
    vals = []
    for r in viz["det_records"]:
        for name, box in r["gts"]:
            best = max((_iou(box, b) for n, _c, b in r["preds"] if n == name), default=0.0)
            vals.append(best)
    if not vals:
        raise ValueError("no boxes")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=20, range=(0, 1), color=C_BOTH)
    ax.axvline(0.5, color="#d62728", linestyle="--", label="counts as found (0.5)")
    ax.set_xlabel("best overlap (IoU) with the true box")
    ax.set_ylabel("true boxes")
    ax.set_title("How well boxes land (0 = missed)")
    ax.legend()
    return _save(fig, path)


def g_image_scores(entry, path):
    plt = _plt()
    scores = [r.get("score", 0.0) for r in (entry.get("label_only") or {}).get("per_image", [])]
    if not scores:
        raise ValueError("no images")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=10, range=(0, 1), color=C_NAMED)
    ax.set_xlabel("per-image label score")
    ax.set_ylabel("photos")
    ax.set_title("Photo by photo: how many were fully right?")
    return _save(fig, path)


def _label_short_class(name: str, head: str = "") -> str:
    """Compact class name for graph tick labels (keeps the value, drops prefixes)."""
    text = str(name or "?")
    prefix = f"{head}_" if head else ""
    if prefix and text.startswith(prefix):
        text = text[len(prefix):]
    return text.replace("_", " ") or "?"


def _label_scores_figure(rows, title, path: Path) -> Path:
    """Histogram of per-image label scores (pure data -> figure helper)."""
    plt = _plt()
    scores = [_csv_float(row.get("score")) for row in rows
              if isinstance(row, dict) and row.get("score") is not None]
    if not scores:
        raise ValueError("no label scores")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=[i / 10 for i in range(11)], color=C_NAMED)
    mean = sum(scores) / len(scores)
    ax.axvline(mean, color="#d62728", linestyle="--", label=f"average {mean:.0%}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("per-image label score = matched / max(1, true)")
    ax.set_ylabel("photos")
    ax.set_title(f"{title} - labels right per photo (box position ignored)")
    ax.legend()
    return _save(fig, path)


def _label_head_figure(rows, title, min_acc: float, path: Path) -> Path:
    """Horizontal bars per head/value with the target line (pure helper)."""
    plt = _plt()
    items = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        head = str(row.get("head") or "").strip()
        value = str(row.get("value") or "").strip()
        accuracy = _csv_float(row.get("accuracy", row.get("recall")))
        label = f"{head}: {value}" if head and value else (value or head or "other")
        support = _csv_float(row.get("support"))
        items.append({"label": label, "accuracy": accuracy, "support": support})
    if not items:
        raise ValueError("no head/value rows")
    items.sort(key=lambda r: r["accuracy"])
    items = items[:30]  # keep the graph readable; full table stays in the report
    fig, ax = plt.subplots(figsize=(max(8, 0.42 * len(items) + 3), max(3.5, 0.34 * len(items) + 1.5)))
    y = range(len(items))
    bars = ax.barh(list(y), [r["accuracy"] * 100 for r in items],
                   color=[_colour(r["accuracy"], min_acc) for r in items])
    ax.bar_label(bars, labels=[f"{r['accuracy']:.0%}" for r in items], padding=3, fontsize=8)
    ax.axvline(min_acc * 100, color="#d62728", linestyle="--", label=f"target {min_acc:.0%}")
    ax.set_yticks(list(y))
    ax.set_yticklabels([r["label"] for r in items], fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("label accuracy (%) = correct images / support images")
    ax.set_title(f"{title} - weakest head/value first")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, path)


def _label_match_miss_extra_figure(rows, title, path: Path) -> Path:
    """Matched / missed / extra counts per image plus overall totals."""
    plt = _plt()
    items = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        items.append({
            "image": str(row.get("image") or "?"),
            "matched": _csv_count(row.get("matched")),
            "missed": _csv_count(row.get("missed")),
            "extra": _csv_count(row.get("extra")),
        })
    if not items:
        raise ValueError("no images")
    worst = sorted(items, key=lambda r: -(float(r["matched"]) / max(1, sum(
        float(r[k]) for k in ("matched", "missed", "extra")))))[:20]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    x = range(len(worst))
    bottom = [0] * len(worst)
    for key, col, lab in (("matched", C_GOOD, "matched"), ("missed", C_BAD, "missed"),
                          ("extra", C_OK, "extra")):
        vals = [float(r[key]) for r in worst]
        ax.bar(list(x), vals, bottom=bottom, color=col, label=lab)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(list(x))
    ax.set_xticklabels([r["image"][:18] for r in worst], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("labels")
    ax.set_title(f"{title} - matched / missed / extra per photo (worst first, up to 20)")
    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    totals = [sum(float(r[k]) for r in items) for k in ("matched", "missed", "extra")]
    bars = ax.bar(["matched", "missed", "extra"], totals,
                  color=[C_GOOD, C_BAD, C_OK])
    ax.bar_label(bars, labels=[f"{v:.0f}" for v in totals], padding=3)
    ax.set_ylabel("total labels")
    ax.set_title("All photos: totals")
    return _save(fig, path)


def _label_confusions_figure(rows, title, path: Path) -> Path:
    """Wrong/extra value confusion counts as a horizontal bar chart."""
    plt = _plt()
    tally = Counter()
    for row in rows:
        if not isinstance(row, dict):
            continue
        head = str(row.get("head") or "").strip()
        true = str(row.get("true") or "").strip()
        pred = str(row.get("predicted") or "").strip()
        count = _csv_count(row.get("count"))
        if not (true and pred):
            continue
        tally[(head, true, pred)] += count
    if not tally:
        raise ValueError("no confusion counts")
    top = sorted(tally.items(), key=lambda kv: -kv[1])[:12]
    labels = [f"{_label_short_class(t, h)} -> {_label_short_class(p, h)} ({h or 'other'})"
              for (h, t, p), _count in top]
    values = [float(v) for _k, v in top]
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(top) + 3), max(3.5, 0.4 * len(top) + 1.5)))
    y = range(len(top))
    bars = ax.barh(list(y), values, color=C_OK)
    ax.bar_label(bars, labels=[f"{v:.0f}" for v in values], padding=3, fontsize=8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("times predicted instead of the true value")
    ax.set_title(f"{title} - label mix-ups (wrong or extra values)")
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, path)


def g_curves(viz, path):
    plt = _plt()
    cur = (viz or {}).get("curves") or {}
    tl, vl, vm = cur.get("train_loss") or [], cur.get("val_loss") or [], cur.get("val_metric") or []
    if not (tl or vl or vm):
        raise ValueError("no training curves")
    fig, axes = plt.subplots(1, 2 if vm else 1, figsize=(10 if vm else 6, 4), squeeze=False)
    ax = axes[0][0]
    if tl:
        ax.plot(tl, label="train loss")
    if vl:
        ax.plot(vl, label="val loss")
    ax.set_xlabel("epoch")
    ax.set_title("Loss")
    ax.legend()
    if vm:
        axes[0][1].plot(vm, color=C_BOTH)
        axes[0][1].set_xlabel("epoch")
        axes[0][1].set_title("New-photo score")
    return _save(fig, path)


def g_history(base: Path, model: str, path):
    plt = _plt()
    hist = base / "history.csv"
    rows = []
    with hist.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["model"] == model]
    if len(rows) < 2:
        raise ValueError("fewer than 2 runs")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for key, lab in (("map50", "mAP50"), ("f1", "F1"), ("label_score", "label score"), ("consistency", "consistency")):
        ax.plot([r["time"] for r in rows], [float(r[key]) * 100 for r in rows], marker="o", label=lab)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title(f"{model} - every tester run")
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    ax.legend()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# example photos
# ---------------------------------------------------------------------------
def save_examples(entry, viz, folder: Path, notes: list) -> list[Path]:
    pop = _popup_mod()
    exs = pop.pick_examples(entry, viz, k=9)
    saved, thumbs = [], []
    for i, ex in enumerate(exs):
        src = pop.find_image(viz["dataset"], viz["split"], ex["image"])
        img = pop.render_example(src, ex["gts"], ex["preds"], max_w=900) if src else None
        if img is None:
            continue
        tag = "best" if ex["title"].startswith("Best") else "worst"
        out = folder / f"{tag}_{i + 1:02d}_{_slug(Path(ex['image']).stem)[:40]}.png"
        img.save(out)
        saved.append(out)
        thumbs.append((img, f"{ex['title']} {ex['score']:.0%} - {ex['note']}"))
    if thumbs:
        saved.append(_contact_sheet(thumbs, folder / "contact_sheet.png"))
    return saved


def _contact_sheet(thumbs, path: Path, cols: int = 3, w: int = 360) -> Path:
    from PIL import Image, ImageDraw
    cells = []
    for img, cap in thumbs:
        t = img.resize((w, max(1, int(img.height * w / img.width))))
        cells.append((t, cap))
    rows = (len(cells) + cols - 1) // cols
    cell_h = max(t.height for t, _ in cells) + 22
    sheet = Image.new("RGB", (cols * (w + 8) + 8, rows * (cell_h + 8) + 8), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (t, cap) in enumerate(cells):
        x, y = 8 + (n % cols) * (w + 8), 8 + (n // cols) * (cell_h + 8)
        sheet.paste(t, (x, y + 18))
        draw.text((x, y), cap[:60], fill="#222")
    sheet.save(path)
    return path


# ---------------------------------------------------------------------------
# data files
# ---------------------------------------------------------------------------
def save_data(entry, folder: Path) -> list[Path]:
    data = entry.get("split_data") or {}
    diag = entry.get("diagnosis") or {}
    files = []
    p = folder / "summary.csv"
    _csv(p, ["split", "map50", "map50_95", "precision", "recall", "f1", "tp", "fp", "fn",
             "overall_label_score", "consistency"],
         [[sp, *(d["detection"].get(k, 0) for k in ("map50", "map50_95", "precision", "recall", "f1", "tp", "fp", "fn")),
           (d["label_only"].get("overall") or {}).get("overall_label_score", 0),
           (d.get("consistency") or {}).get("agreement", 0)] for sp, d in data.items()])
    files.append(p)
    p = folder / "per_head.csv"
    rows = []
    for head in diag.get("heads", []):
        info = (diag.get("per_head") or {}).get(head, {})
        for sp in data:
            r = info.get(sp)
            if isinstance(r, dict):
                rows.append([head, sp, r["n"], r["found"], r["right"], r["found_frac"], r["label_frac"],
                             r["e2e_frac"], r["mean_iou"], info.get("problem", "")])
    _csv(p, ["head", "split", "n", "found", "right", "found_frac", "label_frac", "e2e_frac",
             "mean_iou", "problem"], rows)
    files.append(p)
    p = folder / "per_class.csv"
    _csv(p, ["split", "class", "n", "precision", "recall", "f1", "map50", "map50_95"],
         [[sp, c["class"], c["n"], c["precision"], c["recall"], c["f1"], c["map50"], c["map50_95"]]
          for sp, d in data.items() for c in d["detection"].get("per_class", [])])
    files.append(p)
    p = folder / "per_image.csv"
    _csv(p, ["split", "image", "score", "true", "matched", "missed", "extra"],
         [[sp, r["image"], r.get("score", 0), json.dumps(r.get("true_counts")),
           json.dumps(r.get("matched_counts")), json.dumps(r.get("missed_counts")),
           json.dumps(r.get("extra_counts"))]
          for sp, d in data.items() for r in d["label_only"].get("per_image", [])])
    files.append(p)
    p = folder / "confusions.csv"
    _csv(p, ["split", "head", "true", "predicted", "count"],
         [[sp, h, i["true"], i["predicted"], i["count"]]
          for sp, d in data.items() for h, items in (d.get("confusions") or {}).items() for i in items])
    files.append(p)
    return files


def _append_history(base: Path, entry: dict, stamp: str, folder: Path) -> None:
    hist = base / "history.csv"
    new = not hist.exists()
    kp = dict(kpi_values(entry))
    with hist.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["time", "model", "map50", "map50_95", "precision", "recall", "f1",
                             "label_score", "consistency", "verdict", "folder"])
        writer.writerow([stamp, entry["model"], kp["mAP50"], kp["mAP50-95"], kp["Precision"],
                         kp["Recall"], kp["F1"], kp["Label score"], kp["Consistency"],
                         (entry.get("diagnosis") or {}).get("verdict", ""), folder.name])


# ---------------------------------------------------------------------------
# rebuild the standard graphs from a run folder's CSV files (no YOLO, no Tk)
# ---------------------------------------------------------------------------
def _read_csv_rows(path: Path) -> list[dict]:
    """Dict rows from a CSV; [] for a missing, empty or unreadable file."""
    try:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            return [row for row in csv.DictReader(handle)]
    except (OSError, csv.Error, UnicodeDecodeError):
        return []


def _csv_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _csv_count(value) -> int | float:
    number = _csv_float(value)
    return int(number) if number.is_integer() else number


def _csv_split(rows: list[dict]) -> str:
    splits = [str(row.get("split") or "").strip() for row in rows if row.get("split")]
    return "test" if "test" in splits else (splits[-1] if splits else "")


def _csv_title(folder: Path) -> str:
    return str(_read_json(folder / "meta.json").get("model") or folder.name)


def _csv_head_map(rows: list[dict]) -> dict:
    """Head -> row from the held-out split (all rows if no split column)."""
    split = _csv_split(rows)
    use = [r for r in rows if not split or str(r.get("split") or "").strip() == split] or rows
    out = {}
    for row in use:
        head = str(row.get("head") or "").strip()
        if not head:
            continue
        out[head] = {"n": _csv_float(row.get("n")), "found": _csv_float(row.get("found")),
                     "right": _csv_float(row.get("right")),
                     "found_frac": _csv_float(row.get("found_frac")),
                     "label_frac": _csv_float(row.get("label_frac")),
                     "e2e_frac": _csv_float(row.get("e2e_frac")),
                     "mean_iou": _csv_float(row.get("mean_iou")),
                     "problem": row.get("problem") or "OK"}
    return out


def graphs_from_csv(folder: Path, min_acc: float = 0.70) -> list[Path]:
    """Regenerate the standard PNG graphs from ``<folder>/data/*.csv`` alone.

    Requires only matplotlib (no YOLO, Tk or model inference). Missing or empty
    CSVs skip just the graph that needs them. Returns the PNGs actually written.
    """
    folder = Path(folder)
    data_dir, graph_dir = folder / "data", folder / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    title = _csv_title(folder)

    def emit(name: str, draw) -> None:
        out = graph_dir / name
        try:
            path = Path(draw(out))
            if path.is_file():
                made.append(path)
                print(f"  wrote {path}")
        except Exception as exc:
            print(f"  skipped {name}: {' '.join(str(exc).split())[:120]}")

    summary = _read_csv_rows(data_dir / "summary.csv")
    if summary:
        split = _csv_split(summary)
        row = next((r for r in summary if str(r.get("split") or "").strip() == split), summary[-1])
        keys = (("map50", "map50"), ("map50_95", "map50_95"), ("precision", "precision"),
                ("recall", "recall"), ("f1", "f1"))
        fake = {
            "model": title,
            "result": {"heldout": {name: _csv_float(row.get(col)) for name, col in keys},
                       "consistency": {"agreement": _csv_float(row.get("consistency"))}},
            "label_only": {"overall": {"overall_label_score": _csv_float(row.get("overall_label_score"))}},
        }
        emit("kpi_scores.png", lambda out: g_kpis(fake, min_acc, out))

    head_rows = _read_csv_rows(data_dir / "per_head.csv")
    if head_rows:
        by_head = _csv_head_map(head_rows)
        if by_head:
            fake = {"model": title, "diagnosis": {
                "heads": list(by_head), "last_split": "csv",
                "per_head": {head: {"csv": row} for head, row in by_head.items()}}}
            emit("heads_found_named_both.png", lambda out: g_heads(fake, min_acc, out))
            emit("box_vs_label_map.png", lambda out: g_box_vs_label(fake, min_acc, out))

    class_rows = _read_csv_rows(data_dir / "per_class.csv")
    if class_rows:
        split = _csv_split(class_rows)
        use = [r for r in class_rows if not split or str(r.get("split") or "").strip() == split] or class_rows
        classes = [{"class": r.get("class") or "?", "n": _csv_float(r.get("n")),
                    "precision": _csv_float(r.get("precision")), "recall": _csv_float(r.get("recall")),
                    "f1": _csv_float(r.get("f1")), "map50": _csv_float(r.get("map50")),
                    "map50_95": _csv_float(r.get("map50_95"))} for r in use]
        fake = {"diagnosis": {"last_split": "csv"},
                "split_data": {"csv": {"detection": {"per_class": classes}}}}
        emit("per_class_scores.png", lambda out: g_per_class(fake, out))

    image_rows = _read_csv_rows(data_dir / "per_image.csv")
    if image_rows and "score" in image_rows[0]:
        fake = {"label_only": {"per_image": [{"score": _csv_float(r.get("score"))} for r in image_rows]}}
        emit("image_scores_hist.png", lambda out: g_image_scores(fake, out))

    conf_rows = _read_csv_rows(data_dir / "confusions.csv")
    if conf_rows and "head" in conf_rows[0]:
        grouped = defaultdict(list)
        for row in conf_rows:
            head = str(row.get("head") or "").strip()
            if not head:
                continue
            grouped[head].append({"true": row.get("true") or "", "predicted": row.get("predicted") or "",
                                  "count": _csv_count(row.get("count"))})
        for head, items in grouped.items():
            if not items:
                continue
            emit(f"confusion_{_slug(head)}.png",
                 lambda out, h=head, i=items: _confusion_plot(i, h, out))

    # A label-only run stores label_* CSVs instead of the box-based ones. Rebuild
    # its four PNGs here too, using the same pure helpers as a live label-only
    # run.  Missing label CSVs leave the normal graphs above untouched.
    made += label_graphs_from_csv(data_dir, graph_dir, title, _load_min_head_acc(min_acc))

    print(f"Graphs from CSV: {len(made)} written to {graph_dir}")
    return made


# ---------------------------------------------------------------------------
# label-only: CSVs, graphs, reports and the run folder
# ---------------------------------------------------------------------------
def _label_rows(entry: dict) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Normalise one label-only entry into the rows shared by CSVs and graphs."""
    label = entry.get("label_only") or {}
    overall = label.get("overall") or {}
    images = []
    for row in label.get("per_image") or []:
        true = row.get("true_counts") or {}
        pred = row.get("predicted_counts") or row.get("pred_counts") or {}
        matched = row.get("matched_counts") or {}
        missed = row.get("missed_counts") or {}
        extra = row.get("extra_counts") or {}
        if not pred and row.get("predicted_labels"):
            pred = row["predicted_labels"] if isinstance(row["predicted_labels"], dict) else {}
        images.append({
            "image": row.get("image") or "?",
            "score": _csv_float(row.get("score")),
            "true": true, "predicted": pred,
            "matched": sum(int(_csv_float(v)) for v in matched.values()),
            "missed": sum(int(_csv_float(v)) for v in missed.values()),
            "extra": sum(int(_csv_float(v)) for v in extra.values()),
            "matched_counts": matched, "missed_counts": missed, "extra_counts": extra,
        })
    heads = []
    for row in label.get("per_head_value") or []:
        heads.append({
            "head": str(row.get("head") or ""), "value": str(row.get("value") or ""),
            "support": _csv_count(row.get("support")),
            "predicted_count": _csv_count(row.get("predicted_count")),
            "tp": _csv_count(row.get("tp")), "fp": _csv_count(row.get("fp")),
            "fn": _csv_count(row.get("fn")),
            "precision": _csv_float(row.get("precision")),
            "recall": _csv_float(row.get("recall")),
            "f1": _csv_float(row.get("f1")),
            "accuracy": _csv_float(row.get("accuracy", row.get("recall"))),
        })
    confusions = []
    for row in label.get("confusions") or []:
        confusions.append({"head": str(row.get("head") or ""),
                           "true": str(row.get("true") or ""),
                           "predicted": str(row.get("predicted") or ""),
                           "count": _csv_count(row.get("count"))})
    return images, heads, confusions, overall


def _save_label_only_csvs(entry: dict, folder: Path) -> list[Path]:
    """Write the four label-only CSVs. These are the source for --graphs-from."""
    images, heads, confusions, overall = _label_rows(entry)
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    path = folder / "label_per_image.csv"
    _csv(path, ["image", "score", "true_labels", "predicted_labels",
                "matched", "missed", "extra"],
         [[r["image"], r["score"], json.dumps(r["true"], ensure_ascii=False),
           json.dumps(r["predicted"], ensure_ascii=False), r["matched"], r["missed"], r["extra"]]
          for r in images])
    files.append(path)
    path = folder / "label_per_head.csv"
    _csv(path, ["head", "value", "support", "predicted_count", "tp", "fp", "fn",
                "precision", "recall", "f1", "accuracy"],
         [[r["head"], r["value"], r["support"], r["predicted_count"], r["tp"], r["fp"], r["fn"],
           r["precision"], r["recall"], r["f1"], r["accuracy"]] for r in heads])
    files.append(path)
    path = folder / "label_confusions.csv"
    _csv(path, ["head", "true", "predicted", "count"],
         [[r["head"], r["true"], r["predicted"], r["count"]] for r in confusions])
    files.append(path)
    path = folder / "label_summary.csv"
    _csv(path, ["split", "images", "true_labels", "predicted_labels", "matched", "missed",
                "extra", "overall_label_score", "mean_image_score", "precision", "recall",
                "f1", "consistency"],
         [[entry.get("label_only", {}).get("split", ""), overall.get("images", 0),
           overall.get("true_labels", 0), overall.get("predicted_labels", 0),
           overall.get("tp", 0), overall.get("fn", 0), overall.get("fp", 0),
           overall.get("overall_label_score", 0), overall.get("mean_image_score", 0),
           overall.get("precision", 0), overall.get("recall", 0), overall.get("f1", 0),
           (entry.get("label_only", {}).get("consistency") or {}).get("agreement", 0)]])
    files.append(path)
    return files


def _save_label_only_graphs(entry: dict, folder: Path, min_acc: float, notes=None) -> list[Path]:
    """Draw the four label-only PNGs into ``<run folder>/graphs/``."""
    images, heads, confusions, _overall = _label_rows(entry)
    title = str(entry.get("model") or "model")
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    plan = [
        ("label_scores.png", lambda p: _label_scores_figure(images, title, p)),
        ("label_head_accuracy.png", lambda p: _label_head_figure(heads, title, min_acc, p)),
        ("label_match_miss_extra.png", lambda p: _label_match_miss_extra_figure(images, title, p)),
        ("label_confusions.png", lambda p: _label_confusions_figure(confusions, title, p)),
    ]
    for name, draw in plan:
        if notes is None:
            try:
                out = draw(folder / name)
            except Exception:
                continue
        else:
            out = _try(notes, f"{title} {Path(name).stem}", draw, folder / name)
        if out and Path(out).is_file():
            made.append(Path(out))
    return made


def label_graphs_from_csv(data_dir: Path, graph_dir: Path, title: str = "model",
                          min_acc: float = 0.70) -> list[Path]:
    """Rebuild the four label-only PNGs from label_* CSVs (no YOLO, no Tk)."""
    data_dir, graph_dir = Path(data_dir), Path(graph_dir)
    if not any((data_dir / name).is_file() for name in LABEL_ONLY_CSVS[:3]):
        return []
    graph_dir.mkdir(parents=True, exist_ok=True)
    made = []
    title = str(title or graph_dir.parent.name or "model")

    def emit(name: str, draw) -> None:
        out = graph_dir / name
        try:
            path = Path(draw(out))
            if path.is_file():
                made.append(path)
                print(f"  wrote {path}")
        except Exception as exc:
            print(f"  skipped {name}: {' '.join(str(exc).split())[:120]}")

    image_rows = _read_csv_rows(data_dir / "label_per_image.csv")
    if image_rows:
        images = [{"image": r.get("image") or "?", "score": _csv_float(r.get("score")),
                   "matched": _csv_count(r.get("matched")), "missed": _csv_count(r.get("missed")),
                   "extra": _csv_count(r.get("extra"))} for r in image_rows]
        emit("label_scores.png", lambda out: _label_scores_figure(images, title, out))
        emit("label_match_miss_extra.png", lambda out: _label_match_miss_extra_figure(images, title, out))

    head_rows = _read_csv_rows(data_dir / "label_per_head.csv")
    if head_rows:
        heads = [{"head": r.get("head") or "", "value": r.get("value") or "",
                  "support": _csv_count(r.get("support")),
                  "recall": _csv_float(r.get("recall")),
                  "accuracy": _csv_float(r.get("accuracy", r.get("recall")))}
                 for r in head_rows]
        emit("label_head_accuracy.png", lambda out: _label_head_figure(heads, title, min_acc, out))

    conf_rows = _read_csv_rows(data_dir / "label_confusions.csv")
    if conf_rows:
        confusions = [{"head": r.get("head") or "", "true": r.get("true") or "",
                       "predicted": r.get("predicted") or "",
                       "count": _csv_count(r.get("count"))} for r in conf_rows]
        emit("label_confusions.png", lambda out: _label_confusions_figure(confusions, title, out))
    return made


def save_label_only_run_folders(payload: dict, base, min_acc: float,
                                stamp: str | None = None) -> tuple[dict, list[str]]:
    """Write one ``<model>_<stamp>_label_only`` folder per tested model."""
    stamp = stamp or datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    folders: dict = {}
    ok = [e for e in payload.get("models", []) if e.get("result") and e.get("status") != "failed"]
    for entry in ok:
        folder = base / f"{_slug(entry['model'])}_{stamp}_label_only"
        try:
            data_dir, graph_dir = folder / "data", folder / "graphs"
            data_files = _save_label_only_csvs(entry, data_dir)
            made = _save_label_only_graphs(entry, graph_dir, min_acc, notes)
            one = {**payload, "models": [entry], "failures": [],
                   "label_only_mode": True, "report_type": "label-only",
                   "chart": "graphs/label_head_accuracy.png"}
            md = format_label_only_markdown(one)
            rel = lambda p: p.relative_to(folder).as_posix()
            lines = [md.rstrip(), "", "## Graphs (box position was NOT used)", ""]
            for p in made:
                lines += [f"### {p.stem.replace('_', ' ')}", f"![{p.stem}]({rel(p)})", ""]
            lines += ["### Label-only data files", ""] + [f"- `{rel(p)}`" for p in data_files] + [""]
            (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
            (folder / "report.json").write_text(
                json.dumps(one, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            meta = {"model": entry["model"], "weights": entry.get("weights"), "time": stamp,
                    "mode": "label-only", "splits": payload.get("splits"),
                    "conf": payload.get("conf"), "imgsz": payload.get("imgsz"),
                    "min_head_accuracy": min_acc,
                    "files": {"graphs": len(made), "data": len(data_files)}}
            (folder / "meta.json").write_text(
                json.dumps(meta, indent=2, default=str), encoding="utf-8")
            folders[entry["model"]] = folder
        except Exception as exc:
            notes.append(f"{entry['model']}: label-only folder incomplete "
                         f"({' '.join(str(exc).split())[:150]})")
    return folders, notes


# ---------------------------------------------------------------------------
# one model folder
# ---------------------------------------------------------------------------
def _try(notes, label, fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        notes.append(f"{label} skipped: {' '.join(str(exc).split())[:120]}")
        return None


def _save_model(entry, viz, folder: Path, payload, fmt_md, min_acc, images, stamp, notes) -> Path:
    graphs, data_dir, ex_dir = folder / "graphs", folder / "data", folder / "examples"
    for d in (graphs, data_dir):
        d.mkdir(parents=True, exist_ok=True)
    base = folder.parent
    _append_history(base, entry, stamp, folder)
    data_files = save_data(entry, data_dir)

    made = []
    plan = [
        ("kpi scores", g_kpis, (entry, min_acc, graphs / "kpi_scores.png")),
        ("heads graph", g_heads, (entry, min_acc, graphs / "heads_found_named_both.png")),
        ("box-vs-label graph", g_box_vs_label, (entry, min_acc, graphs / "box_vs_label_map.png")),
        ("split metrics", g_splits, (entry, graphs / "split_metrics.png")),
        ("drop graph", g_drop, (entry, graphs / "train_test_drop.png")),
        ("per-class graph", g_per_class, (entry, graphs / "per_class_scores.png")),
        ("image scores", g_image_scores, (entry, graphs / "image_scores_hist.png")),
        ("loss curves", g_curves, (viz, graphs / "loss_curves.png")),
        ("history trend", g_history, (base, entry["model"], graphs / "history_trend.png")),
    ]
    if viz:
        plan += [("confidence histogram", g_conf_hist, (viz, graphs / "confidence_hist.png")),
                 ("IoU histogram", g_iou_hist, (viz, graphs / "iou_hist.png"))]
    for label, fn, args in plan:
        out = _try(notes, f"{entry['model']} {label}", fn, *args)
        if out:
            made.append(out)
    conf_pngs = _try(notes, f"{entry['model']} mix-up graphs", g_confusions, entry, graphs, notes)
    made += conf_pngs or []

    examples = []
    if images and viz:
        ex_dir.mkdir(parents=True, exist_ok=True)
        examples = _try(notes, f"{entry['model']} example photos", save_examples, entry, viz, ex_dir, notes) or []

    # report.md / report.json / meta.json
    one = {**payload, "models": [entry], "failures": [],
           "chart": "graphs/heads_found_named_both.png"}
    md = fmt_md(one)
    rel = lambda p: p.relative_to(folder).as_posix()
    lines = [md.rstrip(), "", "## 10. Gallery (saved in this folder)", ""]
    for p in made:
        lines += [f"### {p.stem.replace('_', ' ')}", f"![{p.stem}]({rel(p)})", ""]
    if examples:
        lines += ["### Example photos (green = true box, orange = model)", ""]
        lines += [f"![{p.stem}]({rel(p)})" for p in examples if p.name != "contact_sheet.png"]
        lines += [""]
    lines += ["### Data files", ""] + [f"- `{rel(p)}`" for p in data_files] + [""]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps(one, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")
    meta = {"model": entry["model"], "weights": entry.get("weights"), "time": stamp,
            "splits": payload.get("splits"), "conf": payload.get("conf"),
            "imgsz": payload.get("imgsz"), "min_head_accuracy": min_acc,
            "files": {"graphs": len(made), "examples": len(examples), "data": len(data_files)}}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return folder


# ---------------------------------------------------------------------------
# compare folder (2+ models)
# ---------------------------------------------------------------------------
def _compare(entries, vizmap, folder: Path, min_acc, images, notes) -> Path:
    plt = _plt()
    folder.mkdir(parents=True, exist_ok=True)
    names = [e["model"] for e in entries]
    kp = {e["model"]: dict(kpi_values(e)) for e in entries}

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(KPI_NAMES) + 2), 5))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [kp[n][k] * 100 for k in KPI_NAMES]
        bars = ax.bar([p + i * w for p in range(len(KPI_NAMES))], vals, w, label=n)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], fontsize=7, padding=2)
    ax.set_xticks([p + w * (len(names) - 1) / 2 for p in range(len(KPI_NAMES))])
    ax.set_xticklabels(KPI_NAMES)
    ax.axhline(min_acc * 100, color="#d62728", linestyle="--")
    ax.set_ylim(0, 108)
    ax.set_ylabel("%")
    ax.set_title("Model comparison - scores on new photos")
    ax.legend()
    _save(fig, folder / "kpi_compare.png")

    diff_note = _active_diff_note(entries)
    per = {e["model"]: {r["head"]: r for r in _head_rows(e)} for e in entries}
    heads = sorted({r["head"] for e in entries for r in _head_rows(e)})
    if diff_note and len(per) > 1:
        # Different category configs: compare ONLY heads every model knows.
        # Never invent zero rows for a head a model was never trained on.
        heads = sorted(set.intersection(*[set(rows) for rows in per.values()]))
    if heads:
        fig, axes = plt.subplots(3, 1, figsize=(max(8, 1.3 * len(heads) + 3), 10), sharex=True)
        for ax, key, title in zip(axes, ("found", "named", "both"),
                                  ("Found the spot", "Named it right", "Both right")):
            for i, n in enumerate(names):
                ax.bar([p + i * w for p in range(len(heads))],
                       [per[n].get(h, {}).get(key, 0.0) * 100 for h in heads], w, label=n)
            ax.axhline(min_acc * 100, color="#d62728", linestyle="--")
            ax.set_ylim(0, 105)
            ax.set_ylabel("%")
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.25)
        axes[0].legend(ncol=len(names), fontsize=8)
        axes[-1].set_xticks([p + w * (len(names) - 1) / 2 for p in range(len(heads))])
        axes[-1].set_xticklabels([h.replace("_", "\n") for h in heads], fontsize=8)
        _save(fig, folder / "heads_compare.png")

    gaps = [((e.get("result") or {}).get("train") or {}).get("map50") for e in entries]
    if any(g is not None for g in gaps):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        tr = [float(g or 0) * 100 for g in gaps]
        te = [kp[n]["mAP50"] * 100 for n in names]
        ax.bar([p - 0.2 for p in range(len(names))], tr, 0.4, label="practice (train)", color=C_FOUND)
        ax.bar([p + 0.2 for p in range(len(names))], te, 0.4, label="new photos", color=C_BOTH)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_ylim(0, 105)
        ax.set_ylabel("mAP50 %")
        ax.set_title("Practice vs new photos (smaller gap = steadier)")
        ax.legend()
        _save(fig, folder / "gap_compare.png")

    if images:
        _try(notes, "compare example photos", _compare_examples, entries, vizmap, folder / "compare_examples.png")

    _csv(folder / "compare.csv", ["model", *KPI_NAMES, "verdict"],
         [[n, *(kp[n][k] for k in KPI_NAMES), (e.get("diagnosis") or {}).get("verdict", "")]
          for n, e in zip(names, entries)])
    best = {k: max(names, key=lambda n: kp[n][k]) for k in KPI_NAMES}
    md = ["# Model comparison", "", "| Model | " + " | ".join(KPI_NAMES) + " | Verdict |",
          "|---|" + "---:|" * len(KPI_NAMES) + "---|"]
    if diff_note:
        md += ["", diff_note,
               "Only heads known by every model are compared below; "
               "untrained heads are never shown as zeros."]
    for n, e in zip(names, entries):
        md.append(f"| {n} | " + " | ".join(
            (f"**{kp[n][k]:.0%}**" if best[k] == n else f"{kp[n][k]:.0%}") for k in KPI_NAMES)
            + f" | {(e.get('diagnosis') or {}).get('verdict', '')} |")
    md += ["", "Bold = best in that column.", ""]
    if heads:
        md += ["## Best model per head (both right %)", "", "| Head | " + " | ".join(names) + " | Winner |",
               "|---|" + "---:|" * len(names) + "---|"]
        for h in heads:
            vals = {n: per[n].get(h, {}).get("both", 0.0) for n in names}
            md.append(f"| {h} | " + " | ".join(f"{vals[n]:.0%}" for n in names)
                      + f" | {max(vals, key=vals.get)} |")
        md.append("")
    for png in sorted(folder.glob("*.png")):
        md += [f"### {png.stem.replace('_', ' ')}", f"![{png.stem}]({png.name})", ""]
    (folder / "compare.md").write_text("\n".join(md), encoding="utf-8")
    (folder / "compare.json").write_text(
        json.dumps({"models": names, "kpis": kp, "active_class_note": diff_note}, indent=2),
        encoding="utf-8")
    return folder


def _compare_examples(entries, vizmap, path: Path):
    from PIL import Image, ImageDraw
    pop = _popup_mod()
    usable = [e for e in entries if vizmap.get(e["model"])]
    if len(usable) < 2:
        raise ValueError("needs 2 models with photos")
    scores = {e["model"]: {r["image"]: r.get("score", 0.0)
                           for r in (e.get("label_only") or {}).get("per_image", [])} for e in usable}
    common = set.intersection(*(set(s) for s in scores.values()))
    if not common:
        raise ValueError("no shared photos")
    spread = {i: max(s[i] for s in scores.values()) - min(s[i] for s in scores.values()) for i in common}
    mean = {i: sum(s[i] for s in scores.values()) / len(scores) for i in common}
    order = sorted(common, key=lambda i: (-spread[i], mean[i]))[:4]
    w, rows = 360, []
    for image in order:
        cells = []
        for e in usable:
            v = vizmap[e["model"]]
            d = next((x for x in v["det_records"] if x["image"] == image), None)
            src = pop.find_image(v["dataset"], v["split"], image)
            img = pop.render_example(src, d["gts"], d["preds"], max_w=w) if d and src else None
            if img is None:
                raise ValueError("photo missing")
            cap = Image.new("RGB", (w, img.height + 18), "white")
            cap.paste(img, (0, 18))
            ImageDraw.Draw(cap).text((2, 2), f"{e['model']}  {scores[e['model']][image]:.0%}", fill="#222")
            cells.append(cap)
        rows.append(cells)
    h = [max(c.height for c in r) for r in rows]
    sheet = Image.new("RGB", (len(usable) * (w + 6) + 6, sum(h) + 6 * (len(rows) + 1)), "white")
    y = 6
    for r, rh in zip(rows, h):
        for k, c in enumerate(r):
            sheet.paste(c, (6 + k * (w + 6), y))
        y += rh + 6
    sheet.save(path)
    return path


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def save_run_folders(payload: dict, viz: dict | None, base, format_markdown, min_acc: float,
                     images: bool = True, stamp: str | None = None) -> tuple[dict, list[str]]:
    """Write one folder per tested model (+ a compare folder). Returns (folders, notes).

    folders maps model name -> Path; the compare folder is under "__compare__".
    """
    stamp = stamp or datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    viz = viz or {}
    notes: list[str] = []
    folders: dict = {}
    ok = [e for e in payload.get("models", []) if e.get("result")]
    for entry in ok:
        folder = base / f"{_slug(entry['model'])}_{stamp}"
        try:
            folders[entry["model"]] = _save_model(entry, viz.get(entry["model"]), folder, payload,
                                                  format_markdown, min_acc, images, stamp, notes)
        except Exception as exc:
            notes.append(f"{entry['model']}: run folder incomplete ({' '.join(str(exc).split())[:150]})")
    if len(ok) > 1:
        try:
            folders["__compare__"] = _compare(ok, viz, base / f"compare_{stamp}", min_acc, images, notes)
        except Exception as exc:
            notes.append(f"compare folder incomplete ({' '.join(str(exc).split())[:150]})")
    return folders, notes


# ---------------------------------------------------------------------------
# Evaluation / orchestration / CLI
#
# This part is deliberately self-contained.  It never imports the deleted
# evaluate.py / evaluate_labels.py / diagnose_heads.py modules.  Ultralytics,
# Tkinter, Pillow and matplotlib are imported lazily, so `--help` stays light.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
TRAIN_ROOT = ROOT.parent
MULTI_ROOT = TRAIN_ROOT / "multi-models"
DEFAULT_DATASET = MULTI_ROOT / "dataset"
DEFAULT_OUT = TRAIN_ROOT / "runs" / "tester"
CONFIG_PATH = ROOT / "tester_config.json"
HELP_PATH = ROOT / "tester_help.json"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALL_SPLITS = ("train", "val", "test")
DEFAULT_CONF = 0.05

FORMULAS = {
    "IoU": "intersection(box_pred, box_true) / union(box_pred, box_true)",
    "TP/FP/FN": "a detection is TP when IoU >= 0.5 and the class matches; otherwise FP; "
                "an unmatched ground-truth box is FN",
    "Precision": "TP / (TP + FP)",
    "Recall": "TP / (TP + FN)",
    "F1": "2 * Precision * Recall / (Precision + Recall)",
    "AP50": "101-point interpolated area under the precision-recall curve at IoU=0.5",
    "mAP50 / mAP50-95": "mean AP50 over classes / mean AP over IoU 0.50,0.55,...,0.95",
    "found% (box)": "same-head ground-truth box has a predicted box with IoU >= 0.5",
    "label% (given box)": "right value / found boxes of that head",
    "e2e%": "right value / ground-truth boxes of that head (= found% * label%)",
    "Label-only score": "class names only: a true label is correct when predicted at least once "
                        "(any confidence); duplicates of a correct label are not penalised; "
                        "different-value extras are reported but not subtracted",
    "Per-image score": "matched true labels / max(1, true labels); duplicates of a correct label "
                       "are not penalised; extra labels are listed separately and do not subtract",
    "Wilson 95% CI": "p_adj = (p + z^2/2n) / (1 + z^2/n); "
                     "half = z*sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n); z = 1.96",
    "Consistency": "for each matched detection with a dataset-label value: 1 when the "
                   "predicted value equals that label's value, else 0, averaged over the "
                   "checked matches; a sidecar object for the same head is used only when "
                   "it agrees with the label (conflicts are counted, the label wins); "
                   "with no sidecar the dataset label is still used, never a forced 0",
    "Train-new-photo gap": "train score - held-out score; overfit if > 0.15, "
                           "underfit when both scores are low",
}

FORMULA_MD = """## Formulas used for every number in this report

```
IoU           = intersection(pred, true) / union(pred, true)
TP / FP / FN  = IoU >= 0.5 and same head/class -> TP; extra detection -> FP;
                unmatched ground-truth box -> FN
Precision     = TP / (TP + FP)
Recall        = TP / (TP + FN)
F1            = 2 * Precision * Recall / (Precision + Recall)
AP50          = 101-point interpolated area under the precision-recall curve (IoU=0.5)
mAP50-95      = mean AP over IoU 0.50, 0.55, ..., 0.95 and over classes
found% (box)  = ground-truth box has a SAME-HEAD predicted box with IoU >= 0.5
label%        = right value / found boxes of that head
e2e%          = right value / all ground-truth boxes of that head
Label score   = names only: a true label is right if predicted at least once (any confidence)
                duplicates of a correct label are not penalised
Per-photo     = matched true labels / max(1, true labels)
                extra (different-value) labels are listed but do NOT lower this score
Wilson CI     = adjusted p +/- z*sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n), z=1.96
Consistency   = matched detections whose predicted value equals the dataset label value
                (cross-checked with a sidecar object only when it agrees) / checked
                no sidecar -> still compared with the dataset label, never forced to 0
                sidecar/label disagreements are counted as conflicts; the label wins
Gap           = train score - held-out score (overfit above 0.15)
```

In plain words: if the model says "pattern plain" three times and there is one real
"pattern plain", it counts once - duplicates of a correct label are not penalised.
Naming a *different* value (for example "neck v" instead of "neck crew") is reported
as an extra, but extras never subtract from the main accuracy score.
Consistency compares the predicted VALUE with the value in the dataset label for the
same part (neck crew, sleeve_left long, ...). Every matched part is checked once;
a sidecar JSON is only a cross-check - when it agrees it is the source, when it
disagrees the conflict is counted and the dataset label stays the truth. If no
sidecar files exist at all the same dataset-label comparison still runs.

"""

LABEL_ONLY_FORMULAS = {
    "Ground truth set": "T_i = distinct class names from the image's dataset .txt file "
                        "(only active classes for this model)",
    "Predicted set": "P_i = distinct class names emitted by the model for that image "
                     "(only active classes; confidence does not change membership)",
    "Matched": "M_i = {c in T_i : c in P_i}; duplicates of the same name count once",
    "Missed": "F_i = {c in T_i : c not in P_i}",
    "Extra": "E_i = {c in P_i : c not in T_i}; reported but never subtracted",
    "Per-image score": "s_i = |M_i| / max(1, |T_i|)",
    "Overall label score": "mean over images of s_i (macro average)",
    "Micro label score": "sum_i |M_i| / max(1, sum_i |T_i|)",
    "Precision": "sum_i |M_i| / (sum_i |M_i| + sum_i |E_i|)",
    "Recall": "sum_i |M_i| / max(1, sum_i |T_i|)",
    "F1": "2 * Precision * Recall / (Precision + Recall)",
    "Head/value accuracy": "correct images for (head, value) / support images for that value "
                           "(= recall in the per-head/value table)",
    "Consistency": "predicted VALUE equals the dataset-label VALUE for each matched true "
                   "label with any same-head prediction; a sidecar object is used only when "
                   "it agrees with that label; conflicts are counted and the label wins; "
                   "duplicates of a correct label add no extra checks",
    "Box position": "NOT USED. No IoU, no found%, no mAP50, no localization anywhere in this mode.",
}

LABEL_ONLY_FORMULA_MD = """## Formulas (label-only mode - no box maths)

```
T_i  = distinct dataset-label class names for photo i (active classes only)
P_i  = distinct class names predicted for photo i (active classes only)
M_i  = {c in T_i : c in P_i}      (a duplicate of a correct name counts once)
F_i  = {c in T_i : c not in P_i}  (missed)
E_i  = {c in P_i : c not in T_i}  (extra - listed, never subtracted)

per-image score s_i = |M_i| / max(1, |T_i|)
OVERALL label score = average of s_i over all photos (macro)
micro label score   = sum |M_i| / max(1, sum |T_i|)
precision           = sum |M_i| / (sum |M_i| + sum |E_i|)
recall              = sum |M_i| / max(1, sum |T_i|)
F1                  = 2 * precision * recall / (precision + recall)
head/value accuracy = correct photos / support photos for that (head, value)
consistency         = matched predicted values that equal the dataset label value
                      (sidecar only when it agrees; conflicts counted; label wins)

IoU / found% / mAP50 / box overlap are NOT computed and NOT reported.
```

In plain words: we only ask "did the model say the right names for this photo?".
Saying the right name three times is still one right name. Saying an extra, different
name is written down but does not lower the main score. Where the photo was, or how
well any box landed, plays no part in these numbers.

"""

_SIBLINGS: dict = {}


def _sibling(name: str):
    """Import a sibling module (predict_image / select_models) lazily."""
    if name not in _SIBLINGS:
        import importlib.util
        path = ROOT / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"raja_{name}", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Missing sibling module: {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SIBLINGS[name] = mod
    return _SIBLINGS[name]


def _load_yolo(weights: Path):
    """Lazy Ultralytics import (kept separate so it can be stubbed in tests)."""
    from ultralytics import YOLO
    return YOLO(str(weights))


def _read_json(path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_yaml(path) -> dict:
    try:
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _yaml_names(data: dict) -> list[str]:
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, dict):
        def key(item):
            try:
                return int(item)
            except (TypeError, ValueError):
                return str(item)
        return [str(names[k]) for k in sorted(names, key=key)]
    if isinstance(names, (list, tuple)):
        return [str(n) for n in names]
    return []


def _task_config(name: str) -> dict:
    tasks = _read_yaml(TRAIN_ROOT / "tasks.yaml")
    cfg = tasks.get(name)
    return cfg if isinstance(cfg, dict) else {}


def _meta_for(name: str, weights: Path, meta=None) -> dict:
    if isinstance(meta, dict) and meta:
        return meta
    candidates = [
        weights.parent / f"{name}.meta.json",
        MULTI_ROOT / f"{name}.meta.json",
        TRAIN_ROOT / f"{name}.meta.json",
    ]
    for path in candidates:
        data = _read_json(path)
        if data:
            return data
    cfg = _read_json(MULTI_ROOT / "config.json")
    if cfg:
        return cfg
    return {}


def _resolve_dataset(meta: dict, explicit=None, bases=()) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    for key in ("dataset", "dataset_path", "dataset_dir"):
        raw = meta.get(key)
        if raw:
            candidates.append(Path(str(raw)))
    candidates.append(DEFAULT_DATASET)
    for cand in candidates:
        options = [cand] if cand.is_absolute() else [base / cand for base in bases]
        for option in options:
            if option.is_dir():
                return option.resolve()
    return Path(explicit).resolve() if explicit else DEFAULT_DATASET.resolve()


def _context(weights, *, name=None, meta=None, dataset=None, imgsz=None) -> dict:
    path = Path(weights).resolve()
    if not name:
        try:
            name = _sibling("select_models").task_name(path)
        except Exception:
            name = path.stem
    meta = _meta_for(name, path, meta)
    ds = _resolve_dataset(meta, dataset, (path.parent, path.parent.parent,
                                          MULTI_ROOT, TRAIN_ROOT, ROOT))
    task = _task_config(name)
    names = []
    classes = meta.get("classes")
    if isinstance(classes, dict):
        names = [str(v) for v in classes.values()]
    elif isinstance(classes, (list, tuple)) and classes:
        names = [str(v) for v in classes]
    if not names:
        names = _yaml_names(_read_yaml(ds / "data.yaml"))
    if not names and isinstance(task.get("classes"), dict):
        aliases = set()
        for vals in task["classes"].values():
            aliases.update(str(v) for v in (vals if isinstance(vals, (list, tuple)) else [vals]))
        names = sorted(aliases)
    if not imgsz:
        params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
        imgsz = (meta.get("imgsz") or params.get("imgsz") or task.get("imgsz")
                 or _read_json(MULTI_ROOT / "config.json").get("imgsz") or 640)
    return {"weights": path, "name": str(name), "meta": meta, "dataset": ds,
            "names": names, "imgsz": int(imgsz), "task": task}


def _image_paths(dataset: Path, split: str) -> list[Path]:
    found = []
    for folder in (dataset / "images" / split, dataset / split):
        if folder.is_dir():
            found += [p for p in sorted(folder.iterdir())
                      if p.is_file() and p.suffix.lower() in IMG_EXT]
        if found:
            break
    return found


def _label_path(dataset: Path, split: str, image: Path) -> Path:
    for folder in (dataset / "labels" / split, dataset / "labels"):
        path = folder / f"{image.stem}.txt"
        if path.is_file():
            return path
    return dataset / "labels" / split / f"{image.stem}.txt"


def _image_size(path: Path, imgsz: int = 640) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except Exception:
        return int(imgsz), int(imgsz)


def _values(obj) -> list[float]:
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], (list, tuple)):
            return _values(obj[0])
        out = []
        for value in obj:
            try:
                out.append(float(value))
            except (TypeError, ValueError):
                pass
        return out
    if isinstance(obj, (int, float)):
        return [float(obj)]
    return []


def _extract_predictions(result, names: list[str], *, require_box: bool = True):
    """Yield (class name, confidence, xyxy box) from one Ultralytics result.

    ``require_box=False`` is used by label-only mode: a name without a usable
    box still counts there, because box position is never scored.  The default
    stays True so the normal (box-based) path is unchanged.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return
    for i in range(len(boxes)):
        box = boxes[i] if hasattr(boxes, "__getitem__") else None
        if isinstance(box, dict):
            name = box.get("name") or box.get("cls") or box.get("class") or ""
            conf = box.get("conf", box.get("confidence", 1.0))
            xyxy = box.get("box", box.get("xyxy", []))
        elif hasattr(box, "xyxy") and not hasattr(boxes, "xyxy"):
            xyxy = _values(box.xyxy)
            cls_val = _values(getattr(box, "cls", []))
            conf_val = _values(getattr(box, "conf", []))
            idx = int(cls_val[0]) if cls_val else i
            if isinstance(names, dict):
                name = names.get(idx, names.get(str(idx), str(idx)))
            elif 0 <= idx < len(names):
                name = names[idx]
            else:
                name = str(idx)
            conf = conf_val[0] if conf_val else 1.0
        else:
            xyxy = getattr(boxes, "xyxy", None)
            xyxy = _values(xyxy[i]) if xyxy is not None else []
            cls_attr = getattr(boxes, "cls", None)
            conf_attr = getattr(boxes, "conf", None)
            cls_val = _values(cls_attr[i]) if cls_attr is not None else []
            conf_val = _values(conf_attr[i]) if conf_attr is not None else []
            idx = int(cls_val[0]) if cls_val else i
            if isinstance(names, dict):
                name = names.get(idx, names.get(str(idx), str(idx)))
            elif 0 <= idx < len(names):
                name = names[idx]
            else:
                name = str(idx)
            conf = conf_val[0] if conf_val else 1.0
        values = _values(xyxy)
        if len(values) < 4:
            if require_box or not str(name).strip():
                continue
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 1.0
        box = tuple(values[:4]) if len(values) >= 4 else (0.0, 0.0, 0.0, 0.0)
        yield str(name), conf, box


def _head_value(name: str, pi, schema) -> tuple[str, str]:
    """(head, value) using predict_image's single source of head rules."""
    try:
        _garment, head, value = pi._parse_head_class(name, schema=schema)
    except Exception:
        parts = str(name).lower().replace("-", "_").split("_")
        head, value = parts[0] if parts else "other", "_".join(parts[1:])
    return str(head or "other"), str(value or "")


def _keep_labelled_heads(predictions, labelled_names, pi, schema):
    """Ignore predictions for heads absent from the image's ground-truth labels."""
    labelled_heads = {_head_value(name, pi, schema)[0] for name in labelled_names}
    return [prediction for prediction in predictions
            if _head_value(str(prediction[0]), pi, schema)[0] in labelled_heads]


def _garment_categories(ctx) -> dict:
    """categories.json / model.names for the resolver (no metrics affected)."""
    ctx = ctx or {}
    active = ctx.get("active_classes") or {}
    return {
        "classes": list(active.get("names") or ctx.get("names") or []),
        "trained_heads": active.get("trained_heads") or {},
    }


def _head_display_label(head, entry=None, pi=None, schema=None) -> str:
    """Head title with an explicit Top/Bottom prefix where it is known.

    Display only - the raw ``head`` key is never changed, so CSV data,
    thresholds and metrics stay exactly as they were.
    """
    name = str(head or "other")
    garment = None
    if pi is not None:
        try:
            garment = pi._parse_head_class(name, schema=schema)[0]
        except Exception:
            garment = None
        if garment not in ("top", "bottom") and hasattr(pi, "resolve_garment"):
            try:
                resolved = pi.resolve_garment(name, categories=_garment_categories(
                    {"active_classes": (entry or {}).get("active_classes"),
                     "names": ((entry or {}).get("result") or {}).get("classes")}))
                if resolved in ("top", "bottom"):
                    garment = resolved
            except Exception:
                pass
    title = name.replace("_", " ").strip()
    if garment in ("top", "bottom") and title.lower().startswith(f"{garment} "):
        title = title[len(garment) + 1:].strip()
    title = title.title() if title else "Other"
    return f"{garment.title()} {title}" if garment in ("top", "bottom") else title


def _display_head_label(head, mapping=None) -> str:
    """Formatter-side lookup of a computed display label (fallback: title)."""
    mapping = mapping if isinstance(mapping, dict) else {}
    return str(mapping.get(str(head)) or str(head or "other").replace("_", " ").title())


def _load_categories_config(weights, name=None) -> tuple[dict | None, str]:
    """Load ``train/multi-models/<version>.categories.json`` (authoritative).

    Returns ``(config, warning)``. A missing file is fine (``(None, "")``);
    an existing but corrupt/unusable file yields ``(None, warning)`` so the
    caller can fall back to model.names / meta.json and still report clearly.
    """
    version = ""
    try:
        text = str(weights)
        version = Path(text[:-3] if text.lower().endswith(".pt") else text).name
    except Exception:
        version = ""
    candidates = []
    for value in (name, version):
        value = str(value or "").strip()
        if value and value not in candidates:
            candidates.append(value)
    for value in candidates:
        path = MULTI_ROOT / f"{value}.categories.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, (f"Categories config {path.name} was unreadable "
                          f"({' '.join(str(exc).split())[:80]}); "
                          "fell back to the model's own classes.")
        if not isinstance(data, dict):
            return None, (f"Categories config {path.name} was malformed; "
                          "fell back to the model's own classes.")
        classes = data.get("classes")
        if not isinstance(classes, (list, tuple)) or not classes \
                or not all(str(item).strip() for item in classes):
            return None, (f"Categories config {path.name} has no usable classes; "
                          "fell back to the model's own classes.")
        return data, ""
    return None, ""


def _normalise_heads(trained_heads) -> dict[str, dict]:
    """Sanitise ``trained_heads`` from a categories config for reporting."""
    out: dict[str, dict] = {}
    if not isinstance(trained_heads, dict):
        return out
    for head, info in trained_heads.items():
        head = str(head or "").strip()
        if not head:
            continue
        info = info if isinstance(info, dict) else {}
        values = [str(v).strip() for v in (info.get("values") or [])
                  if str(v).strip()]
        counts = {}
        raw_counts = info.get("counts") if isinstance(info.get("counts"), dict) else {}
        for value, count in raw_counts.items():
            try:
                counts[str(value)] = int(count)
            except (TypeError, ValueError):
                continue
        out[head] = {"values": values, "counts": counts}
    return out


def _active_class_info(names, pi, schema, source: str, dataset_names=(),
                       trained_heads=None) -> dict:
    """Describe the model's OWN class set - the only parts this model knows.

    ``names`` comes from a categories.json when present (authoritative),
    otherwise ``model.names``, otherwise meta.json / config.json / tasks.yaml
    via :func:`_context`. Dataset classes the model cannot produce are recorded
    as skipped and are never scored (see :func:`_evaluate_split`).
    """
    active, seen = [], set()
    for raw in (names or []):
        name = str(raw).strip()
        if name and name not in seen:
            seen.add(name)
            active.append(name)
    heads = _normalise_heads(trained_heads)
    by_head: dict[str, list[str]] = {}
    if heads:
        for head, info in heads.items():
            values = list(info["values"])
            for value in info["counts"]:
                if value not in values:
                    values.append(value)
            by_head[head] = values
    for name in active:
        try:
            _garment, head, value = pi._parse_head_class(name, schema=schema)
        except Exception:
            head, value = _head_value(name, pi, schema)
            value = value or name
        head = str(head or "other")
        display = str(value or "").replace("_", " ") or name
        values = by_head.setdefault(head, [])
        if display not in values:
            values.append(display)
    parts = [f"{', '.join(values)} ({head})" for head, values in by_head.items() if values]
    tested_only = "Tested only: " + (
        ", ".join(f"{head.replace('_', ' ').title()} ({', '.join(values)})"
                  for head, values in by_head.items() if values)
        if by_head else (", ".join(active) if active else "none"))
    skipped = [str(n) for n in (dataset_names or [])
               if str(n).strip() and str(n) not in seen]
    summary = "Tested only the parts this model knows: " + (
        "; ".join(parts) if parts else (", ".join(active) if active else "none"))
    return {"names": active, "by_head": by_head, "summary": summary,
            "tested_only": tested_only, "trained_heads": heads,
            "source": source, "skipped": skipped, "skipped_count": len(skipped)}


def _active_diff_note(entries) -> str:
    """Warn when the selected models know different parts (not comparable)."""
    sets = []
    for entry in (entries or []):
        if not isinstance(entry, dict) or entry.get("status") == "failed":
            continue
        active = (entry.get("active_classes") or {}).get("names")
        if not isinstance(active, (list, tuple)):
            active = (entry.get("result") or {}).get("classes") or []
        names = {str(n) for n in active}
        heads = sorted((entry.get("active_classes") or {}).get("by_head") or {})
        detail = ", ".join(sorted(names)) or "none"
        if len(detail) > 90:
            detail = detail[:87] + "..."
        sets.append((str(entry.get("model", "?")), names, heads, detail))
    if len(sets) < 2:
        return ""
    first = sets[0][1]
    if all(other == first for _name, other, _h, _d in sets[1:]):
        return ""
    detail = "; ".join(f"{name} knows {len(names)} part(s): {text}"
                       for name, names, _heads, text in sets)
    return ("Note: these models do NOT know the same parts, so their scores are not "
            f"directly comparable and are NOT merged ({detail}). "
            "Each report and popup uses only its own active classes.")


def _wilson(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _interpolated_ap(precisions: list[float], recalls: list[float]) -> float:
    best = [0.0] * 101
    for precision, recall in zip(precisions, recalls):
        for point in range(101):
            if point / 100 <= recall:
                best[point] = max(best[point], precision)
    return sum(best) / 101.0


def _detection_metrics(gt_by_image: dict, pred_by_image: dict) -> dict:
    """Simple 101-point mAP50 / mAP50-95, plus precision, recall and F1."""
    thresholds = [0.5 + 0.05 * i for i in range(10)]
    classes = sorted({name for rows in gt_by_image.values() for name, _box in rows}
                     | {name for rows in pred_by_image.values() for name, _c, _b in rows})
    per_class = []
    ap50s, ap5095s = [], []
    total_tp = total_fp = total_fn = 0
    for cls in classes:
        gt_count = sum(1 for rows in gt_by_image.values() for name, _b in rows if name == cls)
        preds = sorted([(conf, img, box)
                        for img, rows in pred_by_image.items()
                        for name, conf, box in rows if name == cls],
                       key=lambda item: -item[0])
        aps, final = [], None
        for threshold in thresholds:
            used = defaultdict(set)
            hits, misses = [], []
            for _conf, img, box in preds:
                gts = [b for n, b in gt_by_image.get(img, []) if n == cls]
                best_i, best_iou = -1, 0.0
                for index, gt_box in enumerate(gts):
                    if index in used[img]:
                        continue
                    value = _iou(box, gt_box)
                    if value > best_iou:
                        best_i, best_iou = index, value
                if best_i >= 0 and best_iou >= threshold:
                    used[img].add(best_i)
                    hits.append(1.0)
                    misses.append(0.0)
                else:
                    hits.append(0.0)
                    misses.append(1.0)
            tp = fp = 0
            precisions, recalls = [], []
            for hit, miss in zip(hits, misses):
                tp += hit
                fp += miss
                precisions.append(tp / (tp + fp) if tp + fp else 0.0)
                recalls.append(tp / gt_count if gt_count else 0.0)
            aps.append(_interpolated_ap(precisions, recalls))
            if threshold == 0.5:
                final = (int(tp), int(fp), max(0, gt_count - int(tp)))
        ap50 = aps[0]
        ap5095 = sum(aps) / len(aps)
        tp, fp, fn = final if final else (0, 0, gt_count)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / gt_count if gt_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class": cls, "n": gt_count,
                          "precision": round(precision, 6), "recall": round(recall, 6),
                          "f1": round(f1, 6), "map50": round(ap50, 6),
                          "map50_95": round(ap5095, 6)})
        if gt_count or preds:
            ap50s.append(ap50)
            ap5095s.append(ap5095)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"map50": round(sum(ap50s) / len(ap50s), 6) if ap50s else 0.0,
            "map50_95": round(sum(ap5095s) / len(ap5095s), 6) if ap5095s else 0.0,
            "precision": round(precision, 6), "recall": round(recall, 6),
            "f1": round(f1, 6), "tp": total_tp, "fp": total_fp, "fn": total_fn,
            "n": sum(int(row["n"]) for row in per_class), "per_class": per_class}


def _norm_attr(value) -> str:
    """Lowercase/underscore normalisation shared by sidecar and label values."""
    return str(value if value is not None else "").strip().lower().replace(
        "-", "_").replace(" ", "_").strip("_")


def _worn_group(value) -> str | None:
    worn = _norm_attr(value)
    if worn == "on_body":
        return "on_body"
    if worn in {"flat", "hanging", "flat_hanging"}:
        return "flat/hanging"
    return None


def _worn_index(data_dir=None, dataset_dir=None) -> dict[str, str]:
    """Image stem/id -> recognised worn group from sidecars or dataset metadata."""
    base = Path(data_dir) if data_dir else ROOT.parent.parent / "data"
    values = {}
    if not base.is_dir():
        return values
    for path in sorted(base.rglob("*.json")):
        data = _read_json(path)
        group = _worn_group(data.get("worn"))
        if group:
            values[path.stem] = group
    status_path = Path(dataset_dir) / "head_status.json" if dataset_dir else None
    if status_path and status_path.is_file():
        status_data = _read_json(status_path)
        records = status_data.get("images") or {}
        if isinstance(records, dict):
            for record in records.values():
                if not isinstance(record, dict):
                    continue
                group = _worn_group(record.get("worn"))
                image_id = record.get("image_id")
                if group and image_id:
                    values[str(image_id)] = group
    return values


def _flatten_sidecar(data, out: dict, prefix: str = "") -> dict:
    """Structural parse of ONE sidecar into a ``head -> value`` mapping.

    Sidecars store one JSON object per annotated region::

        {"objects": [
            {"cls": "top", "region": "neck", "attrs": {"neck": "crew"}},
            {"cls": "top", "region": "pattern", "attrs": {"pattern": "plain"}},
            {"cls": "top", "region": "sleeve_left", "attrs": {"sleeve": "long"}},
            ...
        ]}

    Every object contributes keys for its region, for each of its attribute
    names and for the garment-qualified form (``top_neck``).  ALL objects are
    kept - nothing is collapsed by ``setdefault`` and no prefix concatenation
    happens, so the old broken ``objects_attrs_neck`` style keys can never be
    produced.  ``prefix`` is kept only for backwards compatibility.
    """
    if not isinstance(data, dict):
        return out
    objects = data.get("objects")
    if not isinstance(objects, list):
        return out
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        region = _norm_attr(obj.get("region"))
        cls = _norm_attr(obj.get("cls"))
        raw_attrs = obj.get("attrs")
        attrs = {_norm_attr(k): _norm_attr(v)
                 for k, v in (raw_attrs.items() if isinstance(raw_attrs, dict) else [])}
        attrs = {k: v for k, v in attrs.items() if k and v}
        if not attrs:
            continue
        # A region's value lives under its attribute name.  Side-specific
        # regions (sleeve_left / sleeve_right) store the value under "sleeve".
        base = region
        for side in ("_left", "_right"):
            if base.endswith(side):
                base = base[: -len(side)]
                break
        region_value = attrs.get(base) or attrs.get(region)
        if region and region_value:
            out[region] = region_value
            if cls:
                out[f"{cls}_{region}"] = region_value
        for key, value in attrs.items():
            out[key] = value
            if cls:
                out[f"{cls}_{key}"] = value
    return out


def _label_totals(rows: list[dict]) -> dict:
    tp = sum(sum((row.get("matched_counts") or {}).values()) for row in rows)
    fn = sum(sum((row.get("missed_counts") or {}).values()) for row in rows)
    fp = sum(sum((row.get("extra_counts") or {}).values()) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "images": len(rows), "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 6), "recall": round(recall, 6),
        "f1": round(2 * precision * recall / (precision + recall), 6)
        if precision + recall else 0.0,
        "overall_label_score": round(tp / max(1, tp + fn), 6),
        "mean_image_score": round(
            sum(float(row.get("score") or 0.0) for row in rows) / len(rows), 6
        ) if rows else 0.0,
    }


def _worn_metrics(det_records: list[dict], label_rows: list[dict]) -> dict:
    """Calculate the regular tester metrics separately for known worn groups."""
    results = {}
    for group in ("on_body", "flat/hanging"):
        records = [row for row in det_records if row.get("worn_group") == group]
        labels = [row for row in label_rows if row.get("worn_group") == group]
        item = {"images": len(labels), "label_only": _label_totals(labels)}
        if records:
            item["detection"] = _detection_metrics(
                {row["image"]: row["gts"] for row in records},
                {row["image"]: row["preds"] for row in records},
            )
        results[group] = item
    return results


def _classification_scores(pairs: list[tuple[str, str]]) -> dict:
    """Accuracy and macro-F1 over the supplied labelled target/prediction pairs."""
    if not pairs:
        return {"support": 0, "accuracy": 0.0, "macro_f1": 0.0}
    labels = sorted({value for pair in pairs for value in pair})
    f1_values = []
    for label in labels:
        tp = sum(true == label and predicted == label for true, predicted in pairs)
        fp = sum(true != label and predicted == label for true, predicted in pairs)
        fn = sum(true == label and predicted != label for true, predicted in pairs)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
    return {
        "support": len(pairs),
        "accuracy": round(sum(true == predicted for true, predicted in pairs)
                          / len(pairs), 6),
        "macro_f1": round(sum(f1_values) / len(f1_values), 6) if f1_values else 0.0,
    }


def _classification_report(records: list[dict], classes: dict | None = None) -> dict:
    """Score only labelled attribute heads, grouped by garment and worn state.

    Record targets with ``-1``/missing values are unknown and excluded. ``N/A``
    remains a real class when the photo was marked done.
    """
    records = [row for row in records if isinstance(row, dict)]
    heads = list(classes or {})
    if not heads:
        heads = sorted({
            str(head)
            for row in records
            for head in (row.get("targets") or {})
        })

    def report_for(subset: list[dict]) -> dict:
        per_head = {}
        all_pairs = []
        for head in heads:
            pairs = []
            for row in subset:
                target = (row.get("targets") or {}).get(head)
                if target is None or str(target) in {"", "-1"}:
                    continue
                predicted = (row.get("predictions") or {}).get(head)
                pairs.append((str(target), str(predicted or "<missing>")))
            if pairs:
                per_head[head] = _classification_scores(pairs)
                all_pairs.extend(pairs)
        supported_f1 = [metric["macro_f1"] for metric in per_head.values()
                         if metric["support"]]
        overall = _classification_scores(all_pairs)
        overall["macro_f1"] = round(
            sum(supported_f1) / len(supported_f1), 6
        ) if supported_f1 else 0.0
        return {"overall": overall, "per_head": per_head}

    by_garment = {}
    garments = sorted({str(row.get("garment_type") or "unknown") for row in records})
    for garment in garments:
        by_garment[garment] = report_for([
            row for row in records
            if str(row.get("garment_type") or "unknown") == garment
        ])
    by_worn = {}
    worn_groups = sorted({
        _worn_group(row.get("worn")) or "unknown" for row in records
    })
    for worn_group in worn_groups:
        by_worn[worn_group] = report_for([
            row for row in records
            if (_worn_group(row.get("worn")) or "unknown") == worn_group
        ])
    return {
        **report_for(records),
        "by_garment": by_garment,
        "by_worn": by_worn,
    }


def _tune_confidence_thresholds(det_records: list[dict], class_names,
                                default_conf: float = DEFAULT_CONF) -> dict[str, float]:
    """Choose each class's confidence threshold by validation-set F1 at IoU 0.5."""
    thresholds = {}
    for class_name in class_names:
        gt_by_image = {
            row["image"]: [box for name, box in row["gts"] if name == class_name]
            for row in det_records
        }
        gt_count = sum(len(boxes) for boxes in gt_by_image.values())
        class_predictions = [
            (row["image"], confidence, box)
            for row in det_records
            for name, confidence, box in row["preds"]
            if name == class_name
        ]
        if not gt_count or not class_predictions:
            thresholds[str(class_name)] = float(default_conf)
            continue

        candidates = {float(default_conf)}
        candidates.update(
            confidence for _image, confidence, _box in class_predictions
            if confidence >= default_conf
        )
        best_f1, best_threshold = -1.0, float(default_conf)
        for threshold in sorted(candidates):
            used = defaultdict(set)
            tp = fp = 0
            for image, confidence, box in sorted(
                    class_predictions, key=lambda row: -row[1]):
                if confidence < threshold:
                    continue
                matches = gt_by_image.get(image, [])
                best_index, best_iou = -1, 0.0
                for index, gt_box in enumerate(matches):
                    if index in used[image]:
                        continue
                    overlap = _iou(box, gt_box)
                    if overlap > best_iou:
                        best_index, best_iou = index, overlap
                if best_index >= 0 and best_iou >= 0.5:
                    used[image].add(best_index)
                    tp += 1
                else:
                    fp += 1
            fn = gt_count - tp
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            if f1 > best_f1 or (f1 == best_f1 and threshold > best_threshold):
                best_f1, best_threshold = f1, threshold
        thresholds[str(class_name)] = round(best_threshold, 6)
    return thresholds


def _sidecar_consistency(matches: list[dict], data_dir, pi, schema) -> dict:
    """Agreement of predicted values with the dataset label (sidecar cross-check).

    Definition (mirrored in the report's "Consistency" formula)
    -----------------------------------------------------------
    * Each matched detection that carries a true class from the dataset label
      contributes one check.  ``expected`` is the VALUE of that true class -
      the dataset label is the annotation the model should agree with.
    * If a sidecar JSON for the same image has an object for the same head, its
      value is used only when it agrees with that label.  A disagreement is
      counted in ``conflicts`` and the dataset label stays the truth.
    * agreement = (predicted value == expected) / checks.  It is NOT required
      that true == predicted == sidecar.
    * No sidecar files at all is not fatal: consistency is still computed
      against the dataset labels and is never forced to zero.
    """
    note = ("predicted value compared with the sidecar value when it agrees with "
            "the dataset label, otherwise with the dataset label itself")
    base = Path(data_dir) if data_dir else ROOT.parent / "data"
    index: dict[str, dict] = {}
    try:
        for path in base.rglob("*.json"):
            values = _flatten_sidecar(_read_json(path), {})
            if values:
                index[path.stem] = values
    except OSError:
        pass
    if not index:
        note = "predicted value compared with the dataset label (no sidecar found)"
    checked = agree = wrong = missing = no_head = conflicts = sidecar_used = 0
    by_class = Counter()
    for item in matches:
        sidecar = index.get(Path(str(item.get("image", ""))).stem) or {}
        if not sidecar:
            missing += 1
        true_name = str(item.get("true", "") or "")
        predicted_name = str(item.get("predicted", "") or "")
        true_head, true_value = _head_value(true_name, pi, schema)
        _, predicted_value = _head_value(predicted_name, pi, schema)
        expected = _norm_attr(true_value)
        predicted_norm = _norm_attr(predicted_value)
        if not expected or not predicted_norm:
            no_head += 1
            continue
        source = "dataset_label"
        try:
            garment, _g_head, _g_value = pi._parse_head_class(true_name, schema=schema)
        except Exception:
            garment = None
        candidates = []
        if garment:
            candidates.append(f"{_norm_attr(garment)}_{true_head}")
        candidates.append(true_head)
        sidecar_value = None
        for key in candidates:
            if key in sidecar:
                sidecar_value = _norm_attr(sidecar[key])
                break
        if sidecar_value:
            if sidecar_value == expected:
                source = "sidecar"
                sidecar_used += 1
            else:
                conflicts += 1  # dataset label remains the truth
        elif sidecar:
            no_head += 1  # a sidecar exists but has no object for this head
        checked += 1
        if predicted_norm == expected:
            agree += 1
            by_class[true_name] += 1
        else:
            wrong += 1
    if conflicts:
        note += (f"; {conflicts} sidecar/label conflict(s) - the dataset label "
                 "was kept as the truth")
    return {
        "note": note, "source": "sidecar" if sidecar_used else "dataset_label",
        "conflicts": conflicts,
        "agreement": round(agree / checked, 6) if checked else 0.0,
        "matched_boxes": len(matches), "label_checked": checked,
        "wrong_class": wrong, "missing_sidecar": missing,
        "regions_without_matching_class": no_head,
        "by_class": dict(by_class),
    }


def _evaluate_split(ctx: dict, split: str, conf: float, device, pi, schema, data_dir,
                    class_thresholds=None, worn_by_image=None) -> dict:
    """Run one model on one split and return detection, label-only and head stats."""
    ds, model = ctx["dataset"], ctx["model"]
    # ONLY the parts this model actually knows are ever scored.  ctx["names"]
    # is the model's own id->name map (not a generic dataset data.yaml).
    active = set((ctx.get("active_classes") or {}).get("names") or ctx.get("names") or [])
    class_thresholds = class_thresholds if isinstance(class_thresholds, dict) else {}
    worn_by_image = worn_by_image if isinstance(worn_by_image, dict) else {}
    categories_for_garment = _garment_categories(ctx)
    gt_by_image, pred_by_image = {}, {}
    det_records, label_rows, matches, seen_inputs = [], [], [], []
    attribute_records = []
    stats = defaultdict(lambda: {"n": 0, "found": 0, "right": 0, "iou": 0.0})
    confusions = Counter()
    label_by_class = defaultdict(lambda: {"support": 0, "predicted_count": 0, "tp": 0})
    for image in _image_paths(ds, split):
        width, height = _image_size(image, ctx["imgsz"])
        kwargs = dict(conf=conf, imgsz=ctx["imgsz"], verbose=False)
        if device:
            kwargs["device"] = device
        try:
            results = model.predict(str(image), **kwargs)
        except TypeError:
            results = model.predict(str(image), conf=conf, imgsz=ctx["imgsz"], verbose=False)
        predictions = []
        for result in results or []:
            for name, confidence, box in _extract_predictions(result, ctx["names"]):
                if active and str(name) not in active:
                    continue  # a part this model was never trained to know
                try:
                    threshold = max(conf, float(class_thresholds.get(str(name), conf)))
                except (TypeError, ValueError):
                    threshold = conf
                if confidence < threshold:
                    continue
                predictions.append((name, confidence, box))
        gts = []
        label_file = _label_path(ds, split, image)
        if label_file.is_file():
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    cx, cy, w, h = (float(v) for v in parts[1:5])
                except ValueError:
                    continue
                names = ctx["names"]
                if isinstance(names, dict):
                    name = str(names.get(cls_id, names.get(str(cls_id), cls_id)))
                elif 0 <= cls_id < len(names):
                    name = str(names[cls_id])
                else:
                    name = str(cls_id)
                if active and name not in active:
                    continue  # a label this model does not know - do not score it
                box = ((cx - w / 2) * width, (cy - h / 2) * height,
                       (cx + w / 2) * width, (cy + h / 2) * height)
                gts.append((name, box))
        predictions = _keep_labelled_heads(
            predictions, [name for name, _box in gts], pi, schema)
        seen_inputs.extend(
            {"label": name, "confidence": confidence, "categories": categories_for_garment}
            for name, confidence, _box in predictions
        )
        worn_group = worn_by_image.get(image.stem)
        gt_by_image[image.name] = gts
        pred_by_image[image.name] = predictions
        det_records.append({"image": image.name, "gts": gts, "worn_group": worn_group,
                            "preds": [(n, c, b) for n, c, b in predictions]})
        used = set()
        for gt_name, gt_box in gts:
            head, true_value = _head_value(gt_name, pi, schema)
            try:
                garment_type = pi._parse_head_class(gt_name, schema=schema)[0]
            except Exception:
                garment_type = None
            row = stats[head]
            row["n"] += 1
            label_by_class[gt_name]["support"] += 1
            best_i, best_iou, best_pred = -1, 0.0, None
            for index, (pred_name, _conf, pred_box) in enumerate(predictions):
                if index in used:
                    continue
                pred_head, _pred_value = _head_value(pred_name, pi, schema)
                if pred_head != head:
                    continue
                iou = _iou(gt_box, pred_box)
                if iou > best_iou:
                    best_i, best_iou, best_pred = index, iou, pred_name
            if best_i >= 0 and best_iou >= 0.5:
                used.add(best_i)
                row["found"] += 1
                row["iou"] += best_iou
                # "Named it right" means: a same-head prediction with the correct
                # value overlaps this true box. A duplicate of the right value is
                # correct too, even if another value happened to score a higher IoU.
                named_pred = None
                for pred_name, _conf, pred_box in predictions:
                    pred_head, pred_value = _head_value(pred_name, pi, schema)
                    if (pred_head == head and pred_value == true_value
                            and _iou(gt_box, pred_box) >= 0.5):
                        named_pred = pred_name
                        break
                if named_pred is None:
                    named_pred = best_pred
                    confusions[(head, gt_name, best_pred)] += 1
                else:
                    row["right"] += 1
                    label_by_class[gt_name]["tp"] += 1
                matches.append({"image": image.name, "true": gt_name,
                                "predicted": named_pred})
            selected_name = best_pred if best_i >= 0 and best_iou >= 0.5 else "<missing>"
            predicted_head, predicted_value = _head_value(selected_name, pi, schema)
            attribute_records.append({
                "garment_type": garment_type or "unknown",
                "worn": worn_group or "unknown",
                "targets": {head: true_value},
                "predictions": {
                    head: predicted_value if predicted_head == head else "<missing>"
                },
            })
        true_counts = Counter(name for name, _box in gts)
        pred_counts = Counter(name for name, _c, _b in predictions)
        for name, count in pred_counts.items():
            label_by_class[name]["predicted_count"] += count
        # Bag-of-labels rule: a true label is correct if it was predicted at least
        # once (any confidence). More predictions of that SAME label are not extra
        # and never lower the score. Only a different value counts as an extra.
        matched = {name: 1 for name in true_counts if pred_counts.get(name, 0) > 0}
        missed = {name: 1 for name in true_counts if pred_counts.get(name, 0) == 0}
        extra = {name: count for name, count in pred_counts.items() if name not in true_counts}
        hits = sum(matched.values())
        misses = sum(missed.values())
        extras = sum(extra.values())
        true_labels = len(true_counts)
        try:
            grouped = pi.format_grouped_heads(pi.group_predictions(seen_inputs[-len(predictions):])) \
                if predictions else "none"
        except Exception:
            grouped = "none"
        label_rows.append({
            "image": image.name,
            "worn_group": worn_group,
            "score": round(hits / max(1, true_labels), 6),
            "true_counts": dict(true_counts), "matched_counts": matched,
            "missed_counts": missed, "extra_counts": extra, "grouped": grouped,
        })

    detection = _detection_metrics(gt_by_image, pred_by_image)
    # Same rule as each photo: count a true label once when it was predicted at
    # least once. Duplicate predictions of that correct label are not extra, so
    # they cannot lower the main score; only different values are reported extra.
    matched_total = sum(sum(r["matched_counts"].values()) for r in label_rows)
    missed_total = sum(sum(r["missed_counts"].values()) for r in label_rows)
    extra_total = sum(sum(r["extra_counts"].values()) for r in label_rows)
    tp, fp, fn = matched_total, extra_total, missed_total
    true_total = tp + fn
    pred_total = tp + fp
    precision = tp / pred_total if pred_total else 0.0
    recall = tp / true_total if true_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    class_hits, class_missed, class_extra = Counter(), Counter(), Counter()
    for rec in label_rows:
        class_hits.update(rec["matched_counts"])
        class_missed.update(rec["missed_counts"])
        class_extra.update(rec["extra_counts"])
    per_class_labels = []
    names_all = set(label_by_class) | set(class_hits) | set(class_missed) | set(class_extra)
    for name in sorted(names_all):
        support = int(label_by_class[name]["support"])
        hits = int(class_hits[name])
        fp_class = int(class_extra[name])
        fn_class = int(class_missed[name])
        prec = hits / (hits + fp_class) if hits + fp_class else 0.0
        rec = hits / (hits + fn_class) if hits + fn_class else 0.0
        per_class_labels.append({
            "class": name, "support": support, "predicted_count": hits + fp_class,
            "tp": hits, "fp": fp_class, "fn": fn_class,
            "precision": round(prec, 6), "recall": round(rec, 6),
            "f1": round(2 * prec * rec / (prec + rec), 6) if prec + rec else 0.0,
            "accuracy_like": round(rec, 6),
        })
    label_only = {
        "task": ctx["name"], "weights": ctx["weights"].name,
        "dataset": str(ds), "split": split, "split_used": split,
        "classes": ctx["names"], "note": "box position was NOT checked",
        "overall": {"images": len(label_rows), "true_labels": true_total,
                    "predicted_labels": pred_total, "tp": tp, "fp": fp, "fn": fn,
                    "precision": round(precision, 6), "recall": round(recall, 6),
                    "f1": round(f1, 6),
                    "overall_label_score": round(tp / max(1, true_total), 6),
                    "mean_image_score": round(sum(r["score"] for r in label_rows)
                                              / len(label_rows), 6) if label_rows else 0.0},
        "per_class": per_class_labels, "per_image": label_rows, "warnings": [],
    }
    per_head = {}
    for head, row in stats.items():
        n = row["n"]
        found, right = row["found"], row["right"]
        per_head[head] = {
            "n": n, "found": found, "right": right, "iou": round(row["iou"], 6),
            "found_frac": round(found / n, 6) if n else 0.0,
            "label_frac": round(right / found, 6) if found else 0.0,
            "e2e_frac": round(right / n, 6) if n else 0.0,
            "mean_iou": round(row["iou"] / found, 6) if found else 0.0,
        }
    confusion_rows = [{"true": true, "predicted": predicted, "count": count}
                      for (head, true, predicted), count in sorted(
                          confusions.items(), key=lambda kv: (-kv[1], kv[0]))]
    return {"detection": detection, "label_only": label_only, "per_head": per_head,
            "worn_metrics": _worn_metrics(det_records, label_rows),
            "attribute_metrics": _classification_report(attribute_records),
            "confusions": confusion_rows, "consistency": _sidecar_consistency(
                matches, data_dir, pi, schema),
            "det_records": det_records, "seen_inputs": seen_inputs}


def _evaluate_split_label_only(ctx: dict, split: str, conf: float, device, pi, schema,
                               data_dir, class_thresholds=None, worn_by_image=None) -> dict:
    """Name-only evaluation: no IoU, no box matching, no mAP, no found%.

    Ground truth is the SET of class names in each dataset ``.txt`` file;
    predictions are the SET of class names the model emitted for that photo.
    A true label counts once as matched when it was predicted at least once -
    duplicates of a correct label are never penalised.  A different value is
    reported as an extra but never subtracts from the score.
    """
    ds = ctx["dataset"]
    active = set((ctx.get("active_classes") or {}).get("names") or ctx.get("names") or [])
    class_thresholds = class_thresholds if isinstance(class_thresholds, dict) else {}
    worn_by_image = worn_by_image if isinstance(worn_by_image, dict) else {}
    categories_for_garment = _garment_categories(ctx)
    per_image, matches = [], []
    value_stats = defaultdict(lambda: {"support": 0, "predicted": 0, "tp": 0, "fp": 0, "fn": 0})
    confusions = Counter()
    seen_inputs = []

    def head_value(name):
        head, value = _head_value(name, pi, schema)
        return str(head or "other"), str(value or name or "")

    for image in _image_paths(ds, split):
        kwargs = dict(conf=conf, imgsz=ctx["imgsz"], verbose=False)
        if device:
            kwargs["device"] = device
        try:
            results = ctx["model"].predict(str(image), **kwargs)
        except TypeError:
            results = ctx["model"].predict(str(image), conf=conf, imgsz=ctx["imgsz"], verbose=False)
        predictions = []
        for result in results or []:
            # Names only: label-only mode never needs a box to exist.
            for name, confidence, _box in _extract_predictions(
                    result, ctx["names"], require_box=False):
                name = str(name)
                if active and name not in active:
                    continue
                try:
                    threshold = max(conf, float(class_thresholds.get(name, conf)))
                except (TypeError, ValueError):
                    threshold = conf
                if confidence >= threshold:
                    predictions.append((name, confidence))

        true_counts = Counter()
        label_file = _label_path(ds, split, image)
        if label_file.is_file():
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    for raw in parts[1:5]:
                        float(raw)
                except ValueError:
                    continue
                names = ctx["names"]
                if isinstance(names, dict):
                    name = str(names.get(cls_id, names.get(str(cls_id), cls_id)))
                elif 0 <= cls_id < len(names):
                    name = str(names[cls_id])
                else:
                    name = str(cls_id)
                if active and name not in active:
                    continue
                true_counts[name] += 1

        predictions = _keep_labelled_heads(
            predictions, list(true_counts), pi, schema)
        pred_counts = Counter()
        for name, confidence in predictions:
            pred_counts[name] += 1
            seen_inputs.append({"label": name, "confidence": confidence,
                                "categories": categories_for_garment})
        matched = {name: 1 for name in true_counts if pred_counts.get(name, 0) > 0}
        missed = {name: 1 for name in true_counts if pred_counts.get(name, 0) == 0}
        extra = {name: count for name, count in pred_counts.items() if name not in true_counts}
        score = len(matched) / max(1, len(true_counts))
        per_image.append({
            "image": image.name, "score": round(score, 6),
            "worn_group": worn_by_image.get(image.stem),
            "true_counts": dict(true_counts), "predicted_counts": dict(pred_counts),
            "matched_counts": matched, "missed_counts": missed, "extra_counts": extra,
        })

        # Consistency checks: one check per true label that has ANY prediction of
        # the same head.  Prefer a prediction with the right value; a duplicate of
        # the correct label never adds another check.  Wrong values are checked
        # and counted as disagreements (sidecar only used when it agrees).
        pred_by_head = defaultdict(list)
        for name in pred_counts:
            head, _value = head_value(name)
            pred_by_head[head].append(name)
        for true_name in true_counts:
            head, true_value = head_value(true_name)
            candidates = pred_by_head.get(head) or []
            if not candidates:
                continue
            predicted_name = next((p for p in candidates if head_value(p)[1] == true_value),
                                  candidates[0])
            matches.append({"image": image.name, "true": true_name,
                            "predicted": predicted_name})
            value_stats[(head, true_value)]["support"] += 1
            if true_name in matched:  # the exact value was predicted at least once
                value_stats[(head, true_value)]["predicted"] += 1
                value_stats[(head, true_value)]["tp"] += 1
        for true_name in missed:
            head, value = head_value(true_name)
            value_stats[(head, value)]["support"] += 1
            value_stats[(head, value)]["fn"] += 1
            for extra_name in extra:
                ex_head, ex_value = head_value(extra_name)
                if ex_head == head and ex_value != value:
                    confusions[(head, true_name, extra_name)] += 1
        for extra_name in extra:
            head, value = head_value(extra_name)
            value_stats[(head, value)]["predicted"] += 1
            value_stats[(head, value)]["fp"] += 1

    matched_total = sum(len(row["matched_counts"]) for row in per_image)
    missed_total = sum(len(row["missed_counts"]) for row in per_image)
    extra_total = sum(sum(row["extra_counts"].values()) for row in per_image)
    true_total = matched_total + missed_total
    pred_total = matched_total + extra_total
    precision = matched_total / pred_total if pred_total else 0.0
    recall = matched_total / true_total if true_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_image_score = sum(row["score"] for row in per_image) / len(per_image) if per_image else 0.0

    per_head_value = []
    for (head, value), stat in sorted(value_stats.items()):
        support, predicted, tp = stat["support"], stat["predicted"], stat["tp"]
        fp, fn = stat["fp"], stat["fn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_head_value.append({
            "head": head, "value": value, "support": support,
            "predicted_count": predicted, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 6), "recall": round(rec, 6),
            "f1": round(2 * prec * rec / (prec + rec), 6) if prec + rec else 0.0,
            "accuracy": round(rec, 6),
        })
    head_stats = defaultdict(lambda: {"support": 0, "tp": 0, "predicted": 0, "fp": 0})
    for row in per_head_value:
        head = row["head"]
        head_stats[head]["support"] += row["support"]
        head_stats[head]["tp"] += row["tp"]
        head_stats[head]["predicted"] += row["predicted_count"]
        head_stats[head]["fp"] += row["fp"]
    per_head = {}
    for head, stat in sorted(head_stats.items()):
        acc = stat["tp"] / stat["support"] if stat["support"] else 0.0
        per_head[head] = {"head": head, "support": stat["support"],
                          "predicted_count": stat["predicted"],
                          "tp": stat["tp"], "fp": stat["fp"],
                          "accuracy": round(acc, 6),
                          "precision": round(stat["tp"] / (stat["tp"] + stat["fp"]), 6)
                          if stat["tp"] + stat["fp"] else 0.0}

    consistency = _sidecar_consistency(matches, data_dir, pi, schema)
    label_only = {
        "task": ctx["name"], "weights": ctx["weights"].name,
        "dataset": str(ds), "split": split, "split_used": split,
        "classes": ctx["names"], "note": LABEL_ONLY_MODE_NOTE,
        "box_position_used": False,
        "scoring": "SET of predicted class names vs SET of dataset-label class names",
        "overall": {
            "images": len(per_image), "true_labels": true_total,
            "predicted_labels": pred_total, "tp": matched_total,
            "fp": extra_total, "fn": missed_total,
            "overall_label_score": round(mean_image_score, 6),
            "mean_image_score": round(mean_image_score, 6),
            "micro_label_score": round(matched_total / max(1, true_total), 6),
            "precision": round(precision, 6), "recall": round(recall, 6),
            "f1": round(f1, 6),
        },
        "per_head_value": per_head_value, "per_head": list(per_head.values()),
        "per_image": per_image, "worn_metrics": _worn_metrics([], per_image),
        "confusions": [{"head": h, "true": t, "predicted": p, "count": c}
                       for (h, t, p), c in sorted(confusions.items(),
                                                  key=lambda kv: (-kv[1], kv[0]))],
        "consistency": consistency, "warnings": [],
    }
    return {"label_only": label_only, "seen_inputs": seen_inputs}


def _load_curves(weights: Path, name: str) -> dict:
    candidates = [weights.parent / f"{name}_run" / "results.csv",
                  weights.parent / "results.csv",
                  MULTI_ROOT / f"{name}_run" / "results.csv"]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                continue
            keys = [k.strip() for k in rows[0]]
            train_cols = [k for k in keys if k.startswith("train/") and "loss" in k]
            val_cols = [k for k in keys if k.startswith("val/") and "loss" in k]
            metric = next((k for k in keys if k.startswith("metrics/mAP50-95")), None)
            curves = {"train_loss": [], "val_loss": [], "val_metric": []}
            for row in rows:
                clean = {k.strip(): v for k, v in row.items()}
                for key, target in ((train_cols, "train_loss"), (val_cols, "val_loss")):
                    values = []
                    for col in key:
                        try:
                            values.append(float(clean.get(col, 0)))
                        except (TypeError, ValueError):
                            pass
                    curves[target].append(sum(values) if values else 0.0)
                if metric:
                    try:
                        curves["val_metric"].append(float(clean.get(metric, 0)))
                    except (TypeError, ValueError):
                        pass
            return curves
        except (OSError, ValueError):
            continue
    return {}


def _dataset_fingerprint(dataset: Path, splits) -> dict:
    entries = []
    for split in splits:
        for image in _image_paths(dataset, split):
            label = _label_path(dataset, split, image)
            digest = hashlib.sha256(label.read_bytes()).hexdigest() if label.is_file() else ""
            entries.append([f"images/{split}/{image.name}", digest])
    entries.sort()
    payload = json.dumps(entries, separators=(",", ":"), ensure_ascii=True)
    return {"digest": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "files": len(entries)}


def _plain_problem(found: float, labelled: float, min_acc: float) -> tuple[str, str]:
    if found < 0.5 and labelled >= min_acc:
        return "BOX", "It misses the spot, but names it right when it finds it (box problem)."
    if found >= min_acc and labelled < min_acc:
        return "LABEL", "It finds the spot, but often picks the wrong value (label problem)."
    if found < min_acc and labelled < min_acc:
        return "NOT ENOUGH DATA", "Both spotting and naming are weak (more varied photos / clearer rules)."
    return "OK", "Both checks are on target; more varied photos keep it safe."


def _verdict_for(gap, heldout: dict, train: dict | None) -> tuple[str, str, str, list[str]]:
    held_map = float(heldout.get("map50", 0.0) or 0.0)
    train_map = float((train or {}).get("map50", held_map) or held_map)
    if gap is not None and gap > 0.15:
        return ("OVERFITTING", "It memorized the practice photos too well",
                "It scored much higher on the practice photos than on new ones.",
                ["Use more varied photos or train for fewer rounds - it memorized the practice photos."])
    if train_map < 0.40 and held_map < 0.40:
        return ("UNDERFITTING", "It has not learned the parts yet",
                "Scores are low on both practice and new photos.",
                ["Train longer (or use a bigger model) - both practice and new photos are weak."])
    return ("GOOD FIT", "It learned the parts without memorising practice photos",
            "New-photo scores are close to the practice scores.", [])


def _run_one(weights, *, splits, conf: float, imgsz, device, min_acc: float,
             images: bool, data_dir=None, meta=None, tag=None) -> tuple[dict, dict]:
    ctx = _context(weights, name=tag, meta=meta, imgsz=imgsz)
    pi = _sibling("predict_image")
    model = _load_yolo(ctx["weights"])
    ctx["model"] = model
    # A <version>.categories.json written by training is the AUTHORITATIVE
    # record of what this model learned; model.names / meta.json / tasks.yaml
    # are the fallback.  ctx["names"] always stays the model's own id->name
    # map so label ids are decoded correctly even if data.yaml differs.
    class_source = "meta.json / config.json / tasks.yaml"
    model_names = getattr(model, "names", None)
    if model_names:
        if isinstance(model_names, dict):
            ctx["names"] = [str(model_names[k]) for k in sorted(
                model_names, key=lambda x: int(x) if str(x).isdigit() else str(x))]
        elif isinstance(model_names, (list, tuple)):
            ctx["names"] = [str(n) for n in model_names]
        class_source = "model.names"
    config, config_warning = _load_categories_config(ctx["weights"], ctx["name"])
    trained_heads = None
    config_info = {}
    if config:
        active_names = [str(c) for c in config["classes"]]
        if not model_names:
            ctx["names"] = list(active_names)
        class_source = f"categories.json ({Path(str(ctx['weights'])).stem})"
        trained_heads = config.get("trained_heads")
        config_info = {"model": config.get("model"),
                       "base": config.get("base"), "added": config.get("added")}
    schema = pi._head_schema()
    dataset_names = _yaml_names(_read_yaml(ctx["dataset"] / "data.yaml"))
    active_names = config["classes"] if config else ctx["names"]
    active = _active_class_info(active_names, pi, schema, class_source, dataset_names,
                                trained_heads=trained_heads)
    active.update(config_info)
    ctx["active_classes"] = active
    worn_by_image = _worn_index(data_dir, ctx["dataset"])
    stored_thresholds = ctx["meta"].get("confidence_thresholds")
    class_thresholds = {}
    calibration = None
    if isinstance(stored_thresholds, dict) and stored_thresholds:
        for name in active["names"]:
            try:
                value = float(stored_thresholds.get(name, conf))
            except (TypeError, ValueError):
                value = conf
            class_thresholds[name] = min(1.0, max(0.0, value))
    else:
        calibration = _evaluate_split(
            ctx, "val", min(conf, DEFAULT_CONF), device, pi, schema, data_dir,
            worn_by_image=worn_by_image,
        )
        class_thresholds = _tune_confidence_thresholds(
            calibration["det_records"], active["names"], min(conf, DEFAULT_CONF))
    evaluations = {}
    for split in splits:
        if split == "val" and calibration is not None and conf <= DEFAULT_CONF:
            evaluations[split] = calibration
        else:
            evaluations[split] = _evaluate_split(
                ctx, split, conf, device, pi, schema, data_dir,
                class_thresholds=class_thresholds if split != "val" else None,
                worn_by_image=worn_by_image,
            )
    heldout_split = "test" if "test" in evaluations else splits[-1]
    train_split = "train" if "train" in evaluations else None
    held = evaluations[heldout_split]
    train_det = evaluations.get("train", {}).get("detection") if train_split else None
    gap = (round(float(train_det.get("map50", 0.0)) - float(held["detection"].get("map50", 0.0)), 6)
           if train_det else None)
    verdict, verdict_plain, plain_why, actions = _verdict_for(gap, held["detection"], train_det)

    heads = sorted({head for ev in evaluations.values() for head in ev["per_head"]})
    per_head = {}
    label_by_head = defaultdict(lambda: {"support": 0, "tp": 0})
    for row in held["label_only"].get("per_class", []):
        head, _value = _head_value(row.get("class", ""), pi, schema)
        # Use bag-of-labels hits/misses (one per photo and class), not raw box
        # counts, so a duplicate of a correct label is not penalised here either.
        hits = int(row.get("tp", 0) or 0)
        misses = int(row.get("fn", 0) or 0)
        label_by_head[head]["support"] += hits + misses
        label_by_head[head]["tp"] += hits
    for head in heads:
        info = {}
        for split in splits:
            info[split] = evaluations[split]["per_head"].get(
                head, {"n": 0, "found": 0, "right": 0, "found_frac": 0.0,
                       "label_frac": 0.0, "e2e_frac": 0.0, "mean_iou": 0.0})
        last = info.get(heldout_split, {})
        first = info.get("train") if train_split else None
        support_head = label_by_head[head]["support"]
        info["label_only_accuracy_like"] = round(
            label_by_head[head]["tp"] / support_head, 6) if support_head else 0.0
        info["train_test_drop"] = round(float(first.get("e2e_frac", 0.0))
                                        - float(last.get("e2e_frac", 0.0)), 6) \
            if first else None
        info["drop_warning"] = bool(info["train_test_drop"] is not None
                                    and info["train_test_drop"] >= 0.15)
        problem, why = _plain_problem(float(last.get("found_frac", 0.0)),
                                      float(last.get("label_frac", 0.0)), min_acc)
        info["problem"], info["why"] = problem, why
        info["needs_attention"] = problem != "OK" or info["drop_warning"]
        info["label"] = _head_display_label(head, {"active_classes": active}, pi, schema)
        per_head[head] = info

    n_total = sum(row["n"] for row in held["per_head"].values())
    found_total = sum(row["found"] for row in held["per_head"].values())
    right_total = sum(row["right"] for row in held["per_head"].values())
    iou_total = sum(row["iou"] for row in held["per_head"].values())
    overall_box_label = {"n": n_total, "found": found_total, "right": right_total,
                         "found_frac": round(found_total / n_total, 6) if n_total else 0.0,
                         "label_frac": round(right_total / found_total, 6) if found_total else 0.0,
                         "e2e_frac": round(right_total / n_total, 6) if n_total else 0.0,
                         "mean_iou": round(iou_total / found_total, 6) if found_total else 0.0}
    attention = []
    for head in sorted(heads, key=lambda h: per_head[h][heldout_split]["e2e_frac"]):
        info = per_head[head]
        if not info["needs_attention"]:
            continue
        row = info[heldout_split]
        attention.append({"head": head,
                          "head_label": _head_display_label(head, {"active_classes": active},
                                                            pi, schema),
                          "e2e_pct": f"{row['e2e_frac']:.0%}",
                          "label_only_pct": f"{info['label_only_accuracy_like']:.0%}",
                          "problem": info["problem"], "why": info["why"]})
    for item in attention[:3]:
        display = item.get("head_label") or item["head"]
        if item["problem"] == "BOX":
            actions.append(f"Recheck the boxes (and add clearer photos) for {display} "
                           "- the model is missing the spot, not the name.")
        elif item["problem"] == "LABEL":
            actions.append(f"Add more / better labelled examples for {display} - "
                           "extra epochs will not fix confusing names.")
        elif item["problem"] == "NOT ENOUGH DATA":
            actions.append(f"Collect more varied photos of {display} - "
                           "both spotting and naming are weak.")

    try:
        seen_text = pi.format_grouped_heads(pi.group_predictions(held["seen_inputs"])) \
            if held["seen_inputs"] else "none"
    except Exception:
        seen_text = "none"
    held_map = float(held["detection"].get("map50", 0.0) or 0.0)
    train_map = float(train_det.get("map50", held_map) or held_map) if train_det else held_map
    result = {
        "task": ctx["name"], "mode": "detect", "weights": ctx["weights"].name,
        "dataset": str(ctx["dataset"]), "split_used": heldout_split,
        "split_requested": heldout_split, "classes": ctx["names"],
        "active_classes": active,
        "heldout": held["detection"], "per_class": held["detection"]["per_class"],
        "confidence_thresholds": class_thresholds,
        "worn_metrics": held["worn_metrics"],
        "attribute_metrics": held["attribute_metrics"],
        "consistency": held["consistency"], "ci95": _wilson(right_total, n_total),
        "gap_train_minus_val": gap, "train_test_gap": gap,
        "verdict": verdict, "reasons": [f"train mAP50 {train_map:.3f} minus new-photo "
                                        f"mAP50 {held_map:.3f} = {gap:.3f}"]
        if gap is not None else [], "advice": list(actions), "data_warnings": [],
    }
    if train_det is not None:
        result["train"] = train_det
    if "val" in evaluations:
        result["val"] = evaluations["val"]["detection"]
    split_data = {}
    for split in splits:
        ev = evaluations[split]
        split_data[split] = {
            "split": split, "detection": ev["detection"], "confusions": ev["confusions"],
            "label_only": ev["label_only"], "consistency": ev["consistency"],
            "worn_metrics": ev["worn_metrics"],
            "attribute_metrics": ev["attribute_metrics"],
            "per_head_stats": {h: {"n": r["n"], "found": r["found"],
                                   "iou": r["iou"], "right": r["right"]}
                               for h, r in ev["per_head"].items()},
        }
    # Consistency is no longer n/a when sidecars are missing - it is checked
    # against the dataset labels instead, so only warn about the source used.
    warnings = []
    if str((held.get("consistency") or {}).get("source", "")) != "sidecar":
        warnings.append("No sidecar attributes were used for the checked detections; "
                        "consistency was checked against the dataset labels "
                        "(not reported as n/a/0).")
    if config_warning:
        warnings.append(config_warning)
    if not held["det_records"]:
        warnings.append(f"No images found in split '{heldout_split}'.")
    diagnosis = {
        "version": ctx["name"], "weights": ctx["weights"].name,
        "dataset": str(ctx["dataset"]), "conf": conf, "splits": list(splits),
        "imgsz": ctx["imgsz"], "heads": heads, "last_split": heldout_split,
        "train_split": train_split, "min_head_accuracy": min_acc,
        "gap_threshold": 0.15, "split_data": split_data, "per_head": per_head,
        "verdict": verdict, "verdict_plain": verdict_plain, "plain_why": plain_why,
        "reasons": result["reasons"], "technical_advice": list(actions),
        "gap": gap, "overall_label_score": held["label_only"]["overall"]["overall_label_score"],
        "overall_box_label": overall_box_label, "needs_attention": attention,
        "seen_text": seen_text, "actions": actions, "warnings": list(warnings),
        "active_classes": active,
        "head_labels": {head: _head_display_label(head, {"active_classes": active},
                                                  pi, schema) for head in heads},
    }
    entry = {"model": ctx["name"], "weights": str(ctx["weights"]), "splits": list(splits),
             "status": "ok", "warnings": warnings, "result": result,
             "diagnosis": diagnosis, "label_only": held["label_only"],
             "split_data": split_data, "active_classes": active,
             "dataset_fingerprint": _dataset_fingerprint(ctx["dataset"], splits)}
    viz = {"det_records": held["det_records"], "dataset": ctx["dataset"],
           "split": heldout_split, "curves": _load_curves(ctx["weights"], ctx["name"])}
    return entry, viz


def _resolve_model_paths(args, select) -> list[Path]:
    found = select.find_all_weights()
    paths = []
    if getattr(args, "weights", None):
        paths += [Path(value) for value in args.weights]
    for value in getattr(args, "models", []) or []:
        path = Path(value)
        if path.is_file():
            paths.append(path)
            continue
        matches = [w for w in found if select.task_name(w) == value
                   or w.stem == value or w.name == value
                   or f"{value}.pt" == w.name]
        if not matches:
            guess = MULTI_ROOT / f"{value}.pt"
            matches = [guess] if guess.is_file() else []
        if matches:
            paths.append(matches[0])
        else:
            print(f"Warning: model '{value}' not found.")
    if getattr(args, "all", False):
        paths = found
    if not paths and not args.cli:
        paths = select.pick_models(found, title="Select models to test") or []
    elif not paths:
        paths = found
    unique = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def run_models(weights_list, *, splits, conf=DEFAULT_CONF, imgsz=None, device=None,
               min_acc=0.70, images=True, data_dir=None, meta=None,
               holdout=None) -> tuple[dict, dict]:
    """Evaluate every model; one failure is recorded, never fatal to the others."""
    entries, failures, viz = [], [], {}
    try:
        select = _sibling("select_models")
    except Exception:
        select = None

    def model_name(path):
        try:
            return select.task_name(Path(path)) if select else Path(path).stem
        except Exception:
            return Path(path).stem

    for weights in weights_list:
        name = model_name(weights)
        try:
            if not Path(weights).is_file():
                raise FileNotFoundError(f"weights not found: {weights}")
            entry, view = _run_one(weights, splits=splits, conf=conf, imgsz=imgsz,
                                   device=device, min_acc=min_acc, images=images,
                                   data_dir=data_dir, meta=meta)
            entries.append(entry)
            viz[entry["model"]] = view
        except Exception as exc:
            message = " ".join(str(exc).split())[:300]
            failures.append({"model": name, "stage": "evaluate", "error": message})
            entries.append({"model": name, "status": "failed", "error": message,
                            "warnings": []})
            print(f"  ! {name} failed: {message}")
    if not holdout:
        holdout = "test" if "test" in splits else splits[-1] if splits else "test"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "conf": conf, "imgsz": imgsz, "splits": list(splits), "heldout": holdout,
        "min_head_accuracy": min_acc, "gap_threshold": 0.15,
        "models": entries, "failures": failures, "notes": [],
        "active_class_note": _active_diff_note(entries),
        "help": _read_json(HELP_PATH), "formulas": FORMULAS,
        "report_md": "report.md", "chart": "compare/kpi_compare.png",
    }
    return payload, viz


def _run_one_label_only(weights, *, splits, conf: float, imgsz, device, min_acc: float,
                        data_dir=None, meta=None, tag=None) -> tuple[dict, dict]:
    """Load one model and evaluate NAMES only (no IoU / mAP / found%)."""
    ctx = _context(weights, name=tag, meta=meta, imgsz=imgsz)
    pi = _sibling("predict_image")
    model = _load_yolo(ctx["weights"])
    ctx["model"] = model
    class_source = "meta.json / config.json / tasks.yaml"
    model_names = getattr(model, "names", None)
    if model_names:
        if isinstance(model_names, dict):
            ctx["names"] = [str(model_names[k]) for k in sorted(
                model_names, key=lambda x: int(x) if str(x).isdigit() else str(x))]
        elif isinstance(model_names, (list, tuple)):
            ctx["names"] = [str(n) for n in model_names]
        class_source = "model.names"
    config, config_warning = _load_categories_config(ctx["weights"], ctx["name"])
    trained_heads, config_info = None, {}
    if config:
        active_names = [str(c) for c in config["classes"]]
        if not model_names:
            ctx["names"] = list(active_names)
        class_source = f"categories.json ({Path(str(ctx['weights'])).stem})"
        trained_heads = config.get("trained_heads")
        config_info = {"model": config.get("model"), "base": config.get("base"),
                       "added": config.get("added")}
    schema = pi._head_schema()
    dataset_names = _yaml_names(_read_yaml(ctx["dataset"] / "data.yaml"))
    active_names = config["classes"] if config else ctx["names"]
    active = _active_class_info(active_names, pi, schema, class_source, dataset_names,
                                trained_heads=trained_heads)
    active.update(config_info)
    ctx["active_classes"] = active
    worn_by_image = _worn_index(data_dir, ctx["dataset"])
    stored_thresholds = ctx["meta"].get("confidence_thresholds")
    class_thresholds = stored_thresholds if isinstance(stored_thresholds, dict) else {}
    clean_thresholds = {}
    for name in active["names"]:
        try:
            value = float(class_thresholds.get(name, conf))
        except (TypeError, ValueError):
            value = conf
        clean_thresholds[name] = min(1.0, max(0.0, value))

    evaluations = {
        split: _evaluate_split_label_only(
            ctx, split, conf, device, pi, schema, data_dir,
            class_thresholds=class_thresholds, worn_by_image=worn_by_image,
        )
        for split in splits
    }
    heldout_split = "test" if "test" in evaluations else splits[-1]
    held = evaluations[heldout_split]["label_only"]
    warnings = []
    if config_warning:
        warnings.append(config_warning)
    if not held["per_image"]:
        warnings.append(f"No images found in split '{heldout_split}'.")

    below = [row for row in held["per_head"] if float(row.get("accuracy") or 0) < min_acc]
    below.sort(key=lambda row: row.get("accuracy") or 0)
    head_labels = {row["head"]: _head_display_label(
        row["head"], {"active_classes": active}, pi, schema)
        for row in held["per_head"]}
    actions = [f"Check the label examples for {head_labels.get(row['head'], row['head'])}: "
               f"{float(row['accuracy']):.0%} of photos have the right name "
               f"(target {min_acc:.0%})." for row in below[:5]]
    if not actions:
        actions.append("Every head is on target; add more varied photos to keep it safe.")
    seen_inputs = evaluations[heldout_split]["seen_inputs"]
    try:
        seen_text = pi.format_grouped_heads(pi.group_predictions(seen_inputs)) \
            if seen_inputs else "none"
    except Exception:
        seen_text = "none"

    entry = {
        "model": ctx["name"], "weights": str(ctx["weights"]), "splits": list(splits),
        "status": "ok", "warnings": warnings, "label_only_mode": True,
        "active_classes": active, "label_only": held,
        "confidence_thresholds": clean_thresholds,
        "split_data": {sp: ev["label_only"] for sp, ev in evaluations.items()},
        "label_only_below_target": below,
        # Minimal result block: keeps the result window's model tab without
        # inventing any box metric.
        "result": {"split_used": heldout_split, "consistency": held["consistency"],
                   "classes": ctx["names"], "heldout": {}},
        "diagnosis": {
            "last_split": heldout_split, "min_head_accuracy": min_acc,
            "heads": [row["head"] for row in held["per_head"]],
            "head_labels": head_labels,
            "seen_text": seen_text,
            "verdict": "LABEL ONLY", "verdict_plain": "Only the names were checked",
            "plain_why": "Box position was NOT checked in this run.",
            "actions": actions, "warnings": warnings,
        },
        "dataset_fingerprint": _dataset_fingerprint(ctx["dataset"], splits),
    }
    viz = {"dataset": ctx["dataset"], "split": heldout_split, "det_records": [], "curves": {}}
    return entry, viz


def run_models_label_only(weights_list, *, splits, conf=DEFAULT_CONF, imgsz=None, device=None,
                          min_acc=0.70, data_dir=None, meta=None,
                          holdout=None) -> tuple[dict, dict]:
    """Evaluate every model in label-only mode; one failure never stops the rest."""
    entries, failures, viz = [], [], {}
    try:
        select = _sibling("select_models")
    except Exception:
        select = None

    def model_name(path):
        try:
            return select.task_name(Path(path)) if select else Path(path).stem
        except Exception:
            return Path(path).stem

    for weights in weights_list:
        name = model_name(weights)
        try:
            if not Path(weights).is_file():
                raise FileNotFoundError(f"weights not found: {weights}")
            entry, view = _run_one_label_only(
                weights, splits=splits, conf=conf, imgsz=imgsz, device=device,
                min_acc=min_acc, data_dir=data_dir, meta=meta)
            entries.append(entry)
            viz[entry["model"]] = view
        except Exception as exc:
            message = " ".join(str(exc).split())[:300]
            failures.append({"model": name, "stage": "label-only evaluate", "error": message})
            entries.append({"model": name, "status": "failed", "error": message,
                            "warnings": [], "label_only_mode": True})
            print(f"  ! {name} failed: {message}")
    if not holdout:
        holdout = "test" if "test" in splits else splits[-1] if splits else "test"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "conf": conf, "imgsz": imgsz, "splits": list(splits), "heldout": holdout,
        "min_head_accuracy": min_acc, "label_only_mode": True,
        "report_type": "label-only", "box_position_used": False,
        "models": entries, "failures": failures, "notes": [],
        "active_class_note": _active_diff_note(entries),
        "help": _read_json(HELP_PATH), "formulas": LABEL_ONLY_FORMULAS,
        "report_md": "report.md", "chart": "graphs/label_head_accuracy.png",
        "note": LABEL_ONLY_MODE_NOTE,
    }
    return payload, viz


def format_markdown(payload: dict) -> str:
    """Markdown formatter used by save_run_folders() (report.md)."""
    payload = payload or {}
    models = payload.get("models") or []
    failures = payload.get("failures") or []
    try:
        min_acc = float(payload.get("min_head_accuracy", 0.70) or 0.70)
    except (TypeError, ValueError):
        min_acc = 0.70
    try:
        gap_warn = float(payload.get("gap_threshold", 0.15) or 0.15)
    except (TypeError, ValueError):
        gap_warn = 0.15
    lines = [
        "# Combined tester report - what happened and what to do", "",
        f"Generated: {payload.get('generated_at', 'n/a')}",
        "Models: " + (", ".join(str(e.get("model", "?")) for e in models) or "none"),
        f"Splits: {', '.join(payload.get('splits') or [])}   |   "
        f"confidence: {payload.get('conf', 'n/a')}   |   "
        f"min head accuracy: {min_acc:.0%}   |   "
        f"gap warning: {gap_warn:.0%}", "",
        "## Tested parts (each model's own classes)", "",
    ]
    for entry in models:
        if entry.get("status") == "failed":
            continue
        active = entry.get("active_classes") or {}
        if active:
            lines += [
                f"- **{entry.get('model', '?')}:** "
                f"{active.get('tested_only') or active.get('summary', '')}",
                f"  - {active.get('summary', '')}",
                f"  - Active classes ({len(active.get('names') or [])}): "
                f"{', '.join(active.get('names') or []) or 'none'} "
                f"(source: {active.get('source', 'n/a')})",
                f"  - Skipped classes (not known by this model): "
                f"{active.get('skipped_count', 0)}",
            ]
            added = active.get("added")
            if active.get("base") or added:
                lines.append(f"  - Categories config: base={active.get('base') or 'fresh'}, "
                             f"added={', '.join(str(a) for a in added) if isinstance(added, (list, tuple)) and added else 'none'}")
        for warning in (entry.get("warnings") or []):
            if "config" in str(warning).lower():
                lines.append(f"- Warning: {warning}")
    note = _active_diff_note(models) or str(payload.get("active_class_note") or "")
    if note:
        lines += ["", note]
    lines += [
        "", "Only filenames, class names, confidences and metrics appear below.", "",
        FORMULA_MD,
        "## 1. Plain summary (start here)", "",
        "Scoring rule in plain words: a real label counts as right as soon as the model "
        "names it at least once (any confidence) - duplicates of a correct label are not "
        "penalised. A *different* value is reported as an extra, but extras never subtract "
        "from the main accuracy score.", "",
    ]
    for entry in models:
        if entry.get("status") == "failed":
            lines += [f"### {entry.get('model', '?')}", "",
                      f"- **Failed:** {entry.get('error', 'unknown error')}", ""]
            continue
        diag = entry.get("diagnosis") or {}
        result = entry.get("result") or {}
        held = result.get("heldout") or {}
        label = (entry.get("label_only") or {}).get("overall") or {}
        lines += [f"### {entry.get('model', '?')}", "",
                  f"- **Verdict:** {diag.get('verdict_plain', result.get('verdict', 'n/a'))}"
                  f" - {diag.get('plain_why', '')} "
                  f"(technical: `{diag.get('verdict', result.get('verdict', 'n/a'))}`).",
                  f"- **Overall:** {held.get('map50', 0):.0%} mAP50 on new photos; "
                  f"{label.get('overall_label_score', 0):.0%} of names right without boxes; "
                  f"{(diag.get('overall_box_label') or {}).get('e2e_frac', 0):.0%} "
                  "of parts both found and named.",
                  f"- Label details (names only): {label.get('tp', 0)} right, "
                  f"{label.get('fn', 0)} missed, {label.get('fp', 0)} extra - "
                  "extras are listed but do not lower the score.", ""]
        attention = diag.get("needs_attention") or []
        if attention:
            lines.append("- Heads needing work:")
            for item in attention:
                head_name = _display_head_label(item.get("head"), diag.get("head_labels"))
                lines.append(f"    - {head_name}: {item.get('e2e_pct', 'n/a')} e2e "
                             f"(label-only {item.get('label_only_pct', 'n/a')}) - "
                             f"{item.get('problem', '?')}. {item.get('why', '')}")
        lines.append("- What to do next:")
        for action in diag.get("actions") or []:
            lines.append(f"    - {action}")
        lines.append("")
    lines += ["## 2. Score table", "",
              "| Model | Split | mAP50 | mAP50-95 | Precision | Recall | F1 | Consistency | Verdict |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for entry in models:
        result = entry.get("result") or {}
        held = result.get("heldout") or {}
        cons = (result.get("consistency") or {}).get("agreement", 0) or 0
        lines.append(
            f"| {entry.get('model', '?')} | {result.get('split_used', '?')} | "
            + " | ".join(f"{float(held.get(k, 0) or 0):.1%}" for k in
                         ("map50", "map50_95", "precision", "recall", "f1"))
            + f" | {float(cons):.1%} | {(entry.get('diagnosis') or {}).get('verdict', 'n/a')} |")
    lines += ["", "## 3. Metrics by worn condition (held-out split)", "",
              "| Model | Condition | Images | mAP50 | Precision | Recall | F1 | Label F1 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    worn_rows = 0
    for entry in models:
        result = entry.get("result") or {}
        for condition, stats in (result.get("worn_metrics") or {}).items():
            if not stats.get("images"):
                continue
            detection = stats.get("detection") or {}
            labels = stats.get("label_only") or {}
            lines.append(
                f"| {entry.get('model', '?')} | {condition} | {stats['images']} | "
                f"{float(detection.get('map50', 0) or 0):.1%} | "
                f"{float(detection.get('precision', 0) or 0):.1%} | "
                f"{float(detection.get('recall', 0) or 0):.1%} | "
                f"{float(detection.get('f1', 0) or 0):.1%} | "
                f"{float(labels.get('f1', 0) or 0):.1%} |")
            worn_rows += 1
    if not worn_rows:
        lines.append("| (no recognized worn values) | 0 | n/a | n/a | n/a | n/a | n/a |")
    lines += ["", "## 4. Per-head accuracy and macro-F1 (labelled heads only)", "",
              "| Model | Group | Head | Accuracy | Macro-F1 | Labels |",
              "|---|---|---|---:|---:|---:|"]
    classification_rows = 0
    for entry in models:
        result = entry.get("result") or {}
        metrics = result.get("attribute_metrics") or {}
        for head, values in (metrics.get("per_head") or {}).items():
            lines.append(
                f"| {entry.get('model', '?')} | all | {head} | "
                f"{float(values.get('accuracy', 0) or 0):.1%} | "
                f"{float(values.get('macro_f1', 0) or 0):.1%} | "
                f"{int(values.get('support', 0) or 0)} |")
            classification_rows += 1
        for dimension in ("by_garment", "by_worn"):
            for group, group_result in (metrics.get(dimension) or {}).items():
                overall = group_result.get("overall") or {}
                lines.append(
                    f"| {entry.get('model', '?')} | {dimension}: {group} | all | "
                    f"{float(overall.get('accuracy', 0) or 0):.1%} | "
                    f"{float(overall.get('macro_f1', 0) or 0):.1%} | "
                    f"{int(overall.get('support', 0) or 0)} |")
                for head, values in (group_result.get("per_head") or {}).items():
                    lines.append(
                        f"| {entry.get('model', '?')} | {dimension}: {group} | {head} | "
                        f"{float(values.get('accuracy', 0) or 0):.1%} | "
                        f"{float(values.get('macro_f1', 0) or 0):.1%} | "
                        f"{int(values.get('support', 0) or 0)} |")
                classification_rows += 1
    if not classification_rows:
        lines.append("| (no labelled-head classification metrics) | - | - | n/a | n/a | 0 |")
    lines += ["", "## 5. Per-head box vs label (held-out split)", "",
              "found% = same-head box with IoU >= 0.5; label% = right value when found; "
              "e2e% = right value out of every true part.", "",
              "| Model | Head | n | found% | label% | e2e% | drop | problem |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for entry in models:
        diag = entry.get("diagnosis") or {}
        for head in diag.get("heads") or []:
            info = (diag.get("per_head") or {}).get(head) or {}
            row = info.get(diag.get("last_split", "test"), {}) if isinstance(
                info.get(diag.get("last_split", "test")), dict) else {}
            drop = info.get("train_test_drop")
            head_name = _display_head_label(head, diag.get("head_labels"))
            lines.append(f"| {entry.get('model', '?')} | {head_name} | {row.get('n', 0)} | "
                         f"{float(row.get('found_frac', 0) or 0):.0%} | "
                         f"{float(row.get('label_frac', 0) or 0):.0%} | "
                         f"{float(row.get('e2e_frac', 0) or 0):.0%} | "
                         f"{('n/a' if drop is None else f'{float(drop):+.0%}')} | "
                         f"{info.get('problem', 'OK')} |")
    if failures:
        lines += ["", "## 5. Failures", ""]
        for failure in failures:
            lines.append(f"- {failure.get('model', '?')} ({failure.get('stage', '?')}): "
                         f"{failure.get('error', '?')}")
    return "\n".join(lines)


def _label_cell(counts) -> str:
    """Readable, markdown-safe rendering of a class-count mapping."""
    if not counts:
        return "none"
    items = []
    for name, count in sorted(counts.items(), key=lambda kv: str(kv[0])):
        items.append(f"{name} (x{count})" if float(count) > 1 else str(name))
    return ", ".join(items).replace("|", "/").replace("\n", " ")


def format_label_only_markdown(payload: dict) -> str:
    """Detailed technical report. Box location is never part of any number here."""
    payload = payload or {}
    models = payload.get("models") or []
    failures = payload.get("failures") or []
    try:
        min_acc = float(payload.get("min_head_accuracy", 0.70) or 0.70)
    except (TypeError, ValueError):
        min_acc = 0.70
    lines = [
        LABEL_ONLY_MODE_NOTE, "=" * len(LABEL_ONLY_MODE_NOTE), "",
        f"Generated: {payload.get('generated_at', 'n/a')}",
        f"Models: {', '.join(str(e.get('model', '?')) for e in models) or 'none'}",
        f"Splits: {', '.join(payload.get('splits') or [])}   |   "
        f"confidence: {payload.get('conf', 'n/a')}   |   "
        f"min head accuracy: {min_acc:.0%}", "",
        "This report answers one question only: **did the model say the right class names "
        "for each photo?** Ground truth is the set of names in the dataset .txt file. "
        "No IoU, no found%, no mAP and no box position were used anywhere.", "",
    ]
    note = str(payload.get("active_class_note") or "")
    if note:
        lines += [note, ""]

    for entry in models:
        if entry.get("status") == "failed":
            lines += [f"## {entry.get('model', '?')}", "",
                      f"**Failed:** {entry.get('error', 'unknown error')}", ""]
            continue
        label = entry.get("label_only") or {}
        overall = label.get("overall") or {}
        active = entry.get("active_classes") or {}
        split = label.get("split_used") or label.get("split") or "?"
        below = entry.get("label_only_below_target") or [
            row for row in (label.get("per_head") or [])
            if float(row.get("accuracy") or 0) < min_acc]
        lines += [
            f"## Model: {entry.get('model', '?')}", "",
            f"- Held-out split: `{split}`; photos: {overall.get('images', 0)}",
            f"- Scoring: {label.get('scoring', 'predicted name set vs dataset-label name set')}",
            f"- Active classes: {len(active.get('names') or [])} "
            f"(source: {active.get('source', 'n/a')}); "
            f"skipped classes this model cannot produce: {active.get('skipped_count', 0)}",
            f"- Tested parts: {active.get('tested_only') or active.get('summary', 'n/a')}", "",
            "### 1. Overall label-only scores", "",
            "| Metric | Value | Meaning |", "|---|---:|---|",
            f"| **Overall label score** | **{float(overall.get('overall_label_score', 0)):.1%}** "
            "| average of per-photo matched / max(1, true) |",
            f"| Micro label score | {float(overall.get('micro_label_score', 0)):.1%} "
            "| all matched / all true labels |",
            f"| Precision | {float(overall.get('precision', 0)):.1%} "
            "| matched / (matched + extra) |",
            f"| Recall | {float(overall.get('recall', 0)):.1%} | matched / true labels |",
            f"| F1 | {float(overall.get('f1', 0)):.1%} | balanced precision and recall |",
            f"| Consistency | "
            f"{float((label.get('consistency') or {}).get('agreement', 0)):.1%} "
            "| predicted values that agree with the dataset label |", "",
            f"Counts: {overall.get('tp', 0)} matched, {overall.get('fn', 0)} missed, "
            f"{overall.get('fp', 0)} extra. A duplicate of a correct label is not an extra; "
            "extras are listed below but do not lower the score.", "",
            "### Metrics by worn condition", "",
            "| Condition | Images | Label precision | Label recall | Label F1 |",
            "|---|---:|---:|---:|---:|",
        ]
        worn_rows = 0
        for condition, stats in (label.get("worn_metrics") or {}).items():
            if not stats.get("images"):
                continue
            scores = stats.get("label_only") or {}
            lines.append(
                f"| {condition} | {stats['images']} | "
                f"{float(scores.get('precision', 0) or 0):.1%} | "
                f"{float(scores.get('recall', 0) or 0):.1%} | "
                f"{float(scores.get('f1', 0) or 0):.1%} |")
            worn_rows += 1
        if not worn_rows:
            lines.append("| (no recognized worn values) | 0 | n/a | n/a | n/a |")
        lines += [
            "", "### 2. Per head / value (held-out split)", "",
            "Support = photos where the true value appears. Predicted = photos where that value "
            "was predicted at least once. Accuracy = correct photos / support (same as recall).", "",
            "| Head | Value | Support | Predicted | TP | FP | FN | Precision | Recall | F1 | Accuracy |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        head_labels = (entry.get("diagnosis") or {}).get("head_labels") or {}
        for row in label.get("per_head_value") or []:
            acc = float(row.get("accuracy") or 0)
            mark = " **below target**" if acc < min_acc else ""
            head_name = _display_head_label(row.get("head"), head_labels)
            lines.append(
                f"| {head_name.replace('|', '/')} | "
                f"{str(row.get('value') or '?').replace('|', '/')} | "
                f"{row.get('support', 0)} | {row.get('predicted_count', 0)} | "
                f"{row.get('tp', 0)} | {row.get('fp', 0)} | {row.get('fn', 0)} | "
                f"{float(row.get('precision', 0)):.1%} | {float(row.get('recall', 0)):.1%} | "
                f"{float(row.get('f1', 0)):.1%} | {acc:.1%}{mark} |")
        lines += ["", "### 3. Heads below target", ""]
        if below:
            for row in sorted(below, key=lambda r: float(r.get("accuracy") or 0)):
                head_name = _display_head_label(row.get("head"), head_labels)
                lines.append(f"- {head_name}: {float(row.get('accuracy', 0)):.1%} "
                             f"right (target {min_acc:.0%}); "
                             f"{row.get('tp', 0)}/{row.get('support', 0)} photos.")
        else:
            lines.append("- None: every head reached the target.")
        lines += ["", "### 4. Per photo (name sets, no boxes)", "",
                  "| Photo | True labels | Predicted labels | Matched | Missed | Extra | Score |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for row in label.get("per_image") or []:
            lines.append(
                f"| {str(row.get('image', '?')).replace('|', '/')} | "
                f"{_label_cell(row.get('true_counts'))} | "
                f"{_label_cell(row.get('predicted_counts'))} | "
                f"{sum((row.get('matched_counts') or {}).values())} | "
                f"{sum((row.get('missed_counts') or {}).values())} | "
                f"{sum((row.get('extra_counts') or {}).values())} | "
                f"{float(row.get('score', 0)):.1%} |")
        cons = label.get("consistency") or {}
        lines += [
            "", "### 5. Consistency (dataset label is the truth)", "",
            f"- {float(cons.get('agreement', 0)):.1%} agreement over "
            f"{cons.get('label_checked', 0)} checked labels "
            f"({cons.get('wrong_class', 0)} disagreements, "
            f"{cons.get('conflicts', 0)} sidecar/label conflicts).",
            f"- Method: {cons.get('note', 'n/a')}", "",
            "### 6. Wrong / extra value mix-ups", "",
        ]
        conf_rows = label.get("confusions") or []
        if conf_rows:
            lines += ["| Head | True | Predicted instead | Count |", "|---|---|---|---:|"]
            for row in conf_rows[:40]:
                lines.append(f"| {row.get('head', '')} | {row.get('true', '')} | "
                             f"{row.get('predicted', '')} | {row.get('count', 0)} |")
        else:
            lines.append("- No wrong-value mix-ups recorded.")
        lines += ["", "### 7. Warnings", ""]
        warnings = list(entry.get("warnings") or [])
        if not warnings:
            lines.append("- None.")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")

    if failures:
        lines += ["## Failures", ""]
        for failure in failures:
            lines.append(f"- {failure.get('model', '?')} ({failure.get('stage', '?')}): "
                         f"{failure.get('error', '?')}")
        lines.append("")
    lines += [LABEL_ONLY_FORMULA_MD]
    return "\n".join(lines)


def evaluate_for_training(weights: Path, out: Path, *, tag: str | None = None,
                          data_dir: Path | None = None, meta: dict | None = None,
                          device: str | None = None, split: str = "test") -> dict:
    """Compact, popup-free bridge used by train.py before and after training.

    Uses the dataset that was just built (the metadata/dataset under ``out``),
    never prompts, and returns the keys train.py's summary popups expect.
    """
    weights = Path(weights)
    out = Path(out)
    name = tag or weights.stem
    splits = list(dict.fromkeys(["train", "val", split]))
    try:
        payload, _viz = run_models(
            [weights], splits=splits, conf=DEFAULT_CONF, imgsz=None, device=device,
            min_acc=0.70, images=False, data_dir=data_dir, meta=meta,
            holdout=split,
        )
        entry = payload["models"][0]
        if entry.get("status") != "ok":
            raise RuntimeError(entry.get("error", "evaluation failed"))
        result = entry["result"]
        diag = entry["diagnosis"]
        held = result.get("heldout") or {}
        train = result.get("train") or {}
        meta = meta if isinstance(meta, dict) and meta else entry.get("dataset_fingerprint", {})
        fingerprint = meta.get("fingerprint") if isinstance(meta, dict) else None
        fp = fingerprint or entry.get("dataset_fingerprint") or {}
        return {
            "map50": held.get("map50"), "map50_95": held.get("map50_95"),
            "precision": held.get("precision"), "recall": held.get("recall"),
            "f1": held.get("f1"),
            "consistency": (result.get("consistency") or {}).get("agreement", 0.0),
            "consistency_detail": result.get("consistency") or {},
            "verdict": diag.get("verdict", result.get("verdict", "n/a")),
            "overfit_verdict": diag.get("verdict", result.get("verdict", "n/a")),
            "verdict_plain": diag.get("verdict_plain", ""),
            "plain_why": diag.get("plain_why", ""),
            "gap_train_minus_val": result.get("gap_train_minus_val"),
            "split": split, "train": train, "val": result.get("val") or train,
            "reasons": result.get("reasons") or [],
            "actions": diag.get("actions") or [],
            "dataset": result.get("dataset"),
            "dataset_fingerprint": fp, "fingerprint": fp,
            "confidence_thresholds": result.get("confidence_thresholds") or {},
            "heads": list((entry.get("diagnosis") or {}).get("heads") or []),
            "active_classes": (entry.get("active_classes") or {}).get("names") or [],
            "active_summary": (entry.get("active_classes") or {}).get("summary", ""),
            "source": "tester.evaluate_for_training",
        }
    except Exception as exc:
        message = " ".join(str(exc).split())[:300]
        return {
            "map50": None, "map50_95": None, "precision": None, "recall": None,
            "f1": None, "consistency": 0.0, "verdict": "n/a",
            "overfit_verdict": "n/a", "split": split, "note": f"Evaluation unavailable: {message}",
            "reasons": [], "source": "tester.evaluate_for_training",
        }


def _load_min_head_acc(override=None) -> float:
    if override is not None:
        try:
            value = float(override)
            if 0.0 < value <= 1.0:
                return value
        except (TypeError, ValueError):
            pass
    cfg = _read_json(CONFIG_PATH)
    try:
        value = float(cfg.get("min_head_accuracy", 0.70))
        return value if 0.0 < value <= 1.0 else 0.70
    except (TypeError, ValueError):
        return 0.70


def _show_startup_explainer() -> None:
    """Short plain-language explanation before a GUI tester run."""
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        return
    help_data = _read_json(HELP_PATH)
    text = "\n".join(str(line) for line in help_data.get("intro", [])) or (
        "The tester checks finding the spot, naming it right, and practice vs new photos.")
    root = tk.Tk()
    root.withdraw()
    try:
        messagebox.showinfo(str(help_data.get("title", "What the tester does")), text)
    finally:
        root.destroy()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test trained YOLO models: boxes, labels, overfitting and plain-language reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("models", nargs="*", help="model names (model_v1, multi, neck_type, ...)")
    parser.add_argument("--weights", nargs="+", default=None, help="explicit .pt weight files")
    parser.add_argument("--all", action="store_true", help="test every trained model")
    parser.add_argument("--label-only", action="store_true",
                        help="check class names only: no IoU, no found%%, no mAP; "
                             "writes a separate label-only report and four label graphs")
    parser.add_argument("--cli", "--yes", action="store_true", dest="cli",
                        help="headless: no popups, use all weights when none are named")
    parser.add_argument("--no-popup", action="store_true", help="skip the result window")
    parser.add_argument("--splits", default="train,val,test",
                        help="comma-separated splits to evaluate")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="prediction confidence")
    parser.add_argument("--imgsz", type=int, default=None, help="inference size (default: metadata)")
    parser.add_argument("--device", default=None, help="0, cpu, mps ... (blank = auto)")
    parser.add_argument("--min-head-acc", type=float, default=None,
                        help="target per-head accuracy, e.g. 0.75")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output folder for reports")
    parser.add_argument("--no-images", action="store_true", help="skip example photos")
    parser.add_argument("--graphs-from", metavar="FOLDER", default=None,
                        help="regenerate graphs from an existing run folder's data/*.csv and exit")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.graphs_from:
        made = graphs_from_csv(Path(args.graphs_from), _load_min_head_acc(args.min_head_acc))
        print(f"Done: {len(made)} graph(s) in {Path(args.graphs_from) / 'graphs'}")
        return 0
    min_acc = _load_min_head_acc(args.min_head_acc)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()] or list(ALL_SPLITS)
    if not args.cli:
        _show_startup_explainer()
    try:
        select = _sibling("select_models")
    except Exception as exc:
        print(f"Could not load select_models.py: {exc}")
        return 1
    paths = _resolve_model_paths(args, select)
    if not paths:
        print("No models selected (nothing to test).")
        return 1
    mode = "label-only (box position NOT used)" if args.label_only else "box + label"
    print(f"Testing {len(paths)} model(s) on {', '.join(splits)} ... [{mode}]")
    if args.label_only:
        payload, viz = run_models_label_only(
            paths, splits=splits, conf=args.conf, imgsz=args.imgsz,
            device=args.device, min_acc=min_acc)
    else:
        payload, viz = run_models(paths, splits=splits, conf=args.conf, imgsz=args.imgsz,
                                  device=args.device, min_acc=min_acc,
                                  images=not args.no_images)
    out = Path(args.out).resolve()
    try:
        if args.label_only:
            folders, notes = save_label_only_run_folders(payload, out, min_acc)
        else:
            folders, notes = save_run_folders(payload, viz, out, format_markdown, min_acc,
                                              images=not args.no_images)
    except Exception as exc:
        notes = [f"run folders incomplete: {' '.join(str(exc).split())[:200]}"]
        folders = {}
        print(f"Warning: {notes[-1]}")
    payload["notes"] = list(notes)
    out.mkdir(parents=True, exist_ok=True)
    report_md = out / "report.md"
    report_md.write_text(format_label_only_markdown(payload) if args.label_only
                         else format_markdown(payload), encoding="utf-8")
    (out / "report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if not args.label_only:
        compare = folders.get("__compare__")
        if compare and (Path(compare) / "kpi_compare.png").is_file():
            try:
                (out / "score_compare.png").write_bytes(
                    (Path(compare) / "kpi_compare.png").read_bytes())
                payload["chart"] = "score_compare.png"
            except OSError:
                pass
    for entry in payload["models"]:
        if entry.get("status") != "ok":
            continue
        result = entry.get("result") or {}
        held = result.get("heldout") or {}
        diag = entry.get("diagnosis") or {}
        if args.label_only:
            label = (entry.get("label_only") or {}).get("overall") or {}
            cons = ((entry.get("label_only") or {}).get("consistency") or {}).get("agreement", 0)
            print(f"  {entry['model']}: label score="
                  f"{float(label.get('overall_label_score', 0)):.1%} "
                  f"consistency={float(cons or 0):.1%} (box NOT used)")
        else:
            print(f"  {entry['model']}: mAP50={held.get('map50', 0):.1%} "
                  f"verdict={diag.get('verdict', result.get('verdict', 'n/a'))}")
    for failure in payload["failures"]:
        print(f"  ! {failure.get('model')}: {failure.get('error')}")
    print(f"Report: {report_md}")
    if not args.no_popup and not args.cli:
        try:
            pop = _popup_mod()
            pop.show_result_window(payload, report_md, viz, images=not args.no_images,
                                   open_report=pop.open_path, folders=folders)
        except Exception as exc:
            print(f"Result window unavailable: {exc}")
    return 0


if __name__ == "__main__":
    main()