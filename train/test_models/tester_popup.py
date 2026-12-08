#!/usr/bin/env python3
"""Easy-to-read result window for tester.py.

Put this file next to tester.py (train/test_models/). It shows, per model:

  * a coloured verdict banner in plain words
  * six "score cards" (mAP50, precision, recall, F1, label score, consistency)
    each with a one-line meaning and a Good / Okay / Weak rating
  * practice-vs-new-photo comparison bars (the over-fitting check)
  * one row per head with three bars: found the spot / named it right / both,
    and a target line, so weak heads jump out
  * example photos with the boxes drawn on them (green = true box,
    orange = model box); the results window browses EVERY tested photo,
    sorted worst first with a best-first toggle and best/worst jumps
  * per-photo "What we labelled" / "What the model saw" bars under the two
    pictures: one bar per head/value, green for the human truth and orange
    for the model's guesses - only for parts this model actually knows
  * what to do next, what the model saw, and a short glossary

Everything is built from the same payload that report.md/json use.
Example photos are drawn from the dataset's own split folder, only on screen:
nothing is copied, saved, or written to the report. Pass images=False
(CLI: --no-images) to turn the photos off.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

GOOD, OKAY, WEAK, GREY = "#1a7f4b", "#b7791f", "#c0392b", "#667085"
BG, CARD, LINE = "#eef1f5", "#ffffff", "#d9dfe8"
# Same two colours as the boxes drawn by render_example(): green = human truth,
# orange = what the model actually drew.
BAR_TRUE, BAR_MODEL = "#22a559", "#f08c00"
_BAR_VALUE_DISPLAY = {
    "none": "No-button", "half": "Half-button", "down": "Button-down",
    "off_shoulder": "Off shoulders", "not_crew": "not crew",
}

LABEL_ONLY_NOTE = "LABEL-ONLY — box position was NOT checked"

KPI_HELP = {
    "mAP50": "Overall score for finding AND naming parts. 100% = perfect.",
    "Precision": "When it says 'found one', how often it is right.",
    "Recall": "Of all real parts, how many it found.",
    "F1": "One balanced number mixing precision and recall.",
    "Label score": "Names right, ignoring where the box is.",
    "Consistency": "Agrees with your original annotation notes.",
}

GLOSSARY = [
    ("Found the spot", "The model drew a box on the right area (overlap with the true box >= 50%)."),
    ("Named it right", "Of the spots it found, how often it picked the right value."),
    ("Both right", "Found AND named right, out of every true part (= the two above multiplied)."),
    ("Practice vs new photos", "A big drop on new photos means it memorised the practice photos."),
    ("95% range", "The score could honestly sit anywhere in this range; small test sets give wide ranges."),
]


# ---------------------------------------------------------------------------
# Pure helpers (no Tk needed - easy to test)
# ---------------------------------------------------------------------------
def pct(value, digits: int = 0) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "n/a"


def rate(value, target: float = 0.70) -> tuple[str, str]:
    """(word, colour) for a 0-1 score."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a", GREY
    if v >= max(target, 0.75):
        return "Good", GOOD
    if v >= target * 0.7:
        return "Okay", OKAY
    return "Weak", WEAK


def verdict_colour(verdict: str) -> str:
    v = str(verdict or "").upper()
    if v.startswith("GOOD"):
        return GOOD
    if v.startswith("OVERFIT"):
        return WEAK
    if v.startswith("UNDERFIT"):
        return OKAY
    return GREY


def _classification_view(metrics: dict) -> tuple[list[dict], list[dict]]:
    metrics = metrics if isinstance(metrics, dict) else {}
    rows = []
    for head, values in (metrics.get("per_head") or {}).items():
        rows.append({
            "head": str(head),
            "label": str(head).replace("_", " ").title(),
            "accuracy": _as_float(values.get("accuracy")),
            "macro_f1": _as_float(values.get("macro_f1")),
            "support": int(values.get("support", 0) or 0),
        })
    rows.sort(key=lambda row: (row["accuracy"], row["head"]))
    groups = []
    for dimension, title in (("by_garment", "Garment"), ("by_worn", "Worn")):
        for name, result in sorted((metrics.get(dimension) or {}).items()):
            overall = result.get("overall") or {}
            groups.append({
                "dimension": title, "name": str(name),
                "accuracy": _as_float(overall.get("accuracy")),
                "macro_f1": _as_float(overall.get("macro_f1")),
                "support": int(overall.get("support", 0) or 0),
            })
    return rows, groups


def build_model_view(entry: dict) -> dict:
    """Flatten one payload entry into exactly what the window shows."""
    entry = entry or {}
    result = entry.get("result") or {}
    diag = entry.get("diagnosis") or {}
    labels = entry.get("label_only") or {}
    held = result.get("heldout") or {}
    try:
        min_acc = float(diag.get("min_head_accuracy", 0.70) or 0.70)
    except (TypeError, ValueError):
        min_acc = 0.70
    last = labels.get("split_used") or diag.get("last_split") or "test"
    train_split = diag.get("train_split")
    overall_label = labels.get("overall") or {}
    box_label = diag.get("overall_box_label") or {}
    classification_rows, classification_groups = _classification_view(
        result.get("attribute_metrics") or entry.get("attribute_metrics") or {}
    )
    ci = result.get("ci95") or [0.0, 0.0]
    if not isinstance(ci, (list, tuple)) or len(ci) < 2:
        ci = [0.0, 0.0]

    if entry.get("label_only_mode"):
        # Label-only: show name scores only. No mAP, no found%, no IoU.
        cons = labels.get("consistency") or {}
        cards = [
            ("Label score", overall_label.get("overall_label_score"),
             "names right per photo; box ignored"),
            ("Micro score", overall_label.get("micro_label_score"),
             "all matched / all true labels"),
            ("Precision", overall_label.get("precision"), "matched / (matched + extra)"),
            ("Recall", overall_label.get("recall"), "matched / true labels"),
            ("F1", overall_label.get("f1"), "balanced precision and recall"),
            ("Consistency", cons.get("agreement"),
             f"{cons.get('label_checked', 0)} labels checked"),
        ]
        head_rows = []
        head_labels = diag.get("head_labels") or {}
        for row in (labels.get("per_head") or []):
            acc = _as_float(row.get("accuracy"))
            raw_head = str(row.get("head") or "other")
            head_rows.append({
                "head": raw_head,
                "label": str(head_labels.get(raw_head) or raw_head.replace("_", " ").title()),
                "accuracy": acc, "support": row.get("support", 0),
                "predicted_count": row.get("predicted_count", 0),
                "tp": row.get("tp", 0), "fp": row.get("fp", 0),
                "precision": _as_float(row.get("precision")),
                "recall": _as_float(row.get("recall")),
                "f1": _as_float(row.get("f1")),
                "below": acc < min_acc,
            })
        head_rows.sort(key=lambda r: r["accuracy"])
        warnings = entry.get("warnings") or []
        if not isinstance(warnings, (list, tuple)):
            warnings = [warnings]
        actions = diag.get("actions") or []
        if not isinstance(actions, (list, tuple)):
            actions = [actions]
        return {
            "model": entry.get("model", "?"), "split": last, "min_acc": min_acc,
            "label_only_mode": True, "label_head_rows": head_rows,
            "verdict": diag.get("verdict", "LABEL ONLY"),
            "verdict_plain": diag.get("verdict_plain", "Only the names were checked"),
            "why": diag.get("plain_why", LABEL_ONLY_NOTE),
            "cards": cards, "train_map": None, "new_map": None, "gap": None,
            "heads": [], "actions": list(actions), "attention": [],
            "classification_rows": classification_rows,
            "classification_groups": classification_groups,
            "seen": diag.get("seen_text", "none"),
            "images": overall_label.get("images", 0),
            "true_boxes": overall_label.get("true_labels", 0),
            "found_boxes": overall_label.get("tp", 0),
            "warnings": list(warnings)[:3],
        }

    cards = [
        ("mAP50", held.get("map50"), None),
        ("Precision", held.get("precision"), f"95% range {pct(ci[0])} - {pct(ci[1])}"),
        ("Recall", held.get("recall"), None),
        ("F1", held.get("f1"), None),
        ("Label score", overall_label.get("overall_label_score"), None),
        ("Consistency", (result.get("consistency") or {}).get("agreement"),
         f"{(result.get('consistency') or {}).get('label_checked', 0)} boxes checked"),
    ]

    train_map = (result.get("train") or {}).get("map50") if train_split else None
    new_map = held.get("map50")
    gap = result.get("gap_train_minus_val")
    try:
        gap = float(gap) if gap is not None else None
    except (TypeError, ValueError):
        gap = None

    heads = []
    head_labels = diag.get("head_labels") or {}
    for head in diag.get("heads") or []:
        info = (diag.get("per_head") or {}).get(head) or {}
        row = info.get(last, {}) if isinstance(info.get(last), dict) else {}
        heads.append({
            "head": head,
            "label": str(head_labels.get(head) or str(head).replace("_", " ").title()),
            "n": row.get("n", 0),
            "found": row.get("found_frac", 0.0), "named": row.get("label_frac", 0.0),
            "both": row.get("e2e_frac", 0.0), "problem": info.get("problem", "OK"),
            "why": info.get("why", ""), "drop": info.get("train_test_drop"),
            "attention": bool(info.get("needs_attention")),
        })
    heads.sort(key=lambda h: h.get("both") or 0.0)  # weakest first
    actions = diag.get("actions") or []
    if not isinstance(actions, (list, tuple)):
        actions = [actions]
    attention = diag.get("needs_attention") or []
    if not isinstance(attention, (list, tuple)):
        attention = [attention]
    warnings = entry.get("warnings") or []
    if not isinstance(warnings, (list, tuple)):
        warnings = [warnings]

    return {
        "model": entry.get("model", "?"), "split": last, "min_acc": min_acc,
        "verdict": diag.get("verdict") or result.get("verdict", "n/a"),
        "verdict_plain": diag.get("verdict_plain", ""), "why": diag.get("plain_why", ""),
        "cards": cards, "train_map": train_map, "new_map": new_map, "gap": gap,
        "heads": heads, "actions": list(actions),
        "classification_rows": classification_rows,
        "classification_groups": classification_groups,
        "attention": list(attention),
        "seen": diag.get("seen_text", "none"),
        "images": overall_label.get("images", 0),
        "true_boxes": box_label.get("n", 0),
        "found_boxes": box_label.get("found", 0),
        "warnings": list(warnings)[:3],
    }


def pick_examples(entry: dict, viz: dict | None, k: int = 3) -> list[dict]:
    """Best photo first, then the worst ones. Each: image, score, true/pred boxes, note."""
    if not isinstance(viz, dict) or not viz:
        return []
    entry = entry or {}
    active = _active_names(entry)
    records = []
    for record in ((entry.get("label_only") or {}).get("per_image") or []):
        if isinstance(record, dict) and sum(_filter_counts(
                record.get("true_counts"), active).values()) > 0:
            records.append(record)
    if not records:
        return []
    det = {d["image"]: d for d in (viz.get("det_records") or [])
           if isinstance(d, dict) and d.get("image")}
    ranked = sorted(records, key=lambda r: r.get("score", 0.0))
    chosen = [("Best example", ranked[-1])]
    for r in ranked[: max(0, k - 1)]:
        if r is not ranked[-1]:
            chosen.append(("Needs work", r))
    out = []
    for title, rec in chosen[:k]:
        d = det.get(rec["image"])
        if not d:
            continue
        missed = sum((rec.get("missed_counts") or {}).values())
        extra = sum((rec.get("extra_counts") or {}).values())
        matched = sum((rec.get("matched_counts") or {}).values())
        out.append({
            "title": title, "image": rec["image"], "score": rec.get("score", 0.0),
            "gts": _filter_boxes(d.get("gts"), active),
            "preds": _filter_boxes(d.get("preds"), active),
            "active_classes": entry.get("active_classes")
            or (sorted(active) if active else []),
            "note": f"{matched} right, {missed} missed, {extra} extra",
        })
    return out


def render_example(image_path: Path, gts, preds, max_w: int = 300, *,
                   show_true: bool = True, show_pred: bool = True,
                   true_text: bool = False, grouped_text: str = ""):
    """PIL image with boxes drawn (green = true, orange = model). Returns None on failure.

    Extra switches make the same helper draw either side of the comparison view:
    ``show_true``/``show_pred`` pick which boxes appear, ``true_text`` adds the
    true value next to each green box, and ``grouped_text`` adds the grouped
    head text (already deduplicated by predict_image.group_predictions).
    """
    try:
        from PIL import Image, ImageDraw
        img = Image.open(image_path).convert("RGB")
    except Exception:
        return None
    draw = ImageDraw.Draw(img)
    w = max(2, img.width // 200)
    pi = _predict_image()

    def garment_of(name):
        if pi is not None and hasattr(pi, "resolve_garment"):
            try:
                found = pi.resolve_garment(str(name))
                if found in ("top", "bottom"):
                    return found.title() + " "
            except Exception:
                pass
        return ""

    if show_true:
        for name, box in gts:
            draw.rectangle(box, outline="#22a559", width=w)
            if true_text:
                text = garment_of(name) + str(name).replace("_", " ").title()
                draw.text((box[0] + 2, box[1] + 1), text, fill="#167a43")
    if show_pred:
        for name, conf, box in preds[:25]:
            draw.rectangle(box, outline="#f08c00", width=w)
            label = f"{garment_of(name)}{name.rsplit('_', 1)[-1]} {conf:.0%}"
            draw.text((box[0] + 2, box[1] + 1), label, fill="#f08c00")
    if grouped_text:
        lines = [str(line).strip() for line in str(grouped_text).splitlines()
                 if str(line).strip()][:8]
        if lines:
            line_h, pad = 14, 4
            top = max(0, img.height - (len(lines) * line_h + 2 * pad))
            draw.rectangle((0, top, img.width, img.height), fill="white")
            for n, line in enumerate(lines):
                draw.text((pad + 2, top + pad + n * line_h), line[:70], fill="#222")
    scale = max_w / img.width
    return img.resize((max_w, max(1, int(img.height * scale))))


def find_image(dataset: Path, split: str, name: str) -> Path | None:
    for folder in (Path(dataset) / "images" / split, Path(dataset) / split):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Side-by-side results view (pure helpers first, Tk builder below)
# ---------------------------------------------------------------------------
def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _active_names(entry) -> set[str] | None:
    """Class names this model actually knows (None = no restriction available)."""
    entry = entry if isinstance(entry, dict) else {}
    raw = entry.get("active_classes")
    active = raw.get("names") if isinstance(raw, dict) else raw
    if not isinstance(active, (list, tuple, set)):
        active = (entry.get("result") or {}).get("classes")
    if not isinstance(active, (list, tuple, set)):
        return None
    names = {str(n) for n in active if str(n).strip()}
    return names or None


def _active_head_values(entry) -> tuple[set[str], set[str]] | None:
    """(heads, values) from a categories config, if one was used by tester."""
    raw = entry.get("active_classes") if isinstance(entry, dict) else None
    heads = raw.get("trained_heads") if isinstance(raw, dict) else None
    if not isinstance(heads, dict) or not heads:
        return None
    head_names, values = set(), set()
    for head, info in heads.items():
        head_names.add(str(head).lower())
        if isinstance(info, dict):
            for value in (info.get("values") or []):
                values.add(str(value).lower().replace("_", " "))
            for value in (info.get("counts") or {}):
                values.add(str(value).lower().replace("_", " "))
    return head_names, values


def _filter_counts(counts, active) -> dict:
    """Drop counts for values the model does not know."""
    counts = counts if isinstance(counts, dict) else {}
    if not active:
        return dict(counts)
    return {str(k): v for k, v in counts.items() if str(k) in active}


def _filter_boxes(boxes, active) -> list:
    """Drop (name, ...)/dict boxes for values the model does not know."""
    out = []
    for box in (boxes or []):
        if isinstance(box, dict):
            name = box.get("label") or box.get("name") or box.get("cls") or box.get("class")
        elif isinstance(box, (list, tuple)) and box:
            name = box[0]
        else:
            continue
        if name is None or not str(name).strip():
            continue
        if active and str(name) not in active:
            continue
        out.append(box)
    return out


def _counts_from_record(gts, preds) -> tuple[dict, dict, dict]:
    """Bag-of-labels matched/missed/extra counts for a photo with no CSV row."""
    true_names = {str(name) for name, _box in (gts or [])}
    pred_names = Counter(str(pred[0]) for pred in (preds or []) if pred)
    matched = {name: 1 for name in true_names if pred_names.get(name, 0)}
    missed = {name: 1 for name in true_names if not pred_names.get(name, 0)}
    extra = {name: count for name, count in pred_names.items() if name not in true_names}
    return matched, missed, extra


def _score_from_record(gts, preds) -> float:
    matched, _missed, _extra = _counts_from_record(gts, preds)
    true_count = len({str(name) for name, _box in (gts or [])})
    return len(matched) / max(1, true_count) if true_count else 0.0


def _grouped_from_preds(preds, entry=None) -> str:
    """Grouped predictions with an explicit Top/Bottom prefix where known."""
    counts = Counter(str(pred[0]) for pred in (preds or []) if pred)
    if not counts:
        return ""
    pi = _predict_image()
    active = _active_names(entry) or set()
    categories = {"classes": sorted(active)} if active else None
    lines = []
    for name, count in sorted(counts.items()):
        text = name.replace("_", " ")
        garment = None
        if pi is not None and hasattr(pi, "resolve_garment"):
            try:
                resolved = pi.resolve_garment(name, categories=categories)
                if resolved in ("top", "bottom"):
                    garment = resolved
            except Exception:
                pass
        if garment:
            parts = name.strip().lower().replace("-", "_").split("_")
            if parts and parts[0] in ("top", "bottom"):
                parts = parts[1:]
            head = parts[0] if len(parts) > 1 else ""
            value = "_".join(parts[1:]) if head else name
            try:
                head_label = str(pi._group_label(garment, head))
            except Exception:
                head_label = f"{garment.title()} {head.replace('_', ' ').title()}" if head \
                    else garment.title()
            text = f"{head_label}: {value.replace('_', ' ')}"
        lines.append(f"{text} x{count}")
    return "\n".join(lines)


def _example_title(score: float) -> str:
    if score >= 0.999:
        return "All labels right"
    if score >= 0.70:
        return "Mostly right"
    if score <= 0.001:
        return "Needs work"
    return "Partly right"


def comparison_examples(entry: dict | None, viz: dict | None, k: int | None = None,
                        *, worst_first: bool = True) -> list[dict]:
    """Every photo with a prediction, plus any label-only-only photos.

    One entry per image (no k limit by default), each with true boxes, predicted
    boxes, the grouped head text and the counts used by :func:`right_wrong_lines`.
    Ordered worst first by default; ``worst_first=False`` shows the best first.
    ``k`` is an optional cap kept for callers that want a short list.
    """
    entry = entry if isinstance(entry, dict) else {}
    viz = viz if isinstance(viz, dict) else {}
    active = _active_names(entry)
    det = {d["image"]: d for d in (viz.get("det_records") or [])
           if isinstance(d, dict) and d.get("image")}
    per_image = {r["image"]: r for r in ((entry.get("label_only") or {}).get("per_image") or [])
                 if isinstance(r, dict) and r.get("image")}
    names = list(det)
    names += [name for name in per_image if name not in det]

    out = []
    for name in names:
        record = det.get(name) or {}
        row = per_image.get(name) or {}
        gts = _filter_boxes(record.get("gts"), active)
        preds = _filter_boxes(record.get("preds"), active)
        matched = _filter_counts(row.get("matched_counts"), active)
        missed = _filter_counts(row.get("missed_counts"), active)
        extra = _filter_counts(row.get("extra_counts"), active)
        if not (matched or missed or extra):
            matched, missed, extra = _counts_from_record(gts, preds)
        true_counts = _filter_counts(row.get("true_counts"), active)
        score = _as_float(row.get("score"), _score_from_record(gts, preds))
        out.append({
            "title": _example_title(score), "image": name, "score": score,
            "gts": gts, "preds": preds,
            "note": f"{sum(matched.values())} right, {sum(missed.values())} missed, "
                    f"{sum(extra.values())} extra",
            "matched_counts": matched, "missed_counts": missed, "extra_counts": extra,
            "true_counts": true_counts,
            "active_classes": entry.get("active_classes")
            or (sorted(active) if active else []),
            "grouped": _grouped_from_preds(preds, entry) if active
            else (row.get("grouped") or _grouped_from_preds(preds, entry)),
        })
    out.sort(key=lambda ex: ex["score"], reverse=not worst_first)
    return out[:max(0, int(k))] if k is not None else out


def _label_words(name) -> str:
    return str(name or "?").replace("_", " ").capitalize()


def right_wrong_lines(ex: dict | None, limit: int | None = 10) -> list[str]:
    """Compact 'right / wrong' lines from one photo's match counts and confidences."""
    ex = ex if isinstance(ex, dict) else {}
    raw_active = ex.get("active_classes")
    active = ({str(n) for n in raw_active}
              if isinstance(raw_active, (list, tuple, set)) and raw_active else None)
    if isinstance(raw_active, dict):
        active = _active_names(ex)
    hv = _active_head_values(ex)
    allowed_values = hv[1] if hv else None

    def value_ok(name):
        if not allowed_values:
            return True
        value = str(name).lower().replace("-", "_").rsplit("_", 1)[-1].replace("_", " ")
        return value in allowed_values

    def label_words(name):
        text = _label_words(name)
        pi = _predict_image()
        if pi is not None and hasattr(pi, "resolve_garment"):
            try:
                found = pi.resolve_garment(
                    name, categories={"classes": sorted(active)} if active else None)
                if found in ("top", "bottom"):
                    return f"{found.title()} {text}"
            except Exception:
                pass
        return text

    matched = _filter_counts(ex.get("matched_counts"), active)
    extra = _filter_counts(ex.get("extra_counts"), active)
    missed = _filter_counts(ex.get("missed_counts"), active)
    conf: dict[str, float] = {}
    for pred in (ex.get("preds") or []):
        try:
            name, value = str(pred[0]), float(pred[1])
        except (IndexError, TypeError, ValueError):
            continue
        if active and name not in active:
            continue
        if not value_ok(name):
            continue
        conf[name] = max(conf.get(name, 0.0), value)
    lines = []
    for name in sorted(conf, key=lambda n: -conf[n]):
        if name in matched:
            lines.append(f"{label_words(name)} {conf[name]:.0%} ✓ right")
        elif name in extra:
            lines.append(f"{label_words(name)} {conf[name]:.0%} ✗ extra/wrong")
        if limit is not None and len(lines) >= limit:
            return lines
    for name in missed:
        if not value_ok(name):
            continue
        lines.append(f"{label_words(name)} ✗ missed")
        if limit is not None and len(lines) >= limit:
            break
    return lines


_PREDICT_MODULE = None


def _predict_image():
    """Lazily load predict_image for its shared head-grouping rules (or None)."""
    global _PREDICT_MODULE
    if _PREDICT_MODULE is None:
        pi = None
        try:
            from train.test_models import predict_image as pi
        except Exception:
            try:
                import importlib.util
                path = Path(__file__).resolve().parent / "predict_image.py"
                spec = importlib.util.spec_from_file_location("_raja_predict_image", path)
                if spec is not None and spec.loader is not None:
                    pi = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(pi)
            except Exception:
                pi = None
        _PREDICT_MODULE = pi
    return _PREDICT_MODULE


def _bar_name(head: str, value: str) -> str:
    head, value = str(head or "").strip(), str(value or "").strip()
    if head and value:
        return f"{head}: {value}"
    return value or head or "other"


def _prediction_dicts(preds) -> list[dict]:
    """Normalise (name, conf, box) tuples / dicts into predict_image inputs."""
    out = []
    for pred in (preds or []):
        if isinstance(pred, dict):
            name = (pred.get("label") or pred.get("name") or pred.get("cls")
                    or pred.get("class"))
            conf = pred.get("confidence", pred.get("conf", 0.0))
        elif isinstance(pred, (list, tuple)) and pred:
            name = pred[0]
            conf = pred[1] if len(pred) > 1 else 0.0
        else:
            continue
        if name is None or not str(name).strip():
            continue
        out.append({"label": str(name), "confidence": _as_float(conf)})
    return out


def _fallback_pred_groups(preds: list[dict]) -> dict[str, dict]:
    """Minimal stand-in for group_predictions if predict_image is unavailable."""
    single = {"neck", "length", "button", "fit", "sleeve",
              "sleeve_left", "sleeve_right"}
    best: dict[tuple, dict] = {}
    for pred in preds:
        parts = str(pred["label"]).lower().replace("-", "_").split("_")
        if parts and parts[0] in ("top", "bottom"):
            parts = parts[1:]
        head = parts[0] if len(parts) > 1 else None
        value = "_".join(parts[1:]) if head else (parts[0] if parts else "")
        display = _BAR_VALUE_DISPLAY.get(value, value.replace("_", " ")) or str(pred["label"])
        key = (head, value)
        item = {"head": head, "value": value, "display_value": display,
                "confidence": pred["confidence"], "label": pred["label"]}
        if key not in best or item["confidence"] > best[key]["confidence"]:
            best[key] = item
    groups: dict[str, dict] = {}
    for (head, _value), item in best.items():
        label = str(head).replace("_", " ").title() if head else "Other"
        group = groups.setdefault(label, {"label": label, "head": head, "values": []})
        group["values"].append(item)
    for group in groups.values():
        group["values"].sort(key=lambda i: (-i["confidence"], i["value"]))
        if group.get("head") in single:
            group["values"] = group["values"][:1]
    return groups


def build_bars(entry: dict | None) -> tuple[list[dict], list[dict]]:
    """Pure helper: one photo -> (true_rows, model_rows) for the bar panel.

    Every row is a dict with ``name`` (head: value), ``value`` (0..1 bar length),
    ``text`` (percentage / count) and ``colour`` (green truth, orange model).
    Only parts this model knows are included when active classes are available;
    repeated pattern values are collapsed by predict_image's grouping rules.
    Missing or malformed data is handled without raising.
    """
    entry = entry if isinstance(entry, dict) else {}
    active = _active_names(entry)
    hv = _active_head_values(entry)
    allowed_heads, allowed_values = hv if hv else (None, None)
    pi = _predict_image()
    categories = {"classes": sorted(active)} if active else None

    # ---- human labels: true_counts (or the gts names), active parts only ----
    counts: dict[str, int] = {}
    raw_counts = entry.get("true_counts")
    if isinstance(raw_counts, dict):
        for name, count in raw_counts.items():
            if name is None or (active and str(name) not in active):
                continue
            try:
                number = int(count)
            except (TypeError, ValueError):
                number = 1
            if number > 0:
                counts[str(name)] = counts.get(str(name), 0) + number
    if not counts:
        for gt in _filter_boxes(entry.get("gts"), active):
            if isinstance(gt, dict):
                name = gt.get("label") or gt.get("name") or gt.get("cls")
            else:
                name = gt[0]
            if name is not None:
                counts[str(name)] = counts.get(str(name), 0) + 1

    true_agg: dict[tuple[str, str], int] = {}
    for name, count in counts.items():
        head, display, raw_head = "", str(name), None
        if pi is not None:
            try:
                garment, raw_head, raw_value = pi._parse_head_class(name)
                if garment not in ("top", "bottom") and hasattr(pi, "resolve_garment"):
                    try:
                        resolved = pi.resolve_garment(name, categories=categories)
                        if resolved in ("top", "bottom"):
                            garment = resolved
                    except Exception:
                        pass
                head = str(pi._group_label(garment, raw_head))
                display = str(pi._display_value(raw_value) or raw_value or name)
            except Exception:
                head, display = "", str(name)
        else:
            parts = str(name).lower().replace("-", "_").split("_")
            if parts and parts[0] in ("top", "bottom"):
                parts = parts[1:]
            raw_head = parts[0] if len(parts) > 1 else None
            raw_value = "_".join(parts[1:]) if raw_head else (parts[0] if parts else "")
            head = str(raw_head).replace("_", " ").title() if raw_head else ""
            display = _BAR_VALUE_DISPLAY.get(raw_value, raw_value.replace("_", " ")) or str(name)
        if allowed_heads and str(raw_head or "").lower() not in allowed_heads:
            continue
        if allowed_values and display.lower() not in allowed_values:
            continue
        key = (head, display)
        true_agg[key] = true_agg.get(key, 0) + count
    total = sum(true_agg.values())
    true_rows = []
    for (head, display), count in sorted(
            true_agg.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
        share = count / total if total else 0.0
        true_rows.append({
            "name": _bar_name(head, display), "value": share,
            "text": f"{share:.0%} ({count})", "colour": BAR_TRUE,
        })

    # ---- model view: grouped + deduplicated by predict_image's rules --------
    detections = _prediction_dicts(_filter_boxes(entry.get("preds"), active))
    groups: dict[str, dict] = {}
    if detections:
        if pi is not None:
            try:
                groups = pi.group_predictions(detections) or {}
            except Exception:
                groups = _fallback_pred_groups(detections)
        else:
            groups = _fallback_pred_groups(detections)
    model_rows = []
    for label, group in groups.items():
        if allowed_heads and str(group.get("head") or "").lower() not in allowed_heads:
            continue
        for item in (group.get("values") or []):
            conf = _as_float(item.get("confidence"))
            display = str(item.get("display_value") or item.get("value") or "-")
            if allowed_values and display.lower() not in allowed_values:
                continue
            model_rows.append({
                "name": _bar_name(str(label), display), "value": conf,
                "text": f"{conf:.0%}", "colour": BAR_MODEL,
            })
    model_rows.sort(key=lambda row: (-row["value"], row["name"]))
    return true_rows, model_rows


def _fill_bar_section(tk, frame, rows, empty_text, max_rows: int = 14) -> int:
    """Draw horizontal Canvas bars into ``frame``; returns the bars drawn."""
    try:
        children = list(frame.winfo_children())
    except Exception:
        children = []
    for child in children:
        try:
            child.destroy()
        except Exception:
            pass
    rows = [row for row in (rows or []) if isinstance(row, dict)]
    if not rows:
        tk.Label(frame, text=empty_text, bg=CARD, fg=GREY,
                 font=("Segoe UI", 9)).pack(anchor="w")
        return 0
    peak = max(float(row.get("value") or 0.0) for row in rows) or 1.0
    width, height = 190, 13
    shown = rows[:max_rows]
    for row in shown:
        line = tk.Frame(frame, bg=CARD)
        line.pack(fill="x", pady=1)
        tk.Label(line, text=str(row.get("name", "?")), bg=CARD, fg="#222",
                 width=24, anchor="w", font=("Segoe UI", 9)).pack(side="left")
        canvas = tk.Canvas(line, width=width, height=height, bg="#e6eaf0",
                           highlightthickness=0)
        canvas.pack(side="left", padx=(4, 4))
        frac = max(0.0, min(1.0, _as_float(row.get("value")) / peak))
        canvas.create_rectangle(0, 0, width * frac, height,
                                fill=str(row.get("colour") or BAR_MODEL), width=0)
        tk.Label(line, text=str(row.get("text", "")), bg=CARD, fg=GREY,
                 width=10, anchor="w", font=("Segoe UI", 9)).pack(side="left")
    if len(rows) > max_rows:
        tk.Label(frame, text=f"+ {len(rows) - max_rows} more", bg=CARD, fg=GREY,
                 font=("Segoe UI", 8)).pack(anchor="w")
    return len(shown)


def build_results_window(tk, ttk, parent, entry, viz=None, examples=None, keep=None):
    """Open a new window comparing the labelled photo with the model's view.

    Left: TRUE boxes in green with their label text. Right: PREDICTED boxes in
    orange with confidences and the grouped head text. Between the photos and
    the right/wrong list: green "What we labelled" and orange "What the model
    saw" bars, refreshed on every navigation change. Only parts this model
    actually knows are shown.

    Images are only opened from the dataset split folder for display; nothing
    is copied or saved. Does not call mainloop, so it can be tested headlessly.
    Returns the Toplevel (or None if Tk could not create it).
    """
    entry = entry if isinstance(entry, dict) else {}
    viz = viz if isinstance(viz, dict) else {}
    keep = keep if isinstance(keep, list) else []
    exs = [dict(ex) for ex in (examples if examples is not None
                               else comparison_examples(entry, viz))]
    dataset = viz.get("dataset") or (entry.get("result") or {}).get("dataset")
    split = viz.get("split") or (entry.get("result") or {}).get("split_used") or "test"

    try:
        win = tk.Toplevel(parent)
    except Exception:
        return None
    win.title("See the results - " + str(entry.get("model", "model")))
    try:
        win.configure(bg=BG)
        win.geometry("1080x720")
        win.minsize(700, 420)
    except Exception:
        pass

    tk.Label(win, bg=BG, fg="#222", font=("Segoe UI", 13, "bold"),
             text=f"{entry.get('model', 'model')} - {split} photos").pack(
        anchor="w", padx=12, pady=(10, 2))
    tk.Label(win, bg=BG, fg=GREY, font=("Segoe UI", 9),
             text="Left = labelled picture (green = true). "
                  "Right = what the model drew (orange = its guess + confidence).").pack(
        anchor="w", padx=12)
    if entry.get("label_only_mode"):
        tk.Label(win, bg=BG, fg=WEAK, font=("Segoe UI", 9, "bold"),
                 text=LABEL_ONLY_NOTE + " Boxes are only for looking - they were not scored."
                 ).pack(anchor="w", padx=12)

    nav = tk.Frame(win, bg=BG)
    nav.pack(fill="x", padx=12, pady=6)
    counter = tk.Label(nav, bg=BG, fg="#222", font=("Segoe UI", 10, "bold"), text="")
    counter.pack(side="left")
    state = {"i": 0, "photos": [], "worst_first": True}
    order = list(exs)  # comparison_examples() is worst-first by default

    def visible() -> list[dict]:
        return order if state["worst_first"] else list(reversed(order))

    content = ttk.Panedwindow(win, orient="vertical")
    content.pack(fill="both", expand=True, padx=12, pady=(0, 6))
    pics = tk.Frame(content, bg=BG)
    photo_split = ttk.Panedwindow(pics, orient="horizontal")
    photo_split.pack(fill="both", expand=True)
    left_col = tk.Frame(pics, bg=CARD, highlightbackground=LINE, highlightthickness=1,
                        padx=6, pady=6)
    right_col = tk.Frame(pics, bg=CARD, highlightbackground=LINE, highlightthickness=1,
                         padx=6, pady=6)
    photo_split.add(left_col, weight=1)
    photo_split.add(right_col, weight=1)
    tk.Label(left_col, text="Labelled picture (truth)", bg=CARD, fg=GOOD,
             font=("Segoe UI", 10, "bold")).pack(anchor="w")
    tk.Label(right_col, text="Model's view (predictions)", bg=CARD, fg="#f08c00",
             font=("Segoe UI", 10, "bold")).pack(anchor="w")
    left_img = tk.Label(left_col, bg=CARD, text="")
    right_img = tk.Label(right_col, bg=CARD, text="")
    left_img.pack(anchor="w")
    right_img.pack(anchor="w")
    grouped_lbl = tk.Label(right_col, bg=CARD, fg="#222", justify="left", text="")
    grouped_lbl.pack(anchor="w", pady=(4, 0))

    # Bars: what the human labelled vs what the model actually saw.
    bars_box = tk.Frame(content, bg=CARD, highlightbackground=LINE, highlightthickness=1,
                        padx=8, pady=6)
    bar_split = ttk.Panedwindow(bars_box, orient="horizontal")
    bar_split.pack(fill="both", expand=True)
    true_col = tk.Frame(bar_split, bg=CARD)
    model_col = tk.Frame(bar_split, bg=CARD)
    bar_split.add(true_col, weight=1)
    bar_split.add(model_col, weight=1)
    tk.Label(true_col, text="What we labelled", bg=CARD, fg=GOOD,
             font=("Segoe UI", 10, "bold")).pack(anchor="w")
    tk.Label(model_col, text="What the model saw", bg=CARD, fg=BAR_MODEL,
             font=("Segoe UI", 10, "bold")).pack(anchor="w")

    def scrollable_rows(parent):
        canvas = tk.Canvas(parent, bg=CARD, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        rows = tk.Frame(canvas, bg=CARD)
        window = canvas.create_window((0, 0), window=rows, anchor="nw")
        rows.bind("<Configure>", lambda _event: canvas.configure(
            scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(
            window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return rows

    true_rows_box = scrollable_rows(true_col)
    model_rows_box = scrollable_rows(model_col)
    per_image = {r.get("image"): r
                 for r in ((entry.get("label_only") or {}).get("per_image") or [])
                 if isinstance(r, dict)}

    def refresh_bars(ex):
        true_rows, model_rows = build_bars(ex)
        _fill_bar_section(tk, true_rows_box, true_rows, "no labels on this photo",
                          max_rows=len(true_rows))
        _fill_bar_section(tk, model_rows_box, model_rows, "model saw nothing",
                          max_rows=len(model_rows))

    verdicts = tk.Frame(content, bg=CARD, highlightbackground=LINE, highlightthickness=1,
                        padx=8, pady=8)
    summary = tk.Text(verdicts, height=5, wrap="word", bg=CARD, fg="#222",
                      font=("Segoe UI", 10), relief="flat", borderwidth=0,
                      padx=2, pady=2)
    summary_scroll = ttk.Scrollbar(verdicts, orient="vertical", command=summary.yview)
    summary.configure(yscrollcommand=summary_scroll.set, state="disabled")
    summary.pack(side="left", fill="both", expand=True)
    summary_scroll.pack(side="right", fill="y")
    note_lbl = tk.Label(verdicts, bg=CARD, fg=GREY, font=("Segoe UI", 9),
                        justify="left", anchor="w", text="")
    note_lbl.pack(fill="x", pady=(4, 0))

    content.add(pics, weight=4)
    content.add(bars_box, weight=2)
    content.add(verdicts, weight=1)

    def set_summary(text):
        summary.configure(state="normal")
        summary.delete("1.0", "end")
        summary.insert("1.0", text)
        summary.configure(state="disabled")

    def show():
        state["photos"] = []
        photos = visible()
        if not photos:
            counter.configure(text="No images available")
            left_img.configure(image="", text="No labelled picture available")
            right_img.configure(image="", text="No model view available")
            grouped_lbl.configure(text="")
            set_summary("No example images in this payload.")
            note_lbl.configure(text="")
            refresh_bars({})
            for btn in (prev, next, worst_btn, best_btn):
                btn.configure(state="disabled")
            order_btn.configure(state="disabled", text="Sort: worst first")
            return
        i = max(0, min(state["i"], len(photos) - 1))
        state["i"] = i
        ex = photos[i]
        counter.configure(text=f"Photo {i + 1} of {len(photos)}: {ex.get('image', '?')}")
        # Merge the per_image true counts (label-only photos have no gts) and
        # refresh the bars for THIS photo on every navigation/sort change.
        bar_ex = dict(ex)
        row = per_image.get(ex.get("image")) or {}
        if row.get("true_counts") is not None:
            bar_ex["true_counts"] = row["true_counts"]
        refresh_bars(bar_ex)
        prev.configure(state="normal" if i > 0 else "disabled")
        next.configure(state="normal" if i < len(photos) - 1 else "disabled")
        order_btn.configure(text="Sort: best first" if state["worst_first"] else "Sort: worst first")
        path = find_image(dataset, split, ex.get("image", "")) if dataset else None
        if path is None:
            left_img.configure(image="", text="Image not found in dataset folder")
            right_img.configure(image="", text="Image not found in dataset folder")
            grouped_lbl.configure(text="")
        else:
            try:
                from PIL import ImageTk
                left = render_example(path, ex.get("gts") or [], [], max_w=440,
                                      show_true=True, show_pred=False, true_text=True)
                right = render_example(path, [], ex.get("preds") or [], max_w=440,
                                       show_true=False, show_pred=True,
                                       grouped_text=ex.get("grouped") or "")
                if left is None or right is None:
                    raise ValueError("could not open the image")
                p1, p2 = ImageTk.PhotoImage(left), ImageTk.PhotoImage(right)
                state["photos"] = [p1, p2]
                keep.extend([p1, p2])
                left_img.configure(image=p1, text="")
                right_img.configure(image=p2, text="")
                left_img.image, right_img.image = p1, p2
            except Exception as exc:
                left_img.configure(image="", text=f"Could not draw: {' '.join(str(exc).split())[:60]}")
                right_img.configure(image="", text="Could not draw image")
        grouped_lbl.configure(text="Grouped heads: " + (ex.get("grouped") or "none"))
        grouped_lbl.configure(wraplength=max(100, right_col.winfo_width() - 24))
        lines = right_wrong_lines(ex, limit=None)
        set_summary("\n".join(lines) if lines else "No labels to compare.")
        note_lbl.configure(text=f"{ex.get('title', '')} {_as_float(ex.get('score')):.0%} "
                                f"{ex.get('note', '')}".strip())

    def move(step):
        state["i"] = max(0, min(len(visible()) - 1, state["i"] + step))
        show()

    def jump(which):
        photos = visible()
        if not photos:
            return
        chooser = min if which == "worst" else max
        state["i"] = chooser(range(len(photos)), key=lambda n: _as_float(photos[n].get("score")))
        show()

    def toggle_order():
        state["worst_first"] = not state["worst_first"]
        state["i"] = 0
        show()

    prev = ttk.Button(nav, text="Previous", command=lambda: move(-1))
    next = ttk.Button(nav, text="Next", command=lambda: move(1))
    worst_btn = ttk.Button(nav, text="Worst", command=lambda: jump("worst"))
    best_btn = ttk.Button(nav, text="Best", command=lambda: jump("best"))
    order_btn = ttk.Button(nav, text="Sort: best first", command=toggle_order)
    for button in (prev, next, worst_btn, best_btn, order_btn):
        button.pack(side="left", padx=(0, 6))
    ttk.Button(nav, text="Close", command=win.destroy).pack(side="right")
    right_col.bind("<Configure>", lambda event: grouped_lbl.configure(
        wraplength=max(100, event.width - 24)))
    verdicts.bind("<Configure>", lambda event: note_lbl.configure(
        wraplength=max(100, event.width - 24)))
    show()
    return win


# ---------------------------------------------------------------------------
# Tk drawing
# ---------------------------------------------------------------------------
def _bar(tk, parent, frac, target, colour, width=150, height=20):
    c = tk.Canvas(parent, width=width, height=height, bg="#e6eaf0",
                  highlightthickness=0)
    frac = max(0.0, min(1.0, float(frac or 0.0)))
    c.create_rectangle(0, 0, width * frac, height, fill=colour, width=0)
    if target is not None:
        x = width * target
        c.create_line(x, 0, x, height, fill="#222", dash=(2, 2))
    c.create_text(6, height / 2, text=pct(frac), anchor="w", fill="white" if frac > 0.18 else "#222",
                  font=("Segoe UI", 9, "bold"))
    return c


def _section(tk, ttk, parent, title, sub=None):
    ttk.Label(parent, text=title, font=("Segoe UI", 12, "bold"), background=BG).pack(
        anchor="w", pady=(16, 0))
    if sub:
        ttk.Label(parent, text=sub, foreground=GREY, background=BG,
                  wraplength=860, justify="left").pack(anchor="w", pady=(0, 4))


def _scrollable(tk, ttk, parent):
    canvas = tk.Canvas(parent, bg=BG, highlightthickness=0)
    bar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
    inner = tk.Frame(canvas, bg=BG)
    inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=inner, anchor="nw")
    canvas.configure(yscrollcommand=bar.set)
    canvas.pack(side="left", fill="both", expand=True)
    bar.pack(side="right", fill="y")
    canvas.bind("<Enter>", lambda _e: canvas.bind_all(
        "<MouseWheel>", lambda ev: canvas.yview_scroll(int(-ev.delta / 120) or (-1 if ev.delta > 0 else 1), "units")))
    canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
    return inner


def _model_page(tk, ttk, parent, view, examples, dataset, keep, graph_paths=()):
    page = tk.Frame(parent, bg=BG)
    body = _scrollable(tk, ttk, page)
    body.configure(padx=16, pady=8)

    # 1. verdict banner
    colour = verdict_colour(view["verdict"])
    banner = tk.Frame(body, bg=colour, padx=14, pady=10)
    banner.pack(fill="x", pady=(4, 0))
    tk.Label(banner, text=view["verdict_plain"] or view["verdict"], bg=colour, fg="white",
             font=("Segoe UI", 15, "bold")).pack(anchor="w")
    tk.Label(banner, text=view["why"], bg=colour, fg="white", wraplength=840,
             justify="left", font=("Segoe UI", 10)).pack(anchor="w")
    if view.get("label_only_mode"):
        tk.Label(body, bg=BG, fg=WEAK, font=("Segoe UI", 10, "bold"),
                 text=LABEL_ONLY_NOTE).pack(anchor="w", pady=(6, 0))
        tk.Label(body, bg=BG, fg=GREY, font=("Segoe UI", 9), text=(
            f"Checked {view['images']} '{view['split']}' photos, "
            f"{view['true_boxes']} true labels ({view['found_boxes']} named right). "
            "Only names were scored.")).pack(anchor="w")
    else:
        tk.Label(body, bg=BG, fg=GREY, font=("Segoe UI", 9), text=(
            f"Tested on {view['images']} '{view['split']}' photos, {view['true_boxes']} true parts "
            f"({view['found_boxes']} were found). Technical verdict: {view['verdict']}")).pack(anchor="w")

    # 2. score cards
    _section(tk, ttk, body, "Scores on new photos", "Higher is better. Colour shows how it compares with your target.")
    grid = tk.Frame(body, bg=BG)
    grid.pack(fill="x")
    for i, (name, value, extra) in enumerate(view["cards"]):
        word, col = rate(value, view["min_acc"])
        card = tk.Frame(grid, bg=CARD, highlightbackground=LINE, highlightthickness=1, padx=10, pady=8)
        card.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="nsew")
        grid.columnconfigure(i % 3, weight=1)
        tk.Label(card, text=name, bg=CARD, fg=GREY, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(card, text=pct(value), bg=CARD, fg=col, font=("Segoe UI", 22, "bold")).pack(anchor="w")
        tk.Label(card, text=word, bg=CARD, fg=col, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(card, text=KPI_HELP.get(name, ""), bg=CARD, fg=GREY, wraplength=240,
                 justify="left", font=("Segoe UI", 9)).pack(anchor="w")
        if extra:
            tk.Label(card, text=extra, bg=CARD, fg=GREY, font=("Segoe UI", 8)).pack(anchor="w")

    if view.get("label_only_mode"):
        # Label-only: one bar per head - the share of photos whose NAME was right.
        _section(tk, ttk, body, "Each part of the garment (weakest first)",
                 f"Only the name counts. Dashed line = your {view['min_acc']:.0%} target; "
                 "where the box was does not matter here.")
        table = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1, padx=8, pady=6)
        table.pack(fill="x")
        for c, text in enumerate(("Part", "Names right", "Photos", "Predicted", "Right / Total")):
            tk.Label(table, text=text, bg=CARD, fg=GREY,
                     font=("Segoe UI", 9, "bold")).grid(row=0, column=c, padx=6, sticky="w")
        for r, row in enumerate(view["label_head_rows"], start=1):
            tk.Label(table, text=row.get("label") or row["head"].replace("_", " "), bg=CARD,
                     anchor="w", width=16,
                     font=("Segoe UI", 10, "bold")).grid(row=r, column=0, padx=6, pady=3, sticky="w")
            _bar(tk, table, row["accuracy"], view["min_acc"],
                 rate(row["accuracy"], view["min_acc"])[1]).grid(row=r, column=1, padx=6, pady=3)
            tk.Label(table, text=str(row["support"]), bg=CARD, fg=GREY).grid(row=r, column=2, padx=6)
            tk.Label(table, text=str(row["predicted_count"]), bg=CARD, fg=GREY).grid(row=r, column=3, padx=6)
            mark = "below target" if row["below"] else "on target"
            tk.Label(table, text=f"{row['tp']}/{row['support']} - {mark}", bg=CARD,
                     fg=WEAK if row["below"] else GOOD, font=("Segoe UI", 9, "bold")).grid(
                row=r, column=4, padx=6, sticky="w")
    else:
        # 3. practice vs new
        if view["train_map"] is not None and view["gap"] is not None:
            _section(tk, ttk, body, "Practice photos vs new photos",
                     "If the new-photo bar is much shorter, the model memorised its practice photos.")
            box = tk.Frame(body, bg=BG)
            box.pack(fill="x")
            for r, (label, val, col) in enumerate((("Practice (train)", view["train_map"], "#4c78a8"),
                                                    ("New photos", view["new_map"], rate(view["new_map"], view["min_acc"])[1]))):
                tk.Label(box, text=label, bg=BG, width=18, anchor="w").grid(row=r, column=0, pady=2)
                _bar(tk, box, val, view["min_acc"], col, width=420).grid(row=r, column=1, pady=2)
            gap = float(view["gap"])
            tk.Label(box, bg=BG, fg=WEAK if gap > 0.15 else GOOD, font=("Segoe UI", 10, "bold"),
                     text=f"Gap: {gap * 100:+.0f} points ({'too big' if gap > 0.15 else 'acceptable'}; warning above 15)").grid(
                row=2, column=1, sticky="w", pady=(2, 0))

        # 4. per-head bars
        _section(tk, ttk, body, "Each part of the garment (weakest first)",
                 f"Dashed line = your {view['min_acc']:.0%} target. 'Both right' is the one that matters most.")
        table = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1, padx=8, pady=6)
        table.pack(fill="x")
        for c, text in enumerate(("Part", "Found the spot", "Named it right", "Both right", "Photos", "Problem")):
            tk.Label(table, text=text, bg=CARD, fg=GREY, font=("Segoe UI", 9, "bold")).grid(row=0, column=c, padx=6, sticky="w")
        problem_col = {"OK": GOOD, "BOX": WEAK, "LABEL": OKAY, "NOT ENOUGH DATA": WEAK}
        for r, h in enumerate(view["heads"], start=1):
            tk.Label(table, text=h.get("label") or h["head"].replace("_", " "), bg=CARD,
                     anchor="w", width=16,
                     font=("Segoe UI", 10, "bold")).grid(row=r, column=0, padx=6, pady=3, sticky="w")
            for c, key in enumerate(("found", "named", "both"), start=1):
                _bar(tk, table, h[key], view["min_acc"], rate(h[key], view["min_acc"])[1]).grid(row=r, column=c, padx=6, pady=3)
            tk.Label(table, text=str(h["n"]), bg=CARD, fg=GREY).grid(row=r, column=4, padx=6)
            tk.Label(table, text=h["problem"].title(), bg=CARD, fg=problem_col.get(h["problem"], GREY),
                     font=("Segoe UI", 9, "bold")).grid(row=r, column=5, padx=6, sticky="w")
        for h in view["heads"]:
            if h["attention"] and h["why"]:
                tk.Label(body, bg=BG, fg=GREY, wraplength=860, justify="left", anchor="w",
                         text=f"- {h['head'].replace('_', ' ')}: {h['why']}").pack(anchor="w")

    if view.get("classification_rows"):
        _section(tk, ttk, body, "Per-head accuracy and macro-F1",
                 "Only labelled head targets are scored; N/A is included when a photo is marked done.")
        table = tk.Frame(body, bg=CARD, highlightbackground=LINE,
                         highlightthickness=1, padx=8, pady=6)
        table.pack(fill="x")
        for column, title in enumerate(("Head", "Accuracy", "Macro-F1", "Labels")):
            tk.Label(table, text=title, bg=CARD, fg=GREY,
                     font=("Segoe UI", 9, "bold")).grid(
                row=0, column=column, padx=6, sticky="w")
        for row_index, row in enumerate(view["classification_rows"], start=1):
            tk.Label(table, text=row["label"], bg=CARD, anchor="w").grid(
                row=row_index, column=0, padx=6, pady=2, sticky="w")
            tk.Label(table, text=pct(row["accuracy"]), bg=CARD).grid(
                row=row_index, column=1, padx=6)
            tk.Label(table, text=pct(row["macro_f1"]), bg=CARD).grid(
                row=row_index, column=2, padx=6)
            tk.Label(table, text=str(row["support"]), bg=CARD, fg=GREY).grid(
                row=row_index, column=3, padx=6)
        for row in view.get("classification_groups") or []:
            tk.Label(
                body, bg=BG, fg=GREY, anchor="w",
                text=(f"{row['dimension']} — {row['name']}: "
                      f"accuracy {pct(row['accuracy'])}, macro-F1 "
                      f"{pct(row['macro_f1'])}, labels {row['support']}"),
            ).pack(anchor="w")

    # 5. examples
    if examples:
        _section(tk, ttk, body, "Example photos",
                 "Green box = where the part really is. Orange box = what the model drew (with its guess and confidence).")
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x")
        for ex in examples:
            path = find_image(dataset, view["split"], ex["image"]) if dataset else None
            img = render_example(path, ex["gts"], ex["preds"]) if path else None
            if img is None:
                continue
            try:
                from PIL import ImageTk
                photo = ImageTk.PhotoImage(img)
            except Exception:
                break
            keep.append(photo)
            cell = tk.Frame(row, bg=CARD, highlightbackground=LINE, highlightthickness=1, padx=6, pady=6)
            cell.pack(side="left", padx=4, anchor="n")
            tk.Label(cell, image=photo, bg=CARD).pack()
            col = rate(ex["score"], view["min_acc"])[1]
            tk.Label(cell, text=f"{ex['title']} - {ex['score']:.0%}", bg=CARD, fg=col,
                     font=("Segoe UI", 10, "bold")).pack(anchor="w")
            tk.Label(cell, text=ex["note"], bg=CARD, fg=GREY, font=("Segoe UI", 9)).pack(anchor="w")
            tk.Label(cell, text=ex["image"][:34], bg=CARD, fg=GREY, font=("Segoe UI", 8)).pack(anchor="w")

    # 5b. saved graphs (same pictures that are kept in the run folder)
    if graph_paths:
        _section(tk, ttk, body, "Graphs",
                 "These are also saved in this model's run folder (graphs/).")
        gframe = tk.Frame(body, bg=BG)
        gframe.pack(fill="x")
        for n, gp in enumerate(graph_paths):
            try:
                from PIL import Image, ImageTk
                gimg = Image.open(gp)
                gimg = gimg.resize((440, max(1, int(gimg.height * 440 / gimg.width))))
                gphoto = ImageTk.PhotoImage(gimg)
            except Exception:
                continue
            keep.append(gphoto)
            cell = tk.Frame(gframe, bg=CARD, highlightbackground=LINE, highlightthickness=1, padx=4, pady=4)
            cell.grid(row=n // 2, column=n % 2, padx=4, pady=4, sticky="n")
            tk.Label(cell, image=gphoto, bg=CARD).pack()
            tk.Label(cell, text=Path(gp).stem.replace("_", " "), bg=CARD, fg=GREY,
                     font=("Segoe UI", 8)).pack()

    # 6. actions
    _section(tk, ttk, body, "What to do next")
    for i, action in enumerate(view["actions"], start=1):
        tk.Label(body, text=f"{i}. {action}", bg=BG, wraplength=860, justify="left",
                 anchor="w", font=("Segoe UI", 10)).pack(anchor="w", pady=1)

    # 7. seen + glossary
    _section(tk, ttk, body, "What the model saw")
    tk.Label(body, text=view["seen"], bg=BG, fg=GREY, wraplength=860, justify="left").pack(anchor="w")
    _section(tk, ttk, body, "How to read this")
    for term, meaning in GLOSSARY:
        tk.Label(body, text=f"{term}: {meaning}", bg=BG, fg=GREY, wraplength=860,
                 justify="left", anchor="w", font=("Segoe UI", 9)).pack(anchor="w")
    for w in view["warnings"]:
        tk.Label(body, text=f"Note: {w}", bg=BG, fg=OKAY, wraplength=860, justify="left").pack(anchor="w")
    return page


def open_path(path) -> None:
    """Open a folder or file with the system viewer (best effort)."""
    import os
    import subprocess
    import sys
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(path))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    except Exception:
        pass


def show_result_window(payload: dict, report_md: Path, viz: dict | None = None,
                       images: bool = True, open_report=None, folders: dict | None = None) -> bool:
    """Open the window. Returns False when Tk is unavailable (caller falls back)."""
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception:
        return False
    keep: list = []  # keep PhotoImage references alive
    try:
        root.title("Tester result")
        root.geometry("1000x780")
        root.minsize(720, 500)
        root.configure(bg=BG)
        try:
            ttk.Style(root).theme_use("clam")
        except Exception:
            pass
        ttk.Label(root, text="Tester result - plain words, full workings in report.md",
                  font=("Segoe UI", 14, "bold"), background=BG).pack(anchor="w", padx=16, pady=(12, 4))
        if payload.get("label_only_mode") or any(
                isinstance(e, dict) and e.get("label_only_mode")
                for e in (payload.get("models") or [])):
            ttk.Label(root, text=LABEL_ONLY_NOTE + " Photos may be shown, but no box "
                      "position entered any score.", foreground=WEAK, background=BG,
                      font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=16)
        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, padx=12, pady=4)
        folders = folders or {}
        payload = payload or {}
        tab_models: list[str] = []
        tab_data: dict[str, tuple] = {}  # model name -> (entry, model viz)
        for entry in payload.get("models") or []:
            if not isinstance(entry, dict) or entry.get("status") == "failed" \
                    or not entry.get("result"):
                continue
            view = build_model_view(entry)
            tab_models.append(view["model"])
            gdir = Path(folders[view["model"]]) / "graphs" if view["model"] in folders else None
            gpaths = sorted(gdir.glob("*.png")) if gdir and gdir.is_dir() else []
            model_viz = (viz or {}).get(entry.get("model")) or None
            tab_data[view["model"]] = (entry, model_viz)
            examples = pick_examples(entry, model_viz) if images else []
            dataset = model_viz.get("dataset") if model_viz else None
            notebook.add(_model_page(tk, ttk, notebook, view, examples, dataset, keep, gpaths),
                         text=f" {view['model']} ")
        for failure in payload.get("failures") or []:
            failure = failure if isinstance(failure, dict) else {}
            tab = tk.Frame(notebook, bg=BG, padx=16, pady=16)
            tk.Label(tab, bg=BG, fg=WEAK, wraplength=840, justify="left",
                     text=f"{failure.get('model', '?')} could not be tested "
                          f"({failure.get('stage', '?')}): {failure.get('error', '?')}").pack(anchor="w")
            notebook.add(tab, text=f" {failure.get('model', '?')} (failed) ")
        footer = ttk.Frame(root, padding=(16, 6, 16, 12))
        footer.pack(fill="x")

        def current_entry():
            try:
                return tab_data.get(tab_models[notebook.index("current")], (None, None))
            except Exception:
                return None, None

        def open_results():
            entry, model_viz = current_entry()
            if entry is None:
                return
            try:
                build_results_window(tk, ttk, root, entry, model_viz, keep=keep)
            except Exception:
                pass  # a broken comparison must never close the main window

        ttk.Button(footer, text="See the results", command=open_results).pack(side="right", padx=8)
        ttk.Button(footer, text="Close", command=root.destroy).pack(side="right")

        def current_folder():
            try:
                return folders.get(tab_models[notebook.index("current")])
            except Exception:
                return None
        if folders:
            ttk.Button(footer, text="Open this model's run folder",
                       command=lambda: current_folder() and open_path(current_folder())).pack(side="right", padx=8)

            def open_graphs():
                folder = current_folder()
                if folder:
                    open_path(Path(folder) / "graphs")

            ttk.Button(footer, text="Open graphs folder", command=open_graphs).pack(
                side="right", padx=8)
            if folders.get("__compare__"):
                ttk.Button(footer, text="Open compare folder",
                           command=lambda: open_path(folders["__compare__"])).pack(side="right")
        if open_report is not None:
            ttk.Button(footer, text="Open full report",
                       command=lambda: open_report(report_md)).pack(side="right", padx=8)
        root.bind("<Escape>", lambda _e: root.destroy())
        root.mainloop()
        return True
    except Exception:
        try:
            root.destroy()
        except Exception:
            pass
        return False