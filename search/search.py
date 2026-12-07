#!/usr/bin/env python3
"""
Find clothes in your local database that match a reference photo.

Database layout
---------------
    search/database/
        images/
            tops/      <- top images (+ optional .json labels)
            bottoms/   <- bottom images (+ optional .json labels)

Legacy layout (still supported as a fallback)
---------------------------------------------
    search/database/
        top/
        bottom/

How ranking works
-----------------
1. Run the selected model(s) on the reference image -> raw class names, plain
   value tags, grouped annotation heads and inferred garments.
2. For each indexed image, use its sidecar .json attributes when present,
   otherwise run the same models; dominant colours are always detected.
3. Score = 0.75 * label overlap + 0.25 * colour similarity.
4. Build outfits: top-only, bottom-only, or best top + best bottom pairs.

Usage
-----
    python search.py                                   # opens the GUI
    python search.py path/to/reference.jpg
    python search.py path/to/reference.jpg --db database --top 8
    python search.py path/to/reference.jpg --weights ../train/runs/neck_type/weights/best.pt
    python search.py path/to/reference.jpg --all --cls top
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # schema/YAML are optional at import time
    yaml = None

try:  # works both as `python search.py` and as `import search.search`
    from .color_detect import dominant_colors
except (ImportError, ValueError):
    from color_detect import dominant_colors

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "train"
DEFAULT_DB = ROOT / "database"
SCHEMA = ROOT.parent / "annotate" / "labeling_config" / "schema.yaml"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLI_FLAGS = {
    "--db", "--weights", "--all", "--top", "--conf", "--cls",
    "--scan-db", "--no-show", "-h", "--help",
}


# ── multi class-name mapping ───────────────────────────────────────

def _schema_regions() -> dict[str, list[str]]:
    """Regions from annotate/labeling_config/schema.yaml (empty if unavailable)."""
    if yaml is None:
        return {}
    try:
        data = yaml.safe_load(SCHEMA.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    regions = {}
    for garment, names in (data.get("regions") or {}).items():
        names = [str(n) for n in (names or [])]
        if names:
            regions[str(garment)] = names
    return regions


def load_region_prefixes() -> list[str]:
    """
    Known prefixes from schema.yaml regions, longest first.

    Both bare regions (neck, pattern, sleeve_left) and object-qualified
    variants (top_neck, bottom_fit) are included, so a multi class name like
    bottom_fit_skinny loses 'bottom_fit' rather than just 'fit'.
    """
    prefixes: set[str] = set()
    for obj, regions in _schema_regions().items():
        for region in regions:
            prefixes.add(region)
            prefixes.add(f"{obj}_{region}")
    return sorted(prefixes, key=len, reverse=True)


def versioned_region_prefixes() -> list[str]:
    """Extra prefixes recorded by the versioned trainer (config/meta json).

    schema.yaml stays the source of truth, but a newer checkpoint may add a
    region that is only listed in its meta.json. Including those regions keeps
    '<region>_<value>' class names from versioned models mapped to plain values.
    """
    prefixes: set[str] = set()
    multi = TRAIN / "multi-models"

    def add_regions(regions):
        for region in regions or []:
            region = str(region)
            prefixes.add(region)
            for obj in ("top", "bottom"):
                prefixes.add(f"{obj}_{region}")

    for name in ("config.json", "latest.json"):
        try:
            data = json.loads((multi / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        add_regions(data.get("regions"))
        pointer = data.get("latest") or data.get("version")
        if isinstance(pointer, dict):
            pointer = pointer.get("latest") or pointer.get("version")
        if isinstance(pointer, str) and pointer.startswith("model_v"):
            try:
                meta = json.loads((multi / f"{pointer}.meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(meta, dict):
                add_regions(meta.get("regions"))
    return sorted(prefixes, key=len, reverse=True)


REGION_PREFIXES = sorted(set(load_region_prefixes()) | set(versioned_region_prefixes()),
                         key=len, reverse=True)

# Heads whose garment is unambiguous from the class-name prefix alone.
_HEAD_GARMENTS = {
    "top_length": "top",
    "bottom_length": "bottom",
    "bottom_fit": "bottom",
    "neck_type": "top",
    "neck_crew": "top",
    "sleeve_length": "top",
    "sleeve_left": "top",
    "sleeve_right": "top",
    "sleeve": "top",
    "neck": "top",
    "button": "top",
    "fit": "bottom",
}
_ORDERED_HEAD_GARMENTS = sorted(_HEAD_GARMENTS, key=len, reverse=True)


def value_tag(name) -> str:
    """Map '<region>_<value>' multi class names to the plain attribute value.

    Works for the legacy multi model and for versioned model_vN checkpoints:
    e.g. neck_crew -> crew, bottom_fit_skinny -> skinny, sleeve_left_long -> long.
    Individual models already emit plain values (crew, long, skinny, ...) and
    are returned unchanged. Max-confidence-per-tag is handled by callers.
    """
    text = str(name)
    for prefix in REGION_PREFIXES:
        if text.startswith(prefix + "_"):
            return text[len(prefix) + 1:] or text
    return text


# ── garment inference ──────────────────────────────────────────────

def _normal_name(name) -> str:
    return str(name or "").strip().lower().replace("-", "_")


def _category_garments(categories) -> dict[str, str]:
    """Flatten a model categories config into {category_name: garment}."""
    result: dict[str, str] = {}
    if not categories:
        return result

    if isinstance(categories, dict):
        # Direct mapping, e.g. {"neck_crew": "top"}.
        for key, value in categories.items():
            if isinstance(value, str) and _normal_name(value) in ("top", "bottom"):
                result[str(key)] = _normal_name(value)
        classes = categories.get("classes") or categories.get("names") or []
        heads = (categories.get("trained_heads") or categories.get("categories")
                 or categories.get("heads") or {})
    elif isinstance(categories, (list, tuple, set)):
        classes, heads = list(categories), {}
    else:
        return result

    for entry in classes:
        if isinstance(entry, dict):
            cat = (entry.get("name") or entry.get("label") or entry.get("cls")
                   or entry.get("class"))
            garment = entry.get("garment") or entry.get("object")
            if cat and _normal_name(garment) in ("top", "bottom"):
                result[str(cat)] = _normal_name(garment)
            elif cat:
                found = infer_garment(cat)  # categories=None -> no recursion
                if found:
                    result[str(cat)] = found
        elif isinstance(entry, str):
            found = infer_garment(entry)
            if found:
                result[entry] = found

    if isinstance(heads, dict):
        head_items = heads.items()
    elif isinstance(heads, (list, tuple, set)):
        head_items = [(h, None) for h in heads]
    else:
        head_items = []
    for head, meta in head_items:
        garment = None
        if isinstance(meta, dict):
            garment = meta.get("garment") or meta.get("object")
        if _normal_name(garment) not in ("top", "bottom"):
            garment = infer_garment(head)
        if garment:
            result[str(head)] = garment
    return result


def infer_garment(name, categories=None) -> str | None:
    """Infer 'top'/'bottom' from a class name and optional model categories.

    Checks, in order: explicit top_/bottom_ prefixes, a categories config
    (classes / trained_heads from the trainer), well-known single-choice heads,
    and finally schema regions that belong to exactly one garment. Returns
    None when the garment cannot be determined (e.g. a bare value 'crew').
    """
    text = _normal_name(name)
    if not text:
        return None
    if text in ("top", "bottom"):
        return text
    if text.startswith("top_"):
        return "top"
    if text.startswith("bottom_"):
        return "bottom"

    for category, garment in _category_garments(categories).items():
        key = _normal_name(category)
        if key and (text == key or text.startswith(key + "_")):
            if garment in ("top", "bottom"):
                return garment

    for head in _ORDERED_HEAD_GARMENTS:
        if text == head or text.startswith(head + "_"):
            return _HEAD_GARMENTS[head]

    parents: dict[str, set[str]] = {}
    for garment, regions in _schema_regions().items():
        for region in regions:
            parents.setdefault(str(region), set()).add(str(garment))
    for region in sorted(parents, key=len, reverse=True):
        if text == region or text.startswith(region + "_"):
            owners = parents[region]
            if len(owners) == 1:
                return next(iter(owners))
            return None  # longest matching region is ambiguous (length/pattern)
    return None


# ── shared, public garment resolution ───────────────────────────────

def _detection_name(detection_or_name) -> str:
    """Best class/label name from a detection dict or a plain string."""
    if isinstance(detection_or_name, str):
        return detection_or_name
    if isinstance(detection_or_name, dict):
        for key in ("name", "raw", "cls", "label", "tag", "class"):
            value = detection_or_name.get(key)
            if value:
                return str(value)
    return ""


def _prefix_garment(name) -> str | None:
    """top/bottom only from an explicit name prefix - never guess."""
    text = _normal_name(name)
    if not text:
        return None
    if text in ("top", "bottom"):
        return text
    if text.startswith("top_"):
        return "top"
    if text.startswith("bottom_"):
        return "bottom"
    base = text.rstrip("/\\")
    if base in ("top", "tops"):
        return "top"
    if base in ("bottom", "bottoms"):
        return "bottom"
    return None


def _sidecar_garment(sidecar) -> str | None:
    """Find an explicit top/bottom in annotation sidecar objects/cls/region."""
    if not sidecar:
        return None
    if isinstance(sidecar, (list, tuple)):
        for item in sidecar:
            found = _sidecar_garment(item)
            if found:
                return found
        return None
    if not isinstance(sidecar, dict):
        return None
    objects = sidecar.get("objects")
    if isinstance(objects, (list, tuple)):
        for obj in objects:
            found = _sidecar_garment(obj)
            if found:
                return found
    for key in ("cls", "class", "garment", "object", "region", "label", "name"):
        value = sidecar.get(key)
        if not isinstance(value, (str, int, float)):
            continue
        text = _normal_name(value)
        if text in ("top", "bottom"):
            return text
        found = _prefix_garment(text)
        if found:
            return found
    return None


def _category_garment(name, categories) -> str | None:
    """Garment from a model categories config (classes / trained heads)."""
    mapping = _category_garments(categories)
    if not mapping:
        return None
    text = _normal_name(name)
    for category, garment in mapping.items():
        key = _normal_name(category)
        if key and (text == key or text.startswith(key + "_")):
            return garment
    return None


def resolve_garment(detection_or_name, sidecar=None, categories=None) -> str:
    """Resolve 'top' | 'bottom' | 'unknown' for a detection or class name.

    Priority: annotation sidecar ``cls`` / ``region`` first, then explicit
    ``top_`` / ``bottom_`` name prefixes, then the model categories config,
    then the existing schema/head inference.  Nothing is invented: when no
    source decides the garment the result is ``"unknown"`` (shown as
    "Unknown garment").
    """
    found = _sidecar_garment(sidecar)
    if found:
        return found
    if isinstance(detection_or_name, dict):
        for key in ("garment", "object"):
            found = _normal_name(detection_or_name.get(key))
            if found in ("top", "bottom"):
                return found
    name = _detection_name(detection_or_name)
    found = _prefix_garment(name)
    if found:
        return found
    found = _category_garment(name, categories)
    if found in ("top", "bottom"):
        return found
    found = infer_garment(name, categories)
    return found if found in ("top", "bottom") else "unknown"


def garment_display(garment) -> str:
    """Display label for a garment: Top / Bottom / Unknown garment."""
    return {"top": "Top", "bottom": "Bottom"}.get(
        _normal_name(garment), "Unknown garment")


def _category_classes(categories=None) -> list[str]:
    data = load_model_categories() if categories is None else categories
    if isinstance(data, dict):
        return list(data.get("classes") or data.get("names") or [])
    if isinstance(data, (list, tuple, set)):
        return list(data)
    return []


def tag_garment_map(categories=None) -> dict[str, str]:
    """Plain value tag -> garment, derived from model classes/categories.

    Used to keep explicit Top/Bottom labels even when search tags were already
    stripped to plain values (e.g. ``crew`` from ``neck_crew``).
    """
    mapping: dict[str, str] = {}
    for name in _category_classes(categories):
        garment = resolve_garment(name, categories=None)
        if garment in ("top", "bottom"):
            mapping[value_tag(name)] = garment
    return mapping


def tag_class_map(categories=None) -> dict[str, str]:
    """Plain value tag -> full class name (so head labels survive stripping)."""
    mapping: dict[str, str] = {}
    for name in _category_classes(categories):
        mapping.setdefault(value_tag(name), name)
    return mapping


def load_model_categories() -> dict:
    """Merge all *.categories.json files produced by the trainer."""
    classes: set[str] = set()
    heads: dict[str, dict] = {}
    seen_paths: set[Path] = set()
    paths = sorted((TRAIN / "multi-models").glob("*.categories.json"))
    paths += sorted(TRAIN.rglob("*.categories.json"))
    for path in paths:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        classes.update(str(c) for c in (data.get("classes") or []))
        for head, meta in (data.get("trained_heads") or {}).items():
            heads.setdefault(str(head), meta)
    return {"classes": sorted(classes), "trained_heads": heads}


def _unwrap_model(model):
    """Accept a bare model or a (task_name, model) pair."""
    if isinstance(model, (tuple, list)) and len(model) == 2 and hasattr(model[1], "predict"):
        return str(model[0]), model[1]
    return None, model


def _model_categories(models) -> dict:
    """Categories from config files plus the live models' class names."""
    data = load_model_categories()
    classes = set(data.get("classes") or [])
    for model in models or []:
        _, actual = _unwrap_model(model)
        names = getattr(actual, "names", None)
        if isinstance(names, dict):
            classes.update(str(v) for v in names.values())
        elif names:
            try:
                classes.update(str(v) for v in names)
            except TypeError:
                pass
    data["classes"] = sorted(classes)
    return data


# ── database loading ───────────────────────────────────────────────

def find_image_for_json(jp: Path) -> Path | None:
    for ext in IMG_EXT:
        for cand in (jp.with_suffix(ext), jp.with_suffix(ext.upper())):
            if cand.exists():
                return cand
    return None


def load_sidecar(image) -> dict | None:
    """Read the optional annotation sidecar next to an image (if it exists)."""
    try:
        path = Path(str(image)).with_suffix(".json")
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, TypeError, ValueError):
        pass
    return None


def tags_from_json(meta: dict) -> tuple[str | None, dict]:
    """Aggregate attrs from annotation JSON → (cls, tags)."""
    tags: dict[str, str] = {}
    cls = None
    for obj in meta.get("objects", []) or []:
        c = obj.get("cls")
        if c in ("top", "bottom"):
            cls = c
        for key, value in (obj.get("attrs") or {}).items():
            if value:
                tags[key] = str(value)
                tags[str(value)] = str(value)  # index by value for YOLO names
    return cls, tags


def _to_int(value) -> int:
    try:
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            return int(value[0])
        return int(value)
    except (TypeError, ValueError, IndexError):
        return 0


def _to_float(value) -> float:
    try:
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            return float(value[0])
        return float(value)
    except (TypeError, ValueError, IndexError):
        return 0.0


def _result_boxes(result) -> list[tuple[str, float, list[float]]]:
    """Extract (raw class name, confidence, xyxy) from one YOLO result."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    names = getattr(result, "names", None) or {}
    found = []
    for box in boxes:
        cls_id = _to_int(getattr(box, "cls", 0))
        try:
            raw = names[cls_id] if isinstance(names, dict) else names[cls_id]
        except (KeyError, IndexError, TypeError):
            raw = str(cls_id)
        conf = _to_float(getattr(box, "conf", 0.0))
        xyxy = getattr(box, "xyxy", None)
        coords: list[float] = []
        if xyxy is not None:
            try:
                first = xyxy[0]
                values = first.tolist() if hasattr(first, "tolist") else list(first)
                coords = [round(float(v), 1) for v in values]
            except (TypeError, ValueError, IndexError):
                coords = []
        found.append((str(raw), conf, coords))
    return found


def tags_from_models(models: list, image_path: Path, conf: float) -> dict:
    """Run models on an image; return flat set of value tags → confidence.

    Multi names such as neck_crew / bottom_fit_skinny are reduced to the plain
    value (crew / skinny) so they match JSON sidecar tags. The best confidence
    wins when several models predict the same value.
    """
    tags: dict[str, float] = {}
    for model in models or []:
        _, actual = _unwrap_model(model)
        results = actual.predict(str(image_path), conf=conf, verbose=False)
        for result in results:
            for raw_name, score, _box in _result_boxes(result):
                name = value_tag(raw_name)
                if name not in tags or score > tags[name]:
                    tags[name] = score
    return tags


def db_folders(db_path: Path) -> dict[str, Path | None]:
    """Resolve the folder used for each garment (new layout, then legacy)."""
    db = Path(db_path)
    candidates = {
        "top": [db / "images" / "tops", db / "images" / "top",
                db / "tops", db / "top"],
        "bottom": [db / "images" / "bottoms", db / "images" / "bottom",
                   db / "bottoms", db / "bottom"],
    }
    return {
        garment: next((folder for folder in paths if folder.is_dir()), None)
        for garment, paths in candidates.items()
    }


def load_database(db_path: Path, models: list | None, conf: float,
                  run_models_on_db: bool):
    """Load items from the new (images/tops, images/bottoms) or legacy folders.

    Each item:
      {path, garment, cls, tags: {label: score_or_1.0}, colors: [...]}
    `garment` is the reliable field; `cls` is kept for older callers.
    """
    items: list[dict] = []
    folders = db_folders(db_path)
    for garment, folder in folders.items():
        if folder is None:
            continue
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            jp = img.with_suffix(".json")
            cls = garment  # folder is the reliable fallback
            tags: dict = {}
            if jp.exists():
                try:
                    meta = json.loads(jp.read_text(encoding="utf-8"))
                    _, tags = tags_from_json(meta)
                    # An explicit sidecar cls/region wins over the folder name.
                    cls = resolve_garment(garment, sidecar=meta)
                except Exception:
                    pass
            # Fill / override with live model predictions if requested or no tags
            if models and (run_models_on_db or not tags):
                pred = tags_from_models(models, img, conf)
                for key, value in pred.items():
                    tags[key] = value
            # Normalize: presence tags for scoring (value names like crew, short)
            flat: dict[str, float] = {}
            for key, value in tags.items():
                flat[str(key)] = float(value) if isinstance(value, (int, float)) else 1.0
                if not isinstance(value, (int, float)) and str(value) not in flat:
                    flat[str(value)] = 1.0
            try:
                colors = dominant_colors(img, top_k=3)
            except Exception:
                colors = []
            items.append({
                "path": str(img.resolve()),
                "garment": cls,
                "cls": cls,
                "tags": flat,
                "colors": colors,
            })
    return items


# ── reference analysis ─────────────────────────────────────────────

def _grouping_function():
    """Import the shared head grouping helper only when it is needed."""
    sys.path.insert(0, str(TRAIN / "test_models"))
    from predict_image import group_predictions
    return group_predictions


def _simple_groups(predictions: list[dict]) -> dict[str, dict]:
    """Fallback grouping if predict_image cannot be imported."""
    grouped: dict[str, dict] = {}
    for pred in predictions:
        name = str(pred.get("label") or "")
        if not name:
            continue
        garment = pred.get("garment")
        label = f"{str(garment).title() + ' ' if garment else ''}{value_tag(name)}"
        entry = {
            "label": label, "head": value_tag(name), "garment": garment,
            "multi": True, "confidence": _to_float(pred.get("confidence", 0.0)),
            "values": [{
                "garment": garment, "head": value_tag(name), "value": value_tag(name),
                "display_value": value_tag(name), "confidence": _to_float(pred.get("confidence", 0.0)),
                "label": name,
            }],
        }
        prior = grouped.get(label)
        if prior is None or entry["confidence"] > prior["confidence"]:
            grouped[label] = entry
    return grouped


def summarize_reference(detections: list[dict], *, categories=None) -> dict[str, dict]:
    """Group detections by garment and annotation head.

    Returns the existing {"top": {...}, "bottom": {...}, "unknown": {...}}
    shape (each value maps "Top Neck" -> group dict) plus a plain
    ``garment_labels`` list such as ``["Top: Neck crew, Pattern plain"]``.
    """
    predictions = []
    for detection in detections or []:
        label = (detection.get("name") or detection.get("raw")
                 or detection.get("label") or detection.get("tag"))
        if not label:
            continue
        garment = resolve_garment(detection, categories=categories)
        predictions.append({
            "label": label,
            "confidence": detection.get("conf", detection.get("confidence", 0.0)),
            "garment": garment if garment in ("top", "bottom") else None,
            "task": detection.get("task"),
        })
    try:
        groups = _grouping_function()(predictions)
    except Exception:
        groups = _simple_groups(predictions)

    summary: dict[str, dict] = {"top": {}, "bottom": {}, "unknown": {}}
    for label, group in groups.items():
        garment = resolve_garment(group.get("garment") or label, categories=categories)
        key = garment if garment in ("top", "bottom") else "unknown"
        summary[key][label] = group

    # Plain, human-readable garment labels for CLI / GUI display.
    garment_labels: list[str] = []
    for key in ("top", "bottom", "unknown"):
        if not summary[key]:
            continue
        title = garment_display(key)
        parts = []
        for label, group in summary[key].items():
            head = label[len(title):].strip() if label.startswith(title) else label
            values = ", ".join(
                str(item.get("display_value") or item.get("value") or "").strip()
                for item in group.get("values", [])
            ).strip(", ")
            parts.append(f"{head} {values}".strip())
        garment_labels.append(f"{title}: {', '.join(parts)}")
    summary["garment_labels"] = garment_labels
    return summary


class ReferenceAnalysis(dict):
    """Reference analysis dict that also unpacks like the legacy (tags, boxes).

    `tags, boxes = detect_reference(...)` still works, while new callers can
    read analysis["tags"], ["detections"], ["groups"], ["summary"] and
    ["present_garments"].
    """

    def __iter__(self):
        yield self.get("tags", {})
        yield self.get("boxes", self.get("detections", []))

    @property
    def tags(self) -> dict:
        return self.get("tags", {})

    @property
    def detections(self) -> list[dict]:
        return self.get("detections", [])

    @property
    def groups(self) -> dict:
        return self.get("groups", {})

    @property
    def summary(self) -> dict:
        return self.get("summary", {})

    @property
    def present_garments(self) -> set[str]:
        return self.get("present_garments", set())

    @property
    def sidecar(self) -> dict | None:
        return self.get("sidecar")

    @property
    def garment_labels(self) -> list[str]:
        return self.get("summary", {}).get("garment_labels", [])


def detect_reference(models: list, image, conf: float, *, categories=None,
                     sidecar=None) -> ReferenceAnalysis:
    """Analyse a reference photo with the selected models.

    Returns tags, per-detection details (raw class name, plain value tag,
    confidence, box and inferred garment), grouped annotation heads and the
    set of garments seen on the photo. An annotation sidecar beside the photo
    (or passed explicitly) supplies the authoritative top/bottom label. The
    object is dict-like and also unpacks as `(tags, boxes)` for older callers.
    """
    cats = _model_categories(models) if categories is None else categories
    meta = sidecar if sidecar is not None else load_sidecar(image)
    tags: dict[str, float] = {}
    detections: list[dict] = []

    for model in models or []:
        task, actual = _unwrap_model(model)
        results = actual.predict(str(image), conf=conf, verbose=False)
        for result in results:
            for raw_name, score, coords in _result_boxes(result):
                tag = value_tag(raw_name)
                if tag not in tags or score > tags[tag]:
                    tags[tag] = score
                garment = resolve_garment(raw_name, sidecar=meta, categories=cats)
                detections.append({
                    "name": raw_name,
                    "raw": raw_name,
                    "cls": raw_name,
                    "tag": tag,
                    "value": tag,
                    "conf": score,
                    "confidence": score,
                    "xyxy": coords,
                    "box": coords,
                    "garment": garment,
                    "task": task,
                })

    predictions = [{
        "label": d["name"], "confidence": d["conf"],
        "garment": d["garment"], "task": d["task"],
    } for d in detections]
    try:
        groups = _grouping_function()(predictions)
    except Exception:
        groups = _simple_groups(predictions)

    raw_to_head = {}
    for label, group in groups.items():
        for entry in group.get("values", []):
            raw_to_head.setdefault(entry.get("label"), label)
    for detection in detections:
        detection["head"] = raw_to_head.get(detection["name"])

    summary = summarize_reference(detections, categories=cats)
    present = {
        d["garment"] for d in detections
        if d.get("garment") in ("top", "bottom")
    }
    # A labelled reference still tells us its garment even if no model box
    # was detected on it (e.g. a plain pattern-only photo).
    labelled = resolve_garment(image, sidecar=meta, categories=cats)
    if labelled in ("top", "bottom"):
        present.add(labelled)
    return ReferenceAnalysis(
        tags=tags,
        boxes=detections,
        detections=detections,
        groups=groups,
        summary=summary,
        present_garments=present,
        sidecar=meta,
    )


# ── scoring ────────────────────────────────────────────────────────

def color_similarity(c1, c2) -> float:
    if not c1 or not c2:
        return 0.0
    n1 = {c["name"]: c["pct"] for c in c1}
    n2 = {c["name"]: c["pct"] for c in c2}
    common = set(n1) & set(n2)
    if not common:
        return 0.0
    return sum(min(n1[n], n2[n]) for n in common)


def _item_garment(item: dict) -> str | None:
    garment = item.get("garment") or item.get("cls")
    return garment if garment in ("top", "bottom") else None


def rank_items(query_tags: dict, query_colors: list, items: list,
               garment_filter: str | None = None, *, cls_filter: str | None = None):
    """Score label overlap (0.75) + colour similarity (0.25).

    `garment_filter` checks the item's `garment` field, falling back to `cls`
    for older items. `cls_filter` is accepted as a legacy keyword alias.
    """
    query_labels = set(query_tags.keys())
    if not query_labels:
        return []

    wanted = garment_filter if garment_filter is not None else cls_filter
    max_labels = len(query_labels)
    scored = []
    for item in items or []:
        if wanted and _item_garment(item) != wanted:
            continue
        item_labels = set(item.get("tags") or {})
        matched = query_labels & item_labels
        match_count = len(matched)
        if match_count == 0:
            continue
        a_score = match_count / max_labels
        c_score = color_similarity(query_colors, item.get("colors") or [])
        score = 0.75 * a_score + 0.25 * c_score
        scored.append({
            "score": score,
            "match_count": match_count,
            "matched": sorted(matched),
            "a_score": a_score,
            "c_score": c_score,
            "item": item,
        })
    scored.sort(key=lambda row: (-row["match_count"], -row["score"]))
    return scored


def _single_result(row: dict, garment: str | None) -> dict:
    item = row["item"]
    actual = _item_garment(item) or garment or "unknown"
    return {
        "garments": {actual: item},
        "items": [item],
        "item": item,
        "top": item if actual == "top" else None,
        "bottom": item if actual == "bottom" else None,
        "score": row["score"],
        "match_count": row["match_count"],
        "matched": list(row["matched"]),
        "a_score": row.get("a_score", 0.0),
        "c_score": row.get("c_score", 0.0),
        "top_score": row["score"] if actual == "top" else 0.0,
        "bottom_score": row["score"] if actual == "bottom" else 0.0,
        "top_matched": list(row["matched"]) if actual == "top" else [],
        "bottom_matched": list(row["matched"]) if actual == "bottom" else [],
    }


def pair_rankings(tops: list[dict], bottoms: list[dict], n: int) -> list[dict]:
    """Pair rank-i tops with rank-i bottoms; top item always comes first."""
    count = min(len(tops or []), len(bottoms or []), max(0, int(n or 0)))
    results = []
    for top, bottom in zip((tops or [])[:count], (bottoms or [])[:count]):
        top_item, bottom_item = top["item"], bottom["item"]
        results.append({
            "garments": {"top": top_item, "bottom": bottom_item},
            "items": [top_item, bottom_item],  # shown top first
            "item": top_item,
            "top": top_item,
            "bottom": bottom_item,
            "score": (top["score"] + bottom["score"]) / 2.0,
            "match_count": top["match_count"] + bottom["match_count"],
            "matched": sorted(set(top["matched"]) | set(bottom["matched"])),
            "a_score": (top.get("a_score", 0.0) + bottom.get("a_score", 0.0)) / 2.0,
            "c_score": (top.get("c_score", 0.0) + bottom.get("c_score", 0.0)) / 2.0,
            "top_score": top["score"],
            "bottom_score": bottom["score"],
            "top_matched": list(top["matched"]),
            "bottom_matched": list(bottom["matched"]),
        })
    return results


def rank_outfits(query_tags: dict, query_colors: list, items: list,
                 present_garments, top_k: int = 10) -> list[dict]:
    """Rank garments and build up to `top_k` outfit results.

    * only top detected  -> ranked tops
    * only bottom        -> ranked bottoms
    * both               -> rank each separately, pair rank-i with rank-i
    * unknown (empty)    -> rank everything, grouped by available garment
    """
    try:
        limit = max(0, int(top_k))
    except (TypeError, ValueError):
        limit = 10
    if not query_tags or limit == 0:
        return []

    present = {
        str(g).lower() for g in (present_garments or [])
        if str(g).lower() in ("top", "bottom")
    }
    if present == {"top"}:
        rows = rank_items(query_tags, query_colors, items, "top")
        results = [_single_result(row, "top") for row in rows[:limit]]
    elif present == {"bottom"}:
        rows = rank_items(query_tags, query_colors, items, "bottom")
        results = [_single_result(row, "bottom") for row in rows[:limit]]
    elif present == {"top", "bottom"}:
        tops = rank_items(query_tags, query_colors, items, "top")
        bottoms = rank_items(query_tags, query_colors, items, "bottom")
        results = pair_rankings(tops, bottoms, limit)
    else:
        rows = rank_items(query_tags, query_colors, items, None)
        results = [
            _single_result(row, _item_garment(row["item"]))
            for row in rows[:limit]
        ]

    # Grouped labels the reference search actually "saw" (for GUI display).
    # Plain value tags (crew, skinny, ...) get their garment from the model's
    # own classes / categories so Top/Bottom stay explicit in the views.
    tag_garments = tag_garment_map()
    tag_classes = tag_class_map()
    seen = summarize_reference([
        {"name": tag_classes.get(tag, tag), "conf": conf,
         "garment": infer_garment(tag) or tag_garments.get(value_tag(tag))}
        for tag, conf in query_tags.items()
    ])
    seen_labels = [
        label for garment in ("top", "bottom", "unknown")
        for label in seen.get(garment, {})
    ]
    for rank, result in enumerate(results, 1):
        result["rank"] = rank
        result["seen"] = seen
        result["seen_labels"] = seen_labels
        labels = []
        for role, item in _result_items(result):
            resolved = resolve_garment(
                item.get("garment") or item.get("cls") or role or item.get("path"),
                sidecar=item.get("sidecar"),
            )
            labels.append(garment_display(resolved if resolved != "unknown" else role))
        result["garment_labels"] = labels
        result["garment_label_text"] = " + ".join(labels) if labels else garment_display("unknown")
    return results[:limit]


# ── weights / models ───────────────────────────────────────────────

def resolve_weights(cli_weights, use_all: bool = False):
    sys.path.insert(0, str(TRAIN / "test_models"))
    from select_models import find_all_weights, pick_models

    if cli_weights:
        return [Path(w) for w in cli_weights]
    if use_all:
        # Extended selector: individual models + legacy multi.pt + model_v*.pt.
        return find_all_weights()
    # The popup uses the same extended selector, so versioned models show up
    # with a "versioned multi: model_vN" label alongside individual ones.
    return pick_models(title="Select models for closet search") or []


# ── display ────────────────────────────────────────────────────────

def _result_items(row: dict) -> list[tuple[str | None, dict]]:
    """[(garment, item)] for an outfit row; top is always first."""
    garments = row.get("garments")
    if isinstance(garments, dict) and garments:
        ordered = [(g, garments[g]) for g in ("top", "bottom") if g in garments]
        ordered += [(g, item) for g, item in garments.items()
                    if g not in ("top", "bottom")]
        return ordered
    return [(_item_garment(row.get("item", {})), row["item"])] if row.get("item") else []


def show_results(ranked: list, top_n: int, query_tags: dict):
    print("\n" + "=" * 60)
    print("  SEARCH RESULTS")
    print("=" * 60)
    print(f"  Query labels : {', '.join(sorted(query_tags.keys())) or '(none)'}")
    if not ranked:
        print("\n  No matches. Add more images to database/images/tops and")
        print("  database/images/bottoms, or lower --conf, or check that the")
        print("  models detect labels on the reference.")
        print("=" * 60)
        return

    print(f"  Showing top {min(top_n, len(ranked))} of {len(ranked)} matches\n")
    for row in ranked[:top_n]:
        print(f"  #{row['rank']}  score={row['score']:.2f}  "
              f"labels_matched={row['match_count']}")
        for garment, item in _result_items(row):
            resolved = resolve_garment(
                item.get("garment") or item.get("cls") or garment or item.get("path"),
                sidecar=item.get("sidecar"),
            )
            label = garment_display(resolved if resolved != "unknown" else garment)
            matched = row.get(f"{garment}_matched") if garment else None
            matched_text = ", ".join(matched or row["matched"])
            print(f"      {label:15}: {item['path']}")
            print(f"      matched ({label}) : {matched_text}")
            colors = item.get("colors") or []
            if colors:
                print(f"      colors ({label}) : "
                      f"{', '.join(c['name'] for c in colors[:3])}")
        seen = row.get("seen_labels") or []
        if seen:
            print(f"      seen    : {', '.join(seen)}")
        print()
    print("=" * 60)


def try_open_images(ranked: list, top_n: int):
    """Optional OpenCV grid of top matches (outfit items, top first)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return

    tiles = []
    for row in ranked[:top_n]:
        for garment, item in _result_items(row):
            img = cv2.imread(item.get("path", ""))
            if img is None:
                continue
            img = cv2.resize(img, (200, 260))
            resolved = resolve_garment(
                item.get("garment") or item.get("cls") or garment or item.get("path"),
                sidecar=item.get("sidecar"),
            )
            label_name = garment_display(resolved if resolved != "unknown" else garment)
            label = f"{label_name}: {row['match_count']} labels"
            cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(img)
    if not tiles:
        return

    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid_rows = []
    for r in range(rows):
        grid_rows.append(np.hstack(tiles[r * cols:(r + 1) * cols]))
    grid = np.vstack(grid_rows)
    cv2.imshow("raja_fashion search – top matches", grid)
    print("Press any key in the results window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _launch_gui():
    """Open the GUI implemented in search_gui.py (same folder as search.py)."""
    try:
        from .search_gui import launch  # package import
    except (ImportError, ValueError):
        from search_gui import launch  # script import (sys.path has this dir)
    launch()


def has_cli_flags(argv: list[str] | None = None) -> bool:
    """True when any search-specific CLI flag was supplied."""
    argv = list(sys.argv[1:] if argv is None else argv)
    return any(arg.startswith("-") and arg.split("=", 1)[0] in CLI_FLAGS
               for arg in argv)


# ── main ───────────────────────────────────────────────────────────

def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Search a local fashion database for matching tops/bottoms "
                    "(no arguments opens the GUI)",
    )
    ap.add_argument("image", nargs="?", default=None, help="Reference fashion photo")
    ap.add_argument(
        "--db", default=None,
        help="Database root (default: search/database; contains images/tops & images/bottoms)",
    )
    ap.add_argument("--weights", nargs="+", default=None, help="One or more best.pt")
    ap.add_argument("--all", action="store_true", help="Use every trained model")
    ap.add_argument("--top", type=int, default=8, help="How many results to show")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--cls", choices=["top", "bottom"], default=None,
                    help="Only search that garment")
    ap.add_argument(
        "--scan-db", action="store_true",
        help="Also run models on database images (slower; use if DB has no JSON labels)",
    )
    ap.add_argument("--no-show", action="store_true", help="Text results only, no image window")
    args = ap.parse_args(argv)

    if args.image is None and not has_cli_flags(argv):
        _launch_gui()
        return

    img = Path(args.image or "")
    if not img.exists():
        sys.exit(f"Image not found: {img}")

    db = Path(args.db or DEFAULT_DB)
    folders = db_folders(db)
    if not any(folders.values()):
        print(f"Database folders not found under: {db}")
        print("Create:")
        print(f"  {db / 'images' / 'tops'}/")
        print(f"  {db / 'images' / 'bottoms'}/")
        print("(legacy top/ and bottom/ folders are also accepted)")
        print("Put clothing photos in those folders (optional matching .json labels).")
        (db / "images" / "tops").mkdir(parents=True, exist_ok=True)
        (db / "images" / "bottoms").mkdir(parents=True, exist_ok=True)
        sys.exit(1)

    from ultralytics import YOLO  # lazy: pure helpers/GUI do not need it

    weight_paths = [p for p in resolve_weights(args.weights, args.all) if Path(p).exists()]
    if not weight_paths:
        print("No trained weights found. Train models first, then re-run search.")
        sys.exit(1)

    print("Models:")
    models = []
    for weight in weight_paths:
        print(f"  {weight}")
        models.append(YOLO(str(weight)))

    print(f"\nReference: {img}")
    analysis = detect_reference(models, img, conf=args.conf)
    query_tags = analysis["tags"]
    query_colors = dominant_colors(img, top_k=3)

    print("Detected tags:", ", ".join(f"{k}({v:.2f})" for k, v in sorted(query_tags.items())) or "(none)")
    print("Detected garments:", ", ".join(
        garment_display(g) for g in sorted(analysis["present_garments"])) or "Unknown garment")
    print("Heads:", ", ".join(analysis["groups"].keys()) or "(none)")
    print("Garment summary:", "; ".join(analysis["garment_labels"]) or "Unknown garment")
    print("Colors:", ", ".join(c["name"] for c in query_colors) or "(none)")
    if not query_tags:
        print("\nNo labels detected on the reference image. Try lower --conf or different models.")
        sys.exit(1)

    print(f"\nScanning database: {db}")
    items = load_database(db, models if args.scan_db else None, args.conf, args.scan_db)
    # If DB images have no tags and user didn't pass --scan-db, auto-scan
    if items and all(not it["tags"] for it in items):
        print("Database items have no labels – running models on them (--scan-db).")
        items = load_database(db, models, args.conf, run_models_on_db=True)

    print(f"  items indexed: {len(items)}  "
          f"(top={sum(1 for i in items if _item_garment(i) == 'top')}, "
          f"bottom={sum(1 for i in items if _item_garment(i) == 'bottom')})")

    present = set(analysis["present_garments"])
    if args.cls:
        present = {args.cls}
    results = rank_outfits(query_tags, query_colors, items, present,
                           top_k=max(10, args.top))
    show_results(results, args.top, query_tags)

    if not args.no_show and results:
        try_open_images(results, args.top)


if __name__ == "__main__":
    main()
