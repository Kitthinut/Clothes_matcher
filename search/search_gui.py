#!/usr/bin/env python3
"""Tk pop-up flow for closet search (display-only).

Flow
----
1. ``launch()`` (called from search.py with no arguments) opens a small window:
   an "Upload reference image" button at the top-left, a model picker button,
   "Search closet" and "Cancel".
2. Analysis draws green boxes with grouped head labels on the reference photo;
   a side panel lists the plain grouped labels that will be searched.
3. Ranked outfits are shown one at a time: reference on the left, the current
   match on the right (top photo first, then bottom photo when both exist),
   plus rank / score / labels / colours and OK / Next / Previous buttons.
   "Show all 10" opens a read-only grid of the (up to) ten matches.

Everything here is *display only*: no image is ever written, and nothing
sensitive is logged. The pure helpers (``build_reference_view``,
``build_result_view``, ``navigation_state``) are intentionally free of Tk so
they can be unit-tested headlessly with fake detections/results.

Backend imports are lazy and defensive: search.py is loaded from this folder by
path, and the grouped-head helpers come from train/test_models/predict_image.py.
If Tk or a backend function is unavailable, the corresponding wrapper prints a
plain-text fallback instead of crashing.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_TEST_MODELS = ROOT.parent / "train" / "test_models"
DEFAULT_DB = ROOT / "database"
DEFAULT_CONF = 0.25
MAX_RESULTS = 10
BOX_COLOR = "green"  # reference detections are always drawn in green

_BACKEND_CACHE: dict[str, object] = {}
_GROUPING_CACHE: dict[str, object] = {}
_IMPORT_FAILURES = (ImportError, OSError, SyntaxError, AttributeError, ValueError, SystemExit)


# ── robust, lazy imports ─────────────────────────────────────────────────────


def _load_module_from_path(module_name: str, path: Path):
    """Import a .py file by path, with a clear error when it is missing/broken."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required module not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _fallback_group_predictions(predictions: list[dict]) -> dict[str, dict]:
    """Minimal stand-in used only when predict_image.py cannot be imported."""
    regions = {
        "top": ["length", "button", "neck", "pattern", "sleeve_left", "sleeve_right"],
        "bottom": ["length", "pattern", "fit"],
    }
    prefixes: list[tuple[str, str | None]] = []
    for garment, names in regions.items():
        for name in names:
            prefixes.append((f"{garment}_{name}", garment))
            prefixes.append((name, garment))
    prefixes.sort(key=lambda pair: len(pair[0]), reverse=True)
    single = {"neck", "length", "button", "fit", "sleeve", "sleeve_left", "sleeve_right"}
    titles = {
        "length": "Length", "button": "Button", "neck": "Neck", "pattern": "Pattern",
        "sleeve_left": "Sleeves L", "sleeve_right": "Sleeves R", "fit": "Fit",
    }
    best: dict[tuple, dict] = {}
    for prediction in predictions or []:
        if not isinstance(prediction, dict):
            continue
        raw = str(prediction.get("label") or "").strip().lower().replace("-", "_")
        if not raw:
            continue
        garment, head, value = None, None, raw
        for prefix, owner in prefixes:
            if raw == prefix:
                garment, head, value = owner, prefix.split("_")[-1], ""
                break
            if raw.startswith(prefix + "_"):
                garment, head, value = owner, prefix.split("_")[-1], raw[len(prefix) + 1:]
                break
        if head == "sleeve":
            head = "sleeve"
        try:
            conf = float(prediction.get("confidence") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        key = (garment, head, value)
        if key not in best or conf > best[key]["confidence"]:
            best[key] = {
                "garment": garment, "head": head, "value": value,
                "display_value": value.replace("_", " "), "confidence": conf,
                "label": raw,
            }
    by_head: dict[tuple, list[dict]] = {}
    for entry in best.values():
        by_head.setdefault((entry["garment"], entry["head"]), []).append(entry)
    groups: dict[str, dict] = {}
    for (garment, head), entries in by_head.items():
        entries.sort(key=lambda item: (-item["confidence"], item["value"]))
        multi = head not in single
        if not multi:
            entries = entries[:1]
        title = titles.get(head, str(head).replace("_", " ").title() if head else "Other")
        if head in ("sleeve_left", "sleeve_right"):
            label = title if garment in (None, "top") else f"{str(garment).title()} {title}"
        else:
            label = f"{str(garment).title()} {title}" if garment else title
        groups[label] = {
            "label": label, "head": head, "garment": garment, "multi": multi,
            "confidence": entries[0]["confidence"] if entries else 0.0,
            "values": entries,
        }
    return groups


def _fallback_format_grouped_heads(groups: dict[str, dict], *, show_confidence=True) -> str:
    lines = []
    for label, group in groups.items():
        parts = []
        for item in group.get("values", []):
            value = item.get("display_value") or item.get("value") or "-"
            parts.append(f"{value} ({item.get('confidence', 0.0):.0%})" if show_confidence else value)
        lines.append(f"{label}: {', '.join(parts) if parts else '-'}")
    return "; ".join(lines) if lines else "none"


def _grouping_functions():
    """Return (group_predictions, format_grouped_heads) from predict_image.py."""
    if "group" in _GROUPING_CACHE:
        return _GROUPING_CACHE["group"], _GROUPING_CACHE["format"]
    funcs = None
    try:
        if str(TRAIN_TEST_MODELS) not in sys.path:
            sys.path.insert(0, str(TRAIN_TEST_MODELS))
        from predict_image import format_grouped_heads, group_predictions  # type: ignore

        funcs = (group_predictions, format_grouped_heads)
    except _IMPORT_FAILURES:
        try:
            module = _load_module_from_path(
                "_raja_predict_grouping", TRAIN_TEST_MODELS / "predict_image.py"
            )
            funcs = (module.group_predictions, module.format_grouped_heads)
        except _IMPORT_FAILURES:
            # Last resort keeps the pure helpers testable without cv2 installed.
            funcs = (_fallback_group_predictions, _fallback_format_grouped_heads)
    _GROUPING_CACHE["group"], _GROUPING_CACHE["format"] = funcs
    return funcs


def _backend_module():
    """Lazily import search.py (the ranking backend) by file path."""
    if "backend" in _BACKEND_CACHE:
        return _BACKEND_CACHE["backend"]
    path = ROOT / "search.py"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # search.py does `from color_detect import ...`
    try:
        backend = _load_module_from_path("raja_fashion_search_backend", path)
    except _IMPORT_FAILURES as exc:
        raise RuntimeError(f"Cannot import search backend ({path}): {exc}") from exc
    _BACKEND_CACHE["backend"] = backend
    return backend


def _backend_function(name: str):
    backend = _backend_module()
    function = getattr(backend, name, None)
    if not callable(function):
        raise RuntimeError(
            f"search.py does not provide a callable '{name}'; "
            "update the search backend or call search.py directly."
        )
    return function


def _check_backend() -> None:
    """Fail early with one clear message when the backend contract is missing."""
    backend = _backend_module()
    required = ("detect_reference", "load_database", "resolve_weights", "value_tag")
    missing = [name for name in required if not callable(getattr(backend, name, None))]
    if not (callable(getattr(backend, "rank_outfits", None))
            or callable(getattr(backend, "rank_items", None))):
        missing.append("rank_outfits (or rank_items)")
    if missing:
        raise RuntimeError(
            "search.py is missing required function(s): " + ", ".join(missing)
        )


def _invoke(function, values: dict, aliases: dict | None = None, fallback_order=None):
    """Call a backend function using whichever parameter names it declares.

    This keeps the GUI working whether a backend uses ``top_n`` or ``top``,
    ``query_colors`` or ``colors``, etc. Positional-only functions are handled
    through ``fallback_order``.
    """
    aliases = aliases or {}
    signature = inspect.signature(function)
    params = signature.parameters
    kwargs: dict = {}
    used: set[str] = set()
    for key, value in values.items():
        for name in aliases.get(key, (key,)):
            param = params.get(name)
            if param is None or name in used:
                continue
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY):
                kwargs[name] = value
                used.add(name)
                break
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        for key, value in values.items():
            if key not in used:
                kwargs[key] = value
    try:
        signature.bind(**kwargs)
    except TypeError:
        if fallback_order:
            return function(*[values[key] for key in fallback_order if key in values])
        raise
    return function(**kwargs)


# ── pure helpers (no Tk, no YOLO needed) ─────────────────────────────────────


def _as_float(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number else 0.0


def _normalise_detections(detections) -> list[dict]:
    """Accept detect_reference boxes and predict_image detections alike."""
    rows = []
    for detection in detections or []:
        if not isinstance(detection, dict):
            continue
        name = (detection.get("name") or detection.get("cls")
                or detection.get("label") or detection.get("class")
                or detection.get("tag"))
        if not name:
            continue
        rows.append({
            "label": str(name),
            "confidence": _as_float(detection.get("conf", detection.get("confidence", 0.0))),
            "task": detection.get("task"),
            "garment": detection.get("garment") or detection.get("object"),
            "xyxy": detection.get("xyxy") or detection.get("box") or detection.get("bbox"),
        })
    return rows


def _box_label(row: dict, groups: dict[str, dict]) -> str:
    """Grouped head label for one detection box (e.g. 'Top Neck: crew')."""
    for label, group in groups.items():
        for item in group.get("values", []):
            if item.get("label") == row["label"] or item.get("value") == row["label"]:
                value = item.get("display_value") or item.get("value") or "-"
                return f"{label}: {value}"
    return "Detection"


def _resolve_garment(value, categories=None) -> str:
    """Top / Bottom / unknown via search.py's resolver, with a local fallback."""
    try:
        resolved = _backend_function("resolve_garment")(value, categories=categories)
        if resolved in ("top", "bottom", "unknown"):
            return resolved
    except Exception:
        pass
    if isinstance(value, dict):
        for key in ("garment", "object"):
            text = str(value.get(key) or "").strip().lower().replace("-", "_")
            if text in ("top", "bottom"):
                return text
        name = (value.get("name") or value.get("cls") or value.get("label")
                or value.get("tag") or "")
    else:
        name = value
    text = str(name or "").strip().lower().replace("-", "_")
    if text in ("top", "bottom"):
        return text
    if text.startswith("top_"):
        return "top"
    if text.startswith("bottom_"):
        return "bottom"
    return "unknown"


def _garment_display(garment) -> str:
    return {"top": "Top", "bottom": "Bottom"}.get(
        str(garment or "").strip().lower(), "Unknown garment")


def _group_garment(label: str, group: dict) -> str:
    garment = _resolve_garment({"name": label, "garment": group.get("garment")})
    return garment if garment in ("top", "bottom") else "unknown"


def build_reference_view(detections, image_path) -> dict:
    """Detections -> green boxes + plain grouped-head summary for one photo.

    Single-choice heads (neck, length, button, fit, sleeves) keep one best
    value; pattern (and unknown heads) keep every distinct value. Boxes keep
    the original pixel coordinates and get the grouped head label drawn on
    them by the Tk wrapper.
    """
    rows = _normalise_detections(detections)
    group_fn, format_fn = _grouping_functions()
    groups = group_fn(rows)

    boxes = []
    for row in rows:
        xyxy = row["xyxy"]
        if not xyxy or len(xyxy) < 4:
            continue  # classification detections legitimately have no box
        try:
            coords = [float(value) for value in xyxy[:4]]
        except (TypeError, ValueError):
            continue
        boxes.append({
            "xyxy": coords,
            "label": _box_label(row, groups),
            "confidence": row["confidence"],
            "color": BOX_COLOR,
        })

    lines = []
    for label, group in groups.items():
        values = ", ".join(
            f"{item.get('display_value') or item.get('value') or '-'} "
            f"({item.get('confidence', 0.0):.0%})"
            for item in group.get("values", [])
        ) or "-"
        lines.append(f"{label}: {values}")

    # Same groups, but with explicit Top: / Bottom: headers for the GUI.
    garment_lines: list[str] = []
    garment_labels: list[str] = []
    for key, title in (("top", "Top"), ("bottom", "Bottom"), ("unknown", "Unknown garment")):
        detail, plain = [], []
        for label, group in groups.items():
            if _group_garment(label, group) != key:
                continue
            head = label[len(title):].strip() if label.startswith(title) else label
            values = ", ".join(
                f"{item.get('display_value') or item.get('value') or '-'} "
                f"({item.get('confidence', 0.0):.0%})"
                for item in group.get("values", [])
            ) or "-"
            detail.append(f"{head}: {values}")
            plain_values = ", ".join(
                str(item.get("display_value") or item.get("value") or "").strip()
                for item in group.get("values", [])
            ).strip(", ")
            plain.append(f"{head} {plain_values}".strip())
        if detail:
            garment_lines.append(f"{title}:")
            garment_lines.extend(f"  {line}" for line in detail)
            garment_labels.append(f"{title}: " + ", ".join(plain))

    return {
        "image_path": str(image_path),
        "boxes": boxes,
        "groups": groups,
        "summary": format_fn(groups),
        "lines": lines,
        "garment_lines": garment_lines,
        "garment_labels": garment_labels,
        "garment_summary": "\n".join(garment_lines) if garment_lines else format_fn(groups),
        "detection_count": len(rows),
        "head_count": len(groups),
    }


def _first_value(mapping: dict, keys) -> object:
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def _class_from_path(path) -> str | None:
    parts = {str(part).lower() for part in Path(str(path)).parts}
    if "top" in parts:
        return "top"
    if "bottom" in parts:
        return "bottom"
    return None


def _colour_list(value) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = [value]
    colours: list[dict] = []
    seen: dict[str, dict] = {}
    for item in value or []:
        if isinstance(item, dict):
            name = _first_value(item, ("name", "label", "colour", "color", "value"))
            pct = _first_value(item, ("pct", "percent", "percentage", "share"))
            if name is None:
                continue
            name = str(name)
        else:
            name, pct = str(item), 0.0
        entry = {"name": name, "pct": _as_float(pct)}
        if name in seen:
            seen[name]["pct"] = max(seen[name]["pct"], entry["pct"])
        else:
            seen[name] = entry
            colours.append(entry)
    return colours


def _colour_text(colours) -> str:
    parts = [c["name"] if not c["pct"] else f"{c['name']} {c['pct']:.0f}%"
             for c in _colour_list(colours)]
    return ", ".join(parts) if parts else "(none)"


def _label_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [str(key) for key in value.keys() if key not in (None, "")]
    if isinstance(value, (str, Path)):
        return [str(value)]
    labels = []
    for item in value or []:
        if isinstance(item, dict):
            name = _first_value(item, ("name", "label", "value", "tag"))
            if name is not None:
                labels.append(str(name))
        elif item not in (None, ""):
            labels.append(str(item))
    # preserve order, remove duplicates
    return list(dict.fromkeys(labels))


_PHOTO_KEYS = ("path", "file", "image", "image_path", "photo", "filename")
_CONTAINER_KEYS = ("items", "outfit", "photos", "images", "paths", "matches", "results")
_SLOT_KEYS = ("top", "bottom", "top_item", "bottom_item", "top_result",
              "bottom_result", "top_match", "bottom_match")
_WRAPPER_KEYS = ("item", "result", "row", "entry")


def _photo_from_item(item: dict) -> list[dict]:
    path = _first_value(item, _PHOTO_KEYS)
    if path is None:
        return []
    cls = _first_value(item, ("cls", "class", "type", "garment"))
    garment = str(cls).lower() if cls else (_class_from_path(path) or "unknown")
    if garment not in ("top", "bottom"):
        resolved = _resolve_garment({"name": path, "garment": garment})
        if resolved in ("top", "bottom"):
            garment = resolved
    return [{
        "path": str(path),
        "cls": garment,
        "garment": garment,
        "garment_label": _garment_display(garment),
        "colors": _colour_list(_first_value(item, ("colors", "colours"))),
        "labels": _label_list(_first_value(item, ("matched", "labels", "tags"))),
    }]


def _collect_photos(container, depth: int = 0) -> list[dict]:
    """Flatten any supported result shape into photo records."""
    if depth > 3:
        return []
    if isinstance(container, (str, Path)):
        garment = _class_from_path(container) or "unknown"
        return [{
            "path": str(container), "cls": garment, "garment": garment,
            "garment_label": _garment_display(garment),
            "colors": [], "labels": [],
        }]
    if isinstance(container, (list, tuple)):
        photos = []
        for entry in container:
            photos.extend(_collect_photos(entry, depth + 1))
        return photos
    if not isinstance(container, dict):
        return []

    source = None
    for key in _CONTAINER_KEYS:
        value = container.get(key)
        if isinstance(value, (list, tuple)) and value:
            source = list(value)
            break
        if isinstance(value, dict) and value:
            source = list(value.values())
            break

    if source is None:
        slots = []
        for key in _SLOT_KEYS:
            value = container.get(key)
            if value:
                for photo in _collect_photos(value, depth + 1):
                    photo["cls"] = photo["cls"] or ("top" if "top" in key else "bottom")
                    photo["garment"] = photo["cls"]
                    photo["garment_label"] = _garment_display(photo["cls"])
                    slots.append(photo)
        if slots:
            return slots
        for key in _WRAPPER_KEYS:
            value = container.get(key)
            if isinstance(value, (dict, str, Path)):
                return _collect_photos(value, depth + 1)
        return _photo_from_item(container)

    photos = []
    for entry in source:
        photos.extend(_collect_photos(entry, depth + 1))
    return photos


def build_result_view(result, rank: int, total: int) -> dict:
    """One ranked outfit -> display data, with top photo before bottom photo."""
    photos = _collect_photos(result)
    order = {"top": 0, "bottom": 1}
    photos.sort(key=lambda photo: order.get(photo["cls"], 2))  # stable: top first

    labels = _label_list(_first_value(
        result, ("matched", "labels", "tags")
    ) if isinstance(result, dict) else None)
    if not labels:
        for photo in photos:
            for label in photo["labels"]:
                if label not in labels:
                    labels.append(label)

    colours: list[dict] = []
    if isinstance(result, dict):
        colours = _colour_list(_first_value(result, ("colors", "colours")))
    if not colours:
        for photo in photos:
            for colour in photo["colors"]:
                if colour["name"] not in {c["name"] for c in colours}:
                    colours.append(colour)

    score = 0.0
    if isinstance(result, dict):
        score = _as_float(_first_value(result, ("score", "total_score", "a_score")))

    # Label each matched value with the garment it belongs to.
    labelled = [
        f"{photo.get('garment_label') or _garment_display(photo['cls'])}: {label}"
        for photo in photos for label in photo["labels"]
    ]
    if not labelled:
        labelled = list(labels)
    result_garments = (result.get("garment_labels") if isinstance(result, dict) else None)
    if not result_garments:
        result_garments = [photo.get("garment_label") or _garment_display(photo["cls"])
                           for photo in photos]

    rank, total = int(rank), int(total)
    return {
        "rank": rank,
        "total": total,
        "rank_text": f"Match {rank} of {total}",
        "score": score,
        "score_text": f"Score: {score:.2f}",
        "photos": [dict(photo, caption=(
            "Top pic" if photo["cls"] == "top"
            else "Bottom pic" if photo["cls"] == "bottom" else "Unknown garment pic"
        )) for photo in photos],
        "paths": [photo["path"] for photo in photos],
        "labels": labels,
        "labels_text": "Matched labels: " + (", ".join(labelled) if labelled else "(none)"),
        "garment_labels": list(result_garments),
        "garment_label_text": " + ".join(result_garments) if result_garments else "Unknown garment",
        "colors": [colour["name"] for colour in colours],
        "colors_text": "Colours: " + _colour_text(colours),
    }


def navigation_state(index: int, total: int) -> dict:
    """1-based match navigation: can_next / can_prev / human-readable label."""
    total = int(total or 0)
    if total <= 0:
        return {
            "index": 0, "total": 0, "can_next": False, "can_prev": False,
            "label": "No results", "status": "no results",
            "next_index": 0, "prev_index": 0,
        }
    index = max(1, min(int(index or 1), total))
    can_next = index < total
    can_prev = index > 1
    status = "" if can_next else "end of results"
    return {
        "index": index, "total": total, "can_next": can_next, "can_prev": can_prev,
        "label": f"Match {index} of {total}" + (f" — {status}" if status else ""),
        "status": status,
        "next_index": index + 1 if can_next else index,
        "prev_index": index - 1 if can_prev else index,
    }


# ── backend bridge (thin wrappers over the pure helpers) ─────────────────────


def choose_weights() -> list[Path]:
    """Run select_models.pick_models(); return selected paths ([] on cancel)."""
    try:
        if str(TRAIN_TEST_MODELS) not in sys.path:
            sys.path.insert(0, str(TRAIN_TEST_MODELS))
        from select_models import pick_models  # type: ignore
    except _IMPORT_FAILURES:
        # Only used if the picker module itself is unavailable (never on cancel).
        try:
            selected = _invoke(
                _backend_function("resolve_weights"),
                {"cli_weights": None, "use_all": False},
                aliases={"cli_weights": ("cli_weights", "weights"),
                         "use_all": ("use_all", "all_models")},
                fallback_order=["cli_weights", "use_all"],
            )
        except Exception:
            return []
        return [Path(path) for path in (selected or []) if path]
    selected = pick_models(title="Select models for closet search")
    return [Path(path) for path in (selected or []) if path]


def _load_models(weights) -> list:
    paths = [Path(weight) for weight in (weights or []) if Path(weight).exists()]
    if not paths:
        raise RuntimeError("None of the selected model files exist.")
    if str(TRAIN_TEST_MODELS) not in sys.path:
        sys.path.insert(0, str(TRAIN_TEST_MODELS))
    from select_models import load_models  # type: ignore

    # Keep the (task_name, model) pairs: search.py accepts both bare models and
    # pairs, and the task name improves grouped-head labels.
    models = list(load_models(paths) or [])
    if not models:
        raise RuntimeError("Failed to load the selected models.")
    return models


def _query_colours(image_path) -> list[dict]:
    backend = _backend_module()
    function = getattr(backend, "dominant_colors", None)
    if not callable(function):
        return []
    try:
        return function(str(image_path), top_k=3) or []
    except Exception:
        return []


def _unpack_detection(value):
    if isinstance(value, dict) and ("tags" in value or "boxes" in value):
        return value.get("tags") or {}, value.get("boxes") or []
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return value[0], value[1]
    return {}, []


def analyse_reference(image_path, weights, conf: float = DEFAULT_CONF) -> dict:
    """Run detect_reference, then build the display-only reference view."""
    _check_backend()
    models = _load_models(weights)
    analysis = _invoke(
        _backend_function("detect_reference"),
        {"models": models, "image_path": Path(image_path), "conf": conf},
        aliases={"models": ("models", "loaded_models"),
                 "image_path": ("image_path", "image", "path"),
                 "conf": ("conf", "confidence")},
        fallback_order=["models", "image_path", "conf"],
    )
    tags, boxes = _unpack_detection(analysis)
    view = build_reference_view(boxes, image_path)
    view["tags"] = tags or {}
    view["colors"] = _query_colours(image_path)
    view["models"] = models  # re-used by run_search; never displayed
    view["present_garments"] = (
        analysis.get("present_garments", set()) if isinstance(analysis, dict) else set()
    )
    return view


def _rank_closet(query_tags, query_colors, items, top_n: int,
                 present_garments=None) -> list:
    backend = _backend_module()
    rank_fn = getattr(backend, "rank_outfits", None)
    if callable(rank_fn):
        ranked = _invoke(
            rank_fn,
            {"query_tags": query_tags, "query_colors": query_colors,
             "items": items, "top_n": top_n,
             "present_garments": present_garments or set()},
            aliases={"query_tags": ("query_tags", "tags", "reference_tags"),
                     "query_colors": ("query_colors", "colors", "reference_colors"),
                     "items": ("items", "database", "db_items", "closet"),
                     "top_n": ("top_n", "top", "top_k", "limit", "max_results"),
                     "present_garments": ("present_garments", "garments", "detected_garments")},
            fallback_order=["query_tags", "query_colors", "items", "present_garments", "top_n"],
        )
    else:
        ranked = _invoke(
            _backend_function("rank_items"),
            {"query_tags": query_tags, "query_colors": query_colors,
             "items": items, "cls_filter": None},
            aliases={"query_tags": ("query_tags", "tags"),
                     "query_colors": ("query_colors", "colors"),
                     "items": ("items",),
                     "cls_filter": ("cls_filter", "cls")},
            fallback_order=["query_tags", "query_colors", "items", "cls_filter"],
        )
    return list(ranked or [])[:top_n]


def run_search(image_path, weights, query_tags, query_colors, options=None,
               models=None, present_garments=None) -> list[dict]:
    """Load the closet, rank outfits and return at most MAX_RESULTS rows."""
    _check_backend()
    options = dict(options or {})
    db_path = Path(options.get("db", DEFAULT_DB))
    conf = float(options.get("conf", DEFAULT_CONF))
    top_n = min(int(options.get("top_n", MAX_RESULTS)), MAX_RESULTS)
    models = list(models or _load_models(weights))

    load_fn = _backend_function("load_database")
    items = _invoke(
        load_fn,
        {"db_path": db_path, "models": None, "conf": conf,
         "run_models_on_db": False},
        aliases={"db_path": ("db_path", "db", "database"),
                 "models": ("models",),
                 "conf": ("conf", "confidence"),
                 "run_models_on_db": ("run_models_on_db", "run_models", "scan_db")},
        fallback_order=["db_path", "models", "conf", "run_models_on_db"],
    )
    if items and all(not (item.get("tags") if isinstance(item, dict) else None)
                     for item in items):
        # Same auto-scan behaviour as search.py main().
        items = _invoke(
            load_fn,
            {"db_path": db_path, "models": models, "conf": conf,
             "run_models_on_db": True},
            aliases={"db_path": ("db_path", "db", "database"),
                     "models": ("models",),
                     "conf": ("conf", "confidence"),
                     "run_models_on_db": ("run_models_on_db", "run_models", "scan_db")},
            fallback_order=["db_path", "models", "conf", "run_models_on_db"],
        )
    return _rank_closet(query_tags or {}, query_colors or [], items or [], top_n,
                        present_garments)


# ── Tk wrappers (thin: they only render the helper output) ───────────────────


def _thumbnail(image, max_size):
    try:
        resample = getattr(image, "Resampling", None)
        image.thumbnail(tuple(max_size), resample.LANCZOS if resample else 3)
    except Exception:
        pass
    return image


def _pil_image(path, max_size):
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        return _thumbnail(Image.open(str(path)).convert("RGB"), max_size)
    except Exception:
        return None


def _reference_image(view: dict, max_size):
    """Reference photo with green boxes and grouped head labels (never saved)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    try:
        image = Image.open(str(view.get("image_path"))).convert("RGB")
    except Exception:
        return None
    try:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        for box in view.get("boxes", []):
            xyxy = box.get("xyxy") or []
            if len(xyxy) < 4:
                continue
            try:
                coords = [int(float(value)) for value in xyxy[:4]]
            except (TypeError, ValueError):
                continue
            draw.rectangle(coords, outline=BOX_COLOR, width=3)
            text = str(box.get("label") or "detection")
            draw.text((coords[0], max(0, coords[1] - 15)), text, fill=BOX_COLOR,
                      font=font, stroke_width=1, stroke_fill="white")
    except Exception:
        pass  # boxes are a best-effort overlay; the photo still displays
    return _thumbnail(image, max_size)


def _show_plain(view: dict) -> None:
    print("Reference analysis (display unavailable):")
    for line in (view.get("garment_lines") or view.get("lines")
                 or [view.get("summary", "(none)")]):
        print("  " + line)


def show_reference_window(view: dict, on_run_search=None, parent=None, title=None):
    """Window 2: green-boxed reference on the left, plain grouped labels right."""
    try:
        import tkinter as tk
        from tkinter import ttk
        from PIL import ImageTk
    except ImportError:
        _show_plain(view)
        return None
    try:
        window = tk.Toplevel(parent) if parent is not None else tk.Tk()
    except tk.TclError:
        _show_plain(view)
        return None

    refs: dict = {}
    window._gui_refs = refs  # keep PhotoImage objects alive
    window.title(title or "raja_fashion – reference analysis")
    window.geometry("1000x640")
    window.minsize(720, 460)

    pane = ttk.PanedWindow(window, orient="horizontal")
    pane.pack(fill="both", expand=True, padx=12, pady=12)

    left = ttk.Frame(pane, padding=6)
    pane.add(left, weight=3)
    ttk.Label(left, text="Reference photo — green boxes = detections",
              font=("Segoe UI", 10, "bold")).pack(anchor="w")
    photo_label = ttk.Label(left)
    photo_label.pack(fill="both", expand=True, pady=(6, 0))
    image = _reference_image(view, (640, 620))
    if image is not None:
        refs["reference"] = ImageTk.PhotoImage(image)
        photo_label.configure(image=refs["reference"])

    right = ttk.Frame(pane, padding=6)
    pane.add(right, weight=2)
    ttk.Label(right, text="Labels to search (Top: / Bottom: shown explicitly)",
              font=("Segoe UI", 10, "bold")).pack(anchor="w")
    text = tk.Text(right, wrap="word", height=18, font=("Consolas", 10))
    text.pack(fill="both", expand=True, pady=(6, 0))
    text.insert("1.0", view.get("garment_summary") or view.get("summary")
                or "\n".join(view.get("lines", [])) or "none")
    text.configure(state="disabled")

    buttons = ttk.Frame(window, padding=(12, 0, 12, 12))
    buttons.pack(fill="x")

    def run_search():
        if callable(on_run_search):
            on_run_search()

    if callable(on_run_search):
        ttk.Button(buttons, text="Run search", command=run_search).pack(side="left")
    ttk.Button(buttons, text="Close", command=window.destroy).pack(side="right")
    return window


def _show_all_grid(results: list, parent=None) -> None:
    """Optional read-only grid of the (up to) ten ranked matches."""
    try:
        import tkinter as tk
        from tkinter import ttk
        from PIL import ImageTk
    except ImportError:
        for rank, result in enumerate(results, 1):
            view = build_result_view(result, rank, len(results))
            print(f"#{rank}: {view['score_text']} | {view['labels_text']} | "
                  f"{view['colors_text']} | {', '.join(view['paths'])}")
        return
    try:
        window = tk.Toplevel(parent) if parent is not None else tk.Tk()
    except tk.TclError:
        return
    window.title("raja_fashion – all matches")
    window.geometry("980x720")
    refs: list = []
    window._gui_refs = refs  # keep PhotoImage objects alive

    canvas = tk.Canvas(window)
    scrollbar = ttk.Scrollbar(window, orient="vertical", command=canvas.yview)
    grid = ttk.Frame(canvas, padding=8)
    grid.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=grid, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    for rank, result in enumerate(results[:MAX_RESULTS], 1):
        view = build_result_view(result, rank, len(results))
        cell = ttk.LabelFrame(grid, text=f"#{rank} · {view['score_text']}", padding=8)
        cell.grid(row=(rank - 1) // 4, column=(rank - 1) % 4, padx=6, pady=6, sticky="n")
        for photo in view["photos"]:
            ttk.Label(cell, text=photo["caption"], foreground="#667085",
                      font=("Segoe UI", 9, "bold")).pack(anchor="w")
            image = _pil_image(photo["path"], (190, 210))
            if image is None:
                continue
            photo_ref = ImageTk.PhotoImage(image)
            refs.append(photo_ref)
            ttk.Label(cell, image=photo_ref).pack()
        ttk.Label(cell, text=view["labels_text"], wraplength=190,
                  justify="left").pack(anchor="w", pady=(4, 0))
        ttk.Label(cell, text=view["colors_text"], wraplength=190,
                  justify="left", foreground="#667085").pack(anchor="w")

    ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 8))


def show_results_window(reference_view: dict, results: list, *, index: int = 1,
                        parent=None, title=None, top_n: int | None = None) -> object | None:
    """Window 3: reference left, current match right, navigation + OK."""
    if top_n is not None:
        results = list(results)[:max(1, int(top_n))]
    if not results:
        print("No matches found. Add labelled photos to database/top or database/bottom.")
        return None
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import ImageTk
    except ImportError:
        for rank, result in enumerate(results, 1):
            view = build_result_view(result, rank, len(results))
            print(f"#{rank}: {view['score_text']} | {view['labels_text']} | "
                  f"{view['colors_text']} | {', '.join(view['paths'])}")
        return None
    try:
        window = tk.Toplevel(parent) if parent is not None else tk.Tk()
    except tk.TclError:
        return None

    refs: dict = {}
    window._gui_refs = refs
    window.title(title or "raja_fashion – closet search results")
    window.geometry("1100x680")
    window.minsize(860, 540)
    window._state = {"index": index}

    pane = ttk.PanedWindow(window, orient="horizontal")
    pane.pack(fill="both", expand=True, padx=12, pady=12)

    left = ttk.Frame(pane, padding=6)
    pane.add(left, weight=3)
    ttk.Label(left, text="Reference (green boxes = detections)",
              font=("Segoe UI", 10, "bold")).pack(anchor="w")
    reference_label = ttk.Label(left)
    reference_label.pack(fill="both", expand=True, pady=(6, 0))
    reference_image = _reference_image(reference_view or {}, (560, 620))
    if reference_image is not None:
        refs["reference"] = ImageTk.PhotoImage(reference_image)
        reference_label.configure(image=refs["reference"])

    right = ttk.Frame(pane, padding=6)
    pane.add(right, weight=3)
    rank_lbl = ttk.Label(right, font=("Segoe UI", 13, "bold"))
    rank_lbl.pack(anchor="w")
    score_lbl = ttk.Label(right)
    score_lbl.pack(anchor="w")
    labels_lbl = ttk.Label(right, wraplength=460, justify="left")
    labels_lbl.pack(anchor="w", pady=(4, 0))
    colours_lbl = ttk.Label(right, wraplength=460, justify="left", foreground="#667085")
    colours_lbl.pack(anchor="w")
    ttk.Label(right, text="Current match (Top pic first, then Bottom pic)",
              font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2))
    photo_frame = ttk.Frame(right)
    photo_frame.pack(fill="both", expand=True)

    footer = ttk.Frame(window, padding=(12, 0, 12, 12))
    footer.pack(fill="x")
    status_lbl = ttk.Label(footer, foreground="#2f5d8a")
    status_lbl.pack(side="left")

    def render():
        nav = navigation_state(window._state["index"], len(results))
        window._state["index"] = nav["index"]
        view = build_result_view(results[nav["index"] - 1], nav["index"], len(results))
        rank_lbl.configure(text=view["rank_text"])
        score_lbl.configure(text=view["score_text"])
        labels_lbl.configure(text=view["labels_text"])
        colours_lbl.configure(text=view["colors_text"])
        status_lbl.configure(text=nav["label"])
        for child in photo_frame.winfo_children():
            child.destroy()
        refs["photos"] = []
        for photo in view["photos"]:
            cell = ttk.Frame(photo_frame)
            cell.pack(fill="both", expand=True, pady=2)
            ttk.Label(cell, text=photo["caption"], foreground="#667085",
                      font=("Segoe UI", 9, "bold")).pack(anchor="w")
            image = _pil_image(photo["path"], (420, 250))
            if image is not None:
                photo_ref = ImageTk.PhotoImage(image)
                refs["photos"].append(photo_ref)
                ttk.Label(cell, image=photo_ref).pack(anchor="w")
        prev_btn.configure(state="normal" if nav["can_prev"] else "disabled")
        next_btn.configure(state="normal" if nav["can_next"] else "disabled")

    def on_next():
        nav = navigation_state(window._state["index"], len(results))
        if nav["can_next"]:
            window._state["index"] = nav["next_index"]
            render()
        else:
            status_lbl.configure(text="end of results")

    def on_previous():
        nav = navigation_state(window._state["index"], len(results))
        if nav["can_prev"]:
            window._state["index"] = nav["prev_index"]
            render()

    prev_btn = ttk.Button(footer, text="Previous", command=on_previous)
    next_btn = ttk.Button(footer, text="Next match", command=on_next)
    next_btn.pack(side="right")
    prev_btn.pack(side="right", padx=6)
    if len(results) > 1:
        ttk.Button(footer, text="Show all 10",
                   command=lambda: _show_all_grid(results, parent=window)).pack(side="right", padx=6)
    ttk.Button(footer, text="OK", command=window.destroy).pack(side="right", padx=6)

    render()
    return window


def launch(options=None):
    """Entry point called from search.py with no arguments."""
    options = dict(options or {})
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        print("tkinter/Pillow unavailable — use: python search.py <reference image>")
        return None
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"No display available ({exc}) — use: python search.py <reference image>")
        return None

    state = {
        "image": None,
        "weights": [],
        "db": Path(options.get("db", DEFAULT_DB)),
        "conf": float(options.get("conf", DEFAULT_CONF)),
        "top_n": int(options.get("top_n", MAX_RESULTS)),
        "busy": False,
    }
    root.title("raja_fashion – closet search")
    root.geometry("600x250")
    root.minsize(520, 220)

    def status(text, colour="#2f5d8a"):
        status_lbl.configure(text=text, foreground=colour)

    # Upload button is the left-most control of the top row.
    top = ttk.Frame(root, padding=(14, 14, 14, 6))
    top.pack(fill="x")
    ttk.Button(top, text="Upload reference image…", command=lambda: on_upload()).pack(side="left")
    path_lbl = ttk.Label(top, text="No image chosen", foreground="#667085")
    path_lbl.pack(side="left", padx=(10, 0))

    bar = ttk.Frame(root, padding=(14, 4, 14, 8))
    bar.pack(fill="x")
    ttk.Button(bar, text="Choose models…", command=lambda: on_models()).pack(side="left")
    model_lbl = ttk.Label(bar, text="No models selected", foreground="#667085")
    model_lbl.pack(side="left", padx=(10, 0))

    actions = ttk.Frame(root, padding=(14, 4, 14, 12))
    actions.pack(fill="x")
    search_btn = ttk.Button(actions, text="Search closet", command=lambda: on_search())
    search_btn.pack(side="left")
    ttk.Button(actions, text="Cancel", command=root.destroy).pack(side="right")

    status_lbl = ttk.Label(root, text="Upload a reference image, choose models, then search.",
                           padding=(14, 8), foreground="#2f5d8a")
    status_lbl.pack(fill="x")

    def on_upload():
        path = filedialog.askopenfilename(
            parent=root, title="Choose a reference photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All", "*.*")],
        )
        if not path:
            return
        state["image"] = Path(path)
        path_lbl.configure(text=Path(path).name)
        status("Reference ready — choose models, then press Search closet.")

    def on_models():
        try:
            selected = choose_weights()
        except Exception as exc:
            messagebox.showerror("Model picker failed", str(exc), parent=root)
            return
        if not selected:
            messagebox.showinfo("No models", "No models selected — nothing to run.", parent=root)
            return
        state["weights"] = selected
        model_lbl.configure(text=f"{len(selected)} model(s) selected")
        status(f"{len(selected)} model(s) selected.")

    def on_search():
        if state["busy"]:
            return
        if not state["image"]:
            messagebox.showinfo("Upload a picture", "Choose a reference image first.", parent=root)
            return
        if not state["weights"]:
            messagebox.showinfo("Choose models", "Select at least one trained model first.",
                                parent=root)
            return
        image_path, weights = state["image"], list(state["weights"])
        state["busy"] = True
        search_btn.configure(state="disabled")
        status("Analysing reference…")

        def analyse_worker():
            try:
                view = analyse_reference(image_path, weights, state["conf"])
            except Exception as exc:
                root.after(0, lambda error=exc: _fail(error))
                return
            root.after(0, lambda: _show_view(view))

        def _fail(error):
            state["busy"] = False
            search_btn.configure(state="normal")
            status(f"Search failed: {error}", "#b00020")
            messagebox.showerror("Search failed", str(error), parent=root)

        def _show_view(view):
            state["busy"] = False
            search_btn.configure(state="normal")
            status("Analysis ready — review the labels, then run the search.")
            show_reference_window(view, on_run_search=lambda: _run_search(view), parent=root)

        def _run_search(view):
            state["busy"] = True
            status("Searching closet…")

            def search_worker():
                try:
                    ranked = run_search(
                        view.get("image_path"), state["weights"], view.get("tags"),
                        view.get("colors"), state, models=view.get("models"),
                        present_garments=view.get("present_garments"),
                    )
                except Exception as exc:
                    root.after(0, lambda error=exc: _fail(error))
                    return
                root.after(0, lambda: _show_results(view, ranked))

            def _show_results(view, ranked):
                state["busy"] = False
                status(f"Found {len(ranked)} match(es).")
                if not ranked:
                    messagebox.showinfo("No matches", "No matching clothes were found.",
                                        parent=root)
                    return
                show_results_window(view, ranked, parent=root,
                                    top_n=state["top_n"])

            threading.Thread(target=search_worker, daemon=True).start()

        threading.Thread(target=analyse_worker, daemon=True).start()

    root.mainloop()
    return root


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Tk pop-up closet search for raja_fashion (display only)"
    )
    parser.add_argument("--db", default=str(DEFAULT_DB),
                        help="database root containing top/ and bottom/")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF,
                        help="detection confidence (default: 0.25)")
    parser.add_argument("--top", type=int, default=MAX_RESULTS,
                        help="maximum number of matches (<= 10)")
    parser.add_argument("--no-gui", action="store_true",
                        help="print usage without opening Tk (smoke test)")
    args = parser.parse_args(argv)
    if args.no_gui:
        print(f"Closet search GUI ready. db={args.db} conf={args.conf} top={args.top}")
        return 0
    launch({"db": args.db, "conf": args.conf, "top_n": args.top})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
