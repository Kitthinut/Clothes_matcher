#!/usr/bin/env python3
"""Headless stub tests for search_gui.py (no Tk, no YOLO, no real images).

Runs with plain `python test_search_gui.py` and is also pytest-collectable
(every check is a `test_*` function using only plain asserts).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import search_gui  # noqa: E402


def test_reference_view_groups_heads():
    """One neck value, separate L/R sleeves, distinct pattern values."""
    detections = [
        {"name": "neck_crew", "tag": "crew", "conf": 0.92, "xyxy": [10, 10, 50, 60]},
        {"name": "neck_crew", "tag": "crew", "conf": 0.80, "xyxy": [12, 12, 48, 58]},
        {"name": "sleeve_left_long", "tag": "long", "conf": 0.88, "xyxy": [60, 10, 90, 70]},
        {"name": "sleeve_right_short", "tag": "short", "conf": 0.81, "xyxy": [100, 10, 130, 70]},
        {"name": "pattern_stripe", "tag": "stripe", "conf": 0.74, "xyxy": [10, 80, 60, 120]},
        {"name": "pattern_floral", "tag": "floral", "conf": 0.66, "xyxy": [70, 80, 120, 120]},
    ]
    view = search_gui.build_reference_view(detections, "reference.jpg")
    groups = view["groups"]

    assert "Top Neck" in groups
    assert "Sleeves L" in groups and "Sleeves R" in groups
    assert "Pattern" in groups

    neck_values = groups["Top Neck"]["values"]
    assert len(neck_values) == 1
    assert neck_values[0]["display_value"] == "crew"
    assert neck_values[0]["confidence"] == 0.92  # best confidence wins

    assert groups["Sleeves L"]["values"][0]["display_value"] == "long"
    assert groups["Sleeves R"]["values"][0]["display_value"] == "short"

    pattern_values = {item["display_value"] for item in groups["Pattern"]["values"]}
    assert {"stripe", "floral"} <= pattern_values
    assert len(pattern_values) >= 2

    assert len(view["boxes"]) == 6
    assert all(box["color"] == "green" for box in view["boxes"])
    assert all(len(box["xyxy"]) == 4 for box in view["boxes"])
    assert "Top Neck: crew" in view["summary"]
    assert any(line.startswith("Top Neck:") for line in view["lines"])
    assert view["image_path"] == "reference.jpg"


def _item(path, cls, colours=None, labels=None):
    return {
        "path": path, "cls": cls,
        "colors": colours if colours is not None else [{"name": "navy", "pct": 40}],
        "tags": labels or {},
    }


def test_result_view_top_bottom_both():
    """Photo order is top-only, bottom-only, or top then bottom for both."""
    top = _item("closet/top_blue.jpg", "top", labels={"crew": 1.0})
    bottom = _item("closet/bottom_black.jpg", "bottom",
                   colours=[{"name": "black", "pct": 55}], labels={"skinny": 1.0})

    cases = [
        ({"score": 0.91, "matched": ["crew"], "items": [top]},
         ["closet/top_blue.jpg"]),
        ({"score": 0.71, "matched": ["skinny"], "items": [bottom]},
         ["closet/bottom_black.jpg"]),
        # bottom is deliberately first in the backend payload: display must fix it
        ({"score": 0.82, "matched": ["crew", "skinny"], "items": [bottom, top]},
         ["closet/top_blue.jpg", "closet/bottom_black.jpg"]),
        # score-row wrappers with top/bottom slots
        ({"score": 0.66, "top": {"item": top}, "bottom": {"item": bottom}},
         ["closet/top_blue.jpg", "closet/bottom_black.jpg"]),
    ]
    for result, expected_paths in cases:
        view = search_gui.build_result_view(result, 3, 10)
        assert view["paths"] == expected_paths
        assert view["rank_text"] == "Match 3 of 10"
        assert view["score_text"] == f"Score: {result['score']:.2f}"
        assert view["rank"] == 3 and view["total"] == 10

    both = search_gui.build_result_view(cases[2][0], 1, 10)
    assert [photo["caption"] for photo in both["photos"]] == ["Top pic", "Bottom pic"]
    assert "Top:" in both["labels_text"] and "Bottom:" in both["labels_text"]
    assert "crew" in both["labels_text"] and "skinny" in both["labels_text"]
    assert both["garment_labels"] == ["Top", "Bottom"]
    assert "navy" in both["colors_text"] and "black" in both["colors_text"]

    unknown = search_gui.build_result_view(
        {"score": 0.5, "items": [_item("closet/mystery.jpg", "unknown")]}, 1, 1)
    assert unknown["photos"][0]["caption"] == "Unknown garment pic"
    assert unknown["garment_label_text"] == "Unknown garment"


def test_result_view_from_rank_outfits_shape():
    """Ranked outfit rows from search.rank_outfits keep top photo first."""
    top = _item("top.jpg", "top", labels={"crew": 1.0})
    bottom = _item("bottom.jpg", "bottom", labels={"skinny": 1.0})
    outfit = {
        "garments": {"top": top, "bottom": bottom},
        "items": [top, bottom],  # backend already orders top first
        "item": top, "top": top, "bottom": bottom,
        "score": 0.83, "match_count": 2, "matched": ["crew", "skinny"],
        "rank": 1, "seen_labels": ["Top Neck: crew", "Bottom Fit: skinny"],
    }
    view = search_gui.build_result_view(outfit, 1, 10)
    assert view["paths"] == ["top.jpg", "bottom.jpg"]
    assert view["score"] == 0.83
    assert "Top:" in view["labels_text"] and "Bottom:" in view["labels_text"]
    assert "crew" in view["labels_text"] and "skinny" in view["labels_text"]
    assert view["rank_text"] == "Match 1 of 10"


def test_reference_view_garment_headers():
    """The reference panel spells out Top: / Bottom: instead of implying it."""
    detections = [
        {"name": "neck_crew", "conf": 0.92, "xyxy": [10, 10, 50, 60]},
        {"name": "bottom_fit_skinny", "conf": 0.88, "xyxy": [60, 10, 90, 70]},
        {"name": "pattern_plain", "conf": 0.70, "garment": "top",
         "xyxy": [10, 80, 60, 120]},
    ]
    view = search_gui.build_reference_view(detections, "reference.jpg")
    assert any(line.startswith("Top:") for line in view["garment_lines"])
    assert any(line.startswith("Bottom:") for line in view["garment_lines"])
    assert any(label.startswith("Top:") and "Neck" in label
               for label in view["garment_labels"])
    assert any(label.startswith("Bottom:") and "Fit" in label
               for label in view["garment_labels"])
    assert "Top:" in view["garment_summary"]
    assert "Bottom:" in view["garment_summary"]


def test_resolve_garment_priority():
    """Sidecar cls wins, then name prefixes / categories, unknown stays unknown."""
    import search as backend  # noqa: E402 - checked after path setup

    sidecar = {"objects": [{"cls": "top", "attrs": {"neck": "crew"}}]}
    assert backend.resolve_garment("bottom_pattern_stripe", sidecar=sidecar) == "top"
    assert backend.resolve_garment("bottom_fit_skinny") == "bottom"
    assert backend.resolve_garment("top_neck_crew") == "top"
    assert backend.resolve_garment("pattern_plain") == "unknown"
    assert backend.resolve_garment({"name": "pattern_plain", "garment": "top"}) == "top"
    cats = {"classes": ["bottom_fit_skinny", "neck_crew", "pattern_plain"]}
    assert backend.resolve_garment("fit_skinny", categories=cats) == "bottom"
    assert backend.garment_display("bottom") == "Bottom"
    assert backend.garment_display("unknown") == "Unknown garment"


def test_summarize_reference_garment_labels():
    """Plain garment labels group heads under Top / Bottom."""
    import search as backend  # noqa: E402

    summary = backend.summarize_reference([
        {"name": "neck_crew", "conf": 0.92, "garment": "top"},
        {"name": "pattern_plain", "conf": 0.70, "garment": "top"},
        {"name": "bottom_fit_skinny", "conf": 0.88, "garment": "bottom"},
    ])
    assert summary["top"] and summary["bottom"]
    labels = summary["garment_labels"]
    assert any(label.startswith("Top:") and "Neck" in label for label in labels)
    assert any(label.startswith("Top:") and "Pattern" in label for label in labels)
    assert any(label.startswith("Bottom:") and "Fit" in label for label in labels)


def test_predict_and_tester_grouped_labels():
    """Predict/tester grouped heads spell out Top and Bottom."""
    group_fn, fmt_fn = search_gui._grouping_functions()
    groups = group_fn([
        {"label": "neck_crew", "confidence": 0.92},
        {"label": "bottom_fit_skinny", "confidence": 0.88},
    ])
    assert "Top Neck" in groups and "Bottom Fit" in groups
    text = fmt_fn(groups)
    assert "Top Neck: crew" in text and "Bottom Fit: skinny" in text

    train_dir = HERE.parent / "train" / "test_models"
    if str(train_dir) not in sys.path:
        sys.path.insert(0, str(train_dir))
    import predict_image  # noqa: E402
    import tester  # noqa: E402
    schema = predict_image._head_schema()
    assert tester._head_display_label("neck", None, predict_image, schema) == "Top Neck"
    assert tester._head_display_label("bottom_fit", None, predict_image, schema) == "Bottom Fit"


def test_navigation_state():
    """Next advances 1..10; rank 10 reports the end of results."""
    first = search_gui.navigation_state(1, 10)
    assert first["can_next"] is True and first["can_prev"] is False
    assert first["label"] == "Match 1 of 10"
    assert first["next_index"] == 2 and first["status"] == ""

    middle = search_gui.navigation_state(5, 10)
    assert middle["can_next"] is True and middle["can_prev"] is True
    assert middle["label"] == "Match 5 of 10"
    assert middle["next_index"] == 6 and middle["prev_index"] == 4

    last = search_gui.navigation_state(10, 10)
    assert last["can_next"] is False and last["can_prev"] is True
    assert "Match 10 of 10" in last["label"]
    assert "end of results" in last["label"]
    assert last["status"] == "end of results"
    assert last["next_index"] == 10

    empty = search_gui.navigation_state(1, 0)
    assert empty["label"] == "No results"
    assert empty["can_next"] is False and empty["can_prev"] is False


def test_module_import_and_help():
    """Import opens no GUI, and --help works without Tk or a display."""
    assert callable(search_gui.launch)
    assert callable(search_gui.show_reference_window)
    assert callable(search_gui.show_results_window)
    assert callable(search_gui.build_reference_view)

    completed = subprocess.run(
        [sys.executable, str(HERE / "search_gui.py"), "--help"],
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage" in completed.stdout.lower()
    assert "--no-gui" in completed.stdout


def main() -> int:
    checks = sorted(
        (name, function) for name, function in globals().items()
        if name.startswith("test_") and callable(function)
    )
    failures = []
    for name, function in checks:
        try:
            function()
        except Exception as exc:  # noqa: BLE001 - test runner reports details
            failures.append((name, exc))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"\n{len(checks) - len(failures)}/{len(checks)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
