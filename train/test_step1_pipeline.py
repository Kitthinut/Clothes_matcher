"""Focused tests for Step 1 training, dataset and tester behavior."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(TRAIN_DIR / "test_models"))

import build_dataset  # noqa: E402
import train as train_pipeline  # noqa: E402
import tester  # noqa: E402


def test_training_defaults_and_rect_compatibility() -> None:
    parser = train_pipeline.build_parser()
    defaults = parser.parse_args(["--cli"])
    assert defaults.imgsz == 800
    assert defaults.rect is False
    assert parser.parse_args(["--cli", "--rect"]).rect is True
    assert parser.parse_args(["--cli", "--square"]).rect is False


def test_dataset_clips_boxes_without_changing_sidecar(tmp_path: Path) -> None:
    sidecar = tmp_path / "shirt.json"
    original = {
        "objects": [{
            "cls": "top", "region": "pattern",
            "box": [0.98, 0.4, 0.2, 0.2], "attrs": {"pattern": "plain"},
        }],
    }
    sidecar.write_text(json.dumps(original), encoding="utf-8")
    before = sidecar.read_text(encoding="utf-8")
    (tmp_path / "shirt.jpg").write_bytes(b"test image")

    build_dataset.build_multi_dataset(
        tmp_path, tmp_path / "out", build_dataset.load_schema(), 15, 15)

    parts = (tmp_path / "out" / "dataset" / "labels").glob("*/*.txt")
    values = [float(value) for path in parts for value in path.read_text().split()[1:]]
    assert values == pytest.approx([0.94, 0.4, 0.12, 0.2])
    assert sidecar.read_text(encoding="utf-8") == before


def test_confidence_thresholds_choose_validation_f1_and_fallback() -> None:
    records = [{
        "image": "shirt.jpg",
        "gts": [("neck_crew", (0, 0, 10, 10))],
        "preds": [
            ("neck_crew", 0.8, (0, 0, 10, 10)),
            ("neck_crew", 0.4, (20, 20, 30, 30)),
        ],
    }]
    thresholds = tester._tune_confidence_thresholds(
        records, ["neck_crew", "length_short"], default_conf=0.05)
    assert thresholds["neck_crew"] == pytest.approx(0.8)
    assert thresholds["length_short"] == pytest.approx(0.05)


def test_unlabelled_heads_are_excluded_but_same_head_values_remain() -> None:
    class HeadParser:
        @staticmethod
        def _parse_head_class(name, schema=None):
            head, _, value = name.partition("_")
            return "top", head, value

    predictions = [
        ("neck_crew", 0.9),
        ("neck_v", 0.7),
        ("length_cropped", 0.8),
    ]
    kept = tester._keep_labelled_heads(
        predictions, ["neck_crew"], HeadParser(), schema=None)
    assert [row[0] for row in kept] == ["neck_crew", "neck_v"]


def test_worn_metrics_are_separated_by_condition() -> None:
    records = [
        {"image": "body.jpg", "worn_group": "on_body",
         "gts": [("neck_crew", (0, 0, 10, 10))],
         "preds": [("neck_crew", 0.9, (0, 0, 10, 10))]},
        {"image": "flat.jpg", "worn_group": "flat/hanging",
         "gts": [("neck_crew", (0, 0, 10, 10))], "preds": []},
    ]
    labels = [
        {"worn_group": "on_body", "score": 1.0,
         "matched_counts": {"neck_crew": 1}, "missed_counts": {}, "extra_counts": {}},
        {"worn_group": "flat/hanging", "score": 0.0,
         "matched_counts": {}, "missed_counts": {"neck_crew": 1}, "extra_counts": {}},
    ]
    metrics = tester._worn_metrics(records, labels)
    assert metrics["on_body"]["images"] == 1
    assert metrics["on_body"]["detection"]["f1"] == pytest.approx(1.0)
    assert metrics["flat/hanging"]["images"] == 1
    assert metrics["flat/hanging"]["detection"]["f1"] == pytest.approx(0.0)


def test_worn_sidecars_are_grouped_without_defaulting_missing_values(tmp_path: Path) -> None:
    (tmp_path / "body.json").write_text(
        json.dumps({"worn": "on_body"}), encoding="utf-8")
    (tmp_path / "flat.json").write_text(
        json.dumps({"worn": "flat"}), encoding="utf-8")
    (tmp_path / "old.json").write_text(json.dumps({}), encoding="utf-8")

    assert tester._worn_index(tmp_path) == {
        "body": "on_body",
        "flat": "flat/hanging",
    }
