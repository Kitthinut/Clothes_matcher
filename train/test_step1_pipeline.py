"""Focused tests for training, dataset, status, and tester behavior."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

TRAIN_DIR = Path(__file__).resolve().parent
ANNOTATE_DIR = TRAIN_DIR.parent / "annotate"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(TRAIN_DIR / "test_models"))
sys.path.insert(0, str(ANNOTATE_DIR))

import build_dataset  # noqa: E402
import build_attr_dataset  # noqa: E402
import build_garment_dataset  # noqa: E402
import label as annotation_label  # noqa: E402
import suggest_labels  # noqa: E402
import train as train_pipeline  # noqa: E402
import train_attr  # noqa: E402
import train_worn  # noqa: E402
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
    status = json.loads(
        (tmp_path / "out" / "dataset" / "head_status.json").read_text(
            encoding="utf-8")
    )["images"]["shirt.json"]["garments"][0]["heads"]
    assert status["pattern"] == {"status": "labelled", "value": "plain"}
    assert status["length"] == {"status": "unknown"}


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
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "head_status.json").write_text(json.dumps({
        "images": {
            "nested/body.json": {
                "image_id": "body_a1b2c3d4",
                "worn": "flat",
            },
        },
    }), encoding="utf-8")

    assert tester._worn_index(tmp_path, dataset_dir) == {
        "body": "on_body",
        "flat": "flat/hanging",
        "body_a1b2c3d4": "flat/hanging",
    }


def test_head_status_distinguishes_na_from_present_but_unlabelled() -> None:
    schema = build_dataset.load_schema()
    objects = [
        {
            "cls": "top", "region": "length",
            "box": [0.5, 0.5, 0.5, 0.6],
            "attrs": {"length": "regular"},
        },
        {
            "cls": "top", "region": "neck",
            "box": [0.5, 0.3, 0.2, 0.1],
            "attrs": {},
        },
    ]

    done = build_dataset.group_garment_objects(objects, schema, done=True)[0]
    assert done["heads"]["length"] == {
        "status": "labelled", "value": "regular",
    }
    assert done["heads"]["neck"] == {"status": "unknown"}
    assert done["heads"]["pattern"] == {"status": "na"}

    unfinished = build_dataset.group_garment_objects(
        objects[:1], schema, done=False)[0]
    assert unfinished["heads"]["pattern"] == {"status": "unknown"}


def test_annotation_done_flag_persists_for_empty_and_existing_sidecars(
    tmp_path: Path,
) -> None:
    image = tmp_path / "empty.jpg"
    sidecar = image.with_suffix(".json")
    app = object.__new__(annotation_label.App)
    app.cur = 0
    app.files = [image]
    app.jp = sidecar
    app.done_forced = {image}
    app.meta = {}
    app.objs = []
    app.extra = []
    app.schema = {"version": 1}
    app.worn = type("Worn", (), {"get": lambda _self: "flat"})()
    app.status = {}
    app.refresh_row = lambda _index: None
    app.status_of = lambda _objects: "todo"

    app.save()
    assert json.loads(sidecar.read_text(encoding="utf-8"))["done"] is True

    app.done_forced.clear()
    app.meta = json.loads(sidecar.read_text(encoding="utf-8"))
    app.save()
    assert json.loads(sidecar.read_text(encoding="utf-8"))["done"] is False


def test_overlapping_same_region_boxes_stay_separate_garments() -> None:
    schema = build_dataset.load_schema()
    objects = [
        {
            "cls": "top", "region": "length",
            "box": [0.4, 0.5, 0.5, 0.6],
            "attrs": {"length": "regular"},
        },
        {
            "cls": "top", "region": "length",
            "box": [0.55, 0.5, 0.5, 0.6],
            "attrs": {"length": "cropped"},
        },
    ]

    garments = build_dataset.group_garment_objects(objects, schema, done=True)
    assert len(garments) == 2
    assert {garment["heads"]["length"]["value"] for garment in garments} == {
        "regular", "cropped",
    }


def test_invalid_present_value_is_unknown_not_na() -> None:
    garment = build_dataset.group_garment_objects(
        [{
            "cls": "top", "region": "length",
            "box": [0.5, 0.5, 0.4, 0.6],
            "attrs": {"length": "not_in_schema"},
        }],
        build_dataset.load_schema(),
        done=True,
    )[0]
    assert garment["heads"]["length"] == {"status": "unknown"}


def test_masked_attribute_loss_ignores_unknown_targets() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0]], requires_grad=True)
    targets = {"length": torch.tensor([0, -1])}
    loss = train_attr.masked_multhead_loss(
        {"length": logits}, targets, label_smoothing=0.1)
    expected = torch.nn.functional.cross_entropy(
        logits[:1], targets["length"][:1], label_smoothing=0.1)
    assert torch.allclose(loss, expected)
    loss.backward()
    assert torch.equal(logits.grad[1], torch.zeros(2))


def test_kfold_keeps_garments_from_one_photo_together() -> None:
    rows = [
        {"source_json": "same.json", "garment_id": "0", "worn": "flat"},
        {"source_json": "same.json", "garment_id": "1", "worn": "flat"},
        {"source_json": "other.json", "garment_id": "0", "worn": "flat"},
    ]
    folds = train_attr._folds(rows, 2)
    for training, validation in folds:
        training_sources = {row["source_json"] for row in training}
        validation_sources = {row["source_json"] for row in validation}
        assert not training_sources.intersection(validation_sources)


def test_garment_twins_inherit_split_and_flip_boxes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    Image.new("RGB", (20, 20), color="red").save(data_dir / "shirt.jpg")
    source = tmp_path / "dataset"
    source.mkdir()
    record = {
        "image": "shirt.jpg",
        "image_id": "shirt",
        "split": "train",
        "worn": "flat",
        "garments": [{"id": 0, "cls": "top", "box": [0.25, 0.5, 0.4, 0.6]}],
    }
    (source / "head_status.json").write_text(
        json.dumps({"images": {"shirt.json": record}}), encoding="utf-8")

    out = tmp_path / "garment_dataset"
    report = build_garment_dataset.build_garment_dataset(
        data_dir, source, out, flip=True, greyscale=True)

    labels = out / "labels" / "train"
    assert sorted(path.name for path in labels.glob("*.txt")) == [
        "shirt.txt", "shirt__flip.txt", "shirt__greyscale.txt",
    ]
    assert float((labels / "shirt__flip.txt").read_text().split()[1]) == pytest.approx(0.75)
    assert report["images"] == {"train": 3, "val": 0, "test": 0}
    assert report["augmentation"]["images_by_variant"] == {
        "original": 1, "flip": 1, "greyscale": 1,
    }


def test_attribute_builder_writes_crops_and_masked_targets(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    Image.new("RGB", (40, 60), color="blue").save(data_dir / "shirt.jpg")
    source = tmp_path / "dataset"
    source.mkdir()
    record = {
        "image": "shirt.jpg",
        "image_id": "shirt",
        "split": "train",
        "worn": "on_body",
        "garments": [{
            "id": 0,
            "cls": "top",
            "box": [0.5, 0.5, 0.5, 0.8],
            "heads": {
                "length": {"status": "labelled", "value": "regular"},
                "neck": {"status": "unknown"},
                "pattern": {"status": "na"},
            },
        }],
    }
    (source / "head_status.json").write_text(
        json.dumps({"images": {"shirt.json": record}}), encoding="utf-8")

    out = tmp_path / "attr_dataset"
    report = build_attr_dataset.build_attr_dataset(
        data_dir, source, out, schema=build_dataset.load_schema())

    with (out / "labels.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["target_length"] == "regular"
    assert rows[0]["target_neck"] == "-1"
    assert rows[0]["target_pattern"] == "N/A"
    assert rows[0]["target_fit"] == "-1"
    assert (out / rows[0]["crop_path"]).is_file()
    assert (out / rows[0]["upper_crop_path"]).is_file()
    assert report["images"] == {"train": 1, "val": 0, "test": 0}


def test_worn_builder_rejects_unexpected_values(tmp_path: Path, capsys) -> None:
    source = tmp_path / "dataset"
    source.mkdir()
    (source / "head_status.json").write_text(json.dumps({
        "images": {
            "unknown.json": {
                "worn": "worn_sometimes",
                "split": "train",
                "image": "missing.jpg",
                "image_id": "unknown",
                "garments": [],
            },
        },
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="Unexpected or missing worn values"):
        train_worn.build_worn_dataset(tmp_path / "data", source, tmp_path / "out")
    assert '"worn_sometimes": 1' in capsys.readouterr().out


def test_worn_builder_preserves_shared_splits_and_maps_flat_variants(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    Image.new("RGB", (20, 20), color="red").save(data_dir / "body.jpg")
    Image.new("RGB", (20, 20), color="green").save(data_dir / "flat.jpg")
    source = tmp_path / "dataset"
    source.mkdir()
    records = {
        "body.json": {
            "image": "body.jpg", "image_id": "body", "split": "train",
            "worn": "on_body", "garments": [],
        },
        "flat.json": {
            "image": "flat.jpg", "image_id": "flat", "split": "test",
            "worn": "hanging", "garments": [],
        },
    }
    (source / "head_status.json").write_text(
        json.dumps({"images": records}), encoding="utf-8")

    out = tmp_path / "worn_dataset"
    report = train_worn.build_worn_dataset(data_dir, source, out)

    assert (out / "train" / "on_body" / "body.jpg").is_file()
    assert (out / "test" / "flat_hanging" / "flat.jpg").is_file()
    assert report["images"]["train"]["on_body"] == 1
    assert report["images"]["test"]["flat_hanging"] == 1
    assert report["raw_worn_values"] == {"hanging": 1, "on_body": 1}


def test_suggestions_cannot_be_written_inside_source_data(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with pytest.raises(ValueError, match="outside the source data folder"):
        suggest_labels.suggest_labels(
            data_dir,
            tmp_path / "dataset",
            tmp_path / "models",
            suggestions_dir=data_dir / "suggestions",
            pseudo_dir=tmp_path / "pseudo",
        )
