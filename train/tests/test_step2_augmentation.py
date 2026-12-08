"""Focused tests for Step 2 augmentation and rare-value mapping."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

TRAIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN_DIR))

import build_dataset  # noqa: E402
import build_flip_dataset  # noqa: E402
import train as train_pipeline  # noqa: E402


def _write_data_yaml(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"names": dict(enumerate(names))}, sort_keys=False),
        encoding="utf-8",
    )


def _write_image(path: Path, color=(255, 0, 0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 2), color).save(path)


def test_flip_builder_mirrors_boxes_swaps_sleeves_and_keeps_source_split(
    tmp_path: Path,
) -> None:
    source = tmp_path / "dataset"
    _write_data_yaml(source / "data.yaml", ["sleeve_left_short", "pattern_plain"])
    asymmetric = Image.new("RGB", (4, 2))
    for x in range(4):
        for y in range(2):
            asymmetric.putpixel((x, y), (255, 0, 0) if x < 2 else (0, 0, 255))
    source_image = source / "images" / "train" / "shirt.jpg"
    source_image.parent.mkdir(parents=True, exist_ok=True)
    asymmetric.save(source_image, quality=100, subsampling=0)
    _write_image(source / "images" / "val" / "flat.jpg", (0, 255, 0))
    (source / "labels" / "train" / "shirt.txt").parent.mkdir(parents=True)
    (source / "labels" / "train" / "shirt.txt").write_text(
        "0 0.250000 0.500000 0.200000 0.400000\n"
        "1 0.750000 0.500000 0.100000 0.200000\n",
        encoding="utf-8",
    )

    out = tmp_path / "dataset_flip"
    report = build_flip_dataset.build_flip_dataset(source, out)

    label_rows = (out / "labels" / "train" / "shirt_flip.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    assert label_rows == [
        "2 0.750000 0.500000 0.200000 0.400000",
        "1 0.250000 0.500000 0.100000 0.200000",
    ]
    assert report["names"] == [
        "sleeve_left_short", "pattern_plain", "sleeve_right_short",
    ]
    assert (out / "images" / "val" / "flat_flip.jpg").is_file()
    assert not (out / "images" / "train" / "flat_flip.jpg").exists()
    with Image.open(out / "images" / "train" / "shirt_flip.jpg") as image:
        red, green, blue = image.getpixel((0, 0))
        assert red < 5 and green < 5 and blue > 250
    assert report["images"] == {"train": 1, "val": 1, "test": 0}


def test_flip_label_helper_rejects_class_ids_without_a_mirror() -> None:
    with pytest.raises(ValueError, match="missing mirrored class"):
        build_flip_dataset.flipped_label_text(
            "0 0.5 0.5 0.2 0.2\n", ["sleeve_left_short"])


def test_merge_keeps_grey_and_flip_collisions_paired_with_their_labels(
    tmp_path: Path,
) -> None:
    source, grey, flip = (tmp_path / name for name in ("dataset", "grey", "flip"))
    for root in (source, grey, flip):
        _write_data_yaml(root / "data.yaml", ["pattern_plain", "sleeve_right_short"])
        _write_image(root / "images" / "train" / "shirt.jpg")
        (root / "labels" / "train").mkdir(parents=True)
    for root, content in ((source, "source"), (grey, "grey"), (flip, "flip")):
        (root / "labels" / "train" / "shirt.txt").write_text(content, encoding="utf-8")

    mixed = train_pipeline.merge_augmented_datasets(
        source, tmp_path, grey_ds=grey, flip_ds=flip)
    images = sorted(path.name for path in (mixed / "images" / "train").iterdir())
    assert images == ["shirt.jpg", "shirt_2.jpg", "shirt_3.jpg"]
    paired = {
        image.name: (mixed / "labels" / "train" / f"{image.stem}.txt").read_text(
            encoding="utf-8")
        for image in (mixed / "images" / "train").iterdir()
    }
    assert paired == {
        "shirt.jpg": "source",
        "shirt_2.jpg": "grey",
        "shirt_3.jpg": "flip",
    }
    assert yaml.safe_load((mixed / "data.yaml").read_text(encoding="utf-8"))["names"] == {
        0: "pattern_plain", 1: "sleeve_right_short",
    }


def test_merged_sleeve_values_combine_before_the_70_image_default(tmp_path: Path) -> None:
    data = tmp_path / "data"
    schema = build_dataset.load_schema()
    for index, value in enumerate(["camis"] * 35 + ["sleeveless"] * 35):
        sidecar = data / f"photo_{index}.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps({
            "objects": [{
                "cls": "top",
                "region": "sleeve_left",
                "box": [0.5, 0.5, 0.2, 0.2],
                "attrs": {"sleeve": value},
            }],
        }), encoding="utf-8")
        (data / f"photo_{index}.jpg").write_bytes(b"fixture")

    names, _, _ = build_dataset.build_multi_dataset(
        data, tmp_path / "models", schema, 15, 15)
    counts = build_dataset.dataset_class_counts(tmp_path / "models" / "dataset")
    groups = build_dataset.group_categories(names, counts)

    assert names == ["sleeve_left_strappy"]
    assert counts["sleeve_left_strappy"] == 70
    assert train_pipeline.category_defaults(groups) == {"sleeve_left_strappy"}


def test_invalid_value_merge_configuration_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="schema.value_merges"):
        build_dataset.merged_attribute_value(
            {"value_merges": []}, "top", "sleeve", "camis")


def test_train_cli_supports_flip_and_combined_augmentations() -> None:
    parser = train_pipeline.build_parser()
    assert parser.parse_args(["--cli", "--flip"]).flip is True
    args = parser.parse_args(["--cli", "--flip", "--greyscale"])
    assert args.flip is True
    assert args.greyscale is True
