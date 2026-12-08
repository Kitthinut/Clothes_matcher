"""Tests for the pattern-box utility."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TRAIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN_DIR))
UTILITY = TRAIN_DIR / "fix-data" / "expand_pattern_box.py"
SPEC = importlib.util.spec_from_file_location("expand_pattern_box", UTILITY)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load pattern-box utility: {UTILITY}")
epb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(epb)


def _write_json(path: Path, objects: list[dict], **extra) -> None:
    data = {"image": path.stem + ".jpg", "objects": objects}
    data.update(extra)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _patterns(data: dict) -> list[dict]:
    return [o for o in data["objects"] if o.get("region") == "pattern"]


# ---------------------------------------------------------------- pure helpers

def test_is_center_inside_true_and_false() -> None:
    outer = [0.5, 0.5, 0.4, 0.6]  # x: 0.3..0.7, y: 0.2..0.8
    assert epb.is_center_inside([0.35, 0.5, 0.1, 0.1], outer)
    assert epb.is_center_inside([0.7, 0.8, 0.1, 0.1], outer)  # boundary counts as inside
    assert not epb.is_center_inside([0.75, 0.5, 0.1, 0.1], outer)  # outside on x
    assert not epb.is_center_inside([0.5, 0.85, 0.1, 0.1], outer)  # outside on y


def test_calc_intersection_area_overlap_and_no_overlap() -> None:
    overlap = epb.calc_intersection_area(
        [0.5, 0.5, 0.4, 0.4], [0.6, 0.5, 0.4, 0.4]
    )
    assert overlap == pytest.approx(0.12)
    assert epb.calc_intersection_area(
        [0.1, 0.1, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]
    ) == 0.0


def test_find_parent_box_single_parent() -> None:
    parent = [0.5, 0.5, 0.4, 0.6]
    assert epb.find_parent_box([0.75, 0.5, 0.1, 0.1], [parent]) == tuple(parent)


def test_find_parent_box_center_inside_one_of_two() -> None:
    left = [0.3, 0.5, 0.4, 0.6]  # x: 0.1..0.5
    right = [0.8, 0.5, 0.4, 0.6]  # x: 0.6..1.0
    # centre 0.36 is inside left only even though the box also touches right a little
    chosen = epb.find_parent_box([0.36, 0.5, 0.48, 0.1], [left, right])
    assert chosen == tuple(left)


def test_find_parent_box_largest_overlap_fallback() -> None:
    a = [0.5, 0.5, 0.4, 0.6]  # x: 0.3..0.7
    b = [0.9, 0.5, 0.2, 0.6]  # x: 0.8..1.0
    # centre 0.73 is outside both; overlap with a (0.14) > overlap with b (0.10)
    chosen = epb.find_parent_box([0.73, 0.5, 0.34, 0.1], [a, b])
    assert chosen == tuple(a)
    # zero overlap on all -> first parent
    assert epb.find_parent_box([0.5, 0.95, 0.01, 0.01], [a, b]) == tuple(a)


def test_find_parent_box_no_parents() -> None:
    assert epb.find_parent_box([0.5, 0.5, 0.1, 0.1], []) is None


# ------------------------------------------------------------ process_json_file

def test_top_length_parent_expands_dot_and_dry_run(tmp_path: Path) -> None:
    length = [0.5, 0.5, 0.4, 0.6]
    dot = [0.35, 0.5, 0.1, 0.1]
    sidecar = tmp_path / "top_001.json"
    backup = tmp_path / "backup"
    _write_json(
        sidecar,
        [
            {"cls": "top", "region": "length", "box": length, "attrs": {"length": "regular"}},
            {"cls": "top", "region": "pattern", "box": dot, "attrs": {"pattern": "dot"}},
        ],
    )

    stats = epb.process_json_file(sidecar, backup_dir=backup, dry_run=True)
    assert stats["changed"] is True
    assert stats["expanded"] == 1
    assert stats["duplicates"] == 0
    assert _patterns(_read_json(sidecar))[0]["box"] == dot  # dry run: unchanged
    assert not backup.exists()

    stats = epb.process_json_file(sidecar, backup_dir=backup, dry_run=False)
    assert stats["changed"] is True
    assert stats["expanded"] == 1
    assert _patterns(_read_json(sidecar))[0]["box"] == length
    assert (backup / sidecar.name).exists()
    # backup keeps the original (small) dot box
    assert _patterns(_read_json(backup / sidecar.name))[0]["box"] == dot


def test_corner_only_graphic_graphics_keep_own_box(tmp_path: Path) -> None:
    length = [0.5, 0.5, 0.4, 0.6]
    boxes = [[0.11, 0.12, 0.05, 0.05], [0.21, 0.22, 0.06, 0.06], [0.31, 0.32, 0.07, 0.07]]
    sidecar = tmp_path / "keep.json"
    _write_json(
        sidecar,
        [{"cls": "top", "region": "length", "box": length, "attrs": {"length": "regular"}}]
        + [
            {"cls": "top", "region": "pattern", "box": box, "attrs": {"pattern": value}}
            for box, value in zip(
                boxes, ["corner_only", "GRAPHIC", "graphics"]
            )
        ],
    )

    stats = epb.process_json_file(sidecar, backup_dir=tmp_path / "backup", dry_run=False)
    assert stats["expanded"] == 0
    assert stats["duplicates"] == 0
    assert [o["box"] for o in _patterns(_read_json(sidecar))] == boxes


def test_bottom_length_used_and_fit_fallback(tmp_path: Path) -> None:
    length = [0.5, 0.7, 0.4, 0.5]
    fit = [0.5, 0.5, 0.3, 0.4]
    pattern = [0.5, 0.55, 0.1, 0.1]

    with_length = tmp_path / "bottom_length.json"
    _write_json(
        with_length,
        [
            {"cls": "bottom", "region": "length", "box": length, "attrs": {"length": "short"}},
            {"cls": "bottom", "region": "fit", "box": fit, "attrs": {"fit": "skinny"}},
            {"cls": "bottom", "region": "pattern", "box": pattern, "attrs": {"pattern": "stripe"}},
        ],
    )
    epb.process_json_file(with_length, dry_run=False)
    assert _patterns(_read_json(with_length))[0]["box"] == length

    fit_only = tmp_path / "bottom_fit.json"
    _write_json(
        fit_only,
        [
            {"cls": "bottom", "region": "fit", "box": fit, "attrs": {"fit": "baggy"}},
            {"cls": "bottom", "region": "pattern", "box": pattern, "attrs": {"pattern": "check"}},
        ],
    )
    epb.process_json_file(fit_only, dry_run=False)
    assert _patterns(_read_json(fit_only))[0]["box"] == fit


def test_duplicate_patterns_removed_keeping_first(tmp_path: Path) -> None:
    parent = [0.5, 0.5, 0.4, 0.6]
    sidecar = tmp_path / "dupes.json"
    _write_json(
        sidecar,
        [
            {"cls": "top", "region": "length", "box": parent, "attrs": {"length": "regular"}},
            {"cls": "top", "region": "pattern", "box": [0.4, 0.4, 0.1, 0.1], "attrs": {"pattern": "dot"}},
            {"cls": "top", "region": "pattern", "box": [0.6, 0.6, 0.1, 0.1], "attrs": {"pattern": "Dot"}},
        ],
    )
    stats = epb.process_json_file(sidecar, backup_dir=tmp_path / "backup", dry_run=False)
    assert stats["expanded"] == 2
    assert stats["duplicates"] == 1
    assert len(_patterns(_read_json(sidecar))) == 1

    # rounding to 6 dp also counts as duplicate (kept-own-box patterns)
    rounding = tmp_path / "rounding.json"
    _write_json(
        rounding,
        [
            {"cls": "top", "region": "pattern", "box": [0.1, 0.2, 0.3, 0.4], "attrs": {"pattern": "graphic"}},
            {"cls": "top", "region": "pattern", "box": [0.1000000004, 0.2, 0.3, 0.4], "attrs": {"pattern": "graphic"}},
        ],
    )
    stats = epb.process_json_file(rounding, dry_run=False)
    assert stats["duplicates"] == 1
    assert len(_patterns(_read_json(rounding))) == 1


def test_backup_created_only_when_file_changes(tmp_path: Path) -> None:
    sidecar = tmp_path / "nothing.json"
    _write_json(
        sidecar,
        [
            {"cls": "top", "region": "neck", "box": [0.5, 0.2, 0.2, 0.1], "attrs": {"neck": "crew"}},
        ],
    )
    backup = tmp_path / "backup"
    stats = epb.process_json_file(sidecar, backup_dir=backup, dry_run=False)
    assert stats == {"changed": False, "expanded": 0, "duplicates": 0, "error": None}
    assert not backup.exists()


# -------------------------------------------------------------------- CLI / main

def test_is_system_json() -> None:
    for name in [
        "contributor.json",
        "dataset_report.json",
        "meta.json",
        "config.json",
        "latest.json",
        "annotations.json",
        "_session.json",
        "classes.categories.json",
        "2026-01-02_session.json",
    ]:
        assert epb.is_system_json(name)
    assert not epb.is_system_json("top_001.json")
    assert not epb.is_system_json("anything.pattern.json")


def test_main_skips_system_files_and_prints_dry_run(tmp_path: Path, capsys) -> None:
    data_dir = tmp_path / "images"
    data_dir.mkdir()
    length = [0.5, 0.5, 0.4, 0.6]
    dot = [0.35, 0.5, 0.1, 0.1]
    normal = data_dir / "normal.json"
    system = data_dir / "contributor.json"
    _write_json(
        normal,
        [
            {"cls": "top", "region": "length", "box": length, "attrs": {"length": "regular"}},
            {"cls": "top", "region": "pattern", "box": dot, "attrs": {"pattern": "dot"}},
        ],
    )
    _write_json(
        system,
        [
            {"cls": "top", "region": "length", "box": length, "attrs": {"length": "regular"}},
            {"cls": "top", "region": "pattern", "box": dot, "attrs": {"pattern": "dot"}},
        ],
    )

    epb.main(["--data-dir", str(data_dir), "--dry-run"])
    out = capsys.readouterr().out
    assert "Files modified: 1" in out
    assert "Boxes expanded: 1" in out
    assert "dry run — no files written" in out
    assert _patterns(_read_json(normal))[0]["box"] == dot

    epb.main(["--data-dir", str(data_dir)])
    out = capsys.readouterr().out
    assert "Backup path:" in out
    assert "backup_json_before_pattern_expand" in out
    assert _patterns(_read_json(normal))[0]["box"] == length
    assert _patterns(_read_json(system))[0]["box"] == dot  # system file untouched
    assert (tmp_path / "backup_json_before_pattern_expand" / "normal.json").exists()


def test_main_finds_nested_json_and_backs_it_up(tmp_path: Path) -> None:
    data_dir = tmp_path / "images"
    nested = data_dir / "shop" / "winter"
    nested.mkdir(parents=True)
    parent = [0.5, 0.5, 0.4, 0.6]
    sidecar = nested / "nested.json"
    _write_json(
        sidecar,
        [
            {"cls": "top", "region": "length", "box": parent, "attrs": {"length": "cropped"}},
            {"cls": "top", "region": "pattern", "box": [0.4, 0.4, 0.1, 0.1], "attrs": {"pattern": "plain"}},
        ],
    )
    assert epb.main(["--data-dir", str(data_dir)]) == 0
    assert _patterns(_read_json(sidecar))[0]["box"] == parent
    assert (tmp_path / "backup_json_before_pattern_expand" / "nested.json").exists()
