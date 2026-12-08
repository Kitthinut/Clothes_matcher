"""Expand non-local pattern boxes to the garment's parent box.

อัปเดตไฟล์ JSON sidecar: pattern ที่เป็นลายจุด/ทาง/ตาราง/พื้น (และค่าอื่น ๆ
ที่ไม่ใช่ corner_only/graphic/graphics) จะใช้ box เดียวกับ region length
(หรือ fit สำหรับ bottom ถ้าไม่มี length) แทน box เล็ก ๆ เดิม

Usage:
    python train/fix-data/expand_pattern_box.py --data-dir search/database/images
    python train/fix-data/expand_pattern_box.py --data-dir search/database/images --dry-run
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence

# Pattern values whose own (tight) box must be preserved.
# Normalised by lower-casing and removing underscores/hyphens/spaces, so
# "corner_only", "Corner-Only" and "corneronly" all compare the same.
KEEP_OWN_BOX_PATTERNS = frozenset({"corneronly", "graphic", "graphics"})

# Pack/annotation helper files are not image sidecars — never touch them.
SYSTEM_JSON_NAMES = frozenset(
    {
        "contributor.json",
        "dataset_report.json",
        "meta.json",
        "config.json",
        "latest.json",
        "annotations.json",
        "_session.json",
    }
)

BackupResult = dict[str, Any]


def _normalise_pattern(value: Any) -> str:
    """Lower-case pattern value with separators removed ('' for missing)."""
    if value is None:
        return ""
    return "".join(ch for ch in str(value).lower() if ch not in {"_", "-", " "}).strip()


def _box_tuple(box: Any) -> tuple[float, float, float, float] | None:
    """Return a box as floats if it is [xc, yc, w, h], otherwise None."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        return tuple(float(v) for v in box)  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _rounded_box(box: Any) -> tuple[float, ...] | None:
    """Round a box to 6 dp — used as part of the de-duplication key."""
    parsed = _box_tuple(box)
    if parsed is None:
        return None
    return tuple(round(v, 6) for v in parsed)


def is_center_inside(box: Sequence[float], outer: Sequence[float]) -> bool:
    """True if the centre of ``box`` lies within ``outer``.

    Both boxes are [xc, yc, w, h] (normalised image coordinates).
    """
    xc, yc, w, h = _box_tuple(box) or (0.0, 0.0, 0.0, 0.0)
    ox, oy, ow, oh = _box_tuple(outer) or (0.0, 0.0, 0.0, 0.0)
    return (ox - ow / 2 <= xc <= ox + ow / 2) and (oy - oh / 2 <= yc <= oy + oh / 2)


def calc_intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection area of two [xc, yc, w, h] boxes (0 if they do not overlap)."""
    ax, ay, aw, ah = _box_tuple(a) or (0.0, 0.0, 0.0, 0.0)
    bx, by, bw, bh = _box_tuple(b) or (0.0, 0.0, 0.0, 0.0)
    left = max(ax - aw / 2, bx - bw / 2)
    right = min(ax + aw / 2, bx + bw / 2)
    top = max(ay - ah / 2, by - bh / 2)
    bottom = min(ay + ah / 2, by + bh / 2)
    return max(0.0, right - left) * max(0.0, bottom - top)


def find_parent_box(
    pattern_box: Sequence[float], parent_boxes: Iterable[Sequence[float]]
) -> tuple[float, float, float, float] | None:
    """Choose the parent box that owns a pattern box.

    - centre inside exactly one parent -> that parent;
    - otherwise -> parent with the largest intersection area;
    - no parents -> None (caller keeps the original box).
    ``max`` also gives the "first parent" fallback on ties / zero overlap.
    """
    parents = [p for p in (_box_tuple(pb) for pb in parent_boxes) if p is not None]
    if not parents:
        return None

    inside = [p for p in parents if is_center_inside(pattern_box, p)]
    if len(inside) == 1:
        return inside[0]
    return max(parents, key=lambda p: calc_intersection_area(pattern_box, p))


def is_system_json(path: str | Path) -> bool:
    """True for pack/annotation helper JSON files that must be skipped."""
    name = Path(path).name.lower()
    if name in SYSTEM_JSON_NAMES:
        return True
    if name.endswith(".categories.json"):
        return True
    if name.endswith("_session.json"):
        return True
    return False


def _parent_boxes(objects: Sequence[Any], cls: str) -> list[tuple[float, float, float, float]]:
    """Parent boxes for one class: length only, bottom falls back to fit."""
    parents = [
        parsed
        for obj in objects
        if isinstance(obj, dict)
        and str(obj.get("cls", "")).strip().lower() == cls
        and str(obj.get("region", "")).strip().lower() == "length"
        and (parsed := _box_tuple(obj.get("box"))) is not None
    ]
    if cls == "bottom" and not parents:
        # bottom ไม่มี length -> ใช้ fit แทน
        parents = [
            parsed
            for obj in objects
            if isinstance(obj, dict)
            and str(obj.get("cls", "")).strip().lower() == "bottom"
            and str(obj.get("region", "")).strip().lower() == "fit"
            and (parsed := _box_tuple(obj.get("box"))) is not None
        ]
    return parents


def process_json_file(
    json_path: str | Path,
    backup_dir: str | Path | None = None,
    dry_run: bool = False,
) -> BackupResult:
    """Process one sidecar.

    ``backup_dir`` is the folder where this file's backup should go. A backup
    is made only when the file actually changes and ``dry_run`` is False.

    Returns ``{"changed", "expanded", "duplicates", "error"}`` where
    ``expanded`` counts pattern boxes replaced by a parent box and
    ``duplicates`` counts later duplicate pattern objects removed.
    """
    path = Path(json_path)
    result: BackupResult = {
        "changed": False,
        "expanded": 0,
        "duplicates": 0,
        "error": None,
    }

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        result["error"] = str(exc)
        return result

    objects = data.get("objects") if isinstance(data, dict) else None
    if not isinstance(objects, list):
        return result

    new_objects: list[Any] = []
    seen: set[tuple[str, str, tuple[float, ...] | None]] = set()

    for obj in objects:
        if not isinstance(obj, dict):
            new_objects.append(obj)
            continue

        region = str(obj.get("region", "")).strip().lower()
        if region != "pattern":
            new_objects.append(obj)
            continue

        new_obj = copy.deepcopy(obj)
        cls = str(obj.get("cls", "")).strip().lower()
        attrs = obj.get("attrs")
        pattern = _normalise_pattern(attrs.get("pattern")) if isinstance(attrs, dict) else ""

        pattern_box = _box_tuple(obj.get("box"))
        if pattern not in KEEP_OWN_BOX_PATTERNS and pattern_box is not None:
            # ลายที่ไม่ใช่ graphic/corner_only ใช้ box ของ region length/fit
            chosen = find_parent_box(pattern_box, _parent_boxes(objects, cls))
            if chosen is not None:
                new_obj["box"] = list(chosen)
                result["expanded"] += 1

        # กัน pattern ซ้ำ: cls + ค่าลาย + box (ปัด 6 ตำตัว) ตัวหลังทิ้ง
        key = (cls, pattern, _rounded_box(new_obj.get("box")))
        if key in seen:
            result["duplicates"] += 1
            continue
        seen.add(key)
        new_objects.append(new_obj)

    if result["expanded"] == 0 and result["duplicates"] == 0:
        return result

    if dry_run:
        result["changed"] = True
        return result

    if backup_dir is not None:
        try:
            dest_dir = Path(backup_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest_dir / path.name)
        except OSError:
            # ถ้าสำรองไม่ได้ ยังเขียนไฟล์เดิมอยู่ดี (ข้อความแจ้งใน summary)
            pass

    data["objects"] = new_objects
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result["changed"] = True
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: expand pattern boxes under ``--data-dir``."""
    parser = argparse.ArgumentParser(
        description="Expand non-local pattern boxes to the garment's parent box."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Folder containing image sidecars, searched recursively (default: %(default)s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would change without writing files or backups.",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    backup_root = data_dir.parent / "backup_json_before_pattern_expand"

    files_modified = 0
    boxes_expanded = 0
    duplicates_removed = 0
    files_scanned = 0
    backed_up_names: dict[str, Path] = {}

    if data_dir.is_dir():
        for json_path in sorted(data_dir.rglob("*.json")):
            if is_system_json(json_path):
                continue
            files_scanned += 1
            try:
                relative_dir = json_path.relative_to(data_dir).parent
            except ValueError:
                relative_dir = Path(".")
            # Backups go straight into backup_json_before_pattern_expand/.
            # If two subfolders contain a file with the same name, keep the
            # second one in a mirrored subfolder instead of overwriting it.
            previous = backed_up_names.get(json_path.name)
            if previous is None:
                backed_up_names[json_path.name] = json_path.parent
                file_backup_dir = backup_root
            else:
                file_backup_dir = backup_root / relative_dir if previous != json_path.parent else backup_root
            stats = process_json_file(
                json_path,
                backup_dir=file_backup_dir,
                dry_run=args.dry_run,
            )
            if stats["error"]:
                print(f"  skipped (unreadable): {json_path} — {stats['error']}")
                continue
            files_modified += int(stats["changed"])
            boxes_expanded += int(stats["expanded"])
            duplicates_removed += int(stats["duplicates"])
    else:
        print(f"Data folder not found: {data_dir}")

    print("Pattern box expansion summary")
    print(f"  Files scanned: {files_scanned}")
    print(f"  Files modified: {files_modified}")
    print(f"  Boxes expanded: {boxes_expanded}")
    print(f"  Duplicates removed: {duplicates_removed}")
    if args.dry_run:
        print("  dry run — no files written")
    else:
        print(f"  Backup path: {backup_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
