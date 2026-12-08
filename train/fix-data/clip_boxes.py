"""Preview or explicitly apply normalized box clipping to annotation sidecars."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parents[1]
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from build_dataset import clip_box
from expand_pattern_box import is_system_json


def clip_file(path: Path, apply: bool, backup_root: Path, data_dir: Path) -> tuple:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return 0, 0, str(exc)
    if not isinstance(data, dict) or not isinstance(data.get("objects"), list):
        return 0, 0, None

    changed = 0
    invalid = 0
    for obj in data["objects"]:
        if not isinstance(obj, dict):
            continue
        old_box = obj.get("box")
        new_box = clip_box(old_box)
        if new_box is None:
            if old_box is not None:
                invalid += 1
            continue
        if new_box != old_box:
            changed += 1
            obj["box"] = new_box

    if changed and apply:
        relative = path.relative_to(data_dir)
        backup = backup_root / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            raise FileExistsError(f"refusing to overwrite existing backup: {backup}")
        shutil.copy2(path, backup)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return changed, invalid, None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Clip out-of-frame normalized boxes in label JSON sidecars."
    )
    parser.add_argument("--data-dir", type=Path, default=TRAIN_DIR.parent / "data")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write changes after backing up originals (default is preview only)",
    )
    args = parser.parse_args(argv)
    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        parser.error(f"data folder not found: {data_dir}")

    backup_root = data_dir.parent / "backup_json_before_box_clip"
    scanned = modified = clipped = invalid = unreadable = 0
    for path in sorted(data_dir.rglob("*.json")):
        if is_system_json(path):
            continue
        scanned += 1
        changed, bad_boxes, error = clip_file(path, args.apply, backup_root, data_dir)
        modified += bool(changed)
        clipped += changed
        invalid += bad_boxes
        if error:
            unreadable += 1
            print(f"  skipped unreadable: {path} — {error}")
        elif changed:
            action = "clipped" if args.apply else "would clip"
            print(f"  {action}: {path} ({changed} boxes)")

    print("Box clipping summary")
    print(f"  Sidecars scanned: {scanned}")
    if args.apply:
        print(f"  Sidecars changed: {modified}")
    else:
        print(f"  Sidecars that would change: {modified}")
    print(f"  Boxes clipped: {clipped}")
    print(f"  Invalid boxes left unchanged: {invalid}")
    print(f"  Unreadable sidecars: {unreadable}")
    if not args.apply:
        print("  preview only — pass --apply to write changes")
    else:
        print(f"  Original JSON backups: {backup_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
