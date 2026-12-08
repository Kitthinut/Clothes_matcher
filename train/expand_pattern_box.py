"""Compatibility launcher for the utility now in train/fix-data/."""

from __future__ import annotations

import runpy
from pathlib import Path

_utility = Path(__file__).parent / "fix-data" / "expand_pattern_box.py"
_namespace = runpy.run_path(str(_utility), run_name="expand_pattern_box")
for _name in (
    "calc_intersection_area",
    "find_parent_box",
    "is_center_inside",
    "is_system_json",
    "main",
    "process_json_file",
):
    globals()[_name] = _namespace[_name]

if __name__ == "__main__":
    raise SystemExit(main())
