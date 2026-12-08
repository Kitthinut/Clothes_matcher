"""Make shared train modules and sibling pipeline scripts importable."""

from pathlib import Path
import sys

PIPELINE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = PIPELINE_DIR.parent

for _directory in (TRAIN_DIR, PIPELINE_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))
