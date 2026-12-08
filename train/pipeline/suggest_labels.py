#!/usr/bin/env python3
"""Write review-only suggestions for heads still marked unknown."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

try:
    from .predict import predict_image
except ImportError:
    from predict import predict_image

DEFAULT_DATA = ROOT.parent / "data"
DEFAULT_DATASET = ROOT / "multi-models" / "dataset"
DEFAULT_MODELS = ROOT / "multi-models"
DEFAULT_SUGGESTIONS = ROOT / "multi-models" / "suggestions"
DEFAULT_PSEUDO = ROOT / "multi-models" / "pseudo_labels"
AUTO_ACCEPT_CONFIDENCE = 0.8


def _iou(first, second) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _safe_output_name(source_json: str) -> str:
    stem = Path(source_json).stem
    digest = hashlib.sha1(source_json.encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{digest}.json"


def suggest_labels(data_dir: Path, source_dataset: Path, models_dir: Path, *,
                   suggestions_dir: Path = DEFAULT_SUGGESTIONS,
                   pseudo_dir: Path = DEFAULT_PSEUDO,
                   confidence_threshold: float = AUTO_ACCEPT_CONFIDENCE,
                   device: str | None = None) -> dict:
    data_dir, source_dataset, models_dir = (
        Path(data_dir).resolve(), Path(source_dataset).resolve(), Path(models_dir).resolve()
    )
    suggestions_dir, pseudo_dir = (
        Path(suggestions_dir).resolve(), Path(pseudo_dir).resolve()
    )
    if not AUTO_ACCEPT_CONFIDENCE <= confidence_threshold <= 1.0:
        raise ValueError("auto-accept threshold must be between 0.8 and 1")
    if any(
        path == data_dir or data_dir in path.parents
        for path in (suggestions_dir, pseudo_dir)
    ):
        raise ValueError("suggestion outputs must be outside the source data folder")
    if suggestions_dir == pseudo_dir:
        raise ValueError("suggestions and pseudo-labels must use separate folders")
    status_path = source_dataset / "head_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"head status not found: {status_path}")
    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    records = status_data.get("images") if isinstance(status_data, dict) else None
    if not isinstance(records, dict):
        raise ValueError(f"invalid head status file: {status_path}")
    suggestions_dir.mkdir(parents=True, exist_ok=True)
    pseudo_dir.mkdir(parents=True, exist_ok=True)

    written_suggestions = written_pseudo = review_count = unknown_count = 0
    review_queue = []
    for source_json, record in sorted(records.items()):
        targets = [
            (garment, head)
            for garment in record.get("garments", [])
            for head, state in (garment.get("heads") or {}).items()
            if state.get("status") == "unknown"
        ]
        if not targets:
            continue
        image_path = data_dir / str(record["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"source image missing for {source_json}: {image_path}")
        prediction = predict_image(image_path, models_dir, device=device)
        detected = prediction.get("garments") or []
        image_width, image_height = _image_size(image_path)
        garment_suggestions = []
        for garment, head in targets:
            unknown_count += 1
            x, y, width, height = garment["box"]
            target_box = [
                (x - width / 2) * image_width,
                (y - height / 2) * image_height,
                (x + width / 2) * image_width,
                (y + height / 2) * image_height,
            ]
            matches = [
                item for item in detected if item.get("garment") == garment.get("cls")
            ]
            matched = max(
                matches,
                key=lambda item: _iou(target_box, item.get("box", [0, 0, 0, 0])),
                default=None,
            )
            candidates = ((matched or {}).get("attributes") or {}).get(head) or []
            if not candidates:
                continue
            best = dict(candidates[0])
            suggestion = {
                "garment_id": garment.get("id"),
                "garment_type": garment.get("cls"),
                "head": head,
                "value": best["class"],
                "confidence": best["confidence"],
                "adjusted_confidence": best["adjusted_confidence"],
                "threshold": best["threshold"],
                "accepted": best["adjusted_confidence"] >= confidence_threshold,
            }
            garment_suggestions.append(suggestion)
            if suggestion["accepted"]:
                written_pseudo += 1
            else:
                review_count += 1
                review_queue.append({
                    "source_json": source_json,
                    "source_image": record["image"],
                    "suggestion": suggestion,
                    "uncertainty": round(1.0 - suggestion["adjusted_confidence"], 6),
                })

        payload = {
            "source_json": source_json,
            "source_image": record["image"],
            "pseudo": False,
            "unknown_heads": sum(
                1 for garment in record.get("garments", [])
                for state in (garment.get("heads") or {}).values()
                if state.get("status") == "unknown"
            ),
            "suggestions": garment_suggestions,
        }
        (suggestions_dir / _safe_output_name(source_json)).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        written_suggestions += 1
        pseudo_path = pseudo_dir / _safe_output_name(source_json)
        accepted = [item for item in garment_suggestions if item["accepted"]]
        if accepted:
            pseudo_payload = {
                "source_json": source_json,
                "source_image": record["image"],
                "pseudo": True,
                "confidence_threshold": confidence_threshold,
                "accepted_suggestions": accepted,
            }
            pseudo_path.write_text(
                json.dumps(pseudo_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        elif pseudo_path.exists():
            pseudo_path.unlink()

    review_queue.sort(key=lambda item: (-item["uncertainty"], item["source_json"]))
    queue_path = suggestions_dir / "review_queue.json"
    queue_path.write_text(
        json.dumps(review_queue, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "images_with_unknown_heads": written_suggestions,
        "unknown_heads": unknown_count,
        "pseudo_labels_written": written_pseudo,
        "review_items": review_count,
        "review_queue": str(queue_path),
        "suggestions_dir": str(suggestions_dir),
        "pseudo_dir": str(pseudo_dir),
        "confidence_threshold": confidence_threshold,
    }
    print("Suggestion summary: " + json.dumps(summary, ensure_ascii=False))
    return summary


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Suggest labels for unknown heads without editing source JSON."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--suggestions", type=Path, default=DEFAULT_SUGGESTIONS)
    parser.add_argument("--pseudo-labels", type=Path, default=DEFAULT_PSEUDO)
    parser.add_argument("--threshold", type=float, default=AUTO_ACCEPT_CONFIDENCE)
    parser.add_argument("--device")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    suggest_labels(
        args.data, args.source_dataset, args.models,
        suggestions_dir=args.suggestions, pseudo_dir=args.pseudo_labels,
        confidence_threshold=args.threshold, device=args.device,
    )


if __name__ == "__main__":
    main()
