#!/usr/bin/env python3
"""Run worn context, garment detection, and per-garment attribute prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

try:
    from ._bootstrap import TRAIN_DIR as ROOT
except ImportError:
    from _bootstrap import TRAIN_DIR as ROOT

try:
    from .train_attr import classify_crops, load_attribute_model
except ImportError:
    from train_attr import classify_crops, load_attribute_model

DEFAULT_MODELS = ROOT / "multi-models"
VALID_HEADS = {
    "top": ("length", "pattern", "neck", "sleeve_left", "sleeve_right"),
    "bottom": ("length", "fit", "pattern"),
}


def _latest_weights(models_dir: Path, prefix: str) -> Path:
    pointer = models_dir / f"{prefix}_latest.json"
    if pointer.is_file():
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        tag = payload.get("latest")
        if tag:
            path = models_dir / f"{tag}.pt"
            if path.is_file():
                return path
    candidates = []
    for path in models_dir.glob(f"{prefix}_v*.pt"):
        suffix = path.stem.removeprefix(f"{prefix}_v")
        if suffix.isdigit():
            candidates.append((int(suffix), path))
    if not candidates:
        raise FileNotFoundError(f"No {prefix} weights found in {models_dir}")
    return max(candidates, key=lambda row: row[0])[1]


def _yolo(model_path: Path):
    from ultralytics import YOLO
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    return YOLO(str(model_path))


def _names_by_id(names) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    return {index: str(name) for index, name in enumerate(names or [])}


def _classify_worn(model, image_path: Path, device: str | None) -> tuple[str, float, dict]:
    options = {"verbose": False}
    if device:
        options["device"] = device
    results = model.predict(str(image_path), **options)
    if not results or getattr(results[0], "probs", None) is None:
        raise RuntimeError(f"Worn classifier returned no class probabilities for {image_path}")
    names = _names_by_id(getattr(results[0], "names", None) or model.names)
    values = results[0].probs.data.detach().cpu().tolist()
    probabilities = {names[index]: float(value) for index, value in enumerate(values)}
    label = max(probabilities, key=probabilities.get)
    return label, probabilities[label], probabilities


def predict_image(image_path: Path, models_dir: Path = DEFAULT_MODELS, *,
                  garment_weights: Path | None = None,
                  attr_weights: Path | None = None,
                  worn_weights: Path | None = None,
                  device: str | None = None) -> dict:
    image_path = Path(image_path).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    models_dir = Path(models_dir).resolve()
    garment_weights = Path(garment_weights).resolve() if garment_weights else (
        _latest_weights(models_dir, "garment"))
    worn_weights = Path(worn_weights).resolve() if worn_weights else (
        _latest_weights(models_dir, "worn"))
    attr_weights = Path(attr_weights).resolve() if attr_weights else (
        _latest_weights(models_dir, "attr"))

    worn_model = _yolo(worn_weights)
    garment_model = _yolo(garment_weights)
    attr_model, attr_meta, attr_classes, attr_device, transform = load_attribute_model(
        attr_weights, device_name=device)
    worn_label, worn_confidence, worn_probabilities = _classify_worn(
        worn_model, image_path, device)
    context_factor = 0.8 + 0.2 * worn_confidence

    options = {"verbose": False}
    if device:
        options["device"] = device
    detections = garment_model.predict(str(image_path), **options)
    names = _names_by_id(getattr(detections[0], "names", None) or garment_model.names) \
        if detections else _names_by_id(garment_model.names)
    results = []
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
        for detection in detections or []:
            boxes = getattr(detection, "boxes", None)
            if boxes is None:
                continue
            coordinates = boxes.xyxy.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            box_scores = boxes.conf.detach().cpu().tolist()
            for coords, raw_id, box_score in zip(coordinates, class_ids, box_scores):
                class_id = int(raw_id)
                garment_type = names.get(class_id, "")
                if garment_type not in VALID_HEADS:
                    continue
                left, top, right, bottom = [
                    max(0, min(limit, round(value)))
                    for value, limit in zip(coords, (image.width, image.height,
                                                     image.width, image.height))
                ]
                if left >= right or top >= bottom:
                    continue
                full_crop = image.crop((left, top, right, bottom))
                if garment_type == "top":
                    upper_crop = image.crop((
                        left, top, right,
                        min(bottom, top + max(1, round((bottom - top) * 0.55))),
                    ))
                else:
                    upper_crop = full_crop
                head_predictions = classify_crops(
                    attr_model, full_crop, upper_crop, attr_classes,
                    attr_device, transform,
                )
                attributes = {}
                for head in VALID_HEADS[garment_type]:
                    candidates = []
                    for prediction in head_predictions.get(head, []):
                        value = prediction["class"]
                        raw_confidence = float(prediction["confidence"])
                        adjusted = raw_confidence * context_factor
                        threshold = float(
                            (attr_meta.get("thresholds") or {})
                            .get(head, {}).get(value, 0.5)
                        )
                        candidates.append({
                            "class": value,
                            "confidence": round(raw_confidence, 6),
                            "adjusted_confidence": round(adjusted, 6),
                            "threshold": threshold,
                            "accepted": adjusted >= threshold,
                        })
                    attributes[head] = candidates[:2]
                results.append({
                    "garment": garment_type,
                    "box": [left, top, right, bottom],
                    "detection_confidence": round(float(box_score), 6),
                    "attributes": attributes,
                })

    return {
        "image": str(image_path),
        "worn_context": {
            "class": worn_label,
            "confidence": round(worn_confidence, 6),
            "probabilities": worn_probabilities,
            "adjustment_factor": round(context_factor, 6),
            "used_as_hard_filter": False,
        },
        "garments": results,
    }


def _draw_result(image_path: Path, result: dict, output_path: Path) -> None:
    with Image.open(image_path) as opened:
        canvas = opened.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for garment in result.get("garments", []):
        box = garment["box"]
        draw.rectangle(box, outline="orange", width=3)
        lines = [str(garment["garment"])]
        for head, values in garment.get("attributes", {}).items():
            if values:
                lines.append(f"{head}: {values[0]['class']} {values[0]['adjusted_confidence']:.0%}")
        draw.text((box[0], max(0, box[1] - 14)), " | ".join(lines), fill="orange")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict worn state, garment boxes, and per-garment attributes."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--garment-weights", type=Path)
    parser.add_argument("--attr-weights", type=Path)
    parser.add_argument("--worn-weights", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path,
                        help="optional path to save an annotated preview image")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    result = predict_image(
        args.image, args.models, garment_weights=args.garment_weights,
        attr_weights=args.attr_weights, worn_weights=args.worn_weights,
        device=args.device,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output:
        _draw_result(Path(args.image), result, args.output)


if __name__ == "__main__":
    main()
