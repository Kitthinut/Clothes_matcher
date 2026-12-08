# Raja Fashion — project and workflow reference

This guide explains how the project fits together, which workflow to choose,
what each stage reads and writes, and how to run it on Windows. The detailed
staged-pipeline notes are also in [`README_pipeline.md`](./README_pipeline.md).

## Start here

There are two model workflows. They share the annotation files and split
policy, but produce different models:

| Workflow | What it predicts | Main entry points |
|---|---|---|
| **Legacy YOLO** | Attribute-region boxes and values in one detector | `train/train.py`, `train/test_models/tester.py`, `train/test_models/predict_image.py` |
| **Staged pipeline** | Worn context → garment boxes → per-garment attribute heads | Implementations and commands live in `train/pipeline/` |

Use the legacy workflow if you need to keep using existing `model_vN.pt`
weights or the existing search and single-photo GUI. Use the staged workflow
for the garment-detector / masked-attribute-classifier design. Both may be used
from the same source annotations; neither requires relabelling images.

## System workflow

```mermaid
flowchart TD
    PHOTO["Source photos"] --> LABEL["Annotate with annotate/label.py"]
    LABEL --> JSON["Sidecars: regions, values, worn, done"]
    JSON --> SHARED["train/build_dataset.py<br/>shared split + clipped labels + head_status.json"]

    SHARED --> LEGACY["Legacy path<br/>train.py → model_vN.pt"]
    LEGACY --> EVAL["test_models/tester.py"]
    LEGACY --> LEGACY_PRED["test_models/predict_image.py"]
    LEGACY_PRED --> SEARCH["search/search.py / live_demo.py"]

    SHARED --> GDATA["pipeline/build_garment_dataset.py"]
    GDATA --> GMODEL["pipeline/train_garment.py → garment_vN.pt"]
    SHARED --> ADATA["pipeline/build_attr_dataset.py<br/>garment crops + masked targets"]
    ADATA --> AMODEL["pipeline/train_attr.py → attr_vN.pt"]
    SHARED --> WMODEL["pipeline/train_worn.py → worn_vN.pt"]
    GMODEL --> STAGED["pipeline/predict.py<br/>worn context + garments + attributes"]
    AMODEL --> STAGED
    WMODEL --> STAGED
    STAGED --> REVIEW["pipeline/suggest_labels.py<br/>separate suggestions / pseudo-labels"]
```

In the staged route, `head_status.json` is the hand-off between annotation and
training data builders. The three trained models come together only at
inference; the worn result is context, not a hard filter.

## Project map

```text
raja_fashion/
├── annotate/
│   ├── label.py                      # Annotation GUI and sidecar writer
│   ├── check_photos.py               # Photo checks and optional preparation
│   ├── validate.py                   # Sidecar/schema validation
│   ├── pack.py                       # Optional contributor pack creation
│   └── labeling_config/schema.yaml   # Allowed classes, regions, values, merges
├── train/
│   ├── build_dataset.py              # Legacy dataset + shared split/status builder
│   ├── train.py                      # Legacy one-detector training
│   ├── pipeline/                     # Staged builders, trainers, inference, review
│   ├── tests/                        # Focused tests
│   ├── fix-data/                     # Explicit JSON maintenance utilities
│   └── test_models/
│       ├── tester.py                 # Legacy detector evaluation and reports
│       ├── tester_popup.py           # Resizable tester results/context view
│       └── predict_image.py          # Legacy single-photo GUI/CLI
├── search/
│   ├── search.py                     # Existing closet search
│   ├── color_detect.py               # HSV-based color description
│   └── live_demo.py                  # Existing webcam demo
├── data/                             # Source photos and annotation sidecars
├── README.md                         # Project introduction
└── README_pipeline.md                # Staged pipeline quick guide
```

Generated datasets and model files are written under `train/multi-models/`.
They are outputs, not replacements for the source photos or sidecar JSONs.

## Data and annotation contract

`annotate/labeling_config/schema.yaml` is the source of truth for garment
classes, annotation regions, and allowed attribute values:

- Garments: `top`, `bottom`.
- Top regions include length, button, neck, pattern, and left/right sleeves.
- Bottom regions include length, pattern, and fit.
- A JSON `objects[]` entry contains a garment class, region, normalized
  `[x_center, y_center, width, height]` box, and region attributes.
- The annotator stores sleeve values under `sleeve`; the region identifies
  `sleeve_left` or `sleeve_right`. Pattern may have multiple boxes.

The annotator writes a boolean `done` flag when it saves. Old sidecars without
the field are treated as not done. `worn` is image-level context; the annotator
uses `on_body` and `flat`.

The shared builder writes `train/multi-models/dataset/head_status.json`. For
each garment and each valid head, it records:

| Status | Meaning |
|---|---|
| `labelled` | A valid value is known. |
| `na` | The photo is marked done and that head is absent on this garment. |
| `unknown` | The photo is not done and the head is absent, or its region is present but its value is missing, invalid, or conflicting. |

`N/A` becomes a classifier target only for `na`; `unknown` is represented as
`-1` and ignored by masked loss. This avoids treating unlabelled heads as
background or as confirmed absence.

### Split policy

The default is 70% train, 15% validation, and 15% test. The shared `split_of`
helper assigns a stable hash using the relative source JSON path and, when
available, the worn condition. Percentages are approximate for small datasets,
not exact quotas. New builders consume the split in `head_status.json`;
generated flip/greyscale twins stay in their source image's split.

`build_dataset.py` clips boxes to the image bounds while building data. It does
not rewrite the source annotation JSON. Optional `schema.yaml:value_merges`
change training labels only; they do not relabel source files.

## Recommended workflow: staged model

Run commands from `train/` unless a command says otherwise. Install dependencies
from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r annotate\requirements.txt
python -m pip install -r train\requirements.txt
```

### 1. Prepare and annotate photos

```powershell
cd annotate
python check_photos.py ..\data\my_photos
python label.py ..\data\my_photos
python validate.py ..\data\my_photos
```

Check and validate annotations before model-data generation. Packing is
optional; it is for contributor hand-off, not required for local training.

### 2. Build the shared dataset and status file

```powershell
cd ..\train
python build_dataset.py --cli
```

This creates the legacy YOLO dataset and `head_status.json`. It is the required
first dataset step for the staged builders. Its output can be rebuilt safely
from source data; it does not edit the source annotations.

### 3. Train the garment detector

```powershell
python pipeline/train_garment.py --epochs 100
# Optional twins, assigned to the source split:
python pipeline/train_garment.py --flip --greyscale
```

The builder creates a two-class (`top`, `bottom`) YOLO dataset from grouped
region boxes, preferring length/pattern/fit boxes where available. Outputs are
`garment_vN.pt` and `garment_vN.meta.json`.

### 4. Build crops and train attribute heads

```powershell
python pipeline/build_attr_dataset.py
python pipeline/train_attr.py --epochs 50
# Optional cross-validation using only the training split:
python pipeline/train_attr.py --kfold 5
```

The crop builder writes `dataset_attr/labels.csv`, crops, and
`attr_report.json`. The classifier uses a MobileNetV3-small backbone, class
weights, light color/affine augmentation, masked cross-entropy, and validation
early stopping. Neck and sleeve heads use the upper view of top crops rather
than a separate small-region detector. Horizontal flips are avoided for these
crops because they would swap sleeve sides.

Outputs are `attr_vN.pt` and `attr_vN.meta.json`; metadata includes classes,
counts, validation thresholds, and per-head validation/test metrics.

### 5. Train worn-state context

```powershell
python pipeline/train_worn.py --epochs 50
```

This builds the image-level classifier dataset from the same split records,
logs the exact `worn` strings found, and stops if values are missing or
unexpected. `flat`, `hanging`, `flat_hanging`, and `flat/hanging` map to one
flat/hanging class; `on_body` is the other. Outputs are `worn_vN.pt` and
`worn_vN.meta.json`.

### 6. Predict and review suggestions

```powershell
python pipeline/predict.py ..\data\sample.jpg
python pipeline/suggest_labels.py
```

`predict.py` combines the latest worn, garment, and attribute models. Worn
probabilities are soft context only; they never suppress garment or attribute
predictions. Attribute output includes the top two values and confidence
threshold information.

`suggest_labels.py` processes heads marked `unknown` and writes to separate
suggestions/pseudo-label folders. Predictions at or above 0.8 confidence are
marked pseudo-labels; lower-confidence cases are sorted for review. It does not
write to source annotation JSONs.

## Compatibility workflow: one YOLO detector

The legacy workflow remains supported:

```powershell
cd train
# Train without optional flip/greyscale twin datasets.
python train.py --cli
# Train the same detector with generated flip and greyscale twins added.
python train.py --cli --flip --greyscale
# Evaluate every trained legacy model across the default train/val/test splits.
python test_models\tester.py --cli --all
# Predict on this one image; this does not run a dataset evaluation.
python test_models\predict_image.py ..\data\sample.jpg
```

`train.py` defaults to `yolo11n`, square training, and `imgsz=800`; `--rect`
opts into rectangular training. `--flip` uses mirrored twins with left/right
sleeve labels swapped. The trainer retains the existing class-selection and
versioning behavior, writing `model_vN.pt`, `model_vN.meta.json`, and
`model_vN.categories.json`. Per-class confidence thresholds are tuned on the
validation split and saved in metadata.

`test_models/tester.py` evaluates legacy detector weights. It reports box and
label metrics, worn-condition summaries, and per-head accuracy/macro-F1 on
labelled targets. The separate attribute trainer reports its own classifier
metrics in `attr_vN.meta.json`; the legacy tester is not the evaluator for
`attr_vN.pt`.

The legacy closet search and webcam demo remain in `search/`; they consume the
legacy detector workflow. Staged inference is implemented in
`train/pipeline/predict.py`.

## Safe data maintenance

Dataset builders copy source images and leave annotation JSONs unchanged. The
clipping helper is preview-only unless explicitly applied:

```powershell
cd train
python fix-data\clip_boxes.py --data-dir ..\data
python fix-data\clip_boxes.py --data-dir ..\data --apply
```

`--apply` creates backups under `backup_json_before_box_clip/` before writing
changes. Pattern-box expansion also modifies sidecars when run; preview it
first with `python fix-data\expand_pattern_box.py --data-dir ..\data --dry-run`.
Do not run either JSON fixer unless those source changes are intended.

## File guide

| File | Role |
|---|---|
| `annotate/label.py` | GUI labeling, worn value, completion flag, JSON saving. |
| `annotate/validate.py` | Check sidecars against the schema. |
| `train/build_dataset.py` | Shared splits, clipped YOLO labels, head-status sidecar, legacy dataset. |
| `train/train.py` | Existing versioned single-detector training. |
| `train/pipeline/build_garment_dataset.py` / `train/pipeline/train_garment.py` | Two-class garment data and detector. |
| `train/pipeline/build_attr_dataset.py` / `train/pipeline/train_attr.py` | Garment crops, masked targets, multi-head classifier. |
| `train/pipeline/train_worn.py` | Worn dataset creation and image classifier. |
| `train/pipeline/predict.py` | Staged-model inference. |
| `train/pipeline/suggest_labels.py` | Separate suggestions and pseudo-label outputs. |
| `train/tests/` | Focused pipeline, augmentation, and JSON utility tests. |
| `train/test_models/tester.py` | Legacy detector evaluation and reports. |
| `train/test_models/tester_popup.py` | Tester result/context viewer. |
| `train/test_models/predict_image.py` | Legacy detector photo GUI/CLI. |
| `search/search.py` / `search/live_demo.py` | Existing closet search and webcam workflows. |

For runnable staged-pipeline examples and output details, see
[`README_pipeline.md`](./README_pipeline.md). For annotation rules, see
[`annotate/HOW_TO_LABEL.md`](./annotate/HOW_TO_LABEL.md).
