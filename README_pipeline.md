# Fashion model pipeline

This pipeline keeps the original combined YOLO model available and adds a
separate garment detector, masked attribute classifier, worn-state classifier,
and prediction/review tools. Dataset builders copy source images; they do not
edit annotation JSONs.

Run commands from `train/`. Install the project dependencies first with
`python -m pip install -r requirements.txt`.
The staged implementations live in `pipeline/`, and focused tests are in
`tests/`.

## 1. Annotate and build shared status/splits

Annotate images with `annotate/label.py`. The per-photo **done** toggle is
stored in each sidecar as a boolean; older sidecars without it are treated as
not done.

```powershell
python build_dataset.py --cli
```

This creates `multi-models/dataset/`, including the legacy YOLO labels and
`head_status.json`. The shared split is a stable hash of the source JSON path
and worn condition, with the default 70/15/15 percentages. All new builders
reuse that recorded split, so garments and augmentation twins stay with their
source image. The hash gives approximate percentages rather than exact
stratified counts.

For each garment, `head_status.json` records each valid head as:

- `labelled`: a known attribute value;
- `na`: the photo is marked done and that head has no annotation;
- `unknown`: the photo is not done, or the head's region is present but has no
  attribute value / conflicting values.

## 2. Keep the original YOLO pipeline

The existing command remains supported and `yolo11n` remains its default:

```powershell
# Train the legacy detector without optional flip/greyscale twin datasets.
python train.py --cli
# Train the same detector with generated flip and greyscale twins added.
python train.py --cli --flip --greyscale
# Evaluate every trained legacy model on the default train/val/test splits.
python test_models\tester.py --cli --all
# Run prediction on one photo instead of evaluating a dataset split.
python test_models\predict_image.py ..\data\sample.jpg
```

Training is square by default at `--imgsz 800`; `--rect` opts into rectangular
training. The legacy model is versioned as `model_vN.pt`; its metadata retains
class/category information and validation-tuned per-class confidence
thresholds. `tester.py` continues to support these models and ignores
predictions for attribute heads an image never labels.

## 3. Train the garment detector

```powershell
python pipeline/build_garment_dataset.py
python pipeline/train_garment.py --epochs 100
# Optional image twins, assigned to the source image's split:
python pipeline/train_garment.py --flip --greyscale
```

The builder creates a two-class YOLO dataset (`top`, `bottom`) under
`multi-models/dataset_garment/`. It uses the union of a garment's region boxes,
preferring `length`, `pattern`, or `fit` boxes. Versioned outputs are
`garment_vN.pt` and `garment_vN.meta.json`.

## 4. Train masked attribute heads

```powershell
python pipeline/build_attr_dataset.py
python pipeline/train_attr.py --epochs 50
# Optional cross-validation across the training split:
python pipeline/train_attr.py --kfold 5
```

`build_attr_dataset.py` writes padded garment crops, `labels.csv`, and
`attr_report.json` under `multi-models/dataset_attr/`. Unknown or invalid
targets are `-1` and are excluded from cross-entropy; `N/A` is a real target
only for done photos. The trainer uses a pretrained MobileNetV3-small backbone,
class weights, light color/affine augmentation, masked loss, and early stopping.
Neck and sleeve heads use the upper 55% view of top crops; this reuses the same
backbone instead of training a second small-region detector. Horizontal flips
are intentionally not used for these crops because they would swap sleeve
sides without corresponding target changes.

Outputs are `attr_vN.pt` and `attr_vN.meta.json`; the metadata includes heads,
classes, counts, validation thresholds, and per-head metrics.

## 5. Train worn-state context

```powershell
python pipeline/train_worn.py --epochs 50
```

The builder uses the same split and copies images to
`multi-models/dataset_worn/{train,val,test}/`. It prints the exact worn strings
found and stops on missing or unexpected values. The supported source values
are `on_body`, `flat`, `hanging`, `flat_hanging`, and `flat/hanging`; flat
variants map to one training class. Outputs are `worn_vN.pt` and
`worn_vN.meta.json`.

## 6. Predict with staged models

```powershell
# Run staged worn-state, garment, and attribute prediction on one image.
python pipeline/predict.py path/to/image.jpg
```

Prediction returns the worn probabilities as soft context, garment boxes, and
the top two attribute predictions with raw/adjusted confidence and each
class's threshold. Worn output never hard-filters attributes. Attribute
evaluation reports accuracy and macro-F1 per head, garment type, and worn
condition, using labelled targets only.

## 7. Suggest labels for review

```powershell
python pipeline/suggest_labels.py
```

Suggestions are written separately under `multi-models/suggestions/`. Outputs
at or above 0.8 confidence are placed in clearly marked pseudo-label files;
lower-confidence predictions are ordered for manual review. This tool never
writes to source annotation JSONs.

## Data-fix utilities

The `train/fix-data/` folder contains JSON maintenance utilities. Box clipping
is preview-only by default:

```powershell
python fix-data/clip_boxes.py --data-dir ../data
python fix-data/clip_boxes.py --data-dir ../data --apply
```

`--apply` is required to change JSON files and saves originals under
`backup_json_before_box_clip/`. Pattern-box expansion is also available as
`python fix-data/expand_pattern_box.py`; it modifies sidecars when run and
creates backups, so use its `--dry-run` option to preview first.
