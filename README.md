# FRA362-3 Group13 || Raja_fashion

[Project Reference — every file, rule and workflow](PROJECT_REFERENCE.md)

**Find the same (or almost the same) clothes from your own closet given any fashion reference photo.**

A complete open-source pipeline:

1. **Annotate** – label tops & bottoms with detailed attributes (and left/right sleeves)
2. **Train** – the legacy versioned YOLO detector (`python train.py`) or the
   optional garment / attribute / worn pipeline (`README_pipeline.md`)
3. **Search** – detect attributes + dominant color → rank your closet items

---

## Why this design?

| Goal | Decision |
|------|----------|
| Easy progressive training | Attribute-specific boxes: each training run adds classes to the next versioned model |
| Friends can help label | Clean JSON sidecar + strict photo checker + detailed HOW_TO_LABEL.md |
| Low storage | Only images + small JSON (no huge annotation databases) |
| Real-world usable | Color matching (HSV + curated palette) + attribute matching |
| Familiar stack | Ultralytics detection plus a small PyTorch multi-head classifier |

---

## Project structure

```
raja_fashion/
├── annotate/                  # Labeling tools (helpers will get this folder)
│   ├── check_photos.py        # Size + 4:3 ratio gate
│   ├── label.py               # Main labeling GUI
│   ├── validate.py            # Schema checker before you merge data
│   ├── HOW_TO_LABEL.md        # Detailed guide with examples
│   └── labeling_config/
│       └── schema.yaml        # Allowed classes & attributes
│
├── train/                     # Dataset building + YOLO training + evaluation + prediction
│   ├── tasks.yaml             # Legacy per-task definitions (individual models)
│   ├── build_dataset.py       # Legacy YOLO dataset + shared split/status builder
│   ├── train.py               # Legacy versioned multi-attribute YOLO trainer
│   ├── tester.py               # Combined tester: box/label diagnosis, metrics, reports
│   ├── predict_image.py       # GUI: upload a photo → boxes + labelled confidence panel
│   ├── select_models.py       # Shared popup / CLI model picker
│   ├── datasets/              # Legacy per-task datasets (git-ignored)
│   ├── runs/                  # Ultralytics/evaluation outputs (git-ignored)
│   └── multi-models/          # dataset/, model_vN.pt + model_vN.meta.json,
│                              # latest.json, config.json, multi.pt alias (git-ignored)
│
├── search/                    # Inference + closet search + live demo
│   ├── search.py              # Reference photo → ranked closet matches
│   ├── live_demo.py           # Webcam real-time detection
│   └── color_detect.py        # HSV dominant-color extraction
│
├── data/                      # Your photos + closet database (not in git)
│   └── closet/                # Put labeled closet items here
│
├── train/requirements.txt     # Python model/training dependencies
└── README.md                  # ← you are here
```

The original one-stage workflow remains supported by `build_dataset.py`,
`train.py`, `tester.py` and `predict_image.py`. The additional multi-stage
workflow and its independent builders/trainers are documented in
[`README_pipeline.md`](README_pipeline.md). The old `prepare_data.py` and
`build_dataset_multi.py` helpers were **removed**; their legacy functionality
lives in `build_dataset.py` (which exposes `build_multi_dataset` / `SCHEMA_PATH`).

---

## How the pieces work together

```mermaid
flowchart TD
    A[Raw photos] --> B[check_photos.py]
    B -->|size & 4:3 OK| C[label.py]
    C --> D[photo.json sidecars]
    D --> E[validate.py]
    E --> F[build_dataset.py + tasks.yaml]
    F --> G[YOLO dataset]
    G --> H[train.py: versioned multi detector]
    H --> I[model_vN.pt weights]
    I --> J[tester.py]
    J --> K{Good fit?}
    K -->|No| C
    K -->|Yes| L[search.py / live_demo.py]
    L --> M[Closet matches / real-time boxes]
```

---

## Quick start

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r train/requirements.txt

# 2. Check photos before labeling
cd annotate
python check_photos.py ../data/my_photos

# 3. Label
python label.py ../data/my_photos

# 4. Validate
python validate.py ../data/my_photos

# 5. Train ONE model for every labeled attribute region.
#    The dataset is rebuilt automatically; a popup shows the dataset summary and
#    the OLD model's overfit report before training.
cd ../train
python train.py --epochs 80 --batch 16

# 5b. (optional) refresh the shared 70/15/15 dataset without training
python build_dataset.py

# 6. Diagnose the latest version (also run automatically after training)
python test_models/tester.py model_v1    # use your version name

# 6b. Diagnose the models you select (popup picker, all, or explicit list).
#     With no arguments a multi-select popup lists individual, versioned and
#     legacy-multi weights; the held-out split is TEST by default.
python test_models/tester.py
python test_models/tester.py --all
python test_models/tester.py model_v1 model_v2 --splits train,val,test
python test_models/tester.py --cli       # list available models, no GUI

# 7. Test a photo in the GUI: "Upload picture…" (top-left) + model picker.
#    Detected labels, confidence and weights appear in the results panel.
python predict_image.py
#    CLI equivalent: python predict_image.py photo.jpg --weights multi-models/multi.pt

# 8. Search your closet
cd ../search
python search.py path/to/reference.jpg --db ../data/closet

# 9. Live webcam test
python live_demo.py
```

### Training scripts and outputs

The legacy trainer is **`python train.py`** from `train/`. Each run rebuilds the combined detection
dataset from every sidecar under `data/**/*.json`. Classes are `<region>_<value>`
strings such as `neck_crew`, `sleeve_left_long` and `bottom_fit_skinny`, derived
from `schema.yaml`. A category popup (grouped by head, with labelled-image
counts) asks which classes to train: checked by default at **>= 70 images**, but
**OK / Cancel is always required**; unticked classes are excluded. The filtered
dataset with remapped class ids is written to `multi-models/dataset_selected/`.
If a base version is selected, its old classes stay checked/disabled and newly
ticked ones are appended (incremental). Every run writes
`multi-models/model_vN.categories.json` (`model`, `classes`, `trained_heads` with
counts, `base`, `added`) for `tester.py`.

**Versioned output** (all under `train/multi-models/`):

- `model_vN.pt` – weights for version N, starting at `model_v0.pt`.
- `model_vN.meta.json` – `version`, relative `weights` path, `classes`, `regions`,
  `fingerprint` + `fingerprint_entries`, `trained_at`, `base_model`, `params`
  and `evaluation` (filled in after the post-training evaluation).
- `model_vN_run/` – Ultralytics run (`results.csv`, `weights/best.pt`, plots).
- `latest.json` – `{"latest": "model_vN"}` for the newest version.
- `config.json` – compatibility pointer to the latest version's metadata, read
  by `tester.py`. `multi.pt` / `best.pt` are aliases of the latest weights so
  `select_models.py` and `python test_models/tester.py --all` keep working.
- `dataset/data.yaml` and `dataset/dataset_report.json` – classes, image counts
  and train instances from the shared 70/15/15 hash split.

**Before training**, a tkinter popup shows the current dataset summary (class
count, train/val/test image counts, new and relabeled images versus the latest
fingerprint), the old model version and an **overfit / no-overfit verdict for
that old model on the current dataset** computed by `tester.py` (shown as
`n/a` if evaluation fails). The popup lets you change `epochs`, `batch`,
`imgsz`, `device`, `patience`, `seed` and the starting weights (any old
`model_vN` or **fresh base**), then press **Train** or **Cancel**. After
training, a second popup shows mAP50, mAP50-95, precision, recall, F1,
consistency, verdict and the dataset fingerprint; **OK** closes it.

Headless / scripted runs: add `--cli` (alias `--yes`) to skip both popups; use
`--categories neck_crew,neck_v` to choose classes (default in CLI mode: all
classes with >= 70 labelled images). The same fields are available as CLI flags
(`--epochs`, `--batch`, `--imgsz`, `--device`, `--patience`, `--seed`,
`--version`, `--fresh`/`--scratch`, `--init PATH`, `--square`, `--split`,
`--data`, `--out`, `--val`, `--test`, `--model`). With no versions yet, the
fresh base (`yolo11n.pt` by default)
produces `model_v0.pt`; otherwise the latest version is selected by default and
the new run becomes `model_vN+1`. Square training is the default at `--imgsz
800`; `--rect` opts into rectangular training. The optional `--flip` builder
creates mirrored twins with left/right sleeve labels swapped.

The legacy dataset builder is `python build_dataset.py` (from `train/`). It writes
`multi-models/dataset/` and exposes `build_multi_dataset` / `SCHEMA_PATH` for
`train.py`; no YOLO is needed just to rebuild the data. `train.py` also rebuilds
`dataset/` on every run before training (`--data`, `--out`, `--val`, `--test`
override the defaults). `prepare_data.py` and `build_dataset_multi.py` have been
removed — do not call them.

**Greyscale augmentation (optional):** from `train/`, run
`python build_greyscale_dataset.py` (or `--cli` for headless) to write 3-channel
grey twins for train/val/test into `multi-models/dataset_grey/`, leaving the
colour dataset untouched. Then `python train.py --greyscale` trains on both the
colour images and the twins, merged into `multi-models/dataset_mixed/`. Without
that flag, training is unchanged; `model_vN.meta.json` records `greyscale: true/false`.

Standalone diagnosis still works: `python test_models/tester.py` opens a multi-select
model picker; model names, `--all` and `--cli` cover the scripted paths. It reads
`config.json`, the `multi.pt` alias and `dataset/` for legacy/versioned models;
the trainer calls the same `tester.py` helper itself. The held-out split is the
last split in `--splits` (**test** by default).

### Dataset split policy

The legacy shared dataset uses **70% train / 15% validation / 15% test** by
default. Assignment is hash-based (SHA-1 of the source JSON path, with worn
condition as an optional stratum), so each source image stays in one split.
Augmentation twins inherit their source split. To override the defaults, pass
`--val` / `--test` to `train.py` (or
`build_dataset.py`): train takes the remaining `100 - val - test` percent and
`val + test` must stay below 100. The effective percentages are recorded in each
`dataset_report.json` under `split_percent`.

### What `tester.py` reports

- **Overall accuracy-like score**: mAP50 / mAP50-95 for detectors (accuracy for
  classifiers), plus precision, recall, F1 for every class.
- **Consistency**: agreement between a matched detection and the original JSON
  sidecar region/attribute value (region rules from `schema.yaml`).
- **Verdict** (`GOOD FIT` / `OVERFITTING` / `UNDERFITTING`) with reasons and
  suggestions, train↔new-photo gap and small-sample warnings.
- **Per-head BOX vs LABEL diagnosis**: `found%` (was the spot found), `mean IoU`,
  `label%` (right name when found), `e2e%` (both), and the train-to-test drop.
  Each weak head is marked **BOX**, **LABEL** or **NOT ENOUGH DATA**.
- **Label-only score**: bag-of-labels matching that ignores box positions, with
  a per-image weight/confidence table grouped by annotation head.
- **Value mix-ups** (true → predicted) and a grouped "what the model saw" view
  where pattern values appear only once.

**Clean report layout:** `report.md` starts with a plain summary (verdict,
overall %, best/worst heads, what to do next & why), then a model summary table
(**Model | Split | mAP50 / accuracy | F1 | Consistency | Verdict**), the per-head
BOX vs LABEL table, heads needing more photos, value mix-ups, the label-only
per-image table, a score-compare chart reference, technical formulas and plain
examples. The final popup repeats only the plain parts. The held-out split is
the last one in `--splits` (**test** by default).

Outputs: `train/runs/tester/report.md`, `report.json` and `score_compare.png`
(or the directory given by `--out`).

### Photo prediction GUI (`predict_image.py`)

`python predict_image.py` (from `train/`) opens a tkinter window. The
**"Upload picture…"** button is at the top-left; a dropdown lists every trained
model (individual, versioned and legacy multi) and **"Choose models…"** opens
the shared `select_models` picker for multi-select. Picking a picture runs the
selected model(s) immediately: numbered boxes are drawn on the photo and the
results panel lists each detected class, confidence and the weights that made
it. The annotated image is saved under `project/predicts/`; no tokens or
secrets are logged.

Headless mode is unchanged, e.g. `python predict_image.py photo.jpg --weights
multi-models/multi.pt --conf 0.25 --save out.jpg`.

---

## Training flow (one versioned multi model)

One flow only: `python train.py` reads the JSON sidecars, builds the dataset with the
same hash-based **70% train / 15% val / 15% test** split, reviews the old model,
then writes a new version.

```mermaid
flowchart TD
    A["1. python train.py (from train/; --cli skips popups)"] --> B["2. Read label sidecars data/**/*.json + their images"]
    B --> C["3. Hash split 70% train / 15% val / 15% test (--val 15 --test 15)"]
    C --> D["4. Write train/multi-models/dataset/: images/{train,val,test}/*.jpg, labels/{train,val,test}/*.txt, data.yaml, dataset_report.json"]
    D --> E["5. Fingerprint (relative image path, sha256 of YOLO .txt label) + new/relabeled images vs the latest version"]
    E --> F["6. Pre-training popup: dataset summary, old version, OLD model overfit verdict from tester.py; adjust epochs/batch/imgsz/device/patience/seed/starting weights"]
    F --> F2["6b. Category checkbox popup: counts per head, >=70 default, OK/Cancel required; write model_vN.categories.json and filter dataset_selected/ with remapped ids"]
    F2 --> G["7. YOLO train from selected old model or fresh yolo11n.pt: data=train/multi-models/dataset_selected/data.yaml, project=train/multi-models, name=model_vN_run, imgsz 640, rect True (4:3 letterbox ~640x853), fliplr 0.0 if any L/R sleeve class"]
    G --> H["8. best.pt -> train/multi-models/model_vN.pt; write model_vN.meta.json, latest.json, config.json; update multi.pt alias"]
    H --> I["9. tester.py on the NEW model -> metrics popup (mAP50, mAP50-95, precision, recall, F1, consistency, verdict, fingerprint); evaluation dict saved in model_vN.meta.json"]
```

**Where next:** diagnose again any time with `python test_models/tester.py model_v1` (or
`python test_models/tester.py --all`) from `train/` — `config.json` points at the latest
version's metadata. The `train_batchX.jpg` files in `train/multi-models/model_vN_run/`
are debugging mosaics only; the real data stays in `train/multi-models/dataset/`.
To continue training, simply run `python train.py` again: it picks the latest
version by default and writes `model_v(N+1)`.

---

## Labeling philosophy (important)

We do **not** put every attribute into one giant class name.  
Instead each visual region gets its own box:

| Region          | Attribute stored |
|-----------------|------------------|
| length          | regular / cropped |
| button          | none / half / down |
| neck            | crew / v / polo / … |
| pattern         | plain / graphic / … |
| sleeve_left     | short / long / … |
| sleeve_right    | short / long / … |

This makes progressive training trivial: adding attributes adds new `<region>_<value>`
classes to the next version of the single model, without invalidating old labels.

Left / right sleeves are **explicitly chosen by the labeler** (never guessed by position), so horizontal flip augmentation is automatically disabled when sleeve side matters.

---

## Tools & versions used

| Tool | Purpose | Docs |
|------|---------|------|
| **Ultralytics YOLO** (YOLOv8 / YOLO11 / YOLO26 when released) | Detection & classification | https://docs.ultralytics.com |
| **Pillow** | Image I/O, EXIF, padding | https://pillow.readthedocs.io |
| **OpenCV** | Webcam + drawing | https://docs.opencv.org |
| **PyYAML** | schema.yaml & tasks.yaml | https://pyyaml.org |
| **Matplotlib + Pandas** | Training curves & evaluation plots | – |
| **tkinter** | Zero-dependency labeling GUI | built into Python |

We intentionally stay on pure open-source packages so friends can run everything without accounts or paid services.

---

## Color detection formula

We convert RGB → HSV (OpenCV ranges: H ∈ [0,179], S,V ∈ [0,255]) then match against a curated palette of fashion-relevant named colors (navy, burgundy, beige, olive…).

For a pixel $(R,G,B)$:

$$
\begin{align*}
M &= \max(R,G,B),\quad m = \min(R,G,B)\\
V &= M\\
S &= \begin{cases}
0 & \text{if } M=0\\
\frac{M-m}{M} & \text{otherwise}
\end{cases}\\
H &= \begin{cases}
0° & \text{if } M=m\\
60° \times \frac{G-B}{M-m} \bmod 360° & \text{if } M=R\\
60° \times \frac{B-R}{M-m}+120° & \text{if } M=G\\
60° \times \frac{R-G}{M-m}+240° & \text{if } M=B
\end{cases}
\end{align*}
$$

Then H is scaled to $[0,179]$.  
A pixel is assigned to the palette entry whose HSV box contains it; the final dominant colors are the top-k names by pixel count.

Palette inspired by the widely-used [W3Schools color groups](https://www.w3schools.com/colors/colors_groups.asp) and CSS Color Module Level 4 named colors.

---

## Evaluation formulas (tester.py)

### Detection (mAP)

- **Precision** $= \frac{TP}{TP+FP}$
- **Recall** $= \frac{TP}{TP+FN}$
- **AP** = area under the precision-recall curve
- **mAP50-95** = mean AP over IoU thresholds 0.50 … 0.95 (step 0.05)

### Classification

- **Accuracy** $= \frac{\text{correct}}{N}$
- **95 % Wilson score interval** for accuracy $k/n$:

$$
\hat{p} = \frac{k}{n},\quad
z = 1.96,\quad
c = \frac{\hat{p}+\frac{z^2}{2n}}{1+\frac{z^2}{n}},\quad
h = \frac{z\sqrt{\frac{\hat{p}(1-\hat{p})}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}
$$

Interval $= [c-h,\ c+h]$

### Overfitting / underfitting rules of thumb

| Condition | Verdict |
|-----------|---------|
| train_score − val_score > 0.15 (detect) or > 0.08 (cls) | OVERFITTING |
| both train & val scores low | UNDERFITTING |
| val loss bottoms early then rises while train loss keeps falling | OVERFITTING |
| otherwise | GOOD FIT |

These are heuristics, not statistical tests; always look at the sample sizes printed by `tester.py`.

---

## Progressive training workflow

1. Label only the **neck** region on ~200 images.
2. `cd train && python train.py` — creates `model_v0.pt` (fresh base) with a
   dataset summary and an `n/a` old-model report in the pre-training popup.
3. `python test_models/tester.py --all` for a standalone diagnosis at any time.
4. If the model is healthy, expand labeling to length, sleeves, etc. and run
   `python train.py` again — the popup now shows the old version's overfit
   verdict and the new/relabeled image counts; the result is `model_v1.pt`.
5. Repeat: each run continues from the latest version (or your chosen one) and
   increments the version number.

Because every attribute lives in its own box, adding a new attribute never invalidates old labels.

---

## Sending data to the project owner

Friends should only send:

```
friend_name/
├── img001.jpg
├── img001.json
├── img002.jpg
├── img002.json
└── …
```

Zip it and share. The owner runs `validate.py` then merges into the central `data/` folder.

---

## License & credits

- Code: MIT (or whatever the group decides)
- YOLO: Ultralytics AGPL-3.0 (or Enterprise)
- Color palette: public domain / CSS named colors

Happy labeling & searching!
