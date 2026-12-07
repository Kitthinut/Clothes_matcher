# Project Reference — `raja_fashion`

> **FRA362-3 Group 13.** Exhaustive, source-verified reference for every script,
> config, document and generated data contract in this repository.
>
> Verified against the files in this checkout on **2026-12-05** (re-verified after
> the consistency fix in `train/test_models/tester.py` and the v4 training run).
> Where the docs disagree with the code, both are stated (see **§13 Honest limits**
> and the "Discrepancies" notes throughout).
>
> **How to read this document:** §3 is the master file-to-file flowchart; §4.8
> gives a separate small flowchart for **every** meaningful file (inputs → steps →
> outputs → next file); §4–§5 are the prose "what it does / how it thinks / what it
> outputs" reference; §10 is the exact data contracts; §12 is the complete
> value-and-rule index; §13 is the honest-limits / known-discrepancy list.

---

## 1. Project overview

**Goal:** Given any fashion reference photo, find the same (or almost the same)
clothes in your own closet, using only local tools.

**Core design decisions:**

| Topic | Decision |
|---|---|
| Storage | **Local-first**: raw photos + small `.json` sidecars, no database server, no cloud annotation tool, no paid APIs. |
| Stack | Windows + Python 3 + tkinter (GUI), Pillow, PyYAML, OpenCV, NumPy, Matplotlib, Pandas, **Ultralytics YOLO** (`yolo11n.pt` base). |
| Labelling | One box per *visual region* (`neck`, `button`, `pattern`, `sleeve_left`, `sleeve_right`, `length`, `fit`), never one giant class name. |
| Progressive training | A single versioned detector (`model_vN.pt`). Each run can keep old classes and append newly selected ones. |
| Split policy | Hash-based **70 / 15 / 15** train / val / test, stable when new photos are added. |
| Colour | HSV → curated named-colour palette (`search/color_detect.py`); used only for ranking, not for training. |
| Evaluation | One tool: `train/test_models/tester.py` (box diagnosis + label-only scoring + verdicts + reports). |
| Licence note | `README.md` says code is **MIT ("or whatever the group decides")**, YOLO/Ultralytics is **AGPL-3.0 (or Enterprise)**, palette is public-domain/CSS named colours. There is **no `LICENSE` file** in the checkout. |

No network calls, accounts, tokens or secrets are used anywhere in the pipeline.
Generated folders (`data/`, `train/multi-models/`, `train/runs/`, `predicts/`,
`search/database/`) are git-ignored.

---

## 2. Folder tree

Meaningful files only. Generated image/label files are summarised, not listed one by one.

```text
raja_fashion/
├── .gitignore                       # ignores data, models, runs, venv, IDE files
├── .vscode/
│   └── settings.json                # points VS Code at .venv/Scripts/python.exe
├── README.md                        # user-facing guide (one link to this file at top)
├── yolo11n.pt                       # local fresh base weights (git-ignored by *.pt)
├── PROJECT_REFERENCE.md             # ← this document (NEW)
│
├── annotate/                        # labelling / photo-prep toolchain
│   ├── check_photos.py              # size + 4:3 gate, black-bar padding, move-to-delete
│   ├── label.py                     # tkinter labelling GUI, sidecar writer
│   ├── pack.py                      # validate + de-EXIF + downscale + rename + zip "friend kit"
│   ├── validate.py                  # schema checker, exit 0/1
│   ├── HOW_TO_LABEL.md              # human labelling rules (incl. sleeve side rule)
│   ├── requirements.txt             # pyyaml, pillow
│   ├── labeling_config/
│   │   └── schema.yaml              # classes, attributes, regions (single source of truth)
│   ├── examples/                    # ~34 reference .jpg per label value (docs only)
│   ├── delete/                      # generated: bad photos moved here (git-ignored)
│   └── originals_before_4x3/        # generated: backups before padding (git-ignored)
│
├── train/                           # dataset build, training, evaluation, prediction
│   ├── build_dataset.py             # ONLY dataset builder; also class-grouping helpers
│   ├── build_greyscale_dataset.py   # optional 3-channel grey twins
│   ├── train.py                     # ONLY trainer; popups, fingerprints, versions, metadata
│   ├── tasks.yaml                   # legacy per-task definitions (neck_type, etc.)
│   ├── requirements.txt             # ultralytics, opencv-python, pyyaml, pillow, pandas, matplotlib, numpy
│   ├── test_models/
│   │   ├── select_models.py         # shared weight picker (individual / multi / versioned)
│   │   ├── predict_image.py         # single-photo GUI + CLI; head grouping helpers
│   │   ├── tester.py                # single evaluator; reports, graphs, CSV, verdicts
│   │   ├── tester_popup.py          # "See the results" window, bars, per-photo comparison
│   │   ├── tester_config.json       # min_head_accuracy 0.70, gap_threshold 0.15
│   │   └── tester_help.json         # plain-language explainer text for popups
│   ├── datasets/                    # generated legacy per-task datasets (git-ignored)
│   │   ├── bottom_fit/, bottom_length/, neck_crew/, neck_type/,
│   │   │   sleeve_length/, top_length/       # each: images/{train,val,test}, labels/{...}
│   ├── multi-models/                # generated, git-ignored
│   │   ├── dataset/                 # full 70/15/15 YOLO dataset + data.yaml + dataset_report.json
│   │   ├── dataset_grey/            # grey twins (<stem>_grey.jpg/.txt) + data.yaml + report
│   │   ├── dataset_mixed/           # colour + grey merged for --greyscale training
│   │   ├── dataset_selected/        # filtered to chosen classes, ids remapped 0..N-1
│   │   ├── model_v0..v4_run/        # Ultralytics run dirs: results.csv, models/*.png, weights/
│   │   ├── model_vN.pt              # versioned weights v0..v4 (all present, re-verified 2026-12-05)
│   │   ├── model_vN.meta.json       # per-version metadata (v0..v4)
│   │   ├── model_vN.categories.json # authoritative active-class contract (v4 present)
│   │   ├── multi.pt, best.pt        # aliases of latest weights (= v4)
│   │   ├── config.json              # compatibility pointer (currently copies v4 metadata)
│   │   └── latest.json              # {"latest": "model_v4"} (up to date)
│   └── runs/
│       ├── <task>/weights/best.pt   # legacy individual-task weights (none present now)
│       └── tester/                  # generated tester outputs (git-ignored)
│           ├── report.md, report.json, history.csv, score_compare.png
│           └── model_vN_<timestamp>/{data/,graphs/,examples/,report.md,report.json,meta.json}
│           └── compare_<timestamp>/{compare.md,compare.csv,compare.json,*.png}
│
├── search/
│   ├── search.py                    # reference photo → ranked closet matches
│   ├── color_detect.py              # HSV palette dominant colours
│   ├── live_demo.py                 # webcam demo with grouped-head overlay
│   └── database/                    # generated, git-ignored
│       ├── top/                     # closet tops (+ optional matching .json)
│       └── bottom/                  # closet bottoms (+ optional matching .json)
│
├── predicts/                        # generated: saved annotated prediction images
└── data/                            # generated: contributor packs + central labelled photos
    ├── pack_bam_p2/, pack_ben/, pack_ben_camis/, pack_ben_long_stripe/,
    │   pack_ben_short_stripe/, pack_bp/, pack_in/, pack_inch/,
    │   pack_kf/, pack_kf_alpha/      # each: <stem>.jpg/.webp + <stem>.json (+ contributor.json)
```

**Note:** README's structure diagram lists `train/tester.py`,
`train/predict_image.py`, `train/select_models.py` and a root `requirements.txt`;
in this checkout those scripts live in `train/test_models/` and there is no root
`requirements.txt`. Use the paths above.

**Note on `SHARE_WITH_FRIENDS.md`:** the task brief mentions this file, but it
**does not exist anywhere in this checkout** (verified by recursive filename and
content search on 2026-12-05). The *actual* "send data to a friend" workflow is
split across three real files: `annotate/HOW_TO_LABEL.md` §4 (what to send),
`annotate/pack.py` (makes `pack_<contributor>.zip`) and `README.md` §"Sending data
to the project owner". They are documented below instead of inventing a file.

---

## 3. Master flowchart — photos → sidecars → dataset → model → verdict → product

This is the **one diagram that connects every file**. Node labels carry the exact
value/rule enforced at that hop; §4.8 zooms into each individual file.

```mermaid
flowchart TD
    subgraph A["1 · ACQUIRE & LABEL (annotate/)"]
        RAW["Raw photos<br/>any fashion reference photo"] --> CHK["check_photos.py<br/>999 &lt; w,h &lt; 3000<br/>h/w = 4/3 ± 2%"]
        CHK -->|"wrong size, unfixable"| DEL["delete/<br/>photo + same-stem .json moved"]
        CHK -->|"wrong shape, right size"| PAD["originals_before_4x3/<br/>backup + centred black bars<br/>→ EXIF dropped, sidecar boxes remapped"]
        PAD --> LBL
        CHK -->|"pass"| LBL["label.py (tkinter)<br/>TOP/BOTTOM → region card → drag box → value<br/>1 box/region, pattern may repeat<br/>sleeve side EXPLICIT, min box 0.02"]
        LBL --> SIDE["&lt;stem&gt;.json sidecars<br/>image, schema_version, worn,<br/>objects[]: cls, region, box 4×0..1, attrs"]
        SIDE --> VAL["validate.py<br/>exit 0 clean / 1 problems<br/>first 50 errors printed"]
        VAL -->|"clean"| PACK["pack.py (optional)<br/>validate → EXIF strip → ≤1024 px JPEG q85<br/>SHA-1 dedup → contributor_0001_hash8.jpg<br/>pack_&lt;who&gt;.zip + contributor.json"]
        VAL -->|"problems"| LBL
    end

    subgraph B["2 · BUILD DATASET (train/)"]
        SIDE --> BDS["build_dataset.py · build_multi_dataset()<br/>wipes dataset/ · sha1(stem) % 100<br/>h &lt; test → test; h &lt; test+val → val; else train"]
        PACK --> CENTRAL["data/**/*.jpg + *.json<br/>central merged contributor packs"]
        CENTRAL --> BDS
        SCHEMA["labeling_config/schema.yaml<br/>version 1 · top/bottom · attrs · regions"] -.-> LBL
        SCHEMA -.-> VAL
        SCHEMA -.-> BDS
        BDS --> FULL["multi-models/dataset/<br/>images|labels/{train,val,test}<br/>id xc yc w h (6 dp) · data.yaml<br/>dataset_report.json (70/15/15)"]
        FULL --> GREY["build_greyscale_dataset.py<br/>dataset_grey/<br/>&lt;stem&gt;_grey.jpg/.txt (L→L,L,L)"]
        GREY --> MIX["train.py --greyscale<br/>merge_grey_dataset() → dataset_mixed/"]
    end

    subgraph C["3 · TRAIN ONE VERSIONED MODEL"]
        FULL --> SEL
        MIX --> SEL["build_selected_dataset()<br/>keep chosen classes, remap ids 0..N-1<br/>dataset_selected/ + data.yaml + report"]
        SEL --> TR["train.py<br/>fingerprint new/relabelled images<br/>plan popup (old-model verdict)<br/>CATEGORY POPUP: ≥70 images default,<br/>OK/Cancel mandatory, old classes locked"]
        TR --> W["model_vN.pt  (N = latest+1 or 0)<br/>model_vN.categories.json (BEFORE train)<br/>model_vN.meta.json · model_vN_run/<br/>latest.json · config.json · multi.pt/best.pt"]
    end

    subgraph D["4 · EVALUATE"]
        W --> TEST["test_models/tester.py<br/>active classes from categories.json<br/>BOX vs LABEL: IoU ≥ 0.5, found/label/e2e<br/>label-only bag-of-labels (duplicates free)<br/>CONSISTENCY: pred vs DATASET LABEL,<br/>sidecar only if it agrees, conflicts counted<br/>gap > 0.15 → OVERFITTING"]
        TEST --> OLD["evaluate_for_training()<br/>called by train.py before + after run"]
        OLD -.-> TR
        TEST --> POP["tester_popup.py · 'See the results'<br/>score cards, bars, best/worst photos"]
        TEST --> REP["runs/tester/<br/>report.md · report.json · history.csv<br/>per-model data/*.csv · graphs/*.png"]
        TEST -->|"BOX / LABEL / NOT ENOUGH DATA"| LBL
    end

    subgraph E["5 · USE THE MODEL"]
        W --> PICK["select_models.py<br/>runs/*/weights/best.pt · multi.pt · model_vN.pt"]
        PICK --> PRED["predict_image.py<br/>GUI upload / CLI single photo<br/>group_predictions() dedup by head"]
        PICK --> SEARCH["search/search.py<br/>value_tag() overlap + colour"]
        PICK --> LIVE["search/live_demo.py<br/>webcam + grouped overlay, q/s keys"]
        SEARCH --> CDB["color_detect.py<br/>HSV palette 18 colours, top 3"]
        SEARCH --> DB["search/database/<br/>top/ + bottom/ (+ optional .json)"]
    end

    TASKS["tasks.yaml (legacy per-task only)"] -.-> TEST
    TCFG["tester_config.json · 0.70 / 0.15"] -.-> TEST
    TCFG -.-> POP
    HELP["tester_help.json"] -.-> TEST
    REF["PROJECT_REFERENCE.md"] -.->|"documents every node above"| CHK
    REF -.-> BDS
    REF -.-> TR
    REF -.-> TEST
    REF -.-> PICK
```

Config feeds by stage:

- `schema.yaml` → labelling, validation, dataset class names, head grouping, tester consistency.
- `tasks.yaml` → only legacy individual-model naming/metadata fallback in tester/search.
- `tester_config.json` → tester thresholds; `tester_help.json` → tester popup text.
- `model_vN.categories.json` → **authoritative** active-class set for tester and incremental training.
- `config.json` / `latest.json` → compatibility pointers for "latest version"; `multi.pt` / `best.pt` → weight aliases.

**Two genuine feedback loops:** (1) a weak BOX/LABEL head in `tester.py` sends the
team back to `label.py` for more/better boxes; (2) `train.py` calls the tester
both before (old model) and after (new model) training, and writes its verdict
into `model_vN.meta.json:evaluation`.

---

## 4. File-by-file reference

### 4.1 Root files

#### `/.gitignore`
- **Purpose:** keeps generated/binary artefacts out of git.
- **Rules:** `data/`, `annotate/**/delete/`, `annotate/**/originals_before_4x3/`,
  `train/datasets/`, `search/database`, `predicts/`, `train/runs/`,
  `train/multi-models`, `search/snapshot_*.jpg`, `*.pt`, `*.onnx`, `*.engine`,
  `__pycache__/`, `*.py[cod]`, `.venv/`, `venv/`, `.env`, `*.egg-info/`, `dist/`,
  `build/`, `.idea/`, `.vscode/`, `*.swp`, `.DS_Store`.
- **Edge case:** `yolo11n.pt` is ignored by `*.pt` but is present locally, so a
  fresh clone needs the base model downloaded/placed manually (or passed via `--model`).

#### `/.vscode/settings.json`
- **Purpose:** editor convenience. Sets default interpreter to
  `${workspaceFolder}/.venv/Scripts/python.exe` and adds workspace root to
  `python.analysis.extraPaths` (so `from build_dataset import ...` resolves).

#### `/yolo11n.pt`
- **Purpose:** default fresh base weights. `train.py` resolves `--model` (default
  `yolo11n.pt`) by checking cwd, project root, and `train/`; if no local file is
  found it passes the raw name to Ultralytics, which may download it.

---

### 4.2 `annotate/` — code

#### `annotate/check_photos.py`
- **Purpose:** pre-labelling photo gate. Checks displayed size and 4:3 portrait
  ratio; optionally pads to 4:3 with black bars or moves bad photos aside.
- **CLI:**
  ```bash
  python check_photos.py                       # folder chooser GUI
  python check_photos.py ../data/my_photos     # GUI opened on folder
  python check_photos.py ../data/my_photos --cli
  python check_photos.py ../data/my_photos --cli --pad
  python check_photos.py ../data/my_photos --cli --pad --move
  ```
- **Inputs:** image files (`.jpg .jpeg .png .webp`) recursively under the folder.
  Skips `delete/` and `originals_before_4x3/`.
- **Outputs:** console report; padded images in place; backups in
  `<folder>/originals_before_4x3/`; moved bad images + sidecars in `<folder>/delete/`.
- **Key constants:** `MIN_PX = 999`, `MAX_PX = 3000`, `RATIO = 4/3`,
  `RATIO_TOL = 0.02`, `BIG_BLACK_WARN = 0.25`.
- **Key functions:**
  - `display_size()` — EXIF-rotation-aware width/height (cheap, no full decode).
  - `size_ok()`, `shape_ok()`, `problems()` — enforce `999 < side < 3000` and
    `|h/w − 4/3| / (4/3) ≤ 2%`; distinguishes 4:3 *landscape*.
  - `pad_plan()` — if size is OK but shape is not, returns target `(w,h)` after
    centred black bars; refuses if a side would reach 3000 px. Rounds to
    multiples of 3 (width) or 4 (height).
  - `make_4x3()` — bakes EXIF rotation, drops EXIF, saves JPEG q95 / PNG / WEBP
    q95, backs up original image **and** sidecar.
  - `remap_json()` — rescales existing sidecar boxes after padding so normalized
    coordinates stay correct.
  - `move_to_delete()` — moves photo + same-stem `.json` to `delete/`, never
    overwrites (uses `unique_dest()`).
  - `run_cli()`, `run_gui()` — headless and tkinter modes.
- **Called by:** `annotate/label.py` imports `display_size`, `problems`,
  `move_to_delete`, `IMG_EXT`, `DELETE_DIR`, `ORIG_DIR`.
- **Decisions/limits:** padding never stretches or crops; a "bad" photo is moved,
  not erased; a sidecar that cannot be remapped only prints a warning; `--move`
  without `--pad` moves photos that are still fixable (it re-scans after padding).

#### `annotate/label.py`
- **Purpose:** the main tkinter labelling GUI. Draws boxes, attaches one
  attribute value to each box, writes `<stem>.json` next to each photo.
- **CLI:**
  ```bash
  python label.py                              # choose folder in GUI
  python label.py ../data/my_photos
  python label.py ../data/my_photos --only neck
  python label.py ../data/my_photos --only top.neck bottom.fit
  ```
  Shortcuts: `1` TOP, `2` BOTTOM, `N` force-new-box, `←/→` photos, `Delete` box,
  `Ctrl+Z` undo.
- **Inputs:** photos recursively under folder (skips `delete/` and
  `originals_before_4x3/`); `labeling_config/schema.yaml`; `HOW_TO_LABEL.md`;
  existing sidecars.
- **Outputs:** `<stem>.json` sidecars (one per labelled image).
- **Main class `App`:**
  - `__init__` loads schema, builds an `attr_on` BooleanVar per `(class, attribute)`
    (all on unless `--only` given), sets up state (`objs`, `extra`, `sel`, `undo`,
    `done_forced`, `force_draw`).
  - `build_ui()` — 3-column layout: photo list + Done/Next buttons; canvas;
    right scroll panel with `worn` radios, region cards, selected-box value panel,
    live checklist. Mouse wheel over the canvas is consumed so the view cannot shift.
  - `bind_keys()` — keyboard shortcuts listed above.
  - `open_folder()` / `list_images()` — load folder, compute per-photo status,
    open first not-done photo.
  - `read_objs()` / `open_image()` — read sidecar objects; legacy objects whose
    `cls` is `sleeve_left`/`sleeve_right` are converted to
    `cls=top, region=<side>`; broken JSON is renamed to `.json.bad` with a warning.
  - `recompute_status()` / `status_of()` — `todo` (no boxes), `partial` (box with
    empty required attribute), `done` (all relevant attributes filled). A sidecar
    `"done": true` forces the `done` icon.
  - `toggle_done()` — toggles `"done": true` in the sidecar and jumps to the next
    not-done photo. The flag survives reopening.
  - `_letterbox_4x3()` — **display-only** 4:3 letterbox; the file on disk is untouched.
  - `save()` — writes `image`, `schema_version`, `worn`, optional `done`, and
    `objects` (each with rounded `box`, non-empty `attrs`, optional `region`).
    Does not create empty sidecars while merely browsing.
  - `on_press/on_drag/on_release` — draw / move / resize boxes; minimum box size
    `0.02` in normalized units; clicks shorter than 12 px are ignored.
  - `choose_region()` / `build_panel()` / `on_attr()` — pick region card, then
    choose the value with radio buttons; top `length` reorders values to
    `cropped, regular, ...`; `None` means "Not set".
  - `set_sleeve_side()` — radio buttons explicitly assign LEFT/RIGHT; side is
    never inferred from image position.
  - `refresh_checklist()` — warns if a region has no value, if a non-pattern
    region has duplicate boxes, or if only one sleeve side is present; allows
    multiple **pattern** boxes.
  - `delete_photo()` — moves photo + sidecar to `delete/` after confirmation.
  - `open_guide()` — opens `HOW_TO_LABEL.md` in a browser.
- **Decisions/limits:** one value per box; one box per region except pattern;
  both sleeve sides warned (not forced); EXIF rotation baked for display; the GUI
  is visually written but has **no headless visual test** in this repo.

#### `annotate/validate.py`
- **Purpose:** pre-merge schema checker. Exit 0 = clean, 1 = problems.
- **CLI:** `python validate.py <folder>` (exactly one argument).
- **Inputs:** every `*.json` except `contributor.json`, recursively; images with
  same stem; `labeling_config/schema.yaml`.
- **Outputs:** console summary (first 50 errors, then "... and N more").
- **Functions:** `load_schema()`, `find_image()` (tries four case variants of
  `.jpg/.jpeg/.png/.webp`), `object_problems()` (unknown `cls`, unknown attribute,
  value not in allowed list, box must be 4 numbers in 0..1 with `w,h > 0`),
  `check_folder()` (also flags images with no sidecar), `main()`.
- **Called by:** `annotate/pack.py` imports `check_folder`, `find_image`,
  `load_schema`.
- **Limits:** does not check duplicate boxes, sleeve-side completeness, or the
  `"done"` flag; `attrs` with `None` are silently ignored.

#### `annotate/pack.py`
- **Purpose:** build a compact "friend kit" zip for sending labels to the owner.
- **CLI:**
  ```bash
  python pack.py --input my_labeled_folder --contributor ann [--out .]
  ```
- **Inputs:** a validated folder of images + sidecars.
- **Outputs:** `pack_<contributor>.zip` containing renamed images, updated JSONs,
  and `contributor.json`.
- **Constants:** `MAX_SIDE = 1024`, `JPEG_QUALITY = 85`.
- **Flow:** sanitise contributor to alphanumerics lowercase → refuse if
  `validate.check_folder()` found errors → EXIF-transpose + convert RGB + thumbnail
  to 1024 px → SHA-1 of compressed bytes (duplicate photos skipped) → rename
  `<who>_<0001>_<sha[:8]>.jpg` → `meta.update({image, contributor, schema_version,
  sha1})` + `meta.setdefault("worn", "on_body")` → write zip entries → write
  `contributor.json` with `contributor`, `images`, `schema_version`, `packed_at`.
- **Limits:** lossy downscale; runs validation first so bad folders cannot be packed;
  duplicate detection is by hash of the *resized JPEG*, not the original.

---

### 4.3 `train/` — code

#### `train/build_dataset.py`
- **Purpose:** **the only dataset builder.** Converts every sidecar into one
  combined YOLO detection dataset; also provides pure helpers used by `train.py`
  and the tester for category grouping.
- **CLI:**
  ```bash
  python build_dataset.py                                  # build + overview popup
  python build_dataset.py --cli                            # headless
  python build_dataset.py --data ../data --out multi-models --val 15 --test 15
  ```
  Flags: `--data`, `--out`, `--val` (15), `--test` (15), `--seed` (ignored;
  hash split is deterministic), `--cli/--yes`.
- **Inputs:** `data/**/*.json` + images; `annotate/labeling_config/schema.yaml`.
- **Outputs:** `multi-models/dataset/{images,labels}/{train,val,test}/`,
  `data.yaml`, `dataset_report.json`, and a starter `config.json` if none exists.
- **Constants:** `TRAIN_PCT=70`, `VAL_PCT=15`, `TEST_PCT=15`, `SPLITS`,
  `SCHEMA_PATH`, `BASE_MODEL="yolo11n.pt"`.
- **Key functions:**
  - `validate_split(val, test)` — ints, non-negative, `val+test < 100`; returns
    train percentage. Shared by `train.py` and tester-side validation.
  - `split_of(stem)` — `int(sha1(stem) hex, 16) % 100`; `h < test` → test,
    `h < test+val` → val, else train. Stable across rebuilds.
  - `find_image()`, `schema_problems()`, `load_schema()`.
  - `attribute_for_region()` — strips `_left`/`_right` so sleeve boxes store
    their value under `sleeve`.
  - `class_names_for_object()` — only accepts `cls` in schema, `region` valid for
    that class, no schema violations, and a non-empty attribute value. Produces
    `<region>_<value>` for top (no prefix) and `bottom_<region>_<value>` for bottom.
  - `expected_class_names()` — every schema-permitted class, used for
    `missing_types` in the report.
  - `build_multi_dataset()` — wipes `dataset/`, collects boxes first (so the
    class list is complete), sorts names alphabetically for ids, copies images,
    writes `<stem>.txt` lines `id cx cy w h` (6 decimals), writes `data.yaml`
    (`path`, `train/val/test`, `names` as id→name mapping) and `dataset_report.json`.
  - `HEAD_LABELS` / `head_label()` / `class_head_value()` — friendly head names and
    `(head, value)` parser (longest region prefix first; `bottom_` prefix kept).
  - `_dataset_names()`, `dataset_class_counts()` — class-id→name from `data.yaml`
    (report fallback) and labelled-image count per class (an image counts once per
    class even with several boxes).
  - `group_categories()` — `{head: {label, items:[{class,value,count}]}}` for the
    checkbox popup.
  - `build_selected_dataset()` — copies only listed classes into
    `dataset_selected/`, remaps ids to `0..N-1` in the given order, skips images
    with no kept boxes, writes a new `data.yaml` + small `dataset_report.json`.
  - `find_latest_weights()`, `fit_label()`, `evaluation_summary()` — used by the
    CLI overview popup; call `train.evaluate_weights()` lazily.
  - `overview_text()` / `overview_popup()` — plain-text balance report including
    missing types, low counts (<30), imbalance (>4×), and old-model verdict.
- **Called by:** `train.py` imports `SCHEMA_PATH`, `TEST_PCT`, `TRAIN_PCT`,
  `VAL_PCT`, `build_multi_dataset`, `build_selected_dataset`, `class_head_value`,
  `dataset_class_counts`, `group_categories`, `validate_split`.
- **Limits:** rebuild is destructive (`rmtree(dataset/)`); `--seed` is accepted
  but irrelevant; malformed JSON is counted as a warning; images without sidecars
  are ignored (no label).

#### `train/build_greyscale_dataset.py`
- **Purpose:** optional generator of 3-channel greyscale twins; **no training**.
- **CLI:** `python build_greyscale_dataset.py` (summary popup) or `--cli/--yes`;
  `--source train/multi-models/dataset`, `--out train/multi-models/dataset_grey`.
- **Inputs:** the colour `dataset/` (images, labels, `data.yaml`).
- **Outputs:** `dataset_grey/images/{split}/<stem>_grey.jpg`, matching `_grey.txt`
  labels (empty file if source label missing), copied `data.yaml` with repointed
  `path`, and `dataset_report.json` with `note`, `source`, per-split image/label
  counts, `counts`, `total_images`.
- **Key functions:** `resolve_path()` (defaults resolved against project root,
  explicit relative paths against cwd), `image_files()`, `unique_stem()`,
  `grey_rgb()` (`ImageOps.grayscale` → merge L,L,L → JPEG q95), `copy_label()`,
  `copy_data_yaml()`, `build_grey_dataset()`, `summary_text()`, `summary_popup()`.
- **Decisions/limits:** refuses `--out == --source`; wipes `--out` if it exists;
  images become `.jpg` regardless of source format; three channels are required
  by Ultralytics; empty grey labels are written with a printed warning.

#### `train/train.py`
- **Purpose:** the **only trainer**. Rebuilds the full dataset, asks for categories,
  filters/remaps IDs, trains one versioned multi-attribute YOLO detector, writes
  version metadata and runs the tester before/after.
- **CLI flags (complete):**
  ```text
  --data PATH       --out PATH       --val N          --test N
  --model NAME/PATH --version model_vN --fresh/--scratch --init PATH
  --epochs N (100)  --batch N (16)   --imgsz N (640)  --device TEXT
  --patience N (30) --seed N (0)     --square          --greyscale
  --split test|val  --cli/--yes      --categories a,b,c
  --skip-old-eval   --skip-eval
  ```
- **Inputs:** sidecars under `--data`; `dataset_grey/` if `--greyscale`;
  existing versions/categories/meta under `--out`; `yolo11n.pt` base.
- **Outputs:** `multi-models/model_vN.pt`, `model_vN.meta.json`,
  `model_vN.categories.json`, `model_vN_run/`, `latest.json`, `config.json`,
  `multi.pt`, `best.pt`, `dataset_selected/`.
- **Key helpers:**
  - Fingerprints: `dataset_entries()` (sorted `[[relative image, sha256(label txt)]]`),
    `fingerprint_of()` (sha256 of compact JSON + file count),
    `changed_images()` (new vs relabelled paths), `normalize_entries()`.
  - Versions: `discover_versions()`, `latest_version()`, `old_state()`,
    `read_json()`/`write_json()`, `base_weights_value()`, `resolve_weights()`,
    `compat_config()` (adds flat `mode/model/imgsz/weights` to metadata),
    `sync_aliases()` (copies weights to `multi.pt` and `best.pt`).
  - Categories: `read_categories_config()`, `category_defaults()` (≥70 images),
    `merge_categories()` (old classes keep order/ids; new appended in canonical
    order), `selection_summary()`, `categories_payload()` (exact categories.json
    shape), `parse_categories_arg()`.
  - Greyscale: `unique_filename()`, `write_merged_yaml()`, `merge_grey_dataset()`
    (builds `dataset_mixed/` from colour + grey, unique filenames, same class names).
  - Evaluation bridge: `evaluate_weights()` imports `tester.py` (package import
    first, then direct file load when run as a script); `evaluation_note()` returns
    an `n/a` record on failure.
  - Training: `get_yolo_class()` lazy `from ultralytics import YOLO`;
    `train_model()` calls `model.train(data=..., epochs, imgsz, batch, patience,
    fliplr, rect, project=out, name=<tag>_run, exist_ok=True, seed, [device])`,
    then copies `weights/best.pt` to `model_vN.pt` (falls back to in-memory model).
  - Popups: `build_plan_summary()`, `build_result_summary()`, `plan_popup()`
    (Train/Cancel + editable epochs, batch, imgsz, patience, seed, device,
    start-from combobox), `category_popup()` (OK/Cancel mandatory; old classes
    checked+disabled; new ≥70 checked), `result_popup()` (OK).
- **Step by step (what actually happens):**
  1. Validate split; resolve data/out; require `dataset_grey/` if `--greyscale`.
  2. Find base value and existing versions; capture old fingerprint **before**
     rebuilding.
  3. Rebuild full `dataset/` via `build_multi_dataset()`.
  4. If greyscale, merge colour + grey into `dataset_mixed/`.
  5. Fingerprint source; compute new/relabelled images; count labelled images per
     class and group by head.
  6. Build params: `rect = not --square`; `fliplr = 0.0` if any selected class name
     contains "left"/"right" else `0.5`; defaults epochs 100, batch 16, imgsz 640,
     patience 30, seed 0.
  7. Choose start: `--init` > explicit `--version` > latest version > fresh base;
     `--fresh` overrides to base.
  8. Unless `--cli`/`--skip-old-eval`, evaluate the old model on the current data
     (no popup from the tester).
  9. Show pre-training popup (unless `--cli`): dataset summary, new/relabelled
     counts, old overfit verdict, editable settings. Cancel exits with no training.
  10. Choose categories: CLI uses `--categories` or the ≥70 defaults; GUI opens
      the checkbox popup and exits if no display is available (no silent auto-train).
      Fresh starts have no `added` classes.
  11. Build `dataset_selected/` with remapped ids; recompute fingerprint and
      fliplr on the **active** classes.
  12. `tag = model_vN` (latest version + 1, or 0); write `categories.json` before
      training so tester can read the class contract.
  13. Train; write `meta.json` (`version`, `weights`, `classes`, `regions`,
      `fingerprint`, `fingerprint_entries`, `trained_at`, `base_model`,
      `greyscale`, `dataset`, `categories_config`, `all_classes`, `params`,
      `evaluation`), `latest.json`, `config.json`, aliases.
  14. Unless `--skip-eval`, evaluate the new model and write `evaluation` back into
      meta/config; show result popup (unless `--cli`).
- **Limits/honesty:** always retrains on the *full* selected dataset (no
  incremental-only path); `params` is recorded in metadata but not read back from
  a config file; stale string "evaluate.py" remains in the result popup text even
  though `tester.py` is the evaluator.

---

### 4.4 `train/test_models/` — code

#### `train/test_models/select_models.py`
- **Purpose:** shared multi-select model picker used by the tester, prediction GUI,
  live demo and closet search.
- **CLI:** `python select_models.py` (popup) / `python select_models.py --cli`
  (list all paths) / `--runs PATH`.
- **Inputs:** `train/runs/*/weights/best.pt`, `train/multi-models/multi.pt`,
  `train/multi-models/model_vN.pt`.
- **Outputs:** selected paths printed / returned; no file writes.
- **Functions:** `version_info()`, `is_version_name()`, `find_all_weights()`
  (individual sorted, then legacy multi, then versions ascending),
  `task_name()` (`model_v1`, `multi`, or parent task folder name),
  `model_label()` ("versioned multi:", "multi (one model)", "individual:"),
  `pick_models()` (tkinter listbox, Ctrl/Shift multi-select, Select all/Clear,
  preselect-all by default, returns `[]` on cancel or no tkinter),
  `load_models()` (lazy `YOLO` import → `(name, model)` pairs), `main()`.
- **Limits:** if tkinter is unavailable `pick_models()` returns **all** weights
  (documented fallback); missing weights are skipped in `load_models()`.

#### `train/test_models/predict_image.py`
- **Purpose:** single-photo prediction GUI/CLI **and the single source of truth
  for grouped annotation-head display**, imported by tester and live demo.
- **CLI:**
  ```bash
  python predict_image.py                                  # GUI
  python predict_image.py photo.jpg
  python predict_image.py photo.jpg --weights ../train/multi-models/multi.pt
  python predict_image.py photo.jpg --all --conf 0.25
  python predict_image.py photo.jpg --imgsz 640 --save out.jpg
  python predict_image.py --gui
  ```
- **Inputs:** an image; selected weights; `schema.yaml` regions.
- **Outputs:** annotated canvas saved to `project/predicts/<stem>_pred<ext>`
  (unique `_1`, `_2` suffixes); console summary; Tk results panel.
- **Head-rule constants:** `_FALLBACK_REGIONS`, `_HEAD_TITLES`, `_SINGLE_CHOICE`
  (neck, length, button, fit, sleeve*) — one best value per head; pattern and
  unknown heads keep every distinct value; `_VALUE_DISPLAY` (No-button,
  Half-button, Button-down, Off shoulders, not crew); `_TASK_HINTS` maps legacy
  task names (`neck_type`, `top_length`, ...) to garment/head.
- **Key functions:**
  - `_head_schema()` — regions/parents/order from `schema.yaml`, fallback if missing.
  - `_parse_head_class(name, garment, task, attribute)` — `"neck_crew" →
    (top, neck, crew)`, `"bottom_fit_skinny" → (bottom, fit, skinny)`,
    `"sleeve_left_long" → (top, sleeve_left, long)`; longest region match wins.
  - `_group_label()`, `group_predictions()` — dedup by `(garment, head, value)`
    keeping highest confidence; single-choice heads keep top value; pattern keeps
    all; output sorted in schema order.
  - `format_grouped_heads()` — `"Top Neck: crew (90%)"` style line.
  - `letterbox_4x3()` — pad to 4:3 then scale long side to `imgsz` (default 640).
  - `predict_detections()` — runs each model, returns dicts with `task`, `cls`,
    `conf`, `xyxy` (detection) or `xyxy=None` (classification top-1).
  - `detection_groups()`, `detection_rows()`, `detection_text()` — grouping,
    table rows (`#`, head, values, conf, weights, box), console text with bar glyphs.
  - `draw_boxes()`, `_summary_panel()`, `compose_canvas()` — green/orange/palette
    boxes and a right-hand "GROUPED BY HEAD" panel with confidence bars.
  - `save_prediction()` — always writes under `predicts/` unless `--save` given.
  - `run_gui()` — top-left "Upload picture…", model dropdown + "Choose models…"
    picker; choosing a picture immediately runs inference on a daemon thread.
  - `run_cli()` / `main()` — headless path; `cv2.imshow` + any-key close + popup.
- **Called by:** `tester.py` (`_head_schema`, `_parse_head_class`,
  `group_predictions`, `format_grouped_heads`), `tester_popup.py`, `live_demo.py`
  (`group_predictions`), `search.py` uses similar region logic independently.
- **Limits:** GUI not visually tested headlessly; classification results have no
  boxes; grouped display deliberately hides duplicate pattern boxes.

#### `train/test_models/tester.py`
- **Purpose:** the **single evaluation tool** (the old `evaluate.py`,
  `evaluate_labels.py`, `diagnose_heads.py` were folded into it).
- **CLI:**
  ```bash
  python tester.py                              # GUI multi-select picker
  python tester.py model_v1 model_v2 --splits train,val,test
  python tester.py --all
  python tester.py --cli                        # headless: all found weights if none named
  python tester.py --weights path/a.pt path/b.pt --cli
  python tester.py --graphs-from train/runs/tester/model_v1_<stamp>
  ```
  Options: `--no-popup`, `--splits`, `--conf` (0.25), `--imgsz` (metadata),
  `--device`, `--min-head-acc`, `--out`, `--no-images`, `--graphs-from`.
- **Inputs:** weights, a built dataset (`meta.dataset` or `multi-models/dataset`),
  sidecars (`--data`), `<version>.categories.json`, `tester_config.json`,
  `tester_help.json`, `schema.yaml`, `tasks.yaml`, `*_run/results.csv`.
- **Outputs:** default `train/runs/tester/`: per-model
  `report.md`, `report.json`, `meta.json`, `data/*.csv`, `graphs/*.png`,
  `examples/*.png`, plus `compare_<timestamp>/` (2+ models) and
  `history.csv`; top-level `report.md`, `report.json`, `score_compare.png`.
- **Constants:** `ALL_SPLITS`, `KPI_NAMES` (mAP50, mAP50-95, Precision, Recall,
  F1, Label score, Consistency), `FORMULAS`/`FORMULA_MD`, colours, defaults
  `DEFAULT_OUT`, `DEFAULT_DATASET`.
- **Key logic:**
  - `_context()` / `_meta_for()` / `_resolve_dataset()` — model name, metadata and
    dataset resolution with legacy fallbacks.
  - `_load_categories_config()` — `<version>.categories.json` is **authoritative**
    for active classes; corrupt file → warning + fallback to `model.names`.
  - `_active_class_info()` — active names, grouped values, skipped classes,
    source, `tested_only` text.
  - `_active_diff_note()` — warns when selected models know different class sets
    (scores are not comparable / not merged).
  - `_evaluate_split()` — predicts per image; ground truth from YOLO `.txt`;
    filters both GT and predictions to active classes; computes:
    - per-head `found` (same-head box with IoU ≥ 0.5), `right` (correct value
      with IoU ≥ 0.5; a duplicate of the right value also counts), `label_frac =
      right/found`, `e2e_frac = right/n`, `mean_iou`;
    - confusion counts for wrong values;
    - **label-only** bag-of-labels: a true label is matched if predicted at least
      once at any confidence; duplicates of a correct label are **not** extra and
      do not lower the score; only *different* values are recorded as `extra`;
      per-image score `matched / max(1, true_labels)`;
    - detection mAP/P/R/F1 via `_detection_metrics()` (101-point AP at IoU 0.5,
      mAP50-95 over 0.50…0.95 step 0.05, TP = IoU ≥ 0.5 and same class);
    - `_sidecar_consistency()` — **CORRECTED definition**: agreement of the
      *predicted value* with the *dataset ground-truth label* value among matched
      detections. A sidecar object for the same head is used only when it agrees
      with the label; a sidecar/label disagreement is counted in `conflicts` and
      the dataset label stays the truth. Missing sidecars do **not** force 0.
      Full key list in §8 "Corrected consistency definition".
  - `_plain_problem()` — BOX if `found < 0.5` and `label ≥ min_acc`; LABEL if
    `found ≥ min_acc` and `label < min_acc`; NOT ENOUGH DATA if both below; else OK.
  - `_verdict_for()` — OVERFITTING if train−test mAP50 gap > 0.15; UNDERFITTING
    if both train and held-out mAP50 < 0.40; otherwise GOOD FIT.
  - `_run_one()` — assembles `result`, `diagnosis`, `label_only`, `split_data`,
    `dataset_fingerprint`, `viz`; per-head `train_test_drop` with 0.15 warning.
  - `run_models()` — evaluates each model independently; a failed model is
    recorded, never fatal to the others.
  - `format_markdown()` — report.md sections (see §8).
  - `graphs_from_csv()` — regenerates graphs from `data/*.csv` without YOLO/Tk.
  - `evaluate_for_training()` — compact, popup-free bridge used by `train.py`;
    returns mAP/P/R/F1/consistency/verdict/gap/active classes; catches failures as
    `n/a`.
  - `_load_min_head_acc()` — CLI override else `tester_config.json` else 0.70.
  - `_show_startup_explainer()` — tkinter messagebox from `tester_help.json`.
- **Decisions/limits:** active-class filtering prevents classes the model never
  learned from being counted as errors; mAP duplicates still count as FP (only the
  label-only score ignores duplicates); consistency now works **without** sidecars
  by falling back to the dataset label (it is never reported as `n/a`/0 merely
  because sidecars are missing).

#### `train/test_models/tester_popup.py`
- **Purpose:** easy-to-read result window behind tester's **"See the results"**
  button.
- **CLI:** not standalone; invoked by `tester.main()` via `show_result_window()`.
- **Inputs:** `payload` from `tester.run_models()`, per-model viz data, report path,
  run folders.
- **Outputs:** no files; on-screen windows only (example images are drawn from the
  dataset folder, not copied).
- **Key functions/blocks:**
  - `build_model_view()` — flattens one entry into score cards (mAP50, precision,
    recall, F1, label score, consistency), per-head bars, counts, verdict.
  - `pick_examples()` / `comparison_examples()` — best + worst photos, then
    **every** photo with a prediction (plus label-only-only photos) for the
    comparison window.
  - `render_example()` / `find_image()` — draws true boxes green, model boxes
    orange with confidence.
  - `build_bars()` / `_fill_bar_section()` — "What we labelled" (green) vs "What
    the model saw" (orange), one bar per head/value, active classes only, repeated
    pattern values collapsed by `predict_image.group_predictions()`.
  - `build_results_window()` — title `"See the results - <model>"`, two photos
    side by side (labelled vs model), bars, right/wrong list, navigation
    (prev/next, worst-first toggle, jump-to-photo).
  - `_model_page()` — tab with six score cards, practice-vs-new-photo bars,
    per-head bars, example photos, "What the model saw", glossary and actions.
  - `open_path()` — opens report / run folder with the OS default app.
  - `show_result_window()` — notebook tab per model + failed-model tabs, footer
    with "See the results" and "Open this model's run folder".
- **Limits:** Tk only; no visual test headlessly; `--no-images` turns photos off
  at the tester level; broken comparison windows are swallowed so the main window
  stays open.

---

### 4.5 `search/` — code

#### `search/color_detect.py`
- **Purpose:** dominant named colours from an image via HSV + curated palette.
- **CLI:** `python color_detect.py <image> [top_k]`.
- **Inputs:** image path. **Outputs:** list of `{"name","hex","pct"}` / console lines.
- **Palette:** **18** named entries (black, white, gray, beige, cream, navy, blue,
  light_blue, red, burgundy, pink, green, olive, yellow, orange, brown, tan, purple)
  with H ∈ [0,179], S,V ∈ [0,255] boxes and representative hex values.
  (An older note in this document said 17; the source `PALETTE` list has 18.)
- **Functions:** `_rgb_to_hsv()` (manual formula, H scaled /2), `_match_palette()`
  (HSV box test with red wrap-around; distance `2·dh + 0.5·ds + 0.3·dv`),
  `dominant_colors(image, top_k=3, sample=25000)` (EXIF transpose, thumbnail
  450 px, seeded random subsample, Counter → top-k non-"unknown" names).
- **Called by:** `search/search.py`.
- **Limits:** whole-image colour, not per-garment; lighting/background affect it;
  no HSL, no training role.

#### `search/search.py`
- **Purpose:** rank local closet photos against a reference photo.
- **CLI:**
  ```bash
  python search.py path/to/reference.jpg
  python search.py reference.jpg --db database --top 8
  python search.py reference.jpg --weights ../train/multi-models/model_v2.pt --cls top
  python search.py reference.jpg --all --scan-db --no-show
  ```
  Flags: `--db`, `--weights`, `--all`, `--top` (8), `--conf` (0.25),
  `--cls top|bottom`, `--scan-db`, `--no-show`.
- **Inputs:** reference image; `database/top/`, `database/bottom/` images (+ optional
  `.json`); selected weights; `schema.yaml`; `multi-models/config.json`,
  `latest.json`, `<version>.meta.json` for extra region prefixes.
- **Outputs:** console ranked list; optional OpenCV grid of top matches.
- **Key functions:** `load_region_prefixes()`, `versioned_region_prefixes()`,
  `value_tag()` — strip `<region>_` / `<object>_<region>_` prefixes so
  `neck_crew → crew`, `bottom_fit_skinny → skinny`; `tags_from_json()`,
  `tags_from_models()` (best confidence per value wins), `load_database()`,
  `detect_reference()` (tags + raw boxes), `color_similarity()` (sum of min
  percentages of shared colour names), `rank_items()`:
  ```text
  a_score = matched_labels / number_of_query_labels
  c_score = colour_similarity(query, item)
  score   = 0.75 * a_score + 0.25 * c_score
  sort by (-match_count, -score); items with zero matching labels are dropped
  ```
  `resolve_weights()` (uses `select_models.find_all_weights/pick_models`),
  `show_results()`, `try_open_images()`, `main()`.
- **Limits:** if the DB has no tags and `--scan-db` was not passed, it auto-runs
  the models on all DB images (slow); creates empty `top/` and `bottom/` folders
  and exits if none existed; no colour match if either side has no palette names.

#### `search/live_demo.py`
- **Purpose:** webcam demo with several models and grouped-head overlay.
- **CLI:**
  ```bash
  python live_demo.py
  python live_demo.py --weights ../train/runs/neck_type/weights/best.pt
  python live_demo.py --camera 1 --conf 0.35 --imgsz 640 --all
  ```
  Keys: `q` quit, `s` save `snapshot_<epoch>.jpg` (git-ignored).
- **Inputs:** webcam frames; selected weights; `predict_image.group_predictions`.
- **Outputs:** on-screen annotated frames, FPS overlay, optional snapshot files.
- **Flow:** `select_models.pick_models()` unless weights/`--all` → `load_models()` →
  per-frame predict → collect `(label, confidence, task)` → group once → draw boxes
  per task colour with grouped head text → dark overlay panel with one line per
  head → `cv2.imshow`.
- **Limits:** **no real-time performance guarantee** (FPS is measured, not enforced);
  only detection boxes are drawn (classification top-1 has no box); camera index
  may need `--camera 1`.

---

### 4.6 Config files (complete field reference also in §10)

#### `annotate/labeling_config/schema.yaml`
- **Purpose:** single source of truth for classes, attributes and regions.
- **Shape:** `version: 1`; `classes: [top, bottom]`; `attributes.top`
  (`length`, `button`, `neck`, `pattern`, `sleeve`) and `attributes.bottom`
  (`length`, `pattern`, `fit`) with allowed string values; `regions.top =
  [length, button, neck, pattern, sleeve_left, sleeve_right]`;
  `regions.bottom = [length, pattern, fit]`.
- **Consumers:** `label.py`, `validate.py`, `pack.py`, `build_dataset.py`,
  `predict_image.py` (head grouping), `tester.py`, `search.py`.
- **Note:** `sleeve` is an *attribute*, `sleeve_left/right` are *regions* — the
  builder strips the side suffix to find the value under `attrs.sleeve`.

#### `train/tasks.yaml`
- **Purpose:** legacy per-task definitions (individual models). Not used by the
  versioned trainer or dataset builder.
- **Keys:** task name → `mode: detect|cls`, `object`, `attribute`, `classes`
  (mapping label → allowed values), optional `else`, `model`, `imgsz`, `rect`.
- **Tasks present:** `neck_type`, `sleeve_length`, `bottom_length`, `bottom_fit`,
  `neck_crew` (with `else: not_crew`), `top_length`.
- **Consumers:** `tester._task_config()` fallback for names/imgsz, `search.py`
  indirectly via legacy weights. Comments mark several tasks as needing more labels.

#### `train/test_models/tester_config.json`
```json
{
  "min_head_accuracy": 0.70,
  "gap_threshold": 0.15,
  "_comment": "..."
}
```
- `min_head_accuracy` drives BOX/LABEL flags and bar colours; `gap_threshold` is
  documented but the hard-coded verdict check in `tester._verdict_for()` uses
  `> 0.15` directly. CLI `--min-head-acc` overrides the first value.

#### `train/test_models/tester_help.json`
- **Purpose:** plain-language text shown before a GUI tester run and used in reports.
- **Fields:** `title`, `intro[]` (Found%/Label%/drop explanation), `examples[]`
  (Good box weak label, Weak box good label, Both weak, Healthy head),
  `reading_guide[]` (when/means/change rows), `closing[]`.
- **Note:** `closing` says "Nothing here reads or shows the photos themselves" —
  true for scoring text, but the tester GUI can draw example photos unless
  `--no-images` is passed.

#### `annotate/requirements.txt` / `train/requirements.txt`
- annotate: `pyyaml`, `pillow`.
- train: `ultralytics` (commented YOLO26/AGPL-3.0), `opencv-python`, `pyyaml`,
  `pillow`, `pandas`, `matplotlib`, `numpy`.
- There is **no root requirements.txt**; the README quick-start command
  `pip install -r requirements.txt` must be run from the appropriate subfolder.

---

### 4.7 Docs

#### `README.md`
- **Purpose:** onboarding guide, structure diagram, Mermaid flow, quick start,
  dataset/training/tester/GUI descriptions, labelling philosophy, evaluation
  formulas, progressive workflow, sending data, licence.
- **Read-only change for this task:** one link to `PROJECT_REFERENCE.md` at the top.
- **Discrepancies:** several paths and report-section descriptions differ from the
  code (see §13).

#### `annotate/HOW_TO_LABEL.md`
- **Purpose:** exact human labelling instructions; opening gate is `check_photos.py`.
- **Content:** one box per region; tops = length/button/neck/pattern/left+right
  sleeve; bottoms = length/pattern/fit; per-value "when to choose" and "how to
  label" tables with `examples/*.jpg`; sleeve side rule (wearer's LEFT appears on
  the **right** side of a front-facing photo); on-body vs flat/hanging; what to
  send back (images + JSON only, never `delete/` or `originals_before_4x3/`);
  shortcuts; quality checklist.
- **Note:** `examples/bottom_fit_bootcut.jpg`, `bottom_waist_high/low.jpg` and
  other files exist in `annotate/examples/` but are not part of `schema.yaml`.

#### `train/runs/tester/report.md` (generated example)
- **Purpose:** actual output of a tester run; useful as a concrete format sample.
- **Observed headings:** Combined tester report → Tested parts → Formulas →
  1. Plain summary → per-model verdict/overall/label details → 2. Score table →
  3. Per-head box vs label table → (4. Failures when any).
- **Note:** README describes additional sections (value mix-ups, label-only
  per-image table, best/worst heads, chart reference) that live in the per-model
  run folders/graphs, not in `format_markdown()`'s current `report.md`.

---

### 4.8 Per-file process flowcharts (inputs → steps → outputs → next file)

Each diagram below reads top-to-bottom. **Solid arrows = data/file flow**,
**dotted arrows = config read or consumer relationship**. A "next file" is the
downstream script or artefact that consumes the output. All diagrams are
source-verified; exact values are expanded in §12.

#### 4.8.1 `annotate/check_photos.py` — photo gate

```mermaid
flowchart TD
    IN["INPUT: image files recursively under chosen folder<br/>.jpg .jpeg .png .webp; skip delete/ and originals_before_4x3/"] --> CLI{"CLI or Tk folder picker?<br/>--cli [--pad] [--move]"}
    CLI --> DIR["display_size(): EXIF orientation applied,<br/>w,h read without full decode"]
    DIR --> SIZE["size_ok(): 999 &lt; w,h &lt; 3000"]
    DIR --> SHAPE["shape_ok(): abs(h/w - 4/3)/ (4/3) &lt;= 0.02"]
    SIZE --> BAD["problems(): too small / too big /<br/>4:3 LANDSCAPE vs PORTRAIT / not 4:3"]
    SHAPE --> BAD
    BAD --> PLAN{"fixable by padding?<br/>pad_plan(): size OK, shape bad,<br/>rounded W to 3, H to 4, result &lt; 3000"}
    PLAN -->|"yes + --pad"| PAD["make_4x3(): EXIF baked, RGB on black,<br/>JPEG q95 / PNG / WEBP q95;<br/>backup image + .json to ORIG_DIR"]
    PAD --> REMAP["remap_json(): rescale existing boxes<br/>xc*w+ox / nw, yc*h+oy / nh"]
    PLAN -->|"no, or --move"| MOVE["move_to_delete(): photo + same-stem .json<br/>→ delete/ with unique_dest(), never overwrite"]
    PLAN -->|"pass"| OK["console/GUI report: N photos checked,<br/>N OK, N need attention"]
    REMAP --> OK
    OK --> NEXT["NEXT: annotate/label.py (only good photos)"]
```

#### 4.8.2 `annotate/label.py` — sidecar writer

```mermaid
flowchart TD
    IN["INPUT: photo folder, optional --only, schema.yaml,<br/>HOW_TO_LABEL.md, existing sidecars"] --> APP["App.__init__(): per-(cls,attr) checkboxes<br/>all ON unless --only; state: objs, extra, sel, undo, done_forced"]
    APP --> OPEN["open_folder/list_images → open_image():<br/>save previous, EXIF transpose, 4:3 DISPLAY letterbox"] 
    OPEN --> READ["read_objs(): keep known cls; legacy sleeve_left/right<br/>→ cls=top + region=side; broken JSON → .json.bad"]
    READ --> STATUS["status_of(): todo / partial / done;<br/>done flag in sidecar forces done icon"]
    STATUS --> UI["build_ui(): photo list + Done/Next, canvas,<br/>worn radios, region cards, value panel, live checklist"]
    UI --> DRAW["on_press/on_drag/on_release / set_sleeve_side():<br/>drag box, min 0.02, &lt;12px click ignored,<br/>LEFT/RIGHT explicitly chosen"]
    DRAW --> VALUE["choose_region → on_attr(): one value per box;<br/>top length reordered cropped, regular, ..."]
    VALUE --> CHECK["refresh_checklist(): missing values, duplicate<br/>non-pattern boxes, missing sleeve side"]
    CHECK --> SAVE["save(): image, schema_version, worn, optional done,<br/>objects[] with 6-dp box + non-empty attrs"]
    SAVE --> SIDE["OUTPUT: &lt;stem&gt;.json next to every labelled photo"]
    SIDE --> NEXT["NEXT: validate.py → pack.py → build_dataset.py<br/>(also tester.py consistency cross-check)"]
```

#### 4.8.3 `annotate/validate.py` — schema gate

```mermaid
flowchart TD
    IN["INPUT: exactly one folder arg +<br/>annotate/labeling_config/schema.yaml"] --> LOAD["load_schema(): yaml.safe_load"]
    LOAD --> LOOP["check_folder(): every *.json except contributor.json,<br/>recursively"]
    LOOP --> JSON["json.loads; require dict with objects[] list"]
    JSON --> IMG["find_image(): try 4 lower/upper-case variants<br/>of .jpg .jpeg .png .webp"]
    IMG --> OBJ["object_problems(): cls in schema;<br/>attr name + value allowed; box 4 numbers 0..1, w,h>0"]
    OBJ --> RESULT["OUTPUT: (ok_json_paths, errors);<br/>console: N OK, N problems, first 50 errors"]
    RESULT --> EXIT["EXIT CODE: 0 clean / 1 problems"]
    EXIT --> NEXT["NEXT: pack.py imports check_folder/find_image/load_schema;<br/>human fixes problems in label.py"]
```

#### 4.8.4 `annotate/pack.py` — friend kit

```mermaid
flowchart TD
    IN["INPUT: --input folder, --contributor, --out<br/>schema.yaml + validate.py helpers"] --> WHO["sanitise contributor to lowercase alphanumerics;<br/>refuse if empty"]
    WHO --> VAL["check_folder(): refuse to pack if ANY errors<br/>(print first 15)"]
    VAL --> IMG["for each ok sidecar: EXIF transpose → RGB,<br/>thumbnail ≤1024 px, JPEG q85 optimize"]
    IMG --> SHA["SHA-1 of compressed JPEG bytes;<br/>duplicate hash → skip photo"]
    SHA --> RENAME["rename &lt;who&gt;_&lt;0001&gt;_&lt;sha[:8]&gt;.jpg;<br/>meta += image, contributor, schema_version, sha1;<br/>worn defaults on_body"]
    RENAME --> ZIP["OUTPUT: pack_&lt;who&gt;.zip containing<br/>renamed .jpg + .json per photo + contributor.json"]
    ZIP --> NEXT["NEXT: send zip to owner → unzip into data/<br/>→ build_dataset.py"]
```

#### 4.8.5 `annotate/HOW_TO_LABEL.md` — human instruction file (no code)

```mermaid
flowchart TD
    READ["INPUT: a human labeler (friend / group member)"] --> GATE["§Before you start: run check_photos.py<br/>keep &gt;1000 and &lt;3000 px, 4:3 portrait"]
    GATE --> TOOL["§Core idea: 1 box per visual region;<br/>open label.py after the gate"]
    TOOL --> TOPS["§1 Tops: length / button / neck / pattern /<br/>sleeve_left + sleeve_right, with 'when to choose'<br/>and 'how to label' tables + examples/*.jpg"]
    TOOL --> BOTTOMS["§2 Bottoms: length / pattern / fit"]
    TOPS --> SIDE["§Sleeve side rule: wearer's LEFT =<br/>RIGHT side of a front-facing photo"]
    SIDE --> WORN["§3 on_body vs flat/hanging"]
    BOTTOMS --> WORN
    WORN --> SEND["§4 What to send back: images + matching .json only;<br/>NEVER delete/ or originals_before_4x3/"]
    SEND --> NEXT["NEXT: pack.py (friend kit) or direct merge into data/<br/>→ validate.py → build_dataset.py"]
```

#### 4.8.6 `train/build_dataset.py` — dataset builder

```mermaid
flowchart TD
    IN["INPUT: data/**/*.json + paired images,<br/>schema.yaml, --val 15 --test 15 (--seed ignored)"] --> VAL["validate_split(): ints, &gt;=0, val+test &lt; 100<br/>→ train = 100-val-test (default 70)"]
    VAL --> WIPE["rmtree(dataset/); create images|labels/{train,val,test}"]
    WIPE --> SCAN["for every sidecar: parse JSON, find image,<br/>class_names_for_object(): cls + region valid,<br/>no schema problems, attr value non-empty"]
    SCAN --> NAME["class name = region_value (top) or<br/>bottom_region_value (bottom)"]
    NAME --> SPLIT["split_of(stem): sha1(stem) % 100<br/>h&lt;test→test, h&lt;test+val→val, else train"]
    SPLIT --> COPY["copy image; write labels/&lt;split&gt;/&lt;stem&gt;.txt<br/>'id xc yc w h' at 6 decimals; ids sorted alphabetically"]
    COPY --> META["OUTPUT: data.yaml (path, train/val/test, names),<br/>dataset_report.json (split_percent, images,<br/>instances_by_split, garments, missing_types, skipped),<br/>starter config.json if absent"]
    META --> HELP["helpers: group_categories(), dataset_class_counts(),<br/>class_head_value(), build_selected_dataset(),<br/>overview_text()/overview_popup()"]
    META --> NEXT["NEXT: train.py (always rebuilds);<br/>build_greyscale_dataset.py; tester.py reads data.yaml"]
```

#### 4.8.7 `train/build_greyscale_dataset.py` — grey twins

```mermaid
flowchart TD
    IN["INPUT: multi-models/dataset/ colour dataset<br/>--source, --out, --cli/--yes"] --> GUARD["refuse --out == --source;<br/>rmtree(--out) if exists"]
    GUARD --> IMG["per split: ImageOps.grayscale → merge L,L,L,<br/>save &lt;unique_stem&gt;_grey.jpg at q95"]
    IMG --> LBL["copy label to &lt;stem&gt;_grey.txt;<br/>empty file + warning if source label missing"]
    LBL --> YAML["copy data.yaml with same names,<br/>path repointed at grey dataset"]
    YAML --> OUT["OUTPUT: dataset_grey/ + dataset_report.json<br/>(note, source, images, labels, counts, total_images)"]
    OUT --> NEXT["NEXT: train.py --greyscale → merge_grey_dataset()<br/>→ dataset_mixed/ → dataset_selected/"]
```

#### 4.8.8 `train/train.py` — the only trainer

```mermaid
flowchart TD
    IN["INPUT: data sidecars, schema.yaml, yolo11n.pt,<br/>old versions/categories/meta, CLI flags or popups"] --> SPLIT["validate_split(); capture OLD fingerprint<br/>BEFORE rebuilding dataset/"]
    SPLIT --> BUILD["build_multi_dataset() → full 70/15/15 dataset/<br/>--greyscale → merge_grey_dataset() → dataset_mixed/"]
    BUILD --> FP["fingerprint_of(): sha256 of sorted<br/>[[image, sha256(label.txt)]]; new/relabelled images"]
    FP --> PLAN{"--cli / --yes?"}
    PLAN -->|"no"| POP["plan_popup(): dataset summary, old verdict via<br/>tester.evaluate_for_training(), editable params,<br/>Train/Cancel (Cancel exits without training)"]
    PLAN -->|"yes"| PARAMS["params: epochs 100, batch 16, imgsz 640,<br/>patience 30, seed 0, rect=!square,<br/>fliplr 0 if L/R sleeve class else 0.5"]
    POP --> PARAMS
    PARAMS --> START["start weights: --init > --version > latest > fresh base;<br/>--fresh/--scratch overrides"]
    START --> CATS{"--cli / --yes?"}
    CATS -->|"no"| CPOP["category_popup(): ≥70 labelled images checked,<br/>old classes checked+disabled, OK/Cancel required,<br/>no silent auto-train"]
    CATS -->|"yes"| CCLI["--categories a,b,c OR all classes with ≥70 images"]
    CPOP --> MERGE["merge_categories(): old ids kept,<br/>new classes appended in canonical order"]
    CCLI --> MERGE
    MERGE --> SEL["build_selected_dataset() → dataset_selected/<br/>(ids remapped 0..N-1); recompute fingerprint + fliplr"]
    SEL --> TAG["tag = model_vN (latest+1 or 0);<br/>write categories.json BEFORE training"]
    TAG --> TRAIN["get_yolo_class(): YOLO.train(data=selected/data.yaml,<br/>project=out, name=model_vN_run, epochs/batch/imgsz/<br/>patience/seed/rect/fliplr/[device])"]
    TRAIN --> OUT["OUTPUT: weights/best.pt → model_vN.pt,<br/>model_vN.meta.json, model_vN_run/, latest.json,<br/>config.json, multi.pt + best.pt aliases"]
    OUT --> EVAL["evaluate_weights() → tester.evaluate_for_training()<br/>(unless --skip-eval); verdict+fingerprint into meta;<br/>result_popup unless --cli"]
    EVAL --> NEXT["NEXT: tester.py, predict_image.py, select_models.py,<br/>search.py, live_demo.py all consume model_vN.pt"]
```

#### 4.8.9 `train/test_models/select_models.py` — shared weight picker

```mermaid
flowchart TD
    IN["INPUT: --cli or popup, --runs PATH"] --> FIND["find_all_weights():<br/>runs/*/weights/best.pt (sorted individual),<br/>multi.pt (legacy), model_vN.pt ascending"]
    FIND --> LABEL["task_name(): model_v1 / multi / parent task;<br/>model_label(): versioned multi / multi (one model) / individual"]
    LABEL --> PICK{"--cli?"}
    PICK -->|"yes"| LIST["OUTPUT: print all weight paths and exit"]
    PICK -->|"no"| GUI["pick_models(): Tk listbox, Ctrl/Shift multi-select,<br/>Select all / Clear, preselect all; [] on cancel"]
    GUI --> LOAD["load_models(): lazy YOLO import → (name, model) pairs;<br/>missing weights skipped"]
    LOAD --> NEXT["NEXT: tester.py, predict_image.py, search.py, live_demo.py"]
```

#### 4.8.10 `train/test_models/predict_image.py` — single photo + head grouping

> There is **only one** `predict_image.py`, at `train/test_models/predict_image.py`.
> The README/brief path `train/predict_image.py` does not exist in this checkout.

```mermaid
flowchart TD
    IN["INPUT: photo path or Tk upload, weights, schema.yaml,<br/>--conf 0.25, --imgsz 640, --save"] --> LOAD["select_models / --weights / --all → YOLO models"]
    LOAD --> PRE["letterbox_4x3(): pad to 4:3, scale long side to imgsz"]
    PRE --> PRED["predict_detections(): detection boxes +<br/>classification top-1 (xyxy=None for cls)"]
    PRED --> GROUP["group_predictions(): _parse_head_class longest region wins;<br/>dedup by (garment, head, value) keeping max conf;<br/>single-choice heads keep 1 value, pattern keeps all"]
    GROUP --> ROW["detection_rows()/detection_text(): #, head, values,<br/>conf, weights, box; format_grouped_heads()"]
    ROW --> CANVAS["draw_boxes(): green/orange/palette; compose_canvas():<br/>right 'GROUPED BY HEAD' panel with confidence bars"]
    CANVAS --> OUT["OUTPUT: predicts/&lt;stem&gt;_pred&lt;ext&gt; (unique suffixes),<br/>console summary, cv2 view, Tk summary panel"]
    GROUP --> NEXT["NEXT: tester.py + live_demo.py import these<br/>grouping helpers; tester_popup.py draws bars"]
```

#### 4.8.11 `train/test_models/tester.py` — the single evaluator

```mermaid
flowchart TD
    IN["INPUT: weights, dataset (meta.dataset or multi-models/dataset),<br/>sidecars (--data), categories.json, tester_config/help,<br/>schema.yaml, tasks.yaml, *_run/results.csv"] --> SEL["_resolve_model_paths(): names / --weights / --all /<br/>picker; --cli uses ALL weights when none named"]
    SEL --> CTX["_context()/_meta_for()/_resolve_dataset():<br/>meta → dataset → names → imgsz fallbacks"]
    CTX --> ACTIVE["_load_categories_config(): &lt;version&gt;.categories.json<br/>AUTHORITATIVE; fallback model.names → meta/config → tasks → data.yaml"]
    ACTIVE --> SPLIT["for each split in --splits (default train,val,test):<br/>_evaluate_split(): predict + read YOLO .txt GT,<br/>filter BOTH to active classes"]
    SPLIT --> BOX["per head: IoU>=0.5 same-head → found;<br/>correct value among found → right;<br/>label_frac, e2e_frac, mean_iou"]
    SPLIT --> LABEL["label-only bag: true label correct if predicted ≥1x;<br/>duplicates free, 'extra' different values not subtracted"]
    BOX --> CONS["_sidecar_consistency(): predicted VALUE vs<br/>DATASET LABEL value; sidecar used ONLY if it agrees;<br/>conflicts counted; keys agreement/label_checked/..."]
    LABEL --> DET["_detection_metrics(): 101-point AP50,<br/>mAP50-95 0.50..0.95 step 0.05,<br/>TP IoU>=0.5 and same class"]
    CONS --> VERDICT["_plain_problem(): BOX/LABEL/NOT ENOUGH DATA/OK;<br/>_verdict_for(): gap&gt;0.15 OVERFIT,<br/>both mAP50&lt;0.40 UNDERFIT, else GOOD FIT"]
    DET --> VERDICT
    VERDICT --> OUT["OUTPUT: runs/tester/&lt;model&gt;_&lt;stamp&gt;/<br/>data/*.csv, graphs/*.png, examples/*.png, report.md/json/meta.json;<br/>top-level report.md, report.json, history.csv, score_compare.png"]
    OUT --> NEXT["NEXT: tester_popup.show_result_window(payload, viz);<br/>train.py reads evaluate_for_training() result"]
```

#### 4.8.12 `train/test_models/tester_popup.py` — "See the results"

```mermaid
flowchart TD
    IN["INPUT: payload from tester.run_models() + viz map<br/>+ report path + run folders (+ --no-images flag)"] --> MAIN["show_result_window(): Tk notebook,<br/>one tab per ok model + one per failure"]
    MAIN --> VIEW["build_model_view(entry):<br/>6 score cards, per-head bars, verdict, actions,<br/>train/new mAP + gap"]
    VIEW --> BARS["build_bars(): 'What we labelled' green vs<br/>'What the model saw' orange, active classes only,<br/>predict_image.group_predictions() collapses pattern repeats"]
    BARS --> EX["pick_examples(k=3): best + worst photos;<br/>comparison_examples(k=None): EVERY photo with a prediction"]
    EX --> RENDER["render_example(): true boxes green, model boxes orange;<br/>find_image() reads dataset folder"]
    MAIN --> PAGE["_model_page(): score cards, practice-vs-new bars,<br/>per-head bars, examples, glossary, actions"]
    RENDER --> WINDOW["build_results_window(): titled<br/>'See the results - &lt;model&gt;', side-by-side photos,<br/>right/wrong list, prev/next, worst-first, jump"]
    WINDOW --> OUT["OUTPUT: on-screen windows only (no files);<br/>open_path() opens report or run folder"]
```

#### 4.8.13 `search/color_detect.py` — HSV palette

```mermaid
flowchart TD
    IN["INPUT: image path, optional top_k (3), sample (25000)"] --> RGB["_rgb_to_hsv(): manual RGB→HSV,<br/>H [0,179], S,V [0,255]"]
    RGB --> MATCH["_match_palette(): 18 named HSV boxes;<br/>red wrap-around; distance 2*dh + 0.5*ds + 0.3*dv"]
    MATCH --> SAMPLE["dominant_colors(): EXIF transpose, thumbnail 450px,<br/>seeded random subsample, Counter → top-k non-unknown"]
    SAMPLE --> OUT["OUTPUT: [{name, hex, pct}, ...] + console lines"]
    OUT --> NEXT["NEXT: search/search.py (ranking only —<br/>never used for training or labelling)"]
```

#### 4.8.14 `search/search.py` — closet ranking

```mermaid
flowchart TD
    IN["INPUT: reference image, --db (database/top + bottom),<br/>--weights/--all, --top 8, --conf 0.25, --cls, --scan-db"] --> DB["load_database(): each image → {path, cls, tags, colors};<br/>tags from optional same-stem .json or models"]
    IN --> REF["detect_reference(): value_tag() strips region prefixes<br/>→ tags with best confidence + raw boxes"]
    REF --> COLOR["dominant_colors(): top-3 palette names"]
    DB --> RANK["rank_items(): drop zero label matches;<br/>a_score = matched / query_labels;<br/>c_score = Σ shared min(pct_query, pct_item);<br/>score = 0.75*a + 0.25*c"]
    COLOR --> RANK
    RANK --> ORDER["sort by (-match_count, -score); keep --top results"]
    ORDER --> OUT["OUTPUT: console ranked list + optional OpenCV grid<br/>of matches; try_open_images() opens photos"]
    OUT --> NEXT["NEXT: human tries the suggested clothes;<br/>no write-back into training data"]
```

#### 4.8.15 `search/live_demo.py` — webcam demo

```mermaid
flowchart TD
    IN["INPUT: webcam frames, --weights/--all, --camera,<br/>--conf 0.25, --imgsz 640"] --> PICK["select_models.pick_models() unless explicit weights"]
    PICK --> LOOP["per frame: model.predict → (label, conf, task)<br/>→ predict_image.group_predictions() ONCE"]
    LOOP --> DRAW["draw boxes per task colour + grouped head text;<br/>dark overlay panel with one line per head; FPS"]
    DRAW --> OUT["OUTPUT: cv2.imshow window; q quits,<br/>s saves snapshot_&lt;epoch&gt;.jpg (git-ignored)"]
```

#### 4.8.16 Config & doc files

```mermaid
flowchart TD
    SCHEMA["schema.yaml<br/>version, classes, attributes, regions"] -.-> A1["label.py / validate.py / pack.py"]
    SCHEMA -.-> A2["build_dataset.py class names"]
    SCHEMA -.-> A3["predict_image.py head grouping"]
    SCHEMA -.-> A4["tester.py + search.py"]
    TASKS["tasks.yaml<br/>6 legacy tasks, mode/object/attribute/classes"] -.-> B1["tester._task_config() names/imgsz fallback"]
    TC["tester_config.json<br/>min_head_accuracy 0.70, gap_threshold 0.15"] -.-> C1["tester._load_min_head_acc() / verdict payload"]
    TH["tester_help.json<br/>title/intro/examples/reading_guide/closing"] -.-> C2["tester._show_startup_explainer() / report payload"]
    CAT["model_vN.categories.json<br/>model/classes/trained_heads/base/added"] -.-> D1["tester active-class filter"]
    CAT -.-> D2["train.py incremental class merge"]
    LATEST["latest.json + config.json + multi.pt/best.pt"] -.-> D3["select_models / tester / search / live_demo"]
    REQ["annotate/requirements.txt + train/requirements.txt"] -.-> E1["pip install per subfolder<br/>(no root requirements.txt)"]
    README["README.md<br/>user guide, quick start, links here"] -.-> F1["humans → annotate/ → train/ → search/"]
    HOWTO["HOW_TO_LABEL.md<br/>human labelling rules"] -.-> F2["label.py users + pack.py send rules"]
    PR["PROJECT_REFERENCE.md<br/>THIS FILE"] -.-> F3["all of the above<br/>(§3 master, §4.8 per-file, §10 contracts, §12 rules, §13 limits)"]
    ABSENT["SHARE_WITH_FRIENDS.md<br/>DOES NOT EXIST in this checkout"] -.-> F4["equivalent = HOW_TO_LABEL.md §4<br/>+ pack.py + README 'Sending data'"]
```

---

## 5. Labelling workflow (`annotate/`)

### Exact rules

1. **Run `check_photos.py` first.** Both sides must satisfy `999 < px < 3000`
   (i.e. ≥1000 and ≤2999 for integer sizes) and displayed `height/width` must be
   `4/3 ± 2%`. Wrong-shape but right-size photos can be padded with centred black
   bars; originals go to `originals_before_4x3/`. Unfixable photos are moved to
   `delete/` together with their sidecar.
2. **Pick TOP or BOTTOM, then a region card, then drag a box, then choose a value.**
   The tool forces region-first; value is stored in `attrs` for that box.
3. **One box per region.** Exceptions: **pattern may have several boxes**; both
   sleeves are separate regions (`sleeve_left`, `sleeve_right`).
4. **Neck is single**: one tight box around the neckline/collar only.
5. **Length:** top `regular` = shoulders→hem covering torso (no skin below);
   top `cropped` = shoulders→hem **including visible midriff**; bottom `long` =
   waistband→ankle, `short` = waistband→above knee.
6. **Button:** `none` still gets a small box on the centre chest; `half` = short
   placket near neck; `down` = full placket collar→hem.
7. **Pattern:** `plain/graphic/stripe/check/dot/corner_only` for tops;
   `plain/graphic/stripe/check` for bottoms. Multiple pattern boxes allowed.
8. **Sleeves:** `short/long/camis/sleeveless`. Side is **explicitly chosen**, never
   inferred: wearer's LEFT appears on the right of a front-facing photo and vice
   versa. The checklist warns if one side is missing.
9. **Fit (bottom only):** `skinny`, `straight`, `baggy`.
10. **Worn flag:** `on_body` or `flat`, one per photo.
11. **"Done" checkbox:** the left-panel `✔ Done with this photo (toggle)` button
    writes `"done": true` into the sidecar. Status icons: `✔ done`,
    `◐ some attributes empty`, `○ not labeled`. "Next photo not done" skips
    completed ones. A forced-done photo stays done even if attributes are empty.
12. **Auto-save** on every change and on photo switch/close.
13. **Friend kit:** `pack.py` validates, strips EXIF, downscales to ≤1024 px,
    renames to `<contributor>_<number>_<sha1[:8]>.jpg`, adds `contributor`,
    `schema_version`, `sha1`, defaults `worn: on_body`, and zips to
    `pack_<contributor>.zip` with `contributor.json`.

**Colour / HSL / HSV in labelling:** none. The annotator has no colour field.
Colour is detected later in `search/color_detect.py` (OpenCV-style HSV boxes);
`README.md` documents the RGB→HSV formula there.

### Sidecar schema — real short example

From `data/pack_in/in_0064_5b608640.json` (whitespace compacted for display):

```json
{
  "image": "in_0064_5b608640.jpg",
  "schema_version": 1,
  "worn": "flat",
  "objects": [
    {"cls": "bottom", "region": "length",  "box": [0.5, 0.492777, 1, 0.558587], "attrs": {"length": "short"}},
    {"cls": "bottom", "region": "fit",     "box": [0.5, 0.490369, 1, 0.560193], "attrs": {"fit": "skinny"}},
    {"cls": "bottom", "region": "pattern", "box": [0.800214, 0.373194, 0.130342, 0.097913], "attrs": {"pattern": "graphic"}}
  ],
  "contributor": "in",
  "sha1": "5b60864020f0c544366f95448cd24d0356f70a9f"
}
```

| Field | Meaning |
|---|---|
| `image` | File name of the paired image (same stem). |
| `schema_version` | Value of `schema.yaml:version` (currently 1). |
| `worn` | `on_body` or `flat`; set in the GUI, defaulted by `pack.py`. |
| `objects[]` | One entry per drawn region box. |
| `objects[].cls` | `top` or `bottom`. Legacy sleeve-side classes are rewritten to `top` on load. |
| `objects[].region` | One of `schema.yaml:regions[cls]`; optional in legacy whole-garment boxes. |
| `objects[].box` | `[x_center, y_center, width, height]`, all normalized 0..1 relative to the displayed photo. |
| `objects[].attrs` | Map attribute→value for this box (e.g. `{"neck":"crew"}`, `{"sleeve":"long"}`). Empty values are dropped on save. |
| `done` | Optional boolean task-tracker flag written by the Done button; does **not** mean schema-valid. |
| `contributor`, `sha1` | Added by `pack.py`: short pack author and SHA-1 of the resized JPEG bytes. |
| `contributor.json` | Pack-level manifest, excluded by `validate.py`; holds contributor, image count, schema version, packed timestamp. |

---

## 6. Dataset building

### 70/15/15 hash split
- `split_of(stem)`: `h = int(sha1(stem).hexdigest(), 16) % 100`; `h < test → test`,
  `h < test + val → val`, else `train`. Default `val=15`, `test=15`, so `train=70`.
- `--val` / `--test` override; `val + test` must be `< 100`; train takes the
  remainder. Effective percentages are stored in `dataset_report.json:split_percent`.
- `--seed` is accepted for CLI parity but ignored; the split is deterministic by name.

### Per-task vs selected-category datasets
- **Legacy per-task** (`train/datasets/<task>/`) came from older individual-model
  workflows and is git-ignored. `tasks.yaml` describes those tasks. The current
  trainer does **not** use them.
- **Full shared dataset** (`multi-models/dataset/`) is rebuilt on every
  `build_dataset.py` or `train.py` run from all sidecars.
- **Selected dataset** (`multi-models/dataset_selected/`) is produced inside
  `train.py` from the full dataset (or mixed dataset) using the categories chosen
  in the popup/CLI. YOLO actually trains on this folder.

### How label `.txt` is produced
For each valid sidecar: copy the image to `images/<split>/<stem><ext>`, then write
`labels/<split>/<stem>.txt` with one line per kept box:

```text
<class_id> <xc:.6f> <yc:.6f> <w:.6f> <h:.6f>
```

Classes are sorted alphabetically across all observed boxes, so `id = index`.
Sidecars with missing images, no valid boxes, bad JSON or schema violations are
skipped and counted in `dataset_report.json:skipped`.

### Class ID remapping
`build_selected_dataset()` reads id→name from `data.yaml` (report fallback), maps
name→old-id, keeps only rows whose old-id is in the chosen list, rewrites the first
token to the new index in the chosen order, skips images with no remaining boxes,
and writes a fresh `data.yaml` whose `names` is the chosen list.

### `model_vN.categories.json` shape
```json
{
  "model": "model_v4",
  "classes": ["bottom_fit_baggy", "neck_crew", "sleeve_left_long", "..."],
  "trained_heads": {
    "neck": {"values": ["crew", "v"], "counts": {"crew": 342, "v": 132}}
  },
  "base": "fresh",
  "added": []
}
```
`base` is the chosen starting version or `"fresh"`; `added` lists classes newly
appended to an old model (empty for fresh runs). Written **before** training so
the tester can read the class contract, and again after a successful run.

### `data.yaml` / `dataset_report.json`
- `data.yaml`: `path` (absolute dataset dir), `train/val/test` = `images/<split>`,
  `names` = `{id: class_name}`.
- `dataset_report.json` (full dataset): `names`, `regions`, `split_percent`,
  `images`, `instances` (flat train counts, backward compatible),
  `instances_by_split`, `garments` (instances + images per split),
  `missing_types` (schema class names never observed), `skipped`.
- `dataset_report.json` (selected): `names`, `source`, `images`, `instances`,
  `skipped_images`, `missing_classes`.

### Greyscale and mixed datasets
- `build_greyscale_dataset.py` → `dataset_grey/`: `<stem>_grey.jpg` (L→RGB merge),
  `<stem>_grey.txt` verbatim label copies, copied `data.yaml`, and its own report.
- `train.py --greyscale` → `merge_grey_dataset()` → `dataset_mixed/` containing
  colour and grey images/labels with unique filenames and the colour `data.yaml`
  repointed at the merged folder. Training then uses `dataset_selected/` derived
  from `dataset_mixed/`.
- `model_vN.meta.json:greyscale` records `true/false`.

---

## 7. Training

### Version naming and artefacts
`model_vN.pt` starts at `v0`. Each successful run produces:
`model_vN.pt`, `model_vN.meta.json`, `model_vN.categories.json`,
`model_vN_run/` (Ultralytics: `args.yaml`, `results.csv`, curve PNGs,
`weights/best.pt`, `weights/last.pt`), plus `latest.json`, `config.json` and
aliases `multi.pt` / `best.pt`.

### Category checkbox popup rule
- Headed by `build_dataset.group_categories()` with labelled-image counts.
- Checked by default when a class has **≥ 70** labelled images
  (`DEFAULT_MIN_IMAGES = 70`), but **OK / Cancel is always required** — there is
  no silent auto-train in GUI mode.
- Unticked classes are excluded from `dataset_selected/`.
- When continuing from an old version with a `categories.json`, its classes are
  checked **and disabled**; newly ticked classes are appended in canonical order
  and recorded in `added`. Old class IDs therefore stay stable.
- `--cli` skips popups: `--categories a,b,c` selects explicitly, otherwise all
  classes with ≥70 images are selected.

### Adjustable parameters
GUI pre-training popup: `epochs`, `batch`, `imgsz`, `patience`, `seed`, `device`,
`start from` (combobox of `fresh base` + all versions). CLI exposes the same
plus `--val/--test/--split/--square/--greyscale/--init/--version/--fresh`.
Defaults: epochs 100, batch 16, imgsz 640, patience 30, seed 0, device auto,
rect=True (4:3 letterbox ≈ 640×853), fliplr=0.0 if any L/R sleeve class else 0.5.

### Base model and pretrain/overfit report
- Base is `--model` (default `yolo11n.pt`), resolved locally or passed to
  Ultralytics. With no versions, start is fresh → `model_v0`.
- Before training, if an old version is selected and evaluation is not skipped,
  `tester.evaluate_for_training()` scores it on the freshly rebuilt dataset and
  the popup shows the **OVERFITTING / UNDERFITTING / GOOD FIT** verdict (or `n/a`
  if evaluation fails), plus new/relabelled image counts and fingerprints.
- After training the same bridge scores the new model; mAP50, mAP50-95, precision,
  recall, F1, consistency, verdict and fingerprint appear in the result popup and
  are written to `meta.json:evaluation`.

### Greyscale flag
`--greyscale` requires `dataset_grey/` to exist (else the run aborts with an
instruction to run `build_greyscale_dataset.py` first). It merges colour + grey
into `dataset_mixed/` and records `greyscale: true` in metadata.

### CLI flags (full list)
See §4.3 `train/train.py` and §11 for runnable command blocks.

---

## 8. Evaluation / testing

### `tester.py` is the single tool
It replaces `evaluate.py`, `evaluate_labels.py` and `diagnose_heads.py`; `train.py`
calls it through `evaluate_weights()` → `tester.evaluate_for_training()`.

### BOX vs LABEL diagnosis (found%, IoU, label%, E2E)
Per head on the held-out split (`test` by default, else the last `--splits` entry):

| Metric | Meaning |
|---|---|
| `found_frac` | share of GT boxes with a same-head prediction at IoU ≥ 0.5 |
| `mean_iou` | average best IoU over found boxes |
| `label_frac` | correct value among found boxes (right name when the spot was found) |
| `e2e_frac` | correct value over **all** GT boxes of that head (= found × label in aggregate) |
| `train_test_drop` | train e2e − held-out e2e; ≥ 0.15 → `drop_warning` |
| `problem` | BOX / LABEL / NOT ENOUGH DATA / OK from `_plain_problem()` |

- **BOX problem:** found < 0.5 but label ≥ target → fix boxes, not epochs.
- **LABEL problem:** found ≥ target but label < target → add better labels.
- **NOT ENOUGH DATA:** both below target → more varied photos / clearer rules.

### Label-only scoring
- A true label is correct if predicted **at least once** at any confidence.
- Duplicates of a correct label are not extra and never lower the score.
- A *different* value is listed as `extra` but does not subtract.
- Per-image score = `matched / max(1, true_labels)`; overall label score is the
  same rule aggregated, with per-class P/R/F1 and a mean image score.
- Detection mAP/P/R/F1 is computed separately and **does** still count duplicate
  predictions as FP.

### Active-category filtering
`<version>.categories.json` is authoritative. Only classes it lists are scored;
predictions and GT labels outside that set are dropped. Fallback order:
`model.names` → `meta.json/config.json` → `tasks.yaml` → `data.yaml`.
When comparing several models with different active sets, `report.md` and the
popup show a warning that scores are not directly comparable.

### mAP / P / R / F1 / consistency / verdict
- 101-point interpolated AP at IoU 0.5; mAP50-95 over 0.50…0.95 step 0.05.
- Precision TP/(TP+FP), recall TP/(TP+FN), F1 harmonic mean.
- Verdict: gap > 0.15 → OVERFITTING; train and test mAP50 both < 0.40 →
  UNDERFITTING; else GOOD FIT (heuristics, not statistical tests).
- Consistency is defined precisely below — it is **not** "predicted vs sidecar".

### Corrected consistency definition (source-verified, `tester.py:_sidecar_consistency`)

**Ground truth is the dataset label** (the YOLO `.txt` class name decoded through
the model's id→name map), *not* the sidecar. The sidecar is only a cross-check.

```text
for each matched detection (a GT box with a same-head prediction at IoU >= 0.5):
    expected        = VALUE parsed from the TRUE dataset-label class name
    predicted_value = VALUE parsed from the PREDICTED class name
    # both parsed with predict_image._parse_head_class() / tester._head_value()

    look for a sidecar object for the same image + same head
      candidates: "<garment>_<head>" then "<head>"
      (sidecar index built by _flatten_sidecar() over data/**/*.json)

    if sidecar value == expected:
        source = "sidecar"          # sidecar agrees → it is used as the source
    elif sidecar value exists and disagrees:
        conflicts += 1              # dataset label remains the truth
    if no sidecar for this image:  missing_sidecar += 1
    if sidecar exists but no object for this head: regions_without_matching_class += 1

    label_checked += 1
    if predicted_value == expected: agreement_count += 1; by_class[true_name] += 1
    else:                            wrong_class += 1

agreement = agreement_count / label_checked      (0.0 when nothing checked)
```

The formula text written into `report.md` (`FORMULAS` / `FORMULA_MD`, tester.py
lines ~864–928) and the function docstring both state this explicitly:
"a sidecar object for the same head is used only when it agrees with that label;
a disagreement is counted in `conflicts` and the dataset label stays the truth";
"no sidecar files at all is not fatal … never a forced 0".

**Exact output keys returned by `_sidecar_consistency()`:**

| Key | Type | Meaning |
|---|---|---|
| `note` | str | Human explanation of which source was used; appends conflict count and "the dataset label was kept as the truth". |
| `source` | `"sidecar"` \| `"dataset_label"` | Which source was actually used. `"sidecar"` only if at least one agreeing sidecar value was found; otherwise `"dataset_label"`. |
| `conflicts` | int | Sidecar/label disagreements; dataset label wins. |
| `agreement` | float | `agree / label_checked`, rounded to 6 dp; `0.0` when no checks. This is the value shown as the "Consistency" KPI. |
| `matched_boxes` | int | Total matched detections passed in. |
| `label_checked` | int | Detections that had both a parseable true value and a parseable predicted value. |
| `wrong_class` | int | Checked detections whose predicted value ≠ label value. |
| `missing_sidecar` | int | Matched detections with no sidecar index entry. |
| `regions_without_matching_class` | int | Sidecar present but no object for this head (also counts unparseable labels). |
| `by_class` | dict | `true_class_name → count of agreeing checks`. |

`_run_one()` adds a warning when `source != "sidecar"` explaining that consistency
was still checked against dataset labels (not `n/a`); `_run_one()` also stores the
full dict in `result["consistency"]`, `diagnosis["split_data"][split]["consistency"]`
and `entry["split_data"][split]["consistency"]`, and `tester_popup.build_model_view()`
shows `agreement` as a score card with `label_checked` in its subtitle.

### Plain popup sections
`tester_help.json` intro message (GUI only) → result window tabs:
score cards, practice-vs-new bars, per-head bars, example photos,
"What the model saw", glossary and "What to do next". The final popup deliberately
keeps numbers plain; all formulas/mix-ups live in `report.md`.

### `report.md` / `report.json` structure
`report.md` (from `format_markdown()`): title, generated time, models, splits,
conf, min head accuracy, gap warning → "Tested parts" → formulas →
1. Plain summary (verdict, overall %, label details, heads needing work, actions)
→ 2. Score table (Model | Split | mAP50 | mAP50-95 | Precision | Recall | F1 |
Consistency | Verdict) → 3. Per-head box vs label table → 4. Failures.
`report.json` is the full payload: `generated_at`, `conf`, `imgsz`, `splits`,
`heldout`, `min_head_accuracy`, `gap_threshold`, `models[]` (each with `result`,
`diagnosis`, `label_only`, `split_data`, `active_classes`, `dataset_fingerprint`),
`failures`, `notes`, `active_class_note`, `help`, `formulas`.

### CSV → graphs
`python tester.py --graphs-from <run folder>` calls `graphs_from_csv()`, reading
`data/summary.csv`, `per_head.csv`, `per_class.csv`, `per_image.csv`,
`confusions.csv` and writing `graphs/*.png` without loading YOLO or Tk.
Missing CSVs simply skip their corresponding graph.

### "See the results" window
`tester_popup.build_results_window()` opens a model-specific window titled
`See the results - <model>`: left = labelled picture (green true boxes), right =
what the model drew (orange boxes + confidence), between them two bar panels
"What we labelled" vs "What the model saw", a right/wrong list, and navigation
across **all tested photos** (worst-first toggle, prev/next, jump to photo).
Only the model's active classes appear, and repeated pattern values are collapsed
by `predict_image.group_predictions()`.

---

## 9. Search & prediction

### `predict_image.py` GUI / CLI
- GUI: "Upload picture…" top-left; dropdown of all weights + "Choose models…"
  multi-select picker; selecting a photo immediately runs inference on a daemon
  thread; numbered boxes on the photo; results Treeview columns `# / Head /
  Value(s) / Conf. / Weights / Box`; output saved under `predicts/`.
- CLI: `python predict_image.py photo.jpg --weights ... --conf 0.25 --save out.jpg`
  prints grouped heads and boxes, opens `cv2.imshow`, waits for a key, and shows
  a Tk summary popup.
- Both share `predict_detections()` and `detection_groups()`.

### `select_models.py` pickers
Used by tester (no args → multi-select popup), `predict_image.py`, `search.py`,
`live_demo.py`. Finds `train/runs/<task>/weights/best.pt`, legacy `multi.pt`, and
all `model_vN.pt` in ascending version order; labels them
`individual: <task>`, `multi (one model)`, `versioned multi: model_vN`.

### `live_demo.py`
See §4.5. No real-time guarantee; `q` quits, `s` saves a snapshot.

### `search.py` scoring formula
```text
matched = query_label_set ∩ item_label_set
score   = 0.75 * (|matched| / |query_labels|) + 0.25 * colour_similarity
colour_similarity = Σ_shared min(pct_query, pct_item)
```
Items with zero matching labels are dropped; results are sorted by
`(-match_count, -score)`. Colour is therefore a secondary booster only — it can
never create a match by itself.

### Grouped head rules for display
`predict_image.group_predictions()` is the single implementation:
- parse `<garment>_?region_value` into `(garment, head, value)`;
- dedup by `(garment, head, value)` keeping max confidence;
- single-choice heads (`neck`, `length`, `button`, `fit`, `sleeve*`) keep only
  their best value; `pattern` (and unknown heads) keep each distinct value;
- order by schema region order, with top before bottom.

### Colour detection role
`color_detect.dominant_colors()` → top-3 named colours with pixel percentages,
used by `search.py` for both the reference and database items. It is **not** used
for training, testing or labelling.

### Database layout
```text
search/database/
├── top/     # optional <stem>.json sidecars (attrs are read directly)
└── bottom/
```
`--db` can point elsewhere, but both subfolders must exist. If all items have no
tags, `search.py` automatically runs models on them.

---

## 10. Data / config contracts

### Annotation sidecar (`<stem>.json`)
| Field | Type | Meaning |
|---|---|---|
| `image` | str | paired image filename |
| `schema_version` | int | schema version (1) |
| `worn` | str | `on_body` / `flat` |
| `objects` | list | one entry per region box |
| `objects[].cls` | str | `top` / `bottom` |
| `objects[].region` | str | region from `schema.yaml` |
| `objects[].box` | [num×4] | normalized xc, yc, w, h (0..1, w/h > 0) |
| `objects[].attrs` | object | attribute→value (one relevant value per box) |
| `done` | bool | optional task-tracker flag |
| `contributor`, `sha1` | str | added by `pack.py` |

### `categories.json`
| Field | Meaning |
|---|---|
| `model` | version tag, e.g. `model_v4` |
| `classes` | ordered authoritative class names used for training |
| `trained_heads` | head → `{values:[...], counts:{value: labelled_image_count}}` |
| `base` | starting version name or `"fresh"` |
| `added` | classes newly added relative to the base |

### `meta.json`
| Field | Meaning |
|---|---|
| `version` | integer N |
| `weights` | e.g. `model_v3.pt` |
| `classes`, `regions` | active classes and their heads |
| `fingerprint`, `fingerprint_entries` | sha256 digest/count and `[[image, label_sha256]]` |
| `trained_at` | UTC ISO timestamp |
| `base_model` | base weights name (`yolo11n.pt`) |
| `greyscale` | bool |
| `dataset` | path to `dataset_selected/` actually trained on |
| `categories_config` | `model_vN.categories.json` filename |
| `all_classes` | every class available in the full dataset |
| `params` | epochs, batch, imgsz, device, patience, seed, rect, fliplr, val/test %, start weights/source, categories |
| `evaluation` | tester bridge output (or null) |

### `latest.json` / `config.json`
| File | Fields | Meaning |
|---|---|---|
| `latest.json` | `latest` | newest version tag (currently `model_v4`) |
| `config.json` | copy of latest meta + `mode`, `model`, `imgsz`, `weights` | compatibility pointer for tester/legacy flows; before any training, `build_dataset.py` writes `{mode, model, imgsz, classes, regions}` |

### `dataset_report.json`
| Field | Meaning |
|---|---|
| `names`, `regions` | class names and region heads |
| `split_percent` | `{train, val, test}` effective percentages |
| `images` | image count per split |
| `instances` | flat train instance counts (legacy) |
| `instances_by_split` | counts per split/class |
| `garments` | per-garment instances + images per split |
| `missing_types` | schema classes with zero examples |
| `skipped` | counts of skipped sidecars by reason |
| (selected dataset) `source`, `skipped_images`, `missing_classes` | filtering diagnostics |

### `tester_config.json` / `tester_help.json`
See §4.6. `min_head_accuracy=0.70`, `gap_threshold=0.15`; help file fields
`title`, `intro`, `examples`, `reading_guide`, `closing`.

### `tasks.yaml`
| Key | Meaning |
|---|---|
| task name | e.g. `neck_type`, `sleeve_length`, `bottom_fit` |
| `mode` | `detect` or `cls` |
| `object`, `attribute` | schema class and attribute used by the legacy task |
| `classes` | label → allowed raw values |
| `else` | optional fallback class (only `neck_crew`) |
| `model`, `imgsz`, `rect` | legacy training hints |

### `schema.yaml`
| Key | Meaning |
|---|---|
| `version` | sidecar `schema_version` (1) |
| `classes` | `top`, `bottom` |
| `attributes.<cls>.<attr>` | allowed values list |
| `regions.<cls>` | drawable regions; sleeve sides explicit |

### Tester payload → `tester_popup` key structure (exact contract)

`tester.run_models()` returns `(payload, viz)`. `tester.main()` writes `payload`
to `report.json`, passes both to `tester_popup.show_result_window(payload,
report_md, viz, ...)`, and `tester_popup.build_model_view(entry)` flattens one
model entry into the on-screen cards. Keys below are the ones actually read.

**Top-level `payload`**

| Key | Type / example | Consumer |
|---|---|---|
| `generated_at` | ISO UTC string | `report.md` header |
| `conf` | `0.25` | report header / diagnosis |
| `imgsz` | int or `null` | report header |
| `splits` | `["train","val","test"]` | report, tabs |
| `heldout` | `"test"` (else last split) | which bars/numbers are shown |
| `min_head_accuracy` | `0.70` | `build_model_view()` target colouring |
| `gap_threshold` | `0.15` | report warning |
| `models[]` | list of model entries (below) | notebook tabs |
| `failures[]` | `{model, stage, error}` | "(failed)" tabs |
| `notes[]` | strings from run-folder writes | report notes |
| `active_class_note` | str from `_active_diff_note()` | incomparable-model warning |
| `help` | copy of `tester_help.json` | plain-language glossary |
| `formulas` | `FORMULAS` dict | report formulas |
| `report_md` / `chart` | `"report.md"` / `"score_compare.png"` | links in report |

**One `models[]` entry** (status `"ok"`; failed entries only carry `model`,
`status:"failed"`, `error`, `warnings`)

| Key | Shape / important children |
|---|---|
| `model` | e.g. `model_v4` — tab title and `viz` lookup key |
| `weights` | absolute `.pt` path string |
| `splits` | list of evaluated splits |
| `status` | `"ok"` / `"failed"` |
| `warnings` | list[str]; first 3 shown in popup |
| `result` | `task`, `mode`, `weights`, `dataset`, `split_used`, `classes`, `active_classes`, `heldout` (detection dict incl. `map50`, `map50-95`, `precision`, `recall`, `f1`, `per_class`), `per_class`, `consistency` (dict from §8), `ci95` `[lo,hi]`, `gap_train_minus_val`, `verdict`, `reasons[]`, `advice[]`, optional `train` / `val` detection dicts |
| `diagnosis` | `version`, `dataset`, `conf`, `imgsz`, `heads[]`, `last_split`, `train_split`, `min_head_accuracy`, `gap_threshold`, `split_data`, `per_head`, `verdict`, `verdict_plain`, `plain_why`, `reasons[]`, `technical_advice[]`, `gap`, `overall_label_score`, `overall_box_label`, `needs_attention[]`, `seen_text`, `actions[]`, `warnings[]`, `active_classes` |
| `label_only` | `overall{images,true_labels,predicted_labels,tp,fp,fn,precision,recall,f1,overall_label_score,mean_image_score}`, `per_class[]`, `per_image[]` (`image`, `score`, `true_counts`, `matched_counts`, `missed_counts`, `extra_counts`, `grouped`), `note` |
| `split_data` | `{split: {split, detection, confusions, label_only, consistency, per_head_stats}}` |
| `active_classes` | `{names[], by_head{}, summary, tested_only, trained_heads{}, source, skipped[], skipped_count, base, added}` |
| `dataset_fingerprint` | `{digest, files}` |

**`diagnosis.per_head[head]`** — per split plus `label_only_accuracy_like`,
`train_test_drop`, `drop_warning`, `problem`, `why`, `needs_attention`. Each
split row has `n`, `found`, `right`, `iou`, `found_frac`, `label_frac`,
`e2e_frac`, `mean_iou`. `build_model_view()` reads exactly these to draw bars.

**`viz[model_name]`** (parallel dict, *not* written to `report.json`)

| Key | Meaning |
|---|---|
| `det_records[]` | `{image, gts:[(name, box)], preds:[(name, conf, box)]}` — used by `pick_examples`, `comparison_examples`, `render_example`, confusion/IoU graphs |
| `dataset` | dataset folder path, used by `find_image()` |
| `split` | held-out split name |
| `curves` | loaded `*_run/results.csv` curves for loss graphs |

### Tester run outputs
| Path | Meaning |
|---|---|
| `report.md` / `report.json` | plain + full payload |
| `meta.json` | conf, splits, imgsz, weights used |
| `data/summary.csv`, `per_head.csv`, `per_class.csv`, `per_image.csv`, `confusions.csv` | tabular metrics |
| `graphs/*.png` | KPI, heads, box-vs-label, splits, drop, per-class, confusion, confidence/IoU hist, image scores, loss curves, history trend |
| `examples/*.png` | best/worst annotated photos + contact sheet |
| `compare_<stamp>/` | cross-model compare.md/csv/json + kpi/heads/gap/example PNGs |
| `history.csv` | one row per model per run |

---

## 11. How to run common workflows

All commands assume Windows PowerShell / `cmd` from the stated folder and an
activated `.venv` (`.venv\Scripts\activate`).

### End-to-end chain (one copy-paste recipe, Windows PowerShell)

This is the **complete path** matching the master flowchart in §3. Paths are
relative to the project root; `cd` between stages because scripts resolve some
config paths relative to their own folder.

```powershell
# 0. Install (no root requirements.txt — install per subfolder)
python -m venv .venv
.\.venv\Scripts\activate
pip install -r annotate\requirements.txt
pip install -r train\requirements.txt

# 1. Gate + label + validate (annotate/)
cd annotate
python check_photos.py ..\data\my_photos --cli --pad --move   # or without flags for GUI
python label.py ..\data\my_photos                             # draw boxes + values
python validate.py ..\data\my_photos                          # exit 0 = clean
python pack.py --input ..\data\my_photos --contributor ann --out .   # optional friend kit

# 2. Build the 70/15/15 dataset explicitly (train/)
cd ..\train
python build_dataset.py --cli --data ..\data --out multi-models --val 15 --test 15
# optional grey augmentation:
python build_greyscale_dataset.py --cli

# 3. Train ONE versioned model (choose categories via --categories in CLI)
python train.py --cli --epochs 80 --batch 16 --categories neck_crew,neck_v,bottom_fit_skinny
# (GUI equivalent: python train.py  → plan popup → category popup → train → result popup)
# Optional grey run: python train.py --cli --greyscale --categories neck_crew,neck_v

# 4. Evaluate (tester lives in train\test_models, NOT train\)
cd test_models
python tester.py --cli --all                       # evaluates ALL found weights
python tester.py model_v4 --splits train,val,test  # explicit model, held-out = test
python tester.py --weights ..\multi-models\model_v4.pt --cli --no-images
python tester.py --graphs-from ..\runs\tester\model_v4_2026-12-05_120000
# Want just a LIST of models instead of evaluation? Use the picker:
python select_models.py --cli

# 5. Use the model
python predict_image.py ..\..\data\sample.jpg --weights ..\multi-models\multi.pt --conf 0.25 --save ..\..\predicts\out.jpg
cd ..\..\search
python search.py ..\data\sample.jpg --db database --top 8
python live_demo.py          # q = quit, s = snapshot
```

**Feedback loop:** if `tester.py` reports a BOX/LABEL/NOT ENOUGH DATA head,
go back to step 1 for that region, then re-run steps 2–4. `train.py` already
calls the tester before (old model, GUI only) and after training.

### Install
```powershell
cd D:\FIBO_Year_3\FRA362_Studio\raja_fashion
python -m venv .venv
.\.venv\Scripts\activate
pip install -r annotate\requirements.txt
pip install -r train\requirements.txt
```

### Label photos
```powershell
cd annotate
python check_photos.py ..\data\my_photos
python label.py ..\data\my_photos
python validate.py ..\data\my_photos
```

### Check / prepare photos (no GUI)
```powershell
cd annotate
python check_photos.py ..\data\my_photos --cli
python check_photos.py ..\data\my_photos --cli --pad
python check_photos.py ..\data\my_photos --cli --pad --move
```

### Pack a friend kit
```powershell
cd annotate
python pack.py --input my_labeled_folder --contributor ann --out .
```

### Build the full dataset only
```powershell
cd train
python build_dataset.py --cli
python build_dataset.py --data ..\data --out multi-models --val 15 --test 15 --cli
```

### Train fresh (headless)
```powershell
cd train
python train.py --cli --fresh --epochs 80 --batch 16
```

### Train incremental with selected categories
```powershell
cd train
python train.py --cli --version model_v2 --categories neck_crew,neck_v,bottom_fit_skinny
```

### Greyscale training
```powershell
cd train
python build_greyscale_dataset.py --cli
python train.py --cli --greyscale --categories neck_crew,neck_v
```

### Train with the GUI popups
```powershell
cd train
python train.py                 # review popup -> category popup -> result popup
```

### Evaluate / tester
```powershell
cd train\test_models
python tester.py model_v2 model_v3 --splits train,val,test
python tester.py --all --cli
python tester.py --weights ..\multi-models\model_v2.pt --cli --no-images
```

### Rebuild graphs from CSV
```powershell
cd train\test_models
python tester.py --graphs-from ..\runs\tester\model_v2_2026-11-30_150837
```

### Model picker
```powershell
cd train\test_models
python select_models.py
python select_models.py --cli
```

### Predict a single photo
```powershell
cd train\test_models
python predict_image.py                       # GUI
python predict_image.py ..\..\data\sample.jpg --weights ..\multi-models\multi.pt --conf 0.25 --save ..\..\predicts\out.jpg
```

### Search closet
```powershell
cd search
python search.py ..\data\sample.jpg --db database --top 8
python search.py ..\data\sample.jpg --all --cls top --scan-db --no-show
```

### Live demo
```powershell
cd search
python live_demo.py
python live_demo.py --camera 1 --all
```

---

## 12. Decision & rule index

| Rule / threshold | Value | Enforced by |
|---|---|---|
| Photo size | `999 < w,h < 3000` px | `annotate/check_photos.py:size_ok()` (doc says ">1000 px") |
| Photo ratio | `height/width = 4/3 ± 2%` portrait | `check_photos.py:shape_ok()` |
| Black-bar warning | >25% of result would be black | `check_photos.py:BIG_BLACK_WARN` |
| One box per region | except pattern | `label.py:refresh_checklist()` |
| Sleeve side | explicit, never inferred | `label.py:set_sleeve_side()` + `HOW_TO_LABEL.md` |
| Done flag | `"done": true` in sidecar | `label.py:toggle_done()`/`save()` |
| Minimum box size | 0.02 normalized | `label.py:on_drag()/on_release()` |
| Default split | 70 / 15 / 15 | `build_dataset.py:TRAIN_PCT/VAL_PCT/TEST_PCT` |
| Split hash | `sha1(stem) % 100`, test first then val | `build_dataset.py:split_of()` |
| Split validity | non-negative ints, `val+test < 100` | `build_dataset.py:validate_split()` |
| Label line format | `id xc yc w h` with 6 decimals | `build_dataset.py:build_multi_dataset()` |
| Low-count warning | <30 training images per class | `build_dataset.py:overview_text()` |
| Imbalance warning | busiest/rarest >4× | `build_dataset.py:overview_text()` |
| Default category threshold | ≥70 labelled images | `train.py:DEFAULT_MIN_IMAGES`, `category_defaults()` |
| Confirmation required | OK/Cancel in GUI | `train.py:category_popup()`, `plan_popup()` |
| Old classes preserved | checked + disabled, ids kept | `train.py:merge_categories()`, `category_popup()` |
| Version naming | `model_vN`, N = latest+1 or 0 | `train.py:main()` |
| Rect / 4:3 letterbox | `rect=True` default, `--square` disables | `train.py:params`, `train_model()` |
| Horizontal flip | `fliplr=0` if any L/R sleeve class else 0.5 | `train.py:main()` (twice, full and active classes) |
| Base model | `yolo11n.pt` | `build_dataset.py`, `train.py:BASE_MODEL` |
| Tester confidence | 0.25 | `tester.py:run_models()/evaluate_for_training()` |
| IoU "found"/TP threshold | 0.5 | `tester.py:_evaluate_split()`, `_detection_metrics()`, `FORMULAS` |
| mAP thresholds | 0.50…0.95 step 0.05 | `tester.py:_detection_metrics()` |
| Min head accuracy | 0.70 | `tester_config.json`, `tester.py:_load_min_head_acc()` |
| BOX vs LABEL split | found <0.5 vs ≥min_acc | `tester.py:_plain_problem()` |
| Overfit gap | train−test mAP50 >0.15 | `tester.py:_verdict_for()` (also `gap_threshold` in payload) |
| Per-head drop warning | ≥0.15 e2e drop | `tester.py:_run_one()` |
| Underfit rule | train and test mAP50 both <0.40 | `tester.py:_verdict_for()` |
| Label-only duplicates | not penalised; extras not subtracted | `tester.py:_evaluate_split()`, `FORMULA_MD` |
| Active classes | `categories.json` authoritative | `tester.py:_load_categories_config()` |
| Colour match | HSV palette, top-3, seeded sample 25000 | `search/color_detect.py` |
| Search score | 0.75 label overlap + 0.25 colour | `search.py:rank_items()` |
| Search result order | `(-match_count, -score)` | `search.py:rank_items()` |
| Live keys | `q` quit, `s` snapshot | `search/live_demo.py` |
| Pred save location | `project/predicts/` | `predict_image.py:save_prediction()` |
| **Consistency ground truth** | **predicted VALUE vs dataset-label VALUE** (not sidecar) | `tester.py:_sidecar_consistency()` + `FORMULAS`/`FORMULA_MD` |
| **Sidecar role in consistency** | used **only if it agrees** with the dataset label; disagreement → `conflicts`, label wins | `tester.py:_sidecar_consistency()` |
| **Consistency sources** | `"sidecar"` or `"dataset_label"` only | `tester.py:_sidecar_consistency()["source"]` |
| **Consistency keys** | `agreement`, `label_checked`, `wrong_class`, `missing_sidecar`, `conflicts`, `by_class` (+ `note`, `source`, `matched_boxes`, `regions_without_matching_class`) | `tester.py:_sidecar_consistency()`; `tester_popup.build_model_view()` reads `agreement` + `label_checked` |
| Missing sidecar | still compared with dataset label; **never forced to 0 / n/a** | `tester.py:_sidecar_consistency()`, `_run_one()` warning |
| Dataset fallback order | explicit `--data` → meta `dataset`/`dataset_path`/`dataset_dir` → `multi-models/dataset` | `tester.py:_resolve_dataset()` |
| Metadata fallback order | explicit meta → `<name>.meta.json` (weights dir, `multi-models`, `train`) → `multi-models/config.json` → `{}` | `tester.py:_meta_for()` |
| Class-name fallback order | `categories.json` (authoritative) → `model.names` → meta/config `classes` → `data.yaml` → `tasks.yaml` | `tester.py:_context()`, `_load_categories_config()` |
| Held-out split | `test` if present, else **last** entry of `--splits` | `tester.py:_run_one()`, `run_models()` |
| Recommended splits | `train,val,test` (last = held-out) | `tester.py:build_parser()` |
| `tester --cli` behaviour | **evaluates all found weights** when none named (it does not just list them) | `tester.py:_resolve_model_paths()`; list with `select_models.py --cli` |
| Search label/colour weights | `0.75 * label_overlap + 0.25 * colour_similarity` | `search.py:rank_items()` |
| Search colour similarity | Σ over shared names of `min(pct_query, pct_item)` | `search.py:color_similarity()` |
| Search DB layout | `database/top/` + `database/bottom/`, optional same-stem `.json` | `search.py:load_database()`, `main()` |
| Search zero-match rule | items with 0 matching labels are dropped | `search.py:rank_items()` |
| Palette size | **18** named HSV colours, top 3 reported | `search/color_detect.py:PALETTE`, `dominant_colors(top_k=3)` |
| Colour sample | seeded subsample of 25000 px after 450 px thumbnail | `search/color_detect.py:dominant_colors()` |
| Head dedup/group | dedup by `(garment, head, value)` keeping max confidence; single-choice heads `neck,length,button,fit,sleeve*` keep 1 value; `pattern`/unknown keep all | `predict_image.py:group_predictions()`, `_SINGLE_CHOICE` |
| Longest region prefix wins | e.g. `sleeve_left_long` → head `sleeve_left`, value `long` | `predict_image.py:_parse_head_class()` |
| Label-only duplicate rule | correct label predicted ≥1× counts once; duplicates never lower score; different-value `extra` not subtracted | `tester.py:_evaluate_split()` |
| Detection duplicate rule | duplicate predictions **do** count as FP for mAP/P/R/F1 | `tester.py:_detection_metrics()` |
| Max examples saved | `k=9` best/worst annotated PNGs + 1 contact sheet | `tester.py:save_examples()` → `tester_popup.pick_examples()` |
| Max examples in popup | `k=3` (1 best + up to 2 "needs work") | `tester_popup.pick_examples()` |
| Comparison examples | **no cap by default** (`k=None`) — every photo with a prediction | `tester_popup.comparison_examples()` |
| Right/wrong list cap | 10 lines | `tester_popup.right_wrong_lines(limit=10)` |
| Bar panel rows cap | 14 per section | `tester_popup._fill_bar_section(max_rows=14)` |
| Popup warnings shown | first 3 | `tester_popup.build_model_view()` |
| Advice items applied | top 3 weak heads | `tester.py:_run_one()` (`attention[:3]`) |
| Validation errors printed | first 50, then "... and N more" | `annotate/validate.py:main()` |
| Pack errors printed | first 15 | `annotate/pack.py:main()` |
| Builder warnings printed | first 5 unreadable JSONs | `build_dataset.py:build_multi_dataset()` |
| Search results shown | `--top 8` default | `search.py:build_parser()` |
| Undo history kept | last 50 states | `label.py:do_undo()`/`push_undo()` |
| Active-class note truncation | 87 chars + "..." | `tester.py:_active_diff_note()` |
| `--seed` | accepted for CLI parity, **ignored** by hash split | `build_dataset.py:main()` |
| Config files / paths | `schema.yaml` = `annotate/labeling_config/schema.yaml`; `tasks.yaml`, `requirements.txt` = `train/`; `tester_config.json`, `tester_help.json` = `train/test_models/`; `data.yaml`, `dataset_report.json` = `multi-models/dataset*/`; `model_vN.categories.json`, `model_vN.meta.json`, `latest.json`, `config.json`, `multi.pt` = `train/multi-models/`; `args.yaml`, `results.csv` = `model_vN_run/` | every script's `ROOT`/`*_PATH` constants |
| `SHARE_WITH_FRIENDS.md` | **absent** — use `HOW_TO_LABEL.md` §4 + `pack.py` + `README.md` "Sending data" | verified by filename/content search 2026-12-05 |

---

## 13. Honest limits

- **Small / imbalanced data:** several schema classes have very few examples
  (e.g. `button_half`, `neck_square`, `pattern_check`, `pattern_corner_only`,
  `pattern_dot` in the generated `dataset_report.json`). The builder warns about
  <30 counts and >4× imbalance; a 70-image default cannot fix a zero-count class.
- **Zero-count classes:** `missing_types` is reported, not trained. A class with
  no boxes never gets an id in `data.yaml`.
- **mAP duplicates:** detection mAP/P/R/F1 still treat duplicate predictions as
  FP; only the *label-only* score ignores duplicates. "Label-only high, mAP low"
  is therefore expected in some cases.
- **Heuristic verdicts:** overfit/underfit/BAD-head rules are thresholds, not
  statistical tests; sample sizes must be considered.
- **Category config required for correct testing:** without
  `<version>.categories.json`, the tester falls back to `model.names`/meta/tasks;
  classes the model never learned can then contaminate comparisons. The
  `_active_diff_note()` warning exists for exactly this reason.
- **GUI not visually tested headlessly:** all tkinter windows (label, check,
  train popups, tester popup, prediction GUI) are written but have no automated
  visual verification in this repo. Use `--cli` flags for scripted runs.
- **No real-time guarantee:** `live_demo.py` prints measured FPS but performs
  sequential model calls per frame; speed depends on hardware and model count.
- **Colour is crude:** an HSV-box palette over the whole image; lighting and
  background change results, and colour alone never creates a search match.
- **Destructive rebuilds:** `build_dataset.py`, `build_greyscale_dataset.py`,
  `merge_grey_dataset()` and `build_selected_dataset()` delete their output
  folder before writing. Keep `data/` backups.
- **Generated state re-verified 2026-12-05:** `latest.json` now points at
  `model_v4`; `config.json` copies v4 metadata; `model_v4.pt`,
  `model_v4.meta.json`, `model_v4.categories.json`, `model_v4_run/` and the
  `multi.pt`/`best.pt` aliases all exist. Versions v0–v4 are complete. Older
  notes claiming `latest.json` was stale at v3 are no longer true. Treat the
  meta/config files as the source for *completed* versions and still verify
  weight files exist before evaluating (generated folders are git-ignored).
- **Old-model evaluation is GUI-only:** `train.py` evaluates the old version only
  when `not args.cli and not args.skip_old_eval and start_choice != FRESH`.
  A `--cli` run has no pre-training overfit report in its plan summary.
- **Doc/code discrepancies:**
  - README places tester/predict/select at `train/`; they are in
    `train/test_models/`.
  - README claims a root `requirements.txt`; only `annotate/` and `train/` have one.
  - README quick-start `cd ../train && python tester.py model_v1` will fail from
    `train/`; run `python test_models\tester.py ...` or `cd test_models`.
  - README describes report.md sections (mix-ups, per-image label table,
    best/worst heads, chart reference) that `format_markdown()` does not emit;
    they live in per-model run folders/graphs.
  - README `python tester.py --cli` is described as "list available models" but
    actually evaluates **all** found weights when none are named; use
    `python select_models.py --cli` to list.
  - README search example uses `--db ../data/closet`, but `search.py` requires
    `database/top/` and `database/bottom/` (default `search/database/`).
  - `train.py` result popup and the `--split` help text still say
    "evaluate.py" even though the evaluator is `tester.py`.
  - README §"What `tester.py` reports" defines consistency as agreement with the
    "original JSON sidecar region/attribute value". The **code was corrected**:
    ground truth is the **dataset label**, the sidecar is used only if it agrees,
    and conflicts are counted (see §8). This document follows the code.
  - `HOW_TO_LABEL.md` says ">1000 px"; code uses `>999` (1000 is accepted).
  - Earlier revisions claimed `color_detect.py` had 17 palette colours;
    corrected in §4.5/§12 — `PALETTE` has **18** entries (black … purple).
  - `SHARE_WITH_FRIENDS.md` does not exist in this checkout (neither as a file
    nor as a referenced string). Use `HOW_TO_LABEL.md` §4 + `pack.py` +
    README "Sending data to the project owner" instead.
  - `tester_help.json` says no photos are read/shown, while the tester GUI can
    show example photos unless `--no-images` is used.
  - `predict_image.py` error text says "Copy train/select_models.py"; the file
    is actually `train/test_models/select_models.py`.
- **Incremental training is full retraining:** old classes are preserved by id,
  but every run retrains on the whole selected dataset from the chosen checkpoint.
- **EXIF is dropped** by `check_photos.py --pad` and `pack.py` (intentional privacy
  choice, but original orientation metadata is lost in the working copies).
