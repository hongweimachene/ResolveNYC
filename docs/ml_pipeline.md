# ML Pipeline — ResolveNYC

everything you need to understand the pipeline, reproduce it, or hand it off.

---

## What We Are Building

4-class classifier that predicts how long a NYC 311 service request will take to resolve, using only information available at request creation time (so no leakage from `Closed Date` or resolution fields).

| Class | Label | What it means |
|---|---|---|
| 0 | fast | lower tercile of resolved request durations |
| 1 | medium | middle tercile |
| 2 | slow | upper tercile |
| 3 | unresolved | no `Closed Date` — still open at observation cutoff |

Tercile boundaries are computed on training data, then frozen and applied to test via `pd.cut` so the boundaries never leak from test into train.

---

## Data

### Source

- **Train**: NYC 311 service requests Jan 1 – Feb 15, 2025 (`data/raw/311_Service_Requests_01012025_02152025.csv`)
- **Test**: NYC 311 service requests Jan 1 – Jan 15, 2024 (`data/raw/311_Service_Requests_01012024_01152024.csv`)

Train and test are from different time windows intentionally — avoids temporal leakage.

### Complaint Types (10 classes, up to N samples each)

`Noise`, `HEAT/HOT WATER`, `Illegal Parking`, `Blocked Driveway`, `UNSANITARY CONDITION`, `PLUMBING`, `Street Condition`, `Abandoned Vehicle`, `PAINT/PLASTER`, `Water System`

- Train: up to **8,000 per complaint type** → ~79,701 rows total
- Test: up to **2,000 per complaint type** → ~19,468 rows total

### Label Distribution (test set)

| class | support |
|---|---|
| fast (0) | 7,242 |
| medium (1) | 5,997 |
| slow (2) | 6,136 |
| unresolved (3) | 93 |

unresolved is rare — only ~417 in train, 93 in test. this is the hardest class.

---

## Data Pipeline (`src/resolve_nyc/data/make_dataset.py`)

run these functions in order to go from raw CSVs to model-ready CSVs.

### Step 1 — Sample raw data

```python
make_trainset()   # reads data/raw/311_Service_Requests_01012025_02152025.csv
                  # stratified sample up to 8000/class
                  # writes data/processed/train_data.csv

make_testset()    # reads data/raw/311_Service_Requests_01012024_01152024.csv
                  # stratified sample up to 2000/class
                  # writes data/processed/test_data.csv
```

### Step 2 — Generate labels

two labeling strategies exist, we use tercile:

```python
make__tercile_base()
# - computes tercile bins from TRAIN resolution times via pd.qcut (retbins=True)
# - applies those SAME frozen bins to test via pd.cut (no leakage)
# - assigns label 3 to rows where Closed Date is missing (unresolved)
# - writes data/processed/distilbert_train.csv
# - writes data/processed/distilbert_test.csv
```

```python
make_range_base()
# fixed bins instead of data-driven: 0-3 days=fast, 3-14 days=medium, 14+=slow
# not currently used for the main model but available for ablations
```

### Step 3 — (optional) Clean data

```python
clean_data()
# drops leaky and irrelevant columns (Closed Date, Resolution Description, etc.)
# writes data/processed/clean_train_data.csv and clean_test_data.csv
# distilbert_train/test.csv already only keep the columns they need
```

### Important: the bins bug (fixed)

previously `make__tercile_base()` ran `pd.qcut` on BOTH train and test independently — so test labels used different bin boundaries than training. this has been fixed. test now always uses bins computed from train. see issue #45.

---

## File Map (`src/resolve_nyc/`)

### `data/make_dataset.py`
all data pipeline functions. `make_trainset`, `make_testset`, `clean_data`, `make__tercile_base`, `make_range_base`. entry point is `example_make_dataset()` at the bottom — edit it to call whichever functions you need, then run `python -m resolve_nyc.data.make_dataset`.

### `models/distilbert_model.py`
defines `ResolveNYCDistilBertClassifier` — a DistilBERT backbone with a custom 2-layer head:
```
[CLS] (768) → Linear(768→256) → ReLU → Dropout(0.3) → Linear(256→4)
```
also has `load_pretrained_distilbert_classifier()` for initializing from a HuggingFace checkpoint.

### `models/dataset.py`
`NYC311Dataset` — torch Dataset that handles both text (tokenized) and tabular features. built for the future multimodal model. for text-only training we use `DistilBertTextDataset` in `train_distilbert.py` instead (simpler, no tabular branch).

### `models/train_distilbert.py`
full training CLI. the main things it does:
- loads train CSV, optionally splits off a val set
- tokenizes text with DistilBERT tokenizer
- computes class weights (inverse frequency, so unresolved gets huge weight ~0.95)
- trains with `WeightedTrainer` — hybrid loss: class-weighted cross-entropy + cumulative ordinal penalty
- early stopping on macro-F1 (patience=2)
- saves model, tokenizer, and `run_config.json` to `--output-dir`

### `models/eval_distilbert.py`
standalone test-set evaluation CLI (added in issue #45). loads a saved checkpoint and runs it against `distilbert_test.csv`. outputs accuracy, macro/weighted F1, per-class metrics, and confusion matrix. use this to evaluate any checkpoint without retraining.

### `models/predict_distilbert.py`
single-example inference CLI. give it raw text and it prints probabilities for all 4 classes. useful for quick sanity checks on a saved checkpoint.

### `models/logistic_regression_baseline.py`
helpers for the TF-IDF + logistic regression baseline — `train_logistic_regression()` and `full_evaluation()`. used in notebooks, not a standalone CLI.

### `visualization/make_visuals.py`
plotting utilities. not part of the main training loop.

---

## Training

### What we trained

| run | loss | epochs | val macro-F1 | notes |
|---|---|---|---|---|
| `issue_30_smoke_epoch1` | ordinal (weight=1.0) | 1 | 0.5971 | sanity check only |
| `issue_30_ce_baseline_epoch1` | CE only (weight=0.0) | 1 | 0.5976 | ablation comparison |
| `release_candidate_v1` | CE only (weight=0.0) | 6 | 0.5986 | full run, early stopped |
| `release_candidate_v2_ordinal` | ordinal (weight=1.0) | 9 | **0.5987** | current best |

v1 and v2 are basically tied on val — ordinal loss didn't give a measurable gain. the real test-set numbers (evaluated on corrected bins via `eval_distilbert.py`) are what matter.

### Training command (to reproduce v2)

```bash
python -m resolve_nyc.models.distilbert.train \
  --train-path data/processed/distilbert_train.csv \
  --text-col "Problem Detail (formerly Descriptor)" \
  --label-col Label \
  --output-dir models/distilbert_runs/release_candidate_v2_ordinal \
  --epochs 10 \
  --ordinal-loss-weight 1.0 \
  --early-stopping-patience 2 \
  --group-by-length \
  --dataloader-num-workers 2
```

takes about 1h20m on MPS (Apple Silicon). stops early when macro-F1 stops improving.

### Key hyperparameters

| param | value | why |
|---|---|---|
| `--ordinal-loss-weight` | 1.0 | adds penalty for far-off mistakes (e.g. predicting fast when truth is slow) |
| `--early-stopping-patience` | 2 | stops after 2 evals without macro-F1 improvement |
| `--group-by-length` | true | batches similar-length sequences together, reduces padding waste |
| `--label-col` | `Label` | capital L — that's how `make__tercile_base()` writes it |
| class weights | computed automatically | unresolved gets weight ~0.95, others ~0.015 |

---

## Evaluation

### Run eval on the held-out test set

```bash
python -m resolve_nyc.models.distilbert.eval \
  --model-dir models/distilbert_runs/release_candidate_v2_ordinal \
  --test-path data/processed/distilbert_test.csv \
  --save-results
```

`--save-results` writes `eval_results.json` into the model dir.

### Current results (release_candidate_v2_ordinal, corrected test bins)

| metric | score |
|---|---|
| accuracy | 75.02% |
| macro-F1 | 0.5909 |
| weighted-F1 | 0.7389 |
| macro-precision | 0.5909 |
| macro-recall | 0.6086 |

per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| fast | 0.799 | 0.934 | 0.862 | 7,242 |
| medium | 0.697 | 0.484 | 0.572 | 5,997 |
| slow | 0.735 | 0.801 | 0.767 | 6,136 |
| unresolved | 0.133 | 0.215 | 0.164 | 93 |

key takeaways:
- `fast` and `slow` are solid. `medium` is the main problem — 1,498 mediums predicted as fast, 1,594 predicted as slow. text alone can't distinguish the middle class well.
- `unresolved` is weak (F1=0.16) because there are only ~417 train samples. the class weight helps but can't fix the data shortage.

### Quick inference on a single example

```bash
python -m resolve_nyc.models.distilbert.predict \
  --model-dir models/distilbert_runs/release_candidate_v2_ordinal \
  --text "heat is not working in my apartment"
```

---

## Saved Checkpoints

all in `models/distilbert_runs/` (gitignored — not in the repo, local only).

each run dir contains:
- `model.safetensors` — best checkpoint weights
- `tokenizer_config.json`, `vocab.txt`, etc. — tokenizer files
- `run_config.json` — training args + class weights + final val metrics
- `checkpoint-XXXXX/` — intermediate checkpoints saved per epoch

the published model on HuggingFace (`Mohamedhiba/resolvenyc`) is `release_candidate_v2_ordinal`.

---

## What's Next

the text-only model has plateaued around macro-F1 0.59. ordinal loss didn't help much. the main lever left is **multimodal fusion** — adding tabular features (agency, borough, complaint type, time of day) alongside text. the plan is fully written in `docs/issue_21_multimodal_distilbert.md`.

why this should help: a noise complaint handled by NYPD resolves differently than one handled by DEP, regardless of what the description text says. those signals aren't in the text, they're in the structured fields.

expected gains:
- frozen DistilBERT + tabular MLP → 0.62–0.65 macro-F1
- full fine-tune multimodal → 0.65–0.70

implementation order (from the issue doc):
1. `make_multimodal_base()` in `make_dataset.py` — keep tabular cols when saving CSV
2. `MultimodalNYC311Dataset` — tokenize text + encode categoricals
3. `MultimodalDistilBertClassifier` — fuse CLS embedding with tabular MLP
4. `train_multimodal.py` — same WeightedTrainer pattern
5. frozen DistilBERT run first (quick sanity check)
6. full fine-tune if frozen beats 0.62

also still needed: run LR and XGBoost baselines on the corrected test set so we have a proper comparison table for the final report.

---

## Leakage Rules

only features available at request creation time are allowed. explicitly excluded:

- `Closed Date` — this IS the target, using it would be direct leakage
- `Status`, `Resolution Description`, `Resolution Action Updated Date` — reveal outcome after processing
- `Due Date` — derived from resolution pipeline
- `BBL`, raw coordinates — not useful and potentially identifying

---

## Environment

```bash
conda env create -f environment.yml
conda activate resolvenyc
python -m pip install -e .
```
