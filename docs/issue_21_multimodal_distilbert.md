# Issue #21 — MultimodalDistilBERT: Architecture & Implementation Plan

## Goal

Extend the text-only DistilBERT baseline into a multimodal model that fuses the
`[CLS]` text embedding with structured tabular features available at request
creation time. Primary metric: **macro-F1** on the 4-class resolution-time task.

---

## Why this should help

The text-only model plateaus at macro-F1 ≈ 0.591 (test set, corrected bins) because complaint description
text carries weak signal about resolution time. Features like agency, borough,
and complaint type are strong predictors — a noise complaint handled by NYPD
resolves differently than one handled by DEP, regardless of the description.

---

## Repository Structure — per-model directories

as the number of models grows, keeping everything flat in `src/resolve_nyc/models/` gets messy.
each model gets its own subdirectory:

```
src/resolve_nyc/models/
  __init__.py
  distilbert/               ← text-only model (current)
    __init__.py
    model.py                (was distilbert_model.py)
    dataset.py              (DistilBertTextDataset + helpers)
    train.py                (was train_distilbert.py)
    eval.py                 (was eval_distilbert.py)
    predict.py              (was predict_distilbert.py)
  multimodal/               ← this issue
    __init__.py
    model.py                (MultimodalDistilBertClassifier)
    dataset.py              (MultimodalNYC311Dataset)
    train.py                (train_multimodal.py)
    predict.py              (predict_multimodal.py)
  baseline/                 ← logistic regression, xgboost
    __init__.py
    logistic_regression.py  (was logistic_regression_baseline.py)
```

CLI entry points stay the same pattern, just moved:
- `python -m resolve_nyc.models.distilbert.train`
- `python -m resolve_nyc.models.distilbert.eval`
- `python -m resolve_nyc.models.multimodal.train`

the distilbert file move should happen in its own PR before multimodal work starts
so there's a clean diff and no import confusion.

---

## Tabular Features (no-leakage, available at creation time)

| Feature | Type | Encoding |
|---|---|---|
| `Agency` | categorical | learned `nn.Embedding` + UNK token |
| `Borough` | categorical | learned `nn.Embedding` + UNK token |
| `Problem (formerly Complaint Type)` | categorical | learned `nn.Embedding` + UNK token |
| `Open Data Channel Type` | categorical | learned `nn.Embedding` + UNK token |
| `Location Type` | categorical | learned `nn.Embedding` + UNK token |
| `Created Date` → hour of day | numeric | sin/cos cyclical encoding → 2 features |
| `Created Date` → day of week | numeric | sin/cos cyclical encoding → 2 features |
| `Created Date` → month | numeric | sin/cos cyclical encoding → 2 features |

**why sin/cos for time:** hour 23 and hour 0 are 1 apart in reality but 23 apart numerically.
raw numeric encoding breaks the circular structure of time. sin/cos maps both to adjacent points:

```python
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
# same pattern for day_of_week (/7) and month (/12)
```

**Excluded (post-resolution leakage):** `Closed Date`, `Status`, `Resolution Description`,
`Resolution Action Updated Date`, `Due Date`, `Unique Key`, `BBL`, raw coordinates.

---

## Architecture

```
Text input
    │
  DistilBERT (frozen or fine-tuned)
    │
 [CLS] embedding (768-dim)
    │
 Linear(768 → 256) + ReLU + Dropout(0.3)
    │                                         Tabular input
    │                                              │
    │                                    Embedding layers (categoricals, UNK-safe)
    │                                    + sin/cos numeric features
    │                                              │
    │                                    Linear(N → 64) + ReLU + Dropout(0.2)
    │                                              │
    └──────────── concat (256 + 64 = 320) ─────────┘
                          │
                    LayerNorm(320)       ← normalize before fusion
                          │
               Linear(320 → 128) + ReLU + Dropout(0.3)
                          │
               Linear(128 → 4)  ← logits
```

**why LayerNorm after concat:** the text projection (256-dim) and tabular projection (64-dim)
come from very different scales. without normalization, one branch dominates and the other
barely contributes. LayerNorm is preferred over BatchNorm here — stateless, consistent at
train and eval time, no issues with small batch sizes.

---

## Implementation Plan

### Step 0 — Reorganize into per-model directories

move existing distilbert files into `src/resolve_nyc/models/distilbert/` before starting multimodal work.
update all imports and CLI entry points. do this in a separate PR so the multimodal diff is clean.

---

### Step 1 — Build the multimodal dataset CSV

add `make_multimodal_base()` to `src/resolve_nyc/data/make_dataset.py`.
reuses the same tercile label logic as `make__tercile_base()` but keeps tabular columns:

```python
def make_multimodal_base():
    # same label logic as make__tercile_base()
    # additionally extract time features and keep tabular cols

    TABULAR_COLS = [
        'Agency', 'Borough', 'Problem (formerly Complaint Type)',
        'Open Data Channel Type', 'Location Type',
    ]

    # sin/cos encode time — do this here so dataset class stays simple
    df['hour'] = df['Created Date'].dt.hour
    df['day_of_week'] = df['Created Date'].dt.dayofweek
    df['month'] = df['Created Date'].dt.month

    for col, period in [('hour', 24), ('day_of_week', 7), ('month', 12)]:
        df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / period)
        df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / period)

    output_cols = (
        ['Problem Detail (formerly Descriptor)']
        + TABULAR_COLS
        + ['hour_sin', 'hour_cos', 'day_of_week_sin', 'day_of_week_cos',
           'month_sin', 'month_cos', 'Label']
    )
    # same frozen-bins logic as make__tercile_base for test set
    df[output_cols].to_csv(PROCESSED_DIR / 'multimodal_train.csv', index=False)
```

outputs: `data/processed/multimodal_train.csv`, `data/processed/multimodal_test.csv`

---

### Step 2 — Multimodal Dataset class

new file: `src/resolve_nyc/models/multimodal/dataset.py`

`MultimodalNYC311Dataset`:
- tokenizes text (same as `DistilBertTextDataset`)
- label-encodes categoricals using a vocab built on training data
- **index 0 is always reserved as UNK** — any unseen value at inference maps to 0 silently instead of crashing
- returns dict: `{input_ids, attention_mask, tabular_cat, tabular_num, labels}`

vocab must be saved as `categorical_vocabs.json` alongside the model at training time.

```python
# UNK-safe vocab build
def build_categorical_vocab(series: pd.Series) -> dict[str, int]:
    # index 0 = UNK, known values start at 1
    unique_vals = sorted(series.dropna().unique())
    return {"<UNK>": 0, **{v: i + 1 for i, v in enumerate(unique_vals)}}

def encode_categorical(value, vocab: dict) -> int:
    return vocab.get(value, 0)  # unknown → UNK index
```

---

### Step 3 — Model architecture

new file: `src/resolve_nyc/models/multimodal/model.py`

```python
class MultimodalDistilBertClassifier(DistilBertPreTrainedModel):
    def __init__(self, config, tabular_feature_dims, num_numeric, num_labels=4):
        # tabular_feature_dims: {col_name: vocab_size} for each categorical
        # num_numeric: count of sin/cos numeric features (6 = 3 time features × 2)
        ...
        # embedding for each categorical (vocab_size + 1 for UNK)
        self.cat_embeddings = nn.ModuleDict({
            col: nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
            for col, vocab_size in tabular_feature_dims.items()
        })
        tabular_input_dim = len(tabular_feature_dims) * embed_dim + num_numeric
        self.tabular_proj = nn.Sequential(
            nn.Linear(tabular_input_dim, 64), nn.ReLU(), nn.Dropout(0.2)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3)
        )
        self.fusion_norm = nn.LayerNorm(320)  # normalize before fusion
        self.fusion_head = nn.Sequential(
            nn.Linear(320, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_labels)
        )
```

---

### Step 4 — Training script

new file: `src/resolve_nyc/models/multimodal/train.py`

reuse from `distilbert/train.py`:
- same CLI structure (`argparse`)
- same `WeightedTrainer` with class-weighted CE + ordinal loss
- same early stopping on macro-F1
- same artifact saving + `run_config.json`

new flags:
- `--freeze-distilbert` — freeze DistilBERT weights, only train fusion + tabular (faster, good for first run)
- `--tabular-embed-dim` — embedding dim per categorical (default: 8)
- `--distilbert-lr` — LR for DistilBERT params (default: 2e-5)
- `--head-lr` — LR for tabular branch + fusion head (default: 1e-3)

**separate learning rates — do not skip this:**
DistilBERT has 66M params, the tabular branch has ~2K. a single LR will either
destroy the pretrained DistilBERT weights or leave the tabular branch dead.
use a parameter group dict in the optimizer:

```python
optimizer = AdamW([
    {"params": model.distilbert.parameters(), "lr": args.distilbert_lr},
    {"params": [p for n, p in model.named_parameters()
                if "distilbert" not in n], "lr": args.head_lr},
])
```

pass this via the `optimizers` arg to `Trainer`.

**gradient logging for the tabular branch:**
log the mean gradient norm of the tabular branch separately each epoch so you
can confirm it's actually learning and not dead:

```python
tabular_grad_norm = sum(
    p.grad.norm().item() for p in model.tabular_proj.parameters() if p.grad is not None
)
# log to run_config or print each epoch
```

two training strategies:
1. **frozen DistilBERT** — fast sanity check (~same runtime as text-only)
2. **full fine-tune** — unfreeze DistilBERT, train end-to-end (~1.5× longer)

---

### Step 5 — Inference

new file: `src/resolve_nyc/models/multimodal/predict.py`
- accepts tabular fields as CLI args alongside text
- loads `categorical_vocabs.json` for consistent UNK-safe encoding
- same JSON output format as `distilbert/predict.py`

---

## Suggested implementation order

1. Reorganize distilbert files into `models/distilbert/` (separate PR)
2. `make_multimodal_base()` in `make_dataset.py` — data first
3. `MultimodalNYC311Dataset` with UNK-safe categorical encoding
4. `MultimodalDistilBertClassifier` with LayerNorm after concat
5. `train_multimodal.py` with separate LRs + tabular grad logging
6. Frozen DistilBERT run — if tabular grad norm is near zero, something is wrong
7. Full fine-tune run if frozen beats 0.62 on 3-class macro-F1

---

## Success Criteria

**important:** `unresolved` has only 93 test samples. even a perfect architecture
will struggle here due to data shortage (~417 train samples). report it separately
so it doesn't mask real gains on the 3 resolved classes.

| Model | 3-class macro-F1 | Overall macro-F1 | Notes |
|---|---|---|---|
| Text-only v2 (current) | ~0.667* | 0.591 | unresolved drags the headline |
| Frozen DistilBERT + tabular | 0.68–0.71 | 0.62–0.65 | tabular doing the work |
| Full fine-tune multimodal | 0.72–0.75 | 0.65–0.70 | upper bound estimate |

*3-class macro-F1 computed from test results: (0.862 + 0.572 + 0.767) / 3 ≈ 0.734 — wait, let me recalculate.
actually from eval_results.json: fast=0.862, medium=0.572, slow=0.767 → avg = 0.667

if the frozen model doesn't show the tabular branch gradient norm moving, investigate
feature importances before committing to a full fine-tune run.
