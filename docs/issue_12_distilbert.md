# Issue #12: DistilBERT Fine-Tuning Implementation Notes

Date: 2026-04-02

## Goal

Set up a text-only DistilBERT fine-tuning path for ResolveNYC so the project can:

- load labeled CSV data
- tokenize the `Problem Detail (formerly Descriptor)` text column
- train a 4-class classifier
- evaluate with macro-F1 and related metrics
- save model artifacts for later inference/export

This implementation is intentionally **text-only**. Multimodal fusion with tabular features is a later step.

## Files Added Or Updated

### [`src/resolve_nyc/models/distilbert_model.py`](../src/resolve_nyc/models/distilbert_model.py)

What it does:

- defines `ResolveNYCDistilBertClassifier`
- wraps `DistilBertModel`
- adds the project classifier head:

```text
[CLS] -> Linear(768, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 4)
```

- computes cross-entropy loss when labels are provided, though trainer-side fine-tuning now overrides this with the project loss from issue `#30`
- provides `load_pretrained_distilbert_classifier(...)` to load pretrained DistilBERT weights with the custom head

Why it exists:

- the project proposal called for a custom two-layer classification head, not the default Hugging Face single linear classifier

### [`src/resolve_nyc/models/train_distilbert.py`](../src/resolve_nyc/models/train_distilbert.py)

What it does:

- parses CLI arguments for training
- loads train/validation CSV data
- validates the text and label columns
- replaces missing text with `[EMPTY]`
- converts labels to validated integer classes
- tokenizes text with Hugging Face `AutoTokenizer`
- builds a PyTorch dataset for training
- computes class weights for imbalanced labels
- runs training through Hugging Face `Trainer`
- evaluates with:
  - accuracy
  - macro-F1
  - weighted-F1
  - macro-precision
  - macro-recall
- saves the model, tokenizer, and `run_config.json`

Important helper pieces inside this file:

- `DistilBertTextDataset`
  - simple dataset for tokenized text + labels
- `WeightedTrainer`
  - overrides `compute_loss` so training uses class-weighted cross-entropy plus a cumulative ordinal penalty
- `compute_metrics`
  - centralizes evaluation metrics
- `build_training_args`
  - keeps `TrainingArguments` setup in one place

Why it exists:

- this is the actual fine-tuning entry point for issue `#12`

### [`src/resolve_nyc/models/__init__.py`](../src/resolve_nyc/models/__init__.py)

What it does:

- exports `NYC311Dataset`
- exports `ResolveNYCDistilBertClassifier`
- exports `load_pretrained_distilbert_classifier`

Why it exists:

- keeps imports simple for the rest of the project

### [`tests/models/test_distilbert_model.py`](../tests/models/test_distilbert_model.py)

What it does:

- creates a tiny CPU-safe DistilBERT config
- runs a forward pass without downloading pretrained weights
- checks that logits shape is `[batch_size, 4]`
- checks that a loss is returned when labels are passed

Why it exists:

- protects the model module from shape/regression bugs

### [`tests/models/test_train_distilbert_helpers.py`](../tests/models/test_train_distilbert_helpers.py)

What it does:

- tests text normalization
- tests label normalization
- tests invalid label rejection
- tests class-weight calculation
- tests missing-column validation

Why it exists:

- most training failures happen in data-contract handling before the model ever trains

### [`docs/dl_model_plan.md`](./dl_model_plan.md)

What changed:

- updated the task statuses to reflect the current implementation state
- updated the description of what code now exists in the repo

Why it matters:

- the plan file now matches the actual branch state

## Training Flow

The current text-only training flow is:

```text
processed labeled CSV
-> validate text/label columns
-> normalize text and labels
-> tokenize text
-> build text dataset
-> compute class weights
-> train custom DistilBERT classifier
-> evaluate metrics
-> save artifacts
```

## Data Contract

The training script expects a CSV with at least:

- one text column
  - default: `Problem Detail (formerly Descriptor)`
- one label column
  - default: `label`
  - values must be integers in `0..3`

Canonical label meaning:

- `0 = fast`
- `1 = medium`
- `2 = slow`
- `3 = unresolved`

If no validation CSV is provided, the script makes one from the training CSV using a stratified split.

## Example Command

```bash
conda run -n resolvenyc python -m resolve_nyc.models.distilbert.train \
  --train-path data/processed/train_labeled.csv \
  --val-path data/processed/val_labeled.csv \
  --text-col "Problem Detail (formerly Descriptor)" \
  --label-col label \
  --output-dir models/distilbert_runs/exp001
```

## What This Does Not Do Yet

- it does not train on the current raw sampled CSVs unless those files include the final integer `label` column
- it does not do multimodal fusion with tabular features
- it does not export to Hugging Face Hub yet
- it does not deploy to Cloud Run yet

## Verification

Verified with:

```bash
conda run -n resolvenyc python -m pytest tests/models/test_distilbert_model.py tests/models/test_train_distilbert_helpers.py -q
```

Current result:

```text
6 passed
```

## Next Follow-Up

Before full end-to-end training on project data, the processed CSVs still need a final integer `label` column.
