# Issue #53 — Multimodal `predict.py` usage

This document describes how to run `src/resolve_nyc/models/multimodal/predict.py` from the command line for **single-example** inference on a saved multimodal checkpoint.

## File and entry point

- Script: `src/resolve_nyc/models/multimodal/predict.py`
- Module: `python -m resolve_nyc.models.multimodal.predict`

Run from the **repository root** (directory that contains `pyproject.toml`). If the package is not installed:

```bash
export PYTHONPATH=src
```

(or `pip install -e .` once).

## What the script does

1. Loads **`multimodal_config.json`** and **`categorical_vocabs.json`** from `--model-dir`.
2. Loads **`MultimodalDistilBertClassifier`** weights and the Hugging Face **tokenizer** from the same directory (`AutoTokenizer.from_pretrained`).
3. Tokenizes **`--text`** with the same max-length behavior as training (`--max-length`, default `128`).
4. Maps each categorical CLI field to an integer id using the **saved vocab dicts** (`encode_categorical_inputs`). Lookup is **exact string match** on the keys in `categorical_vocabs.json`; if the string is missing, the id is **`0` (`<UNK>`)**. There is no case-folding in this script—pass values that match the training vocabulary spelling (e.g. `"HPD"`, not `"hpd"`), or extend the script to normalize.
5. Builds the **six cyclical time features** from **`--created-date`** with the same formulas as `make__multimodal` / training data (`hour`, `day_of_week` Monday=0..Sunday=6, `month`; sin/cos with periods 24, 7, 12).
6. Runs one forward pass and prints **JSON** with argmax class and per-class softmax probabilities (six decimal places).

Training still uses **`MultimodalNYC311Dataset`**. Current `predict.py` does inference-time tensor construction directly for text and numeric features, and uses saved vocab mapping for categorical ids.

**`os` in `model.forward`:** Upstream `model.py` may reference `os.environ` without importing `os`. This repo’s `predict.py` binds `os` onto the loaded `resolve_nyc.models.multimodal.model` module after import so inference does not require editing `model.py`. If you run **`train.py`** against the same `model.py`, add the same binding there or add `import os` in `model.py`, otherwise the first training step can raise **`NameError: name 'os' is not defined`**.

Optional debug: set environment variable **`RESOLVENYC_DEBUG_FORWARD_NORMS=1`** to print tabular vs text vector norms from `MultimodalDistilBertClassifier.forward` (`model.py`).

## Required `--model-dir` layout

`--model-dir` must be a **single directory** that **directly** contains:

- `model.safetensors` or `pytorch_model.bin`
- Hugging Face `config.json` plus tokenizer files as saved by training
- `multimodal_config.json`
- `categorical_vocabs.json`

If the Trainer wrote checkpoints only under `checkpoint-XXXX`, point **`--model-dir`** at that folder (or consolidate artifacts into one directory). There is no automatic subdirectory search.

## CLI arguments

**Required**

- `--model-dir` — path as above
- `--text` — complaint / problem detail text
- `--agency`, `--borough`, `--complaint-type`, `--channel`, `--location-type` — must align with keys in `categorical_vocabs.json` for each column (see `multimodal_config.json` → `categorical_cols` for column order and names)
- `--created-date` — parsed with **`datetime.fromisoformat`** only, e.g. `2025-01-15` or `2025-01-15T08:30:00` or `2025-01-15 08:30:00` if valid for `fromisoformat` in your Python version

**Optional**

- `--max-length` — tokenizer truncation length (default `128`)

## Example

```bash
export PYTHONPATH=src

python -m resolve_nyc.models.multimodal.predict \
  --model-dir models/multimodal_runs/frozen_run_v1 \
  --text "Street light is broken in front of 123 Main St." \
  --agency "NYPD" \
  --borough "BROOKLYN" \
  --complaint-type "Street Light Condition" \
  --channel "PHONE" \
  --location-type "Street/Sidewalk" \
  --created-date "2025-01-15T08:30:00"
```

Use complaint-type and location strings that **exist** in your saved `categorical_vocabs.json`; otherwise those fields become `<UNK>` (index `0`) **without a warning**.

## Output format

Printed to stdout:

```json
{
  "predicted_class": 0,
  "predicted_label": "fast",
  "probabilities": {
    "fast": 0.123456,
    "medium": 0.234567,
    "slow": 0.345678,
    "unresolved": 0.296299
  }
}
```

## Device

Automatic order: **CUDA** if available, else **MPS**, else **CPU**.

## Near-uniform probabilities (~0.25 per class)

If all four classes sit around **0.22–0.28**, softmax is reporting **similar logits** for every class. That is often a **weak or short-trained checkpoint** (e.g. frozen backbone runs), not proof that `predict.py` is wrong.

Sanity checks:

1. Confirm categoricals are **not all UNK**—use vocab keys that appear in `categorical_vocabs.json`.
2. Training uses **`remove_unused_columns=False`** so `tabular_cat` / `tabular_num` are not dropped by the Trainer.
3. Improve the model itself: more epochs, unfreeze DistilBERT for the main run, or evaluate on rows similar to `multimodal_train.csv`.

## Current status note (Issue #53 follow-up)

- `predict.py` now loads vocab from `dataset.py` helper (`load_categorical_vocabs`) and encodes CLI categoricals via `encode_categorical`.
- Categorical ids come from `categorical_vocabs.json`; unknown values map to `<UNK>` index `0`.
- Inference no longer depends on saving one-row vocab files; keep `categorical_vocabs.json` as the training-time mapping for the selected checkpoint.

## Legacy path names

Older drafts used paths like `models/deep_learning/multimodal_fusion`. This repo’s runs usually live under **`models/multimodal_runs/<run_name>`**; `--model-dir` must match where **`model.safetensors`** and the JSON files actually are.
