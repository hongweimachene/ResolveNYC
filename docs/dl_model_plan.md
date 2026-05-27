---
name: DistilBERT Fine-tuning Setup
overview: Add Hugging Face Transformers–based DistilBERT fine-tuning for 4-class `Descriptor` text classification, matching [docs/proposal.md](docs/proposal.md), where labels `0` to `2` are resolved-duration bins and label `3` is the separate unresolved class.
todos:
  - id: deps
    content: Add transformers (+ optional accelerate) to pyproject.toml; optionally sync environment.yml pip deps for torch/transformers
    status: completed
  - id: model-module
    content: Implement custom DistilBERT + proposal head in src/resolve_nyc/models/distilbert_model.py
    status: completed
  - id: train-cli
    content: Implement train_distilbert.py with Trainer, CSV loading, macro-F1, stratified split option, class weights, CLI args aligned with proposal (seq 128, AdamW, cosine+warmup)
    status: completed
  - id: makefile-test
    content: Optional Makefile target + minimal pytest for forward-pass shape on CPU
    status: completed
isProject: false
---

# DistilBERT fine-tuning plan (Issue #12)

## Context from the repo

- **Task framing** (three resolved-duration bins plus a separate unresolved class, using text from `Descriptor`) and **success metric** (macro-F1) are documented in [README.md](README.md) and spelled out in [docs/proposal.md](docs/proposal.md).
- **Proposed DistilBERT setup** (already agreed in the proposal):

```text
`[CLS] -> Linear(768, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 4)`

Planned training setup:

- optimizer: AdamW
- schedule: linear warmup with cosine decay
- max sequence length: 128 tokens
```

- **Target semantics**: labels `0`, `1`, and `2` come from quantile-based bins over resolved requests only, while label `3` is reserved for requests that are still open at the observation cutoff. Issue `#30` revises the original loss choice: training now uses a class-weighted hybrid objective that preserves the natural ordering of `0 -> 1 -> 2 -> 3` while heavily upweighting the rare unresolved class.
- **Current code**: `[src/resolve_nyc/models/dataset.py](src/resolve_nyc/models/dataset.py)` provides the data-loading foundation from issue #20. `[src/resolve_nyc/models/distilbert_model.py](src/resolve_nyc/models/distilbert_model.py)` now contains the custom DistilBERT classifier head, and `[src/resolve_nyc/models/train_distilbert.py](src/resolve_nyc/models/train_distilbert.py)` now contains the text-only fine-tuning CLI for labeled CSV inputs. `[pyproject.toml](pyproject.toml)` and `[environment.yml](environment.yml)` already include `transformers` and `accelerate`.

## Recommended approach

Use the **Hugging Face `Trainer` API** (PyTorch backend, standard for this stack) with `AutoModelForSequenceClassification`, which implements the classification head. To match the proposal’s **custom head** (768→256→ReLU→Dropout→4), either:

- **Option A (preferred for fidelity):** Subclass `DistilBertPreTrainedModel` / compose `DistilBertModel` + `nn.Sequential` for the head, then wire a small custom model class into `Trainer` (still using HF tokenization, `TrainingArguments`, checkpointing, and metrics).
- **Option B (faster MVP):** Use `AutoModelForSequenceClassification` with `num_labels=4` (single linear layer on `[CLS]`). Easier but **not** the two-layer head in the proposal—acceptable only if the team explicitly relaxes the spec.

The plan below assumes **Option A** unless you prefer speed over matching the proposal diagram.

## Data contract (until the pipeline exists)

Define a **minimal CSV schema** the script expects (configurable column names via CLI):


| Column | Role                                                |
| ------ | --------------------------------------------------- |
| Text   | `Descriptor` (or normalized name e.g. `descriptor`) |
| Label  | Integer `0`–`3` using the proposal's canonical label mapping |


Train/validation can be **two files** (`--train_path`, `--val_path`) or one file with `**--val_fraction`** stratified split. Empty/missing descriptors should be mapped to a placeholder string (e.g. `"[EMPTY]"`) so tokenization never breaks.

This keeps the script independent of `[make_dataset.py](src/resolve_nyc/data/make_dataset.py)` until that pipeline outputs modeling-ready CSV/Parquet with the observation cutoff and label mapping already applied; later you only point the CLI at `data/processed/...`.

## Implementation outline

1. **Dependencies**
  - Add to `[pyproject.toml](pyproject.toml)`: `transformers` (pin a recent stable range, e.g. `>=4.36`), and optionally `accelerate` if you want multi-GPU/`fp16` without extra code.  
  - Optionally align `[environment.yml](environment.yml)` with `pip:` entries for `torch` + `transformers` so conda-only users get a consistent stack (today `torch` is only via `pip install -e .`).
2. **Package layout**
  - Create `[src/resolve_nyc/models/](src/resolve_nyc/models/)` with:
    - `distilbert_model.py` — custom `nn.Module` wrapping `DistilBertModel` + proposal head + `forward` returning logits.
    - `train_distilbert.py` — CLI (`argparse`): model name default `distilbert-base-uncased`, paths, columns, batch size, epochs, learning rate, warmup ratio, weight decay, max length `128`, seed, `output_dir` (e.g. under `models/distilbert_runs/<run_id>/`).
  - Use `AutoTokenizer`, `DataCollatorWithPadding`, `Trainer`, `TrainingArguments` with:
    - Optimizer: AdamW (via `TrainingArguments`)
    - Schedule: linear warmup + cosine decay (`lr_scheduler_type="cosine"`, `warmup_ratio` or `warmup_steps`)
    - Evaluation: **macro-F1** via `sklearn.metrics` in `compute_metrics` (already a project dependency)
    - Class imbalance and ordinal structure: compute inverse-frequency class weights from the training labels, apply them inside `CrossEntropyLoss`, and add a cumulative ordinal penalty so distant class errors are punished more than adjacent-bin mistakes.
3. **Artifacts**
  - Save tokenizer + model weights + minimal `training_args.json` / run config under `output_dir`.  
  - Document how to load for inference in a one-line comment or docstring (no new markdown files unless the team asks).
4. **Makefile (optional)**
  - Add a `make train-distilbert` target that invokes `python -m resolve_nyc.models.train_distilbert` with documented env vars or a small example—helps teammates reproduce runs.
5. **Tests (light)**
  - One pytest that builds the model on CPU, runs a forward pass on tiny fake token IDs, and asserts logits shape `[batch, 4]`—guards against refactor breaks without downloading weights in CI (use a tiny random init or mock).

## Dependency note

```mermaid
flowchart LR
  raw[data/raw CSV]
  processed[data/processed CSV with Descriptor and label]
  script[train_distilbert CLI]
  artifacts[models/ checkpoint]
  raw --> processed
  processed --> script
  script --> artifacts
```



Fine-tuning work can proceed **in parallel** with whoever implements row filtering, observation-cutoff handling, label binning, and export in `make_dataset.py`; the script only needs the processed CSV contract above.

## Out of scope for this issue

- Multimodal fusion (DistilBERT + tabular MLP) — later milestone per proposal, after text-only DistilBERT is validated.  
- Full evaluation framework / confusion-matrix reporting — tracked separately (e.g. proposal issue #13).  
- XGBoost / TF-IDF baselines — separate tasks.
