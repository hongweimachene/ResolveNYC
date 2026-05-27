# Multimodal Model Architecture and Training Script

**Issues:** #51 (model.py) and #52 (train.py)  
**Author:** Mohamed Hiba  
**Depends on:** Issue #49 (Hong Wei's `make_multimodal_base()`), Issue #50 (Hong Wei's `MultimodalNYC311Dataset`)

---

## What This Does

The text-only DistilBERT model (issue #12) can only read the complaint description text. It hits a ceiling around macro-F1 ≈ 0.59 because a lot of the signal isn't in the text — it's in *who* filed the complaint (Agency), *where* (Borough), *what type* (complaint type), and *when* (time of day).

This adds a second "tabular branch" that reads those structured fields and fuses them with the text representation before classifying.

---

## Architecture (`model.py`)

```
Text input (complaint description)
         │
   DistilBERT encoder
         │
     [CLS] token (768-dim)
         │
  Linear(768 → 256) + ReLU + Dropout(0.3)
         │                                        Tabular input
         │                                   (Agency, Borough, etc.)
         │                                             │
         │                              nn.Embedding per column (dim=8)
         │                              + 6 sin/cos time features
         │                                             │
         │                              Linear(N → 64) + ReLU + Dropout(0.2)
         │                                             │
         └──────────── concat → [batch, 320] ──────────┘
                                    │
                             LayerNorm(320)   ← normalize here so neither branch dominates
                                    │
                        Linear(320 → 128) + ReLU + Dropout(0.3)
                                    │
                        Linear(128 → 4)  ← logits (fast / medium / slow / unresolved)
```

### Two classes

**`TabularBranch`** handles everything on the right side. It takes:
- `tabular_cat` — integer-encoded categorical indices (one per column)
- `tabular_num` — the 6 sin/cos float features (hour, day_of_week, month)

Each categorical column gets its own `nn.Embedding` table. We use `embed_dim=8` (small) because these are low-cardinality categoricals (e.g. Borough only has 5 values). The embeddings are concatenated and passed through a small MLP.

**`MultimodalDistilBertClassifier`** extends `DistilBertPreTrainedModel` (same base class as the text-only model). It wires together the DistilBERT text branch and the `TabularBranch`, concatenates their outputs, applies LayerNorm, then runs the fusion head.

### Why LayerNorm after concat

The text projection outputs values around 0 ± 0.3 (after training). The tabular embeddings start random and may live at a different scale entirely. Without normalization, one branch can dominate the fusion head and the other barely contributes. LayerNorm fixes this by standardizing the concatenated vector before it goes into the final MLP.

### Why not BatchNorm

LayerNorm is stateless — it normalizes each sample independently. BatchNorm depends on batch statistics, which are unstable with small batches and behave differently at train vs eval time. LayerNorm has neither problem.

---

## Training Script (`train.py`)

### Dual learning rates — the key design decision

The DistilBERT backbone has ~66M pretrained parameters. The tabular branch has ~10K randomly initialized parameters. A single learning rate will either:
- Destroy the pretrained representations (LR too high for DistilBERT), or
- Leave the tabular branch dead (LR too low for random init)

We use two separate rates:

```python
optimizer = AdamW([
    {"params": model.distilbert.parameters(), "lr": args.distilbert_lr},   # default: 2e-5
    {"params": [p for n, p in model.named_parameters()
                if "distilbert" not in n], "lr": args.head_lr},            # default: 1e-3
])
```

The tabular branch and fusion head get 50× the LR of DistilBERT. This lets the tabular branch learn fast while DistilBERT adapts slowly and doesn't catastrophically forget.

### `--freeze-distilbert` flag

Run training with `--freeze-distilbert` first. This freezes all 66M DistilBERT parameters so only the ~10K tabular params train. It's a fast sanity check:
- If val macro-F1 improves → the tabular features are actually useful
- If tabular grad norms (printed each epoch) are near zero → something is wrong with the setup, don't bother with full fine-tune

The frozen run finishes in ~10 minutes per epoch on Apple Silicon, vs ~35 minutes for full fine-tune.

### Tabular gradient norm logging

Every epoch we print:
```
[epoch end] tabular branch grad norm: 1240.790714
```

This is deliberately there to catch a dead tabular branch early. If the norm is 0.0 after epoch 1, the gradients aren't reaching the tabular branch — check that `remove_unused_columns=False` is set in `TrainingArguments` (without this, HuggingFace Trainer silently drops `tabular_cat` and `tabular_num` from the batch).

### Loss function — reused from text-only model

Exact same loss as `distilbert/train.py`: class-weighted cross-entropy + cumulative ordinal penalty. The ordinal term penalizes far-off mistakes (predicting "fast" when truth is "slow") more than close ones. See `docs/issue_30_ordinal_loss.md` for the full derivation.

### "label" vs "labels" key

Hong Wei's `MultimodalNYC311Dataset.__getitem__` returns `"label"` (no s). HuggingFace Trainer internally expects `"labels"` (with s) to compute metrics. Our `MultimodalWeightedTrainer.compute_loss` handles both:

```python
labels = inputs.get("labels", inputs.get("label"))
```

This lets us use Hong Wei's dataset as-is without modifying it.

### Artifacts saved per run

| File | What it contains |
|---|---|
| `model.safetensors` | Best checkpoint weights (selected by val macro-F1) |
| `tokenizer_config.json`, `vocab.txt`, etc. | DistilBERT tokenizer files |
| `categorical_vocabs.json` | Vocab dicts for all 5 categorical columns — needed at inference to encode inputs the same way as training |
| `multimodal_config.json` | Architecture params: vocab sizes, num_numeric, embed_dim — needed to reconstruct the model at inference |
| `run_config.json` | Training args, class weights, tabular grad norms per epoch, final val metrics |

**`categorical_vocabs.json` is critical.** Without it, inference will encode categories differently from training (e.g. "BROOKLYN" might map to a different index) and produce garbage predictions.

---

## How to Run

### Sanity check (frozen DistilBERT, fast)

```bash
python -m resolve_nyc.models.multimodal.train \
  --train-path data/processed/multimodal_train.csv \
  --text-col "Problem Detail (formerly Descriptor)" \
  --label-col Label \
  --output-dir models/multimodal_runs/frozen_v1 \
  --freeze-distilbert \
  --epochs 10 \
  --ordinal-loss-weight 1.0 \
  --early-stopping-patience 2
```

After epoch 1 check:
1. `[epoch end] tabular branch grad norm:` should be > 0 (e.g. 1000+)
2. Val macro-F1 should be moving upward

### Full fine-tune (all 66M params + tabular)

```bash
python -m resolve_nyc.models.multimodal.train \
  --train-path data/processed/multimodal_train.csv \
  --text-col "Problem Detail (formerly Descriptor)" \
  --label-col Label \
  --output-dir models/multimodal_runs/full_finetune_v1 \
  --epochs 10 \
  --distilbert-lr 2e-5 \
  --head-lr 1e-3 \
  --ordinal-loss-weight 1.0 \
  --early-stopping-patience 2
```

Full fine-tune takes ~35 min/epoch on Apple Silicon or ~7 min/epoch on a T4 GPU.

### All CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--train-path` | required | Path to `multimodal_train.csv` |
| `--output-dir` | `models/multimodal_runs/latest` | Where to save checkpoint + artifacts |
| `--freeze-distilbert` | off | Freeze DistilBERT for a fast sanity check |
| `--distilbert-lr` | `2e-5` | LR for DistilBERT parameters |
| `--head-lr` | `1e-3` | LR for tabular branch + fusion head |
| `--tabular-embed-dim` | `8` | Embedding dim per categorical column |
| `--ordinal-loss-weight` | `1.0` | Weight of the ordinal penalty term |
| `--early-stopping-patience` | `2` | Stop after N epochs with no val macro-F1 gain |
| `--epochs` | `3.0` | Max epochs (early stopping usually triggers before this) |
| `--fp16` | off | Enable fp16 mixed precision (recommended on GPU) |
| `--val-fraction` | `0.1` | How much of train to hold out for validation |

---

## What's Not in This PR

- **Inference script** (`predict.py`) — Issue #53, assigned to EiCho11
- **Evaluation** (`eval.py`) — Part of issue #54, assigned to EiCho11
- **Running training and producing results table** — Issue #54, assigned to EiCho11

---

## Design Decisions Summary

| Decision | Reason |
|---|---|
| `DistilBertPreTrainedModel` as base class | Gets HuggingFace Trainer integration, checkpoint saving, and `from_pretrained` for free |
| Separate LRs via `optimizers=` arg to Trainer | Single LR either destroys backbone or leaves tabular branch dead |
| LayerNorm after concat (not BatchNorm) | Stateless, stable with small batches, consistent at train and eval time |
| `embed_dim=8` per categorical | Low-cardinality features (5 boroughs, ~10 agencies) don't need large embeddings |
| `remove_unused_columns=False` | HuggingFace Trainer silently drops non-standard keys — without this, `tabular_cat` and `tabular_num` disappear from the batch |
| Grad norm logged per epoch | Catches a dead tabular branch before wasting hours on a full fine-tune |
