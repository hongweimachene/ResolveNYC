# Issue 30: Weighted Ordinal Loss

## Scope

Issue 30 changes the DistilBERT training objective to address two problems:

- class imbalance: class `3` (`Unresolved`) is only `417 / 79,700` rows
- ordinal structure: labels `0 -> 1 -> 2 -> 3` have a natural order that plain cross-entropy ignores

## Branch

- branch: `issue-30-ordinal-loss`

## Commits So Far

- `1ae146e` `Implement weighted ordinal loss for DistilBERT training`
- `ff9c81a` `Document weighted ordinal training objective`

## Implementation Summary

Code changes are centered in [train_distilbert.py](../src/resolve_nyc/models/train_distilbert.py):

- `WeightedTrainer` now computes a hybrid loss
- class weights are normalized inverse-frequency weights
- the new helper `compute_weighted_ordinal_cross_entropy_loss(...)` adds a cumulative ordinal penalty on top of weighted cross-entropy
- the training CLI now accepts `--ordinal-loss-weight`, so `0.0` reproduces weighted cross-entropy only on the same codepath
- run metadata now records the loss type and ordinal-loss weight

## Tests

Current targeted test coverage includes:

- balanced class weights stay equal
- the rare unresolved class gets a much larger weight
- farther ordinal mistakes cost more than nearby mistakes

Verified command:

```bash
/usr/local/Caskroom/miniforge/base/envs/resolvenyc/bin/python -m pytest tests/models -q
```

Initial result after implementing the loss:

```text
9 passed
```

## Training Run: Hybrid Loss

Command used:

```bash
/usr/local/Caskroom/miniforge/base/envs/resolvenyc/bin/python -m resolve_nyc.models.distilbert.train \
  --train-path data/processed/distilbert_train.csv \
  --text-col "Problem Detail (formerly Descriptor)" \
  --label-col Label \
  --output-dir models/distilbert_runs/issue_30_smoke_epoch1 \
  --epochs 1 \
  --logging-steps 500
```

Saved run config:

- [run_config.json](../models/distilbert_runs/issue_30_smoke_epoch1/run_config.json)

Observed metrics:

- `eval_loss`: `1.17831289768219`
- `eval_accuracy`: `0.7163111668757842`
- `eval_macro_f1`: `0.5970543863062678`
- `eval_weighted_f1`: `0.6986989210290203`
- `eval_macro_precision`: `0.64223625429853`
- `eval_macro_recall`: `0.5940380941834391`

Observed class weights:

- `[0.0150925, 0.0150931, 0.0150925, 0.9547219]`

Interpretation:

- the run completed successfully on the full training CSV
- the model is clearly better than a trivial majority-class baseline
- class `3` is still difficult after only one epoch

Per-class validation report:

```text
              precision    recall  f1-score   support

           0     0.6726    0.9361    0.7828      2643
           1     0.6966    0.4204    0.5243      2643
           2     0.7907    0.8002    0.7954      2643
           3     0.4091    0.2195    0.2857        41
```

## Ablation: Weighted Cross-Entropy Only

Command used:

```bash
/usr/local/Caskroom/miniforge/base/envs/resolvenyc/bin/python -m resolve_nyc.models.distilbert.train \
  --train-path data/processed/distilbert_train.csv \
  --text-col "Problem Detail (formerly Descriptor)" \
  --label-col Label \
  --output-dir models/distilbert_runs/issue_30_ce_baseline_epoch1 \
  --epochs 1 \
  --logging-steps 500 \
  --ordinal-loss-weight 0.0
```

Saved run config:

- [run_config.json](../models/distilbert_runs/issue_30_ce_baseline_epoch1/run_config.json)

Observed metrics:

- `eval_loss`: `0.8256189823150635`
- `eval_accuracy`: `0.717189460476788`
- `eval_macro_f1`: `0.597620594437589`
- `eval_weighted_f1`: `0.6994499815515204`
- `eval_macro_precision`: `0.6423621422557587`
- `eval_macro_recall`: `0.5947002205549865`

Per-class validation report:

```text
              precision    recall  f1-score   support

           0     0.6759    0.9342    0.7843      2643
           1     0.6970    0.4204    0.5244      2643
           2     0.7875    0.8048    0.7960      2643
           3     0.4091    0.2195    0.2857        41
```

## Majority Baseline

Using the same validation split, a trivial majority-class predictor gives:

- `accuracy`: `0.3316`
- `macro_f1`: `0.1245`
- `weighted_f1`: `0.1652`

This confirms both learned models are far above a naive baseline.

## Comparison Summary

After one epoch, the hybrid loss and weighted cross-entropy only are effectively tied on this split.

| Run | Accuracy | Macro-F1 | Weighted-F1 | Class 3 F1 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid loss (`ordinal-loss-weight=1.0`) | `0.7163` | `0.5971` | `0.6987` | `0.2857` |
| Weighted CE only (`ordinal-loss-weight=0.0`) | `0.7172` | `0.5976` | `0.6994` | `0.2857` |

Current conclusion:

- the new implementation is correct and trainable
- one epoch is not enough to show a measurable gain from the ordinal term
- class `3` is learned somewhat, but still weak
- the next meaningful experiment is a longer run, likely `3` epochs, before deciding whether to keep or retune the ordinal penalty

## Terminal Inference

A lightweight inference CLI was added so saved checkpoints can be tested directly from the terminal without retraining.

Example command:

```bash
conda run -n resolvenyc python -m resolve_nyc.models.distilbert.predict \
  --model-dir models/distilbert_runs/issue_30_ce_baseline_epoch1 \
  --text "heat is not working"
```

Observed output:

```text
model_dir: /Users/mohamedhiba/Documents/csci1910s26-ResolveNYC/models/distilbert_runs/issue_30_ce_baseline_epoch1
device: mps
ordinal_loss_weight: 0.0
{"text": "heat is not working", "predicted_label": 2, "predicted_name": "slow", "probabilities": {"fast": 0.160091, "medium": 0.34003, "slow": 0.487246, "unresolved": 0.012633}}
```
