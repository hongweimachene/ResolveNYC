# Target Label Audit

## Purpose

This note documents how the current processed CSVs encode the 4-class target used by the DistilBERT training pipeline.

It reflects the data that currently exists in:

- [train_data.csv](../data/processed/train_data.csv)
- [distilbert_train.csv](../data/processed/distilbert_train.csv)
- [test_data.csv](../data/processed/test_data.csv)
- [distilbert_test.csv](../data/processed/distilbert_test.csv)

## Target Construction

For closed requests, the target is based on resolution duration:

`resolution_hours = Closed Date - Created Date`

where the duration is measured in hours.

The label mapping is:

- `0 = fast`
- `1 = medium`
- `2 = slow`
- `3 = unresolved`

Classes `0`, `1`, and `2` are terciles over resolved durations.

Class `3` is not part of the tercile split. It is assigned when `Closed Date` is missing.

## Current Training Split Thresholds

From the current pair:

- [train_data.csv](../data/processed/train_data.csv)
- [distilbert_train.csv](../data/processed/distilbert_train.csv)

the effective thresholds are:

- `0` if `resolution_hours <= 4.0158`
- `1` if `4.0167 <= resolution_hours <= 58.0664`
- `2` if `resolution_hours >= 58.0672`
- `3` if `Closed Date` is missing

Equivalent day-scale interpretation:

- `0` if `resolution_days <= 0.1673`
- `1` if `0.1674 <= resolution_days <= 2.4194`
- `2` if `resolution_days >= 2.4195`

Observed training label counts:

- `0: 26,428`
- `1: 26,427`
- `2: 26,428`
- `3: 417`

## Current Test Split Thresholds

From the current pair:

- [test_data.csv](../data/processed/test_data.csv)
- [distilbert_test.csv](../data/processed/distilbert_test.csv)

the effective thresholds are:

- `0` if `resolution_hours <= 2.6575`
- `1` if `2.6597 <= resolution_hours <= 52.2378`
- `2` if `resolution_hours >= 52.2447`
- `3` if `Closed Date` is missing

Observed test label counts:

- `0: 6,462`
- `1: 6,461`
- `2: 6,461`
- `3: 84`

## Important Finding

The current processed test CSV appears to have been binned using its own tercile thresholds instead of reusing the training thresholds.

That differs from the intended rule in [proposal.md](./proposal.md), which says the resolved-duration cutoffs should be computed on the training split and then frozen for reuse on validation and test data.

## Additional Note

The current training data contains a small number of negative resolution durations, and those rows currently fall into class `0`.

That is likely timestamp noise or a data-quality issue rather than intended target behavior.
