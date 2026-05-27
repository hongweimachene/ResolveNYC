# Issue #20: NYC311Dataset Completion Notes

Date: 2026-04-02

## What Was Implemented

- Added [`src/resolve_nyc/models/dataset.py`](../src/resolve_nyc/models/dataset.py) with `NYC311Dataset`.
- Exported the dataset from [`src/resolve_nyc/models/__init__.py`](../src/resolve_nyc/models/__init__.py).
- Added smoke test [`tests/models/test_dataset.py`](../tests/models/test_dataset.py) with 100 dummy rows.
- Added `transformers` and `accelerate` dependencies with a safe pin (`transformers>=4.36,<5`) in:
  - [`pyproject.toml`](../pyproject.toml)
  - [`environment.yml`](../environment.yml)

## Dataset Contract

`NYC311Dataset` accepts:

- `dataframe`
- `label_col` (required integer class labels)
- `text_col` (default: `Problem Detail (formerly Descriptor)`)
- `tabular_cols` (optional; must already be numeric/encoded)
- tokenizer config (`tokenizer` or `tokenizer_name`)
- `max_len` (default: 128)

Each sample returns a dictionary with:

- `input_ids` (`torch.long`)
- `attention_mask` (`torch.long`)
- `tabular` (`torch.float32`)
- `label` (`torch.long`)

## Verification

Run:

```bash
conda run -n resolvenyc python -m pytest tests/models/test_dataset.py -q
```

Current result: `1 passed`.

## Notes for Next Issue

- The processed training CSV still needs a final integer `label` column before real training can run end-to-end.
- `distilbert_model.py` and `train_distilbert.py` are left as clean stubs for issue #21 and #23 implementation.
