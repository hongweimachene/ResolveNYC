# Baseline Refactor — XGBoost Move, Bug Fixes & Tests

## What Changed

### 1. File Move

`xgboost_baseline.py` was moved from the flat `src/resolve_nyc/models/` directory into `src/resolve_nyc/models/baseline/`, matching the per-model directory structure established in PR #47.

```
before:
  src/resolve_nyc/models/xgboost_baseline.py

after:
  src/resolve_nyc/models/baseline/xgboost_baseline.py   ← same as logistic_regression.py
```

---

### 2. Bug Fixes in `xgboost_baseline.py`

#### Bug 1 — Broken indentation (code outside the function)

The `if text_col not in train_df.columns` block and everything below it was sitting at module level instead of inside `train_xgboost`. This meant all names like `train_df`, `test_df`, and `text_col` were undefined at import time and the function would crash immediately on any call.

```python
# broken — everything below the first line was at module level
def train_xgboost(train_df, test_df):
    text_col = "Problem Detail (formerly Descriptor)"

if text_col not in train_df.columns:   # ← outside the function
    text_col = "complaint_text"
    ...

# fixed — all code is properly indented inside the function
def train_xgboost(train_df, test_df):
    text_col = "Problem Detail (formerly Descriptor)"
    if text_col not in train_df.columns:
        text_col = "complaint_text"
    ...
```

#### Bug 2 — Categorical columns passed as raw strings to scipy sparse

`Borough` and `Open Data Channel Type` are string columns. The original code did:

```python
X_train_tabular = train_df[tabular_cols].fillna(0)
X_train = hstack([X_train_tabular.values, X_train_text])
```

`scipy.sparse.hstack` cannot combine a dense object-dtype array (strings) with a sparse float matrix — it raises a `TypeError: no supported conversion for types`. Also, if `tabular_cols` ended up empty, `hstack` would receive mismatched shapes and raise a `ValueError`.

**Fix:** use `pd.get_dummies` to one-hot encode the categorical columns into proper float arrays, then align the test columns to the training columns so unseen categories at inference time are handled silently (filled with 0):

```python
if tabular_cols:
    train_dummies = pd.get_dummies(train_df[tabular_cols].fillna("unknown")).astype(float)
    test_dummies = pd.get_dummies(test_df[tabular_cols].fillna("unknown")).astype(float)
    # unseen test categories get a 0 column instead of crashing
    test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0)

    X_train = hstack([csr_matrix(train_dummies.values), X_train_text])
    X_test = hstack([csr_matrix(test_dummies.values), X_test_text])
else:
    X_train = X_train_text
    X_test = X_test_text
```

---

### 3. Dependencies

`xgboost` was added to both `environment.yml` and `pyproject.toml`. It was already used in the code but missing from the declared dependencies, so a fresh environment setup would install everything except xgboost and fail at import time.

---

### 4. Tests Added — `tests/models/test_baseline.py`

Five tests covering both baseline models with small dummy DataFrames (no real data needed, fast):

| Test | What it checks |
|---|---|
| `test_logistic_regression_returns_correct_types` | Function returns `(LogisticRegression, predictions, TfidfVectorizer)` |
| `test_logistic_regression_predictions_are_valid_classes` | Predictions are a subset of `{0, 1, 2, 3}` |
| `test_xgboost_returns_correct_types` | Function returns `(XGBClassifier, TfidfVectorizer)` |
| `test_xgboost_predictions_are_valid_classes` | Model is fitted with 4 classes (`model.n_classes_ == 4`) |
| `test_xgboost_text_col_fallback` | When `"Problem Detail (formerly Descriptor)"` is absent, function falls back to `"complaint_text"` without crashing |

Matplotlib's `plt.show` is patched in the logistic regression tests so the confusion matrix plots don't block the test runner.

Run with:

```bash
conda run -n resolvenyc python -m pytest tests/models/test_baseline.py -v
```

Expected output: `5 passed`.

---

## Known Limitations

- `train_logistic_regression` still hardcodes `text_col = "complaint_text"` — this does not match the project's actual column name `"Problem Detail (formerly Descriptor)"`. It needs the same fallback logic added to XGBoost (or a shared column-resolution helper).
- Neither baseline returns evaluation metrics as a dict — they only print the classification report. For the final report, the results should be captured and saved like the DistilBERT eval script does with `eval_results.json`.
