"""Ablation study: mask Agency / Borough features and measure macro-F1 drop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)
from transformers import AutoTokenizer, DistilBertConfig

from resolve_nyc.models.multimodal.model import MultimodalDistilBertClassifier

MODEL_DIR = Path("models/multimodal_runs/full_finetune_v1")
TEST_CSV = Path("data/processed/multimodal_test.csv")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH_SIZE = 64
LABEL_NAMES = ["Fast", "Medium", "Slow", "Unresolved"]
CAT_COLS = [
    "Agency",
    "Problem (formerly Complaint Type)",
    "Location Type",
    "Borough",
    "Open Data Channel Type",
]
NUM_COLS = [
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
]


def load_model():
    with open(MODEL_DIR / "multimodal_config.json") as f:
        mm_cfg = json.load(f)
    config = DistilBertConfig.from_pretrained(MODEL_DIR, num_labels=4)
    model = MultimodalDistilBertClassifier(
        config,
        cat_vocab_sizes=mm_cfg["cat_vocab_sizes"],
        num_numeric=mm_cfg["num_numeric"],
        embed_dim=mm_cfg["embed_dim"],
    )
    state = load_file(MODEL_DIR / "model.safetensors", device=DEVICE)
    model.load_state_dict(state)
    model.eval().to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    return model, tokenizer, mm_cfg


def encode_cats(df: pd.DataFrame, cat_vocabs: dict, mask_cols: list[str]) -> np.ndarray:
    """Encode categorical columns; masked columns are set to UNK (index 0)."""
    indices = []
    for col in CAT_COLS:
        vocab = cat_vocabs[col]
        if col in mask_cols:
            indices.append(np.zeros(len(df), dtype=np.int64))
        else:
            indices.append(
                df[col].map(lambda v, v2=vocab: v2.get(v, 0)).to_numpy(dtype=np.int64)
            )
    return np.stack(indices, axis=1)


def evaluate(model, tokenizer, df, cat_indices, label_name="run"):
    all_preds, all_labels = [], []

    texts = df["Problem Detail (formerly Descriptor)"].fillna("[EMPTY]").tolist()
    num_feats = df[NUM_COLS].to_numpy(dtype=np.float32)
    labels = df["Label"].to_numpy(dtype=np.int64)

    for start in range(0, len(df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(df))
        batch_texts = texts[start:end]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=128,
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)
        tab_cat = torch.tensor(cat_indices[start:end], dtype=torch.long).to(DEVICE)
        tab_num = torch.tensor(num_feats[start:end], dtype=torch.float).to(DEVICE)

        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                tabular_cat=tab_cat,
                tabular_num=tab_num,
            ).logits
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels[start:end])

    preds_arr = np.array(all_preds)
    labels_arr = np.array(all_labels)

    macro_f1 = f1_score(labels_arr, preds_arr, average="macro")
    f1_3class = f1_score(labels_arr, preds_arr, average="macro", labels=[0, 1, 2])
    acc = accuracy_score(labels_arr, preds_arr)
    per_class = f1_score(labels_arr, preds_arr, average=None, labels=[0, 1, 2, 3])

    print(f"\n{'='*55}")
    print(f"  {label_name}")
    print(f"{'='*55}")
    print(f"  Macro-F1 (4 class) : {macro_f1:.4f}")
    print(f"  Macro-F1 (3 class) : {f1_3class:.4f}")
    print(f"  Accuracy           : {acc:.4f}  ({acc*100:.2f}%)")
    print("  Per-class F1:")
    for i, name in enumerate(LABEL_NAMES):
        print(f"    {name:<12}: {per_class[i]:.4f}")
    return {
        "name": label_name,
        "macro_f1": round(macro_f1, 4),
        "macro_f1_3class": round(f1_3class, 4),
        "accuracy": round(acc, 4),
        "fast_f1": round(per_class[0], 4),
        "medium_f1": round(per_class[1], 4),
        "slow_f1": round(per_class[2], 4),
        "unresolved_f1": round(per_class[3], 4),
    }


def main():
    print("Loading model...")
    model, tokenizer, mm_cfg = load_model()

    with open(MODEL_DIR / "categorical_vocabs.json") as f:
        cat_vocabs = json.load(f)

    print(f"Loading test data: {TEST_CSV}")
    df = pd.read_csv(TEST_CSV)
    print(f"Test rows: {len(df):,}")

    results = []

    # 1. Baseline — all features
    cat_idx = encode_cats(df, cat_vocabs, mask_cols=[])
    results.append(evaluate(model, tokenizer, df, cat_idx, "Baseline (all features)"))

    # 2. Mask Agency only
    cat_idx = encode_cats(df, cat_vocabs, mask_cols=["Agency"])
    results.append(evaluate(model, tokenizer, df, cat_idx, "Mask Agency → UNK"))

    # 3. Mask Borough only
    cat_idx = encode_cats(df, cat_vocabs, mask_cols=["Borough"])
    results.append(evaluate(model, tokenizer, df, cat_idx, "Mask Borough → UNK"))

    # 4. Mask both Agency + Borough
    cat_idx = encode_cats(df, cat_vocabs, mask_cols=["Agency", "Borough"])
    results.append(evaluate(model, tokenizer, df, cat_idx, "Mask Agency + Borough"))

    # 5. Mask all categoricals (text + time only)
    cat_idx = encode_cats(df, cat_vocabs, mask_cols=CAT_COLS)
    results.append(evaluate(model, tokenizer, df, cat_idx, "Mask ALL categoricals"))

    # Summary table
    print(f"\n\n{'='*75}")
    print("  ABLATION SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Run':<30} {'Macro-F1':>9} {'3-cls F1':>9} {'Accuracy':>9}")
    print(f"  {'-'*30} {'-'*9} {'-'*9} {'-'*9}")
    baseline = results[0]["macro_f1"]
    for r in results:
        delta = r["macro_f1"] - baseline
        delta_str = f"  ({delta:+.4f})" if delta != 0 else ""
        print(
            f"  {r['name']:<30} {r['macro_f1']:>9.4f}{delta_str:<12} {r['macro_f1_3class']:>9.4f}  {r['accuracy']:>9.4f}"
        )

    # Save results
    out = Path("models/multimodal_runs/full_finetune_v1/ablation_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
