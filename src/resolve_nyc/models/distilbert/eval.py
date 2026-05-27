"""Standalone test-set evaluation for saved ResolveNYC DistilBERT checkpoints.

we had a bug where the tercile bins weren't frozen between train and test
so test labels were computed on a different distribution than training
this is now fixed - bins from train are applied to test via pd.cut
this script lets us evaluate the saved model on corrected test data
without having to retrain (which takes like 1h20m with weighted ordinal)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from resolve_nyc.models.distilbert.model import ResolveNYCDistilBertClassifier

# reusing the same helpers from training so we dont duplicate preprocessing logic
from resolve_nyc.models.distilbert.train import (
    DEFAULT_TEXT_COL,
    DistilBertTextDataset,
    normalize_labels,
    normalize_texts,
    validate_columns,
)

# both distilbert_train.csv and distilbert_test.csv use capital L - make_dataset writes it that way
DEFAULT_LABEL_COL = "Label"

LABEL_NAMES = {0: "fast", 1: "medium", 2: "slow", 3: "unresolved"}


def parse_args() -> argparse.Namespace:
    """CLI args for running evaluation on a saved checkpoint."""
    parser = argparse.ArgumentParser(
        description="Evaluate a saved ResolveNYC DistilBERT checkpoint on the held-out test set."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to saved checkpoint directory (e.g. models/distilbert_runs/release_candidate_v2_ordinal).",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        required=True,
        help="Path to the corrected test CSV (data/processed/distilbert_test.csv).",
    )
    parser.add_argument("--text-col", default=DEFAULT_TEXT_COL)
    parser.add_argument(
        "--label-col",
        default=DEFAULT_LABEL_COL,
        help="Label column name - make_dataset writes 'Label' (capital L).",
    )
    parser.add_argument("--num-labels", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Write eval_results.json into --model-dir.",
    )
    return parser.parse_args()


def print_confusion_matrix(cm: np.ndarray, num_labels: int) -> None:
    """print confusion matrix with label names so its easier to read."""
    header = "              " + "  ".join(
        f"pred_{LABEL_NAMES.get(i, str(i))[:4]:>4}" for i in range(num_labels)
    )
    print(header)
    for i, row in enumerate(cm):
        row_label = f"true_{LABEL_NAMES.get(i, str(i))[:4]:>4}  "
        print(row_label + "  ".join(f"{v:>13}" for v in row))


def main() -> None:
    """
    Load a saved checkpoint, run inference on the test set, and print metrics.

    no retraining needed - weights are fixed, we just needed correct test labels.
    uses Trainer.predict() so batching and device handling is consistent with training.
    """
    args = parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    #if not args.test_path.exists():
     #   raise FileNotFoundError(f"Test CSV not found: {args.test_path}")

    # load test data and preprocess same way as training
    test_df = pd.read_csv("data/processed/distilbert_test.csv")
    validate_columns(test_df, args.text_col, args.label_col)
    texts = normalize_texts(test_df, args.text_col)
    labels = normalize_labels(test_df, args.label_col, args.num_labels)

    # tokenize - same max_length as training default
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    test_dataset = DistilBertTextDataset(
        texts=texts,
        labels=labels,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    # load the saved model weights
    model = ResolveNYCDistilBertClassifier.from_pretrained(model_dir)

    # we only need TrainingArguments to drive Trainer.predict(), not for actual training
    eval_args = TrainingArguments(
        output_dir=str(model_dir),
        per_device_eval_batch_size=args.batch_size,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    # run batched inference - predictions.predictions is shape [n_samples, num_labels]
    predictions = trainer.predict(test_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = np.array(labels)

    # aggregate metrics
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        true_labels, pred_labels, average="weighted", zero_division=0
    )
    accuracy = accuracy_score(true_labels, pred_labels)

    # per class so we can see if unresolved (class 3) is getting learned
    per_class_p, per_class_r, per_class_f1, per_class_support = (
        precision_recall_fscore_support(
            true_labels,
            pred_labels,
            average=None,
            zero_division=0,
            labels=list(range(args.num_labels)),
        )
    )

    cm = confusion_matrix(true_labels, pred_labels, labels=list(range(args.num_labels)))

    # print results
    print(f"\n=== test-set evaluation: {model_dir.name} ===")
    print(f"  samples        : {len(true_labels)}")
    print(f"  accuracy       : {accuracy:.4f}")
    print(f"  macro_f1       : {macro_f1:.4f}")
    print(f"  weighted_f1    : {weighted_f1:.4f}")
    print(f"  macro_precision: {macro_precision:.4f}")
    print(f"  macro_recall   : {macro_recall:.4f}")

    print("\n--- per-class metrics ---")
    print(
        f"  {'class':<12} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>10}"
    )
    for i in range(args.num_labels):
        name = LABEL_NAMES.get(i, str(i))
        print(
            f"  {name:<12} {per_class_p[i]:>10.4f} {per_class_r[i]:>10.4f}"
            f" {per_class_f1[i]:>10.4f} {int(per_class_support[i]):>10}"
        )

    print("\n--- confusion matrix ---")
    print_confusion_matrix(cm, args.num_labels)

    results = {
        "model_dir": str(model_dir),
        "test_path": str(args.test_path),
        "num_samples": len(true_labels),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "per_class": {
            LABEL_NAMES.get(i, str(i)): {
                "precision": float(per_class_p[i]),
                "recall": float(per_class_r[i]),
                "f1": float(per_class_f1[i]),
                "support": int(per_class_support[i]),
            }
            for i in range(args.num_labels)
        },
        "confusion_matrix": cm.tolist(),
    }

    if args.save_results:
        out_path = model_dir / "eval_results.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nresults saved to: {out_path}")


if __name__ == "__main__":
    main()
