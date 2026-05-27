"""CLI foundation for text-only DistilBERT fine-tuning on ResolveNYC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    EvalPrediction,
    Trainer,
    TrainingArguments,
    set_seed,
)

from resolve_nyc.models.distilbert.model import load_pretrained_distilbert_classifier

DEFAULT_TEXT_COL = "Problem Detail (formerly Descriptor)"
DEFAULT_LABEL_COL = "label"
MISSING_TEXT_TOKEN = "[EMPTY]"
DEFAULT_ORDINAL_LOSS_WEIGHT = 1.0
DEFAULT_EARLY_STOPPING_PATIENCE = 2
DEFAULT_EARLY_STOPPING_THRESHOLD = 0.0


class DistilBertTextDataset(Dataset[dict[str, torch.Tensor]]):
    """
    Tokenized text dataset for Hugging Face training.

    Preconditions:
    - ``texts`` and ``labels`` have the same length.
    - ``tokenizer`` is compatible with the target DistilBERT checkpoint.

    Postconditions:
    - ``__getitem__`` returns token ids, attention mask, and integer labels.
    """

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")

        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self, idx: int
    ) -> dict[
        str, torch.Tensor
    ]:  # to make sure that we get input_ids, attention_mask, and the labels.
        item = {
            key: torch.tensor(value[idx], dtype=torch.long)
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    """
    Trainer override that applies class-weighted ordinal-aware loss.

    Preconditions:
    - ``class_weights`` matches the number of model output classes when provided.

    Postconditions:
    - Training loss combines weighted cross-entropy with a cumulative ordinal penalty.
    """

    def __init__(
        self,
        *args: Any,
        class_weights: torch.Tensor | None = None,
        ordinal_loss_weight: float = DEFAULT_ORDINAL_LOSS_WEIGHT,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.ordinal_loss_weight = ordinal_loss_weight

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        del num_items_in_batch
        labels = inputs["labels"]
        model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits

        loss = compute_weighted_ordinal_cross_entropy_loss(
            logits=logits.view(-1, model.config.num_labels),
            labels=labels.view(-1),
            class_weights=self.class_weights,
            ordinal_loss_weight=self.ordinal_loss_weight,
        )

        return (loss, outputs) if return_outputs else loss


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for DistilBERT training setup.

    Preconditions:
    - CLI inputs follow the expected argument names and types.

    Postconditions:
    - Returns a namespace containing the data and training configuration.
    """
    parser = argparse.ArgumentParser(
        description="Prepare and validate ResolveNYC text data for DistilBERT training."
    )
    parser.add_argument(
        "--train-path", type=Path, required=True, help="Path to training CSV."
    )
    parser.add_argument(
        "--val-path", type=Path, default=None, help="Optional validation CSV."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/distilbert_runs/latest")
    )
    parser.add_argument("--text-col", default=DEFAULT_TEXT_COL)
    parser.add_argument("--label-col", default=DEFAULT_LABEL_COL)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--num-labels", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size-train", type=int, default=16)
    parser.add_argument("--batch-size-eval", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument(
        "--group-by-length",
        action="store_true",
        help="Batch together examples with similar token lengths to reduce padding waste.",
    )
    parser.add_argument(
        "--ordinal-loss-weight",
        type=float,
        default=DEFAULT_ORDINAL_LOSS_WEIGHT,
        help="Scale factor for the cumulative ordinal penalty. Set to 0.0 for weighted cross-entropy only.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=DEFAULT_EARLY_STOPPING_PATIENCE,
        help="Stop training after this many evaluations without macro-F1 improvement. Set to 0 to disable.",
    )
    parser.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=DEFAULT_EARLY_STOPPING_THRESHOLD,
        help="Minimum macro-F1 improvement required to reset early stopping patience.",
    )
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fp16", action="store_true", help="Enable fp16 mixed precision."
    )
    parser.add_argument("--no-cuda", action="store_true", help="Force CPU training.")
    return parser.parse_args()


def validate_columns(frame: pd.DataFrame, text_col: str, label_col: str) -> None:
    """
    Ensure the dataframe has the text and label columns needed for training.

    Preconditions:
    - ``frame`` is a loaded dataframe.

    Postconditions:
    - Returns normally only when both columns are present.

    Raises:
    - ``KeyError`` if either column is missing.
    """
    missing = [col for col in [text_col, label_col] if col not in frame.columns]
    if missing:
        raise KeyError(f"Missing required columns in dataframe: {missing}")


def normalize_texts(frame: pd.DataFrame, text_col: str) -> list[str]:
    """
    Replace missing or empty text values with a fallback token.

    Preconditions:
    - ``text_col`` exists in ``frame``.

    Postconditions:
    - Returns one cleaned text string per row.
    """
    text_series = frame[text_col].fillna(MISSING_TEXT_TOKEN).astype(str).str.strip()
    text_series = text_series.replace("", MISSING_TEXT_TOKEN)
    return text_series.tolist()


def normalize_labels(frame: pd.DataFrame, label_col: str, num_labels: int) -> list[int]:
    """
    Convert labels to validated integer class ids.

    Preconditions:
    - ``label_col`` exists in ``frame``.
    - Labels are numeric and intended to be in ``[0, num_labels - 1]``.

    Postconditions:
    - Returns integer labels suitable for training.

    Raises:
    - ``ValueError`` if labels are missing, non-integer, or out of range.
    """
    labels = pd.to_numeric(frame[label_col], errors="coerce")
    if labels.isna().any():
        raise ValueError(
            f"Label column '{label_col}' contains missing or non-numeric values."
        )
    if not ((labels % 1) == 0).all():
        raise ValueError(
            f"Label column '{label_col}' must contain integer class labels."
        )

    labels = labels.astype(int)
    invalid = labels[(labels < 0) | (labels >= num_labels)]
    if not invalid.empty:
        raise ValueError(
            f"Found out-of-range labels in '{label_col}'. Expected [0, {num_labels - 1}]."
        )
    return labels.tolist()


def load_train_val_frames(
    train_path: Path,
    val_path: Path | None,
    val_fraction: float,
    label_col: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load training and validation dataframes.

    Preconditions:
    - ``train_path`` exists.
    - ``val_fraction`` is between 0 and 1 when ``val_path`` is not provided.

    Postconditions:
    - Returns two dataframes: train and validation.

    Raises:
    - ``FileNotFoundError`` for missing CSV files.
    - ``ValueError`` for invalid split configuration.
    """
    if not train_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")

    train_df = pd.read_csv(train_path)
    if val_path is not None:
        if not val_path.exists():
            raise FileNotFoundError(f"Validation CSV not found: {val_path}")
        return train_df, pd.read_csv(val_path)

    if not 0.0 < val_fraction < 1.0:
        raise ValueError(
            "--val-fraction must be between 0 and 1 when --val-path is not provided."
        )

    split_train, split_val = train_test_split(
        train_df,
        test_size=val_fraction,
        random_state=seed,
        stratify=train_df[label_col],
    )
    return split_train.reset_index(drop=True), split_val.reset_index(drop=True)


def compute_class_weights(labels: list[int], num_labels: int) -> torch.Tensor:
    """
    Compute normalized inverse-frequency class weights.

    Preconditions:
    - ``labels`` contains integer class ids in ``[0, num_labels - 1]``.

    Postconditions:
    - Returns one float weight per class.
    """
    counts = np.bincount(np.array(labels, dtype=np.int64), minlength=num_labels)
    weights = np.zeros(num_labels, dtype=np.float32)
    for idx, count in enumerate(counts):
        weights[idx] = 0.0 if count == 0 else 1.0 / float(count)
    nonzero_weight_sum = float(weights.sum())
    if nonzero_weight_sum > 0.0:
        weights = weights / nonzero_weight_sum
    return torch.tensor(weights, dtype=torch.float32)


def compute_weighted_ordinal_cross_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    ordinal_loss_weight: float = DEFAULT_ORDINAL_LOSS_WEIGHT,
) -> torch.Tensor:
    """
    Combine class-weighted cross-entropy with a cumulative ordinal penalty.

    Preconditions:
    - ``logits`` has shape ``[batch_size, num_labels]``.
    - ``labels`` contains integer class ids with shape ``[batch_size]``.

    Postconditions:
    - Returns a scalar loss where farther ordinal mistakes incur larger penalties.
    """
    weights = class_weights.to(logits.device) if class_weights is not None else None
    # The base term still does standard class-weighted multi-class classification.
    cross_entropy = F.cross_entropy(logits, labels, weight=weights)

    num_labels = logits.size(-1)
    # For label k, each threshold j asks "is the true class greater than j?".
    ordinal_targets = (
        labels.unsqueeze(1)
        > torch.arange(num_labels - 1, device=labels.device).unsqueeze(0)
    ).to(logits.dtype)
    # Convert class probabilities into cumulative probabilities P(y > j) for each threshold.
    cumulative_probs = 1.0 - torch.cumsum(torch.softmax(logits, dim=-1), dim=-1)[:, :-1]
    cumulative_probs = cumulative_probs.clamp(min=1e-6, max=1.0 - 1e-6)

    ordinal_terms = F.binary_cross_entropy(
        cumulative_probs,
        ordinal_targets,
        reduction="none",
    )
    per_sample_ordinal = ordinal_terms.mean(dim=1)

    if weights is None:
        ordinal_loss = per_sample_ordinal.mean()
    else:
        # Reuse class weights here so the rare unresolved class also has more influence
        # on the ordinal component, not only on the cross-entropy term.
        sample_weights = weights[labels]
        ordinal_loss = (
            per_sample_ordinal * sample_weights
        ).sum() / sample_weights.sum().clamp_min(1e-12)

    return cross_entropy + (ordinal_loss_weight * ordinal_loss)


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """
    Compute core classification metrics for evaluation.

    Postconditions:
    - Returns accuracy, macro-F1, weighted-F1, macro-precision, and macro-recall.
    """
    predictions = (
        eval_pred.predictions[0]
        if isinstance(eval_pred.predictions, tuple)
        else eval_pred.predictions
    )
    pred_labels = np.argmax(predictions, axis=1)
    labels = eval_pred.label_ids
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels, pred_labels, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(labels, pred_labels, average="weighted", zero_division=0)
    accuracy = accuracy_score(labels, pred_labels)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
    }


def build_training_args(args: argparse.Namespace) -> TrainingArguments:
    """
    Build Hugging Face training arguments from CLI inputs.

    Postconditions:
    - Returns a ``TrainingArguments`` object configured for text classification.
    """
    return TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size_train,
        per_device_eval_batch_size=args.batch_size_eval,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        save_total_limit=2,
        dataloader_num_workers=args.dataloader_num_workers,
        group_by_length=args.group_by_length,
        fp16=args.fp16,
        no_cuda=args.no_cuda,
        seed=args.seed,
    )


def build_trainer_callbacks(args: argparse.Namespace) -> list[EarlyStoppingCallback]:
    """
    Build optional trainer callbacks from CLI inputs.

    Postconditions:
    - Returns an early stopping callback when patience is enabled.

    Raises:
    - ``ValueError`` if callback-related arguments are invalid.
    """
    if args.early_stopping_patience < 0:
        raise ValueError("--early-stopping-patience must be non-negative.")
    if args.early_stopping_threshold < 0.0:
        raise ValueError("--early-stopping-threshold must be non-negative.")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be at least 1.")
    if args.dataloader_num_workers < 0:
        raise ValueError("--dataloader-num-workers must be non-negative.")

    if args.early_stopping_patience == 0:
        return []

    return [
        EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_threshold=args.early_stopping_threshold,
        )
    ]


def main() -> None:
    """
    Train and evaluate the text-only DistilBERT classifier.

    Postconditions:
    - Saves model/tokenizer artifacts and a small run config under ``output_dir``.
    """
    args = parse_args()
    set_seed(args.seed)
    train_df, val_df = load_train_val_frames(
        train_path=args.train_path,
        val_path=args.val_path,
        val_fraction=args.val_fraction,
        label_col=args.label_col,
        seed=args.seed,
    )
    validate_columns(train_df, args.text_col, args.label_col)
    validate_columns(val_df, args.text_col, args.label_col)

    train_texts = normalize_texts(train_df, args.text_col)
    val_texts = normalize_texts(val_df, args.text_col)
    train_labels = normalize_labels(train_df, args.label_col, args.num_labels)
    val_labels = normalize_labels(val_df, args.label_col, args.num_labels)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_dataset = DistilBertTextDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    val_dataset = DistilBertTextDataset(
        texts=val_texts,
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    class_weights = compute_class_weights(train_labels, args.num_labels)
    model = load_pretrained_distilbert_classifier(
        model_name=args.model_name,
        num_labels=args.num_labels,
    )
    training_args = build_training_args(args)
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if args.fp16 else None,
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=build_trainer_callbacks(args),
        class_weights=class_weights,
        ordinal_loss_weight=args.ordinal_loss_weight,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "train_path": str(args.train_path),
                "val_path": str(args.val_path) if args.val_path else None,
                "text_col": args.text_col,
                "label_col": args.label_col,
                "model_name": args.model_name,
                "num_labels": args.num_labels,
                "max_length": args.max_length,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "dataloader_num_workers": args.dataloader_num_workers,
                "group_by_length": args.group_by_length,
                "loss_name": "class_weighted_cross_entropy_plus_cumulative_ordinal",
                "ordinal_loss_weight": args.ordinal_loss_weight,
                "early_stopping_patience": args.early_stopping_patience,
                "early_stopping_threshold": args.early_stopping_threshold,
                "class_weights": class_weights.tolist(),
                "eval_metrics": eval_metrics,
            },
            handle,
            indent=2,
        )

    print("Training complete.")
    print(f"Artifacts saved to: {args.output_dir}")
    print(f"Eval metrics: {eval_metrics}")


if __name__ == "__main__":
    main()
