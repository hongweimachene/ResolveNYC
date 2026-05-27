"""
Training script for the multimodal DistilBERT + tabular model.

This builds on Hong Wei's MultimodalNYC311Dataset (issue #50) and the
MultimodalDistilBertClassifier (issue #51) to actually train the model.

Key things this script handles that the text-only training script doesn't:
  - Two separate learning rates (DistilBERT backbone vs tabular branch)
  - --freeze-distilbert flag for a fast sanity-check run
  - Tabular gradient norm logging so we can catch a dead tabular branch early
  - Compatibility with Hong Wei's dataset ("label" key vs HuggingFace's "labels")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    DistilBertConfig,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from resolve_nyc.models.distilbert.train import (
    compute_class_weights,
    compute_metrics,
    compute_weighted_ordinal_cross_entropy_loss,
    normalize_labels,
    validate_columns,
)
from resolve_nyc.models.multimodal.dataset import (
    MultimodalNYC311Dataset,
    save_categorical_vocabs,
)
from resolve_nyc.models.multimodal.model import MultimodalDistilBertClassifier

DEFAULT_ORDINAL_LOSS_WEIGHT = 1.0
DEFAULT_EARLY_STOPPING_PATIENCE = 2
DEFAULT_TEXT_COL = "Problem Detail (formerly Descriptor)"
DEFAULT_LABEL_COL = "Label"

# these are the exact column names in multimodal_train.csv (created by Hong Wei in issue #49)
# categorical ones get embedded, numeric ones are the sin/cos time features
CATEGORICAL_COLS = [
    "Agency",
    "Problem (formerly Complaint Type)",
    "Location Type",
    "Borough",
    "Open Data Channel Type",
]
NUMERIC_COLS = [
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
]


class MultimodalWeightedTrainer(Trainer):
    """
    Custom Trainer that handles three things the default Trainer doesn't:

    1. Class-weighted ordinal loss — same as the text-only model, penalizes
       far-off mistakes more (e.g. predicting fast when truth is slow)

    2. "label" vs "labels" key — Hong Wei's dataset returns "label" (no s)
       but HuggingFace Trainer internally uses "labels" (with s). We handle
       both here so neither dataset nor Trainer needs to change.

    3. Tabular gradient norm — we capture it inside training_step() right
       after backward() and BEFORE optimizer.zero_grad() clears everything.
       The epoch callback reads it from self._last_tabular_grad_norm.
       If this is 0 after epoch 1, the tabular branch isn't getting gradients
       and something is wrong — usually remove_unused_columns=True dropping
       tabular_cat and tabular_num from the batch silently.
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
        self._last_tabular_grad_norm: float = 0.0

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        del num_items_in_batch

        # accept "label" (Hong Wei's key) or "labels" (HuggingFace's key)
        labels = inputs.get("labels", inputs.get("label"))

        # strip the label key before passing to the model — model doesn't expect it
        model_inputs = {k: v for k, v in inputs.items() if k not in ("labels", "label")}
        outputs = model(**model_inputs)
        logits = outputs.logits

        # class-weighted cross-entropy + ordinal penalty — same loss as distilbert/train.py
        loss = compute_weighted_ordinal_cross_entropy_loss(
            logits=logits.view(-1, model.num_labels),
            labels=labels.view(-1),
            class_weights=self.class_weights,
            ordinal_loss_weight=self.ordinal_loss_weight,
        )
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model: nn.Module, inputs: dict, num_items_in_batch=None):
        # run the normal step (forward + backward + gradient clip)
        loss = super().training_step(model, inputs, num_items_in_batch)

        # capture tabular grad norm right here — this is the only window where
        # gradients are available after backward() but before zero_grad() erases them
        total = 0.0
        for p in model.tabular_branch.parameters():
            if p.grad is not None:
                total += p.grad.norm().item()
        self._last_tabular_grad_norm = total

        return loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the multimodal DistilBERT+tabular classifier on NYC 311 data."
    )

    # data
    parser.add_argument(
        "--train-path", type=Path, required=True, help="Path to multimodal_train.csv"
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=None,
        help="Optional separate val CSV — if not given we split from train",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/multimodal_runs/latest"),
        help="Where to save the checkpoint and all artifacts",
    )
    parser.add_argument("--text-col", default=DEFAULT_TEXT_COL)
    parser.add_argument("--label-col", default=DEFAULT_LABEL_COL)

    # model backbone
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
        help="Base DistilBERT checkpoint — 'distilbert-base-uncased' or a HuggingFace hub ID "
        "like 'Mohamedhiba/resolvenyc' to start from our fine-tuned text-only model",
    )
    parser.add_argument("--num-labels", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)

    # training setup
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size-train", type=int, default=16)
    parser.add_argument("--batch-size-eval", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument(
        "--ordinal-loss-weight",
        type=float,
        default=DEFAULT_ORDINAL_LOSS_WEIGHT,
        help="How much to weight the ordinal penalty on top of cross-entropy",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=DEFAULT_EARLY_STOPPING_PATIENCE,
        help="Stop training after this many epochs with no val macro-F1 improvement",
    )
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Mixed precision — recommended on GPU, don't use on MPS",
    )
    parser.add_argument("--no-cuda", action="store_true")

    # multimodal-specific
    parser.add_argument(
        "--freeze-distilbert",
        action="store_true",
        help="Freeze all DistilBERT weights so only the tabular branch + fusion head train. "
        "Run this first as a sanity check — it's fast and tells you if the tabular "
        "features are actually useful before committing to a full fine-tune.",
    )
    parser.add_argument(
        "--tabular-embed-dim",
        type=int,
        default=8,
        help="Embedding dimension per categorical column — 8 is enough for low-cardinality features",
    )
    parser.add_argument(
        "--distilbert-lr",
        type=float,
        default=2e-5,
        help="Learning rate for DistilBERT parameters — keep this small so we don't "
        "destroy the pretrained representations",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=1e-3,
        help="Learning rate for the tabular branch + fusion head — these start from random "
        "so they need a much bigger LR than DistilBERT",
    )
    return parser.parse_args()


def load_frames(
    train_path: Path,
    val_path: Path | None,
    val_fraction: float,
    label_col: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/val dataframes — either from separate files or by splitting train."""
    if not train_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")
    train_df = pd.read_csv(train_path)

    if val_path is not None:
        if not val_path.exists():
            raise FileNotFoundError(f"Validation CSV not found: {val_path}")
        return train_df, pd.read_csv(val_path)

    # no separate val file — split off val_fraction from train, stratified by label
    split_train, split_val = train_test_split(
        train_df,
        test_size=val_fraction,
        random_state=seed,
        stratify=train_df[label_col],
    )
    return split_train.reset_index(drop=True), split_val.reset_index(drop=True)


def build_model(
    args: argparse.Namespace,
    cat_vocab_sizes: dict[str, int],
) -> MultimodalDistilBertClassifier:
    """
    Build the model and load the DistilBERT backbone weights.

    We can't just call DistilBertModel.from_pretrained(our_checkpoint) directly
    because our checkpoints (ResolveNYCDistilBertClassifier) save keys prefixed
    with "distilbert." — e.g. "distilbert.embeddings.word_embeddings.weight".
    But DistilBertModel expects keys WITHOUT that prefix.

    The fix: load the raw state dict, filter to just the "distilbert.*" keys,
    strip the prefix, then load manually.
    """
    config = DistilBertConfig.from_pretrained(
        args.model_name,
        num_labels=args.num_labels,
        seq_classif_dropout=0.3,
    )
    model = MultimodalDistilBertClassifier(
        config=config,
        cat_vocab_sizes=cat_vocab_sizes,
        num_numeric=len(NUMERIC_COLS),
        embed_dim=args.tabular_embed_dim,
    )

    from safetensors.torch import load_file
    from transformers import DistilBertModel

    if args.model_name == "distilbert-base-uncased":
        # base model — keys match directly, standard from_pretrained works fine
        pretrained = DistilBertModel.from_pretrained(args.model_name)
        model.distilbert.load_state_dict(pretrained.state_dict())
        del pretrained
    else:
        # our fine-tuned checkpoint — need to extract and strip the "distilbert." prefix
        local_path = Path(args.model_name)
        if local_path.exists():
            state_file = str(local_path / "model.safetensors")
        else:
            # download from HuggingFace hub
            from huggingface_hub import hf_hub_download

            state_file = hf_hub_download(args.model_name, filename="model.safetensors")

        full_state = load_file(state_file)
        distilbert_state = {
            k[len("distilbert.") :]: v
            for k, v in full_state.items()
            if k.startswith("distilbert.")
        }
        model.distilbert.load_state_dict(distilbert_state, strict=False)
        print(
            f"[backbone] loaded {len(distilbert_state)} distilbert keys from {args.model_name}"
        )

    if args.freeze_distilbert:
        # freeze DistilBERT so only the tabular branch + fusion head train
        # useful for a quick sanity check — if val improves, tabular features help
        for param in model.distilbert.parameters():
            param.requires_grad = False

    return model


def build_optimizer(
    model: MultimodalDistilBertClassifier, args: argparse.Namespace
) -> AdamW:
    """
    Two separate learning rates — this is the whole point of this function.

    DistilBERT has 66M pretrained parameters. The tabular branch has ~10K random ones.
    A single LR will either:
      - destroy DistilBERT's pretrained knowledge (too high), or
      - leave the tabular branch stuck at random weights (too low)

    So we give DistilBERT a tiny LR (2e-5) and the new parts a big LR (1e-3).
    That's 50x difference. The tabular branch learns fast, DistilBERT adapts slowly.
    """
    return AdamW(
        [
            # DistilBERT backbone — small LR, protect pretrained weights
            {"params": model.distilbert.parameters(), "lr": args.distilbert_lr},
            # tabular branch + fusion head — big LR, these start from scratch
            {
                "params": [
                    p for n, p in model.named_parameters() if "distilbert" not in n
                ],
                "lr": args.head_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_df, val_df = load_frames(
        args.train_path, args.val_path, args.val_fraction, args.label_col, args.seed
    )
    validate_columns(train_df, args.text_col, args.label_col)
    validate_columns(val_df, args.text_col, args.label_col)

    # compute class weights from training labels — unresolved is rare so it gets a high weight
    train_labels = normalize_labels(train_df, args.label_col, args.num_labels)
    class_weights = compute_class_weights(train_labels, args.num_labels)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    # build train and val datasets using Hong Wei's MultimodalNYC311Dataset
    # we pass the exact column lists so the dataset knows what to tokenize vs embed vs pass through
    train_dataset = MultimodalNYC311Dataset(
        dataframe=train_df,
        label_col=args.label_col,
        text_col=args.text_col,
        categorical_cols=CATEGORICAL_COLS,
        numeric_cols=NUMERIC_COLS,
        max_len=args.max_length,
    )
    val_dataset = MultimodalNYC311Dataset(
        dataframe=val_df,
        label_col=args.label_col,
        text_col=args.text_col,
        categorical_cols=CATEGORICAL_COLS,
        numeric_cols=NUMERIC_COLS,
        max_len=args.max_length,
    )

    # get the vocab from the TRAINING dataset — never from val or test, that would be leakage
    # the vocab tells us how many unique values each categorical column has (for embedding sizes)
    vocab = train_dataset._get_vocab()
    cat_vocab_sizes = {col: len(v) for col, v in vocab.items()}

    model = build_model(args, cat_vocab_sizes)
    optimizer = build_optimizer(model, args)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size_train,
        per_device_eval_batch_size=args.batch_size_eval,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        load_best_model_at_end=True,  # keep the best checkpoint, not the last one
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        save_total_limit=2,  # only keep 2 checkpoints to save disk space
        dataloader_num_workers=args.dataloader_num_workers,
        fp16=args.fp16,
        no_cuda=args.no_cuda,
        seed=args.seed,
        # this is critical — without it, HuggingFace Trainer silently drops tabular_cat
        # and tabular_num from every batch because they're not "standard" transformer inputs
        remove_unused_columns=False,
    )

    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        )

    tabular_grad_norms: list[float] = []

    trainer = MultimodalWeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        class_weights=class_weights,
        ordinal_loss_weight=args.ordinal_loss_weight,
        optimizers=(
            optimizer,
            None,
        ),  # pass our custom optimizer, let Trainer build the scheduler
    )

    # log the tabular grad norm at the end of each epoch
    # if this is 0 after epoch 1 the tabular branch is dead — stop and debug before continuing
    class GradNormLogger(TrainerCallback):
        def on_epoch_end(self, _args, _state, _control, **kwargs):  # type: ignore[override]
            norm = trainer._last_tabular_grad_norm
            tabular_grad_norms.append(norm)
            print(f"[epoch end] tabular branch grad norm: {norm:.6f}")

    trainer.add_callback(GradNormLogger())
    trainer.train()
    eval_metrics = trainer.evaluate()

    # save everything
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    # categorical_vocabs.json is critical for inference — without it, categories
    # get encoded differently at inference time and the model produces garbage predictions
    save_categorical_vocabs(vocab, str(args.output_dir / "categorical_vocabs.json"))

    # multimodal_config.json lets us rebuild the model architecture at inference time
    # (HuggingFace doesn't know about our custom tabular branch so we store it separately)
    with (args.output_dir / "multimodal_config.json").open("w") as f:
        json.dump(
            {
                "cat_vocab_sizes": cat_vocab_sizes,
                "num_numeric": len(NUMERIC_COLS),
                "embed_dim": args.tabular_embed_dim,
                "num_labels": args.num_labels,
                "categorical_cols": CATEGORICAL_COLS,
                "numeric_cols": NUMERIC_COLS,
            },
            f,
            indent=2,
        )

    # run_config.json records everything about this training run for reproducibility
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "train_path": str(args.train_path),
                "text_col": args.text_col,
                "label_col": args.label_col,
                "model_name": args.model_name,
                "freeze_distilbert": args.freeze_distilbert,
                "distilbert_lr": args.distilbert_lr,
                "head_lr": args.head_lr,
                "ordinal_loss_weight": args.ordinal_loss_weight,
                "class_weights": class_weights.tolist(),
                "tabular_grad_norms_per_epoch": tabular_grad_norms,
                "eval_metrics": eval_metrics,
            },
            f,
            indent=2,
        )

    print("Training complete.")
    print(f"Artifacts saved to: {args.output_dir}")
    print(f"Eval metrics: {eval_metrics}")
    print(f"Tabular grad norms: {tabular_grad_norms}")


if __name__ == "__main__":
    main()
