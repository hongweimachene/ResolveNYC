from __future__ import annotations

import argparse

import pandas as pd
import pytest
import torch
from torch.nn import functional as F
from transformers import EarlyStoppingCallback

from resolve_nyc.models.distilbert.train import (
    MISSING_TEXT_TOKEN,
    build_trainer_callbacks,
    build_training_args,
    compute_class_weights,
    compute_weighted_ordinal_cross_entropy_loss,
    normalize_labels,
    normalize_texts,
    validate_columns,
)


def make_training_namespace(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "output_dir": "models/distilbert_runs/test",
        "epochs": 3.0,
        "batch_size_train": 16,
        "batch_size_eval": 32,
        "gradient_accumulation_steps": 1,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "logging_steps": 50,
        "dataloader_num_workers": 0,
        "group_by_length": False,
        "fp16": False,
        "no_cuda": False,
        "seed": 42,
        "early_stopping_patience": 2,
        "early_stopping_threshold": 0.0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_normalize_texts_replaces_missing_and_empty_values() -> None:
    frame = pd.DataFrame(
        {
            "Problem Detail (formerly Descriptor)": ["No heat", "", None, "  leak  "],
        }
    )

    texts = normalize_texts(frame, "Problem Detail (formerly Descriptor)")

    assert texts == ["No heat", MISSING_TEXT_TOKEN, MISSING_TEXT_TOKEN, "leak"]


def test_normalize_labels_validates_integer_range() -> None:
    frame = pd.DataFrame({"label": [0, 1, 3, 2]})

    labels = normalize_labels(frame, "label", 4)

    assert labels == [0, 1, 3, 2]


def test_normalize_labels_rejects_out_of_range_values() -> None:
    frame = pd.DataFrame({"label": [0, 4]})

    with pytest.raises(ValueError):
        normalize_labels(frame, "label", 4)


def test_compute_class_weights_matches_balanced_case() -> None:
    labels = [0, 1, 2, 3]

    weights = compute_class_weights(labels, 4)

    assert weights.tolist() == [0.25, 0.25, 0.25, 0.25]


def test_compute_class_weights_upweights_rare_unresolved_class() -> None:
    labels = [0] * 26428 + [1] * 26427 + [2] * 26428 + [3] * 417

    weights = compute_class_weights(labels, 4)

    assert weights[3].item() > weights[0].item() * 50
    assert weights[3].item() > weights[1].item() * 50
    assert weights[3].item() > weights[2].item() * 50


def test_ordinal_loss_penalizes_farther_mistakes_more_than_nearby_mistakes() -> None:
    labels = torch.tensor([0], dtype=torch.long)
    close_miss_logits = torch.tensor([[0.0, 4.0, 0.0, 0.0]], dtype=torch.float32)
    far_miss_logits = torch.tensor([[0.0, 0.0, 0.0, 4.0]], dtype=torch.float32)

    close_loss = compute_weighted_ordinal_cross_entropy_loss(
        logits=close_miss_logits,
        labels=labels,
    )
    far_loss = compute_weighted_ordinal_cross_entropy_loss(
        logits=far_miss_logits,
        labels=labels,
    )

    assert far_loss.item() > close_loss.item()


def test_ordinal_loss_weight_zero_matches_weighted_cross_entropy() -> None:
    logits = torch.tensor(
        [[2.0, 0.5, -1.0, -2.0], [0.2, 1.5, 0.1, -0.7]],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 3], dtype=torch.long)
    weights = torch.tensor([0.1, 0.1, 0.1, 0.7], dtype=torch.float32)

    expected = F.cross_entropy(logits, labels, weight=weights)
    actual = compute_weighted_ordinal_cross_entropy_loss(
        logits=logits,
        labels=labels,
        class_weights=weights,
        ordinal_loss_weight=0.0,
    )

    assert torch.isclose(actual, expected)


def test_validate_columns_raises_for_missing_fields() -> None:
    frame = pd.DataFrame({"text": ["a"], "label": [1]})

    with pytest.raises(KeyError):
        validate_columns(frame, "Problem Detail (formerly Descriptor)", "label")


def test_build_training_args_includes_new_efficiency_settings() -> None:
    args = make_training_namespace(
        gradient_accumulation_steps=4,
        dataloader_num_workers=2,
        group_by_length=True,
    )

    training_args = build_training_args(args)

    assert training_args.gradient_accumulation_steps == 4
    assert training_args.dataloader_num_workers == 2
    assert training_args.group_by_length is True


def test_build_trainer_callbacks_returns_early_stopping_when_enabled() -> None:
    callbacks = build_trainer_callbacks(
        make_training_namespace(
            early_stopping_patience=3,
            early_stopping_threshold=0.01,
        )
    )

    assert len(callbacks) == 1
    assert isinstance(callbacks[0], EarlyStoppingCallback)
    assert callbacks[0].early_stopping_patience == 3
    assert callbacks[0].early_stopping_threshold == 0.01


def test_build_trainer_callbacks_allows_disabling_early_stopping() -> None:
    callbacks = build_trainer_callbacks(
        make_training_namespace(early_stopping_patience=0)
    )

    assert callbacks == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("early_stopping_patience", -1),
        ("early_stopping_threshold", -0.1),
        ("gradient_accumulation_steps", 0),
        ("dataloader_num_workers", -1),
    ],
)
def test_build_trainer_callbacks_rejects_invalid_runtime_settings(
    field: str,
    value: int | float,
) -> None:
    with pytest.raises(ValueError):
        build_trainer_callbacks(make_training_namespace(**{field: value}))
