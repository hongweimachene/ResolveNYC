"""Single-example inference for a saved MultimodalDistilBERT + tabular checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import resolve_nyc.models.multimodal.dataset as multimodal_dataset 
from resolve_nyc.models.multimodal.model import MultimodalDistilBertClassifier

LABEL_NAMES = {0: "fast", 1: "medium", 2: "slow", 3: "unresolved"}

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


# ---------------------------------------------------------------------------
# CMD Title 1: Parse CLI arguments
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one example through a saved multimodal DistilBERT + tabular checkpoint."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing weights, multimodal_config.json, categorical_vocabs.json.",
    )
    parser.add_argument("--text", required=True, help="Complaint description text.")
    parser.add_argument("--agency", required=True, help="Agency e.g. HPD, NYPD, DOT.")
    parser.add_argument("--borough", required=True, help="Borough e.g. BRONX, BROOKLYN.")
    parser.add_argument(
        "--complaint-type",
        dest="complaint_type",
        required=True,
        help="Problem (formerly Complaint Type) value.",
    )
    parser.add_argument(
        "--channel", required=True, help="Open Data Channel Type e.g. PHONE."
    )
    parser.add_argument(
        "--location-type", dest="location_type", required=True, help="Location Type value."
    )
    parser.add_argument(
        "--created-date",
        required=True,
        help="Timestamp for time features e.g. 2025-01-15 08:30:00",
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON output to a file.",
    )
    return parser.parse_args()


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_checkpoint_dir(raw: Path) -> Path:
    d = raw.expanduser().resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"Not a directory: {d}")
    has_weights = (d / "model.safetensors").is_file() or (d / "pytorch_model.bin").is_file()
    if not has_weights:
        raise FileNotFoundError(f"Missing model weights in {d}.")
    if not (d / "multimodal_config.json").is_file():
        raise FileNotFoundError(f"Missing multimodal_config.json in {d}")
    if not (d / "categorical_vocabs.json").is_file():
        raise FileNotFoundError(f"Missing categorical_vocabs.json in {d}")
    return d


def _parse_created_date(raw: str) -> datetime:
    raw = raw.strip()
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue

    raise ValueError(f"Could not parse --created-date {raw!r}. Use e.g. 2025-01-15 08:30:00")


def _compute_time_features(dt: datetime) -> dict[str, float]:
    hour = dt.hour
    dow = dt.weekday()
    month = dt.month
    return {
        "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
        "day_of_week_sin": float(np.sin(2 * np.pi * dow / 7.0)),
        "day_of_week_cos": float(np.cos(2 * np.pi * dow / 7.0)),
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
    }


def _build_inference_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    dt = _parse_created_date(args.created_date)
    time_features = _compute_time_features(dt)

    row: dict[str, object] = {
        multimodal_dataset.TEXT_COL: " ".join(str(args.text).split()),
        "Agency": str(args.agency).strip(),
        "Problem (formerly Complaint Type)": str(args.complaint_type).strip(),
        "Location Type": str(args.location_type).strip(),
        "Borough": str(args.borough).strip(),
        "Open Data Channel Type": str(args.channel).strip(),
        "Label": 0,
        **time_features,
    }
    return pd.DataFrame([row])


def _load_tokenizer(model_dir: Path):
    try:
        return AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    except (OSError, ValueError):
        return AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)


def _build_text_and_numeric_inputs(
    infer_df: pd.DataFrame,
    tokenizer,
    max_length: int,
    numeric_cols: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build text and numeric tensors directly, without dataset_obj[0]."""
    text_value = str(infer_df.iloc[0][multimodal_dataset.TEXT_COL])
    encoded = tokenizer(
        text_value,
        add_special_tokens=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    numeric_values = infer_df.loc[0, numeric_cols].to_numpy(dtype="float32")
    tabular_num = torch.tensor(numeric_values, dtype=torch.float32).unsqueeze(0).to(device)
    return input_ids, attention_mask, tabular_num


# encode the categorical inputs with the checkpoint vocab
def _encode_categorical_inputs(
    infer_df: pd.DataFrame,
    categorical_vocabs: dict[str, dict[str, int]],
    cat_cols: list[str],
) -> list[int]:
    """
    Encode one-row categorical inputs with checkpoint vocab.
    Unknown values are mapped to UNK index 0.
    """
    missing_vocab_cols = [col for col in cat_cols if col not in categorical_vocabs]
    if missing_vocab_cols:
        raise KeyError(
            "Missing vocab for categorical columns in categorical_vocabs.json: "
            f"{missing_vocab_cols}"
        )

    return [
        multimodal_dataset.encode_categorical(
            infer_df.iloc[0][col], categorical_vocabs.get(col, {"<UNK>": 0})
        )
        for col in cat_cols
    ]


def main() -> None:
    # -----------------------------------------------------------------------
    # CMD Title 2: Validate checkpoint path and load multimodal config
    # -----------------------------------------------------------------------
    args = parse_args()
    ckpt_dir = resolve_checkpoint_dir(args.model_dir)

    with (ckpt_dir / "multimodal_config.json").open(encoding="utf-8") as f:
        mm_cfg: dict[str, Any] = json.load(f)

    # -----------------------------------------------------------------------
    # CMD Title 3: Load categorical_vocabs.json for consistent UNK-safe encoding
    # -----------------------------------------------------------------------
    categorical_vocabs = multimodal_dataset.load_categorical_vocabs(
        str(ckpt_dir / "categorical_vocabs.json")
    )

    cat_cols: list[str] = list(mm_cfg.get("categorical_cols", CATEGORICAL_COLS))
    cat_vocab_sizes: dict[str, int] = {
        col: int(mm_cfg["cat_vocab_sizes"][col]) for col in cat_cols
    }
    numeric_cols: list[str] = list(mm_cfg.get("numeric_cols", NUMERIC_COLS))
    num_numeric = int(mm_cfg.get("num_numeric", len(numeric_cols)))
    embed_dim = int(mm_cfg["embed_dim"])

    # -----------------------------------------------------------------------
    # CMD Title 4: Load MultimodalDistilBertClassifier from --model-dir
    # -----------------------------------------------------------------------
    device = resolve_device()
    tokenizer = _load_tokenizer(ckpt_dir)
    model = MultimodalDistilBertClassifier.from_pretrained(
        str(ckpt_dir),
        cat_vocab_sizes=cat_vocab_sizes,
        num_numeric=num_numeric,
        embed_dim=embed_dim,
    ).to(device)
    model.eval()

    # -----------------------------------------------------------------------
    # CMD Title 5: Parse --created-date and compute 6 sin/cos time features
    # -----------------------------------------------------------------------
    infer_df = _build_inference_dataframe(args)

    # -----------------------------------------------------------------------
    # CMD Title 8: Encode categorical inputs with loaded vocab (unknown -> 0)
    # -----------------------------------------------------------------------
    cat_indices = _encode_categorical_inputs(
        infer_df=infer_df,
        categorical_vocabs=categorical_vocabs,
        cat_cols=cat_cols,
    )

    input_ids, attention_mask, tabular_num = _build_text_and_numeric_inputs(
        infer_df=infer_df,
        tokenizer=tokenizer,
        max_length=args.max_length,
        numeric_cols=numeric_cols,
        device=device,
    )
    tabular_cat = torch.tensor(cat_indices, dtype=torch.long).unsqueeze(0).to(device)

    # -----------------------------------------------------------------------
    # CMD Title 9: Run inference and print probabilities for all 4 classes
    # -----------------------------------------------------------------------
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tabular_cat=tabular_cat,
            tabular_num=tabular_num,
        )
        probs = torch.softmax(outputs.logits, dim=-1).cpu()[0]

    pred = int(torch.argmax(probs).item())
    payload = {
        "predicted_class": pred,
        "predicted_label": LABEL_NAMES.get(pred, str(pred)),
        "probabilities": {LABEL_NAMES[i]: round(float(probs[i].item()), 6) for i in range(4)},
    }
    output_text = json.dumps(payload, ensure_ascii=True, indent=2)
    print(output_text)

    if args.output_json is not None:
        out_path = args.output_json.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text + "\n", encoding="utf-8")
        print(f"wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()