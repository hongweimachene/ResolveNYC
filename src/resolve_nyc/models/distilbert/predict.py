"""Terminal inference helper for saved ResolveNYC DistilBERT checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from resolve_nyc.models.distilbert.model import ResolveNYCDistilBertClassifier

LABEL_NAMES = {
    0: "fast",
    1: "medium",
    2: "slow",
    3: "unresolved",
}


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for checkpoint-based inference.

    Postconditions:
    - Returns the model path and one or more raw input texts.
    """
    parser = argparse.ArgumentParser(
        description="Run a saved ResolveNYC DistilBERT checkpoint on raw text."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing a saved DistilBERT checkpoint.",
    )
    parser.add_argument(
        "--text",
        action="append",
        required=True,
        help="Raw input text to classify. Repeat --text for multiple examples.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum tokenized sequence length.",
    )
    return parser.parse_args()


def resolve_device() -> torch.device:
    """
    Choose the best available inference device.

    Postconditions:
    - Prefers CUDA, then MPS, then CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_run_metadata(model_dir: Path) -> dict[str, object]:
    """
    Load optional run metadata saved during training.

    Postconditions:
    - Returns parsed metadata when available, otherwise an empty dict.
    """
    run_config_path = model_dir / "run_config.json"
    if not run_config_path.exists():
        return {}
    with run_config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    """
    Load a saved checkpoint and print predictions for raw text inputs.

    Raises:
    - ``FileNotFoundError`` if the checkpoint directory does not exist.
    """
    args = parse_args()
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = ResolveNYCDistilBertClassifier.from_pretrained(model_dir).to(device)
    model.eval()

    encoded = tokenizer(
        args.text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1).cpu()

    metadata = load_run_metadata(model_dir)
    print(f"model_dir: {model_dir}")
    print(f"device: {device}")
    if metadata:
        print(f"ordinal_loss_weight: {metadata.get('ordinal_loss_weight')}")

    for text, probs in zip(args.text, probabilities):
        pred = int(torch.argmax(probs).item())
        payload = {
            "text": text,
            "predicted_label": pred,
            "predicted_name": LABEL_NAMES.get(pred, str(pred)),
            "probabilities": {
                LABEL_NAMES.get(index, str(index)): round(float(prob), 6)
                for index, prob in enumerate(probs.tolist())
            },
        }
        print(json.dumps(payload, ensure_ascii=True))


if __name__ == "__main__":
    main()
