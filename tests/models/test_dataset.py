from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer

from resolve_nyc.models.distilbert.dataset import NYC311Dataset


def build_test_tokenizer(tmp_path) -> DistilBertTokenizer:
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "no",
        "heat",
        "broken",
        "heater",
        "noise",
        "complaint",
        "street",
        "water",
        "leak",
        "issue",
    ]
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text("\n".join(vocab), encoding="utf-8")
    return DistilBertTokenizer(vocab_file=str(vocab_path), do_lower_case=True)


def test_nyc311_dataset_smoke(tmp_path) -> None:
    rows = 100
    tokenizer = build_test_tokenizer(tmp_path)
    dataframe = pd.DataFrame(
        {
            "Problem Detail (formerly Descriptor)": [
                None if idx % 10 == 0 else f"No heat complaint {idx}"
                for idx in range(rows)
            ],
            "hour_created": [idx % 24 for idx in range(rows)],
            "borough_code": [idx % 5 for idx in range(rows)],
            "label": [idx % 4 for idx in range(rows)],
        }
    )

    dataset = NYC311Dataset(
        dataframe=dataframe,
        text_col="Problem Detail (formerly Descriptor)",
        label_col="label",
        tabular_cols=["hour_created", "borough_code"],
        tokenizer=tokenizer,
        max_len=128,
    )

    assert len(dataset) == rows

    sample = dataset[0]
    assert set(sample) == {"input_ids", "attention_mask", "tabular", "label"}
    assert sample["input_ids"].shape == torch.Size([128])
    assert sample["attention_mask"].shape == torch.Size([128])
    assert sample["tabular"].shape == torch.Size([2])
    assert sample["input_ids"].dtype == torch.long
    assert sample["attention_mask"].dtype == torch.long
    assert sample["tabular"].dtype == torch.float32
    assert sample["label"].dtype == torch.long

    batch = next(iter(DataLoader(dataset, batch_size=16, shuffle=False)))
    assert batch["input_ids"].shape == torch.Size([16, 128])
    assert batch["attention_mask"].shape == torch.Size([16, 128])
    assert batch["tabular"].shape == torch.Size([16, 2])
    assert batch["label"].shape == torch.Size([16])
