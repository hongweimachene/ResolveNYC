from __future__ import annotations

import torch
from transformers import DistilBertConfig

from resolve_nyc.models.distilbert.model import ResolveNYCDistilBertClassifier


def test_distilbert_forward_shape_cpu() -> None:
    config = DistilBertConfig(
        vocab_size=100,
        max_position_embeddings=128,
        n_layers=2,
        n_heads=2,
        dim=64,
        hidden_dim=128,
        dropout=0.1,
        attention_dropout=0.1,
        seq_classif_dropout=0.3,
        num_labels=4,
    )
    model = ResolveNYCDistilBertClassifier(config)
    model.eval()

    batch_size = 3
    seq_len = 16
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    labels = torch.tensor([0, 1, 3], dtype=torch.long)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    assert outputs.logits.shape == torch.Size([batch_size, config.num_labels])
    assert outputs.loss is not None
