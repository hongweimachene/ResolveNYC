"""
Multimodal classifier that fuses DistilBERT text with structured tabular features.

The text-only model was stuck around macro-F1 0.59 because a lot of the signal
isn't in the complaint text at all — it's in who filed it (Agency), where (Borough),
what type it is, and when. This model adds a second branch that reads those structured
fields and combines them with the text representation before predicting the class.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from transformers import DistilBertConfig, DistilBertModel, DistilBertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class TabularBranch(nn.Module):
    """
    This is the right side of the model — it handles everything that isn't text.

    It takes:
      - tabular_cat: integer indices for categorical columns (Agency, Borough, etc.)
      - tabular_num: the 6 sin/cos time features (already computed in the CSV)

    And it outputs a single 64-dim vector that we can combine with the text side.
    """

    def __init__(
        self,
        cat_vocab_sizes: dict[str, int],
        num_numeric: int,
        embed_dim: int = 8,
        output_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # each categorical column gets its own small embedding table
        # we use embed_dim=8 because these are low-cardinality features
        # (Borough only has 5 values, Agency has ~10) — no need for large embeddings
        # the column names get cleaned up so they're valid Python identifiers for ModuleDict
        self.embeddings = nn.ModuleDict(
            {
                col.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_"): nn.Embedding(vocab_size, embed_dim)
                for col, vocab_size in cat_vocab_sizes.items()
            }
        )

        # total input size = (number of cat columns × embed_dim) + number of numeric features
        total_cat_dim = len(cat_vocab_sizes) * embed_dim
        input_dim = total_cat_dim + num_numeric

        # small MLP that compresses everything down to 64 dims
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, tabular_cat: Tensor, tabular_num: Tensor) -> Tensor:
        """
        tabular_cat: [batch, num_cat_cols]  — one integer index per categorical column
        tabular_num: [batch, num_numeric]   — sin/cos time features as floats
        returns:     [batch, output_dim=64] — single compressed vector per example
        """
        # look up the embedding for each categorical column separately, then stack them
        embeds = [
            list(self.embeddings.values())[i](tabular_cat[:, i])
            for i in range(tabular_cat.size(1))
        ]
        # concatenate all categorical embeddings into one flat vector
        cat_vec = torch.cat(embeds, dim=-1)  # [batch, num_cat_cols * embed_dim]

        # stick the numeric features on the end
        combined = torch.cat([cat_vec, tabular_num], dim=-1)  # [batch, input_dim]

        # pass through the MLP to get a compact 64-dim representation
        return self.proj(combined)  # [batch, 64]


class MultimodalDistilBertClassifier(DistilBertPreTrainedModel):
    """
    The full model — text branch + tabular branch, fused together.

    We extend DistilBertPreTrainedModel so we get HuggingFace Trainer integration,
    checkpoint saving/loading, and from_pretrained for free. That's the only reason
    we inherit from it instead of plain nn.Module.

    Architecture:

      complaint text
           │
      DistilBERT encoder (frozen or fine-tuned)
           │
       [CLS] token  (768-dim, summarizes the whole sentence)
           │
      Linear(768 → 256) + ReLU + Dropout
           │                                     Agency / Borough / type / time
           │                                              │
           │                                   nn.Embedding per column (8-dim each)
           │                                   + sin/cos time features (6 floats)
           │                                              │
           │                                   Linear(N → 64) + ReLU + Dropout
           │                                              │
           └──────────── concat → [batch, 320] ──────────┘
                                       │
                                LayerNorm(320)    ← this is important, explained below
                                       │
                           Linear(320 → 128) + ReLU + Dropout
                                       │
                           Linear(128 → 4)   ← logits for fast/medium/slow/unresolved

    Why LayerNorm after concat:
    The text projection and tabular projection come out at very different scales.
    Without normalizing first, one branch dominates the fusion head and the other
    basically gets ignored — all that tabular information goes to waste.
    LayerNorm fixes this by standardizing the combined vector before the final MLP.
    We use LayerNorm instead of BatchNorm because LayerNorm normalizes per-sample
    so it works the same at train and eval time, and doesn't break with small batches.
    """

    config_class = DistilBertConfig

    def __init__(
        self,
        config: DistilBertConfig,
        cat_vocab_sizes: dict[
            str, int
        ],  # {column_name: vocab_size} for each categorical
        num_numeric: int = 6,  # how many sin/cos features (3 time features × 2 = 6)
        embed_dim: int = 8,  # embedding size per categorical column
    ) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels

        # text branch — same structure as the text-only DistilBERT model
        self.distilbert = DistilBertModel(config)
        self.text_proj = nn.Sequential(
            nn.Linear(config.dim, 256),  # compress 768 down to 256
            nn.ReLU(),
            nn.Dropout(getattr(config, "seq_classif_dropout", 0.3)),
        )

        # tabular branch — defined above
        self.tabular_branch = TabularBranch(
            cat_vocab_sizes=cat_vocab_sizes,
            num_numeric=num_numeric,
            embed_dim=embed_dim,
        )

        # fusion head — takes the combined 320-dim vector (256 text + 64 tabular)
        fusion_dim = 256 + 64
        self.fusion_norm = nn.LayerNorm(fusion_dim)  # normalize before the MLP sees it
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(getattr(config, "seq_classif_dropout", 0.3)),
            nn.Linear(128, config.num_labels),
        )

        # HuggingFace requires this at the end of __init__ — initializes weights properly
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        tabular_cat: Optional[torch.LongTensor] = None,
        tabular_num: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[Tensor, ...], SequenceClassifierOutput]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # run the complaint text through DistilBERT
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        # grab the [CLS] token — index 0, it summarizes the whole sequence
        # DistilBERT has no pooler so we always take index 0 manually
        last_hidden = outputs.last_hidden_state if return_dict else outputs[0]
        text_vec = self.text_proj(last_hidden[:, 0])  # [batch, 256]

        # run the structured features through the tabular branch
        tab_vec = self.tabular_branch(tabular_cat, tabular_num)  # [batch, 64]

        # combine both branches, normalize, then classify
        fused = torch.cat([text_vec, tab_vec], dim=-1)  # [batch, 320]
        fused = self.fusion_norm(fused)  # normalize so scales match
        logits = self.classifier(fused)  # [batch, num_labels]

        # only compute loss if labels are provided (training/eval, not pure inference)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, self.num_labels), labels.view(-1)
            )

        # return in whatever format HuggingFace Trainer expects
        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
