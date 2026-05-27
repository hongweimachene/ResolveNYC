"""DistilBERT model definitions for ResolveNYC classification."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from torch import nn
from transformers import DistilBertConfig, DistilBertModel, DistilBertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class ResolveNYCDistilBertClassifier(DistilBertPreTrainedModel):
    """
    DistilBERT classifier with the proposal head:
    [CLS] -> Linear(768, 256) -> ReLU -> Dropout(0.3) -> Linear(256, num_labels)
    """

    config_class = DistilBertConfig

    def __init__(self, config: DistilBertConfig) -> None:
        """
        Build the custom DistilBERT classifier.

        Preconditions:
        - ``config`` is a valid ``DistilBertConfig``.
        - ``config.num_labels`` is the number of output classes.

        Postconditions:
        - The encoder and classification head are initialized.
        - The model is ready for a forward pass on tokenized text inputs.
        """
        super().__init__(config)
        self.num_labels = config.num_labels
        self.distilbert = DistilBertModel(config)
        self.pre_classifier = nn.Linear(config.dim, 256)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(getattr(config, "seq_classif_dropout", 0.3))
        self.classifier = nn.Linear(256, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor, ...], SequenceClassifierOutput]:
        """
        Run a forward pass for sequence classification.

        Preconditions:
        - ``input_ids`` and ``attention_mask`` follow the DistilBERT input contract.
        - ``labels`` are integer class ids when provided.

        Postconditions:
        - Returns logits with shape ``[batch_size, num_labels]``.
        - Returns cross-entropy loss when ``labels`` are provided.
        """
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        # DistilBERT has no pooled output, so we classify from the first token state.
        last_hidden_state = outputs.last_hidden_state if return_dict else outputs[0]
        cls_state = last_hidden_state[:, 0]
        pooled = self.pre_classifier(cls_state)
        pooled = self.activation(pooled)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def load_pretrained_distilbert_classifier(
    model_name: str = "distilbert-base-uncased",
    num_labels: int = 4,
) -> ResolveNYCDistilBertClassifier:
    """
    Load the custom classifier with pretrained DistilBERT backbone weights.

    Preconditions:
    - ``model_name`` points to a valid pretrained DistilBERT checkpoint.

    Postconditions:
    - Returns a classifier with pretrained encoder weights and a fresh task head.
    """
    config = DistilBertConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        seq_classif_dropout=0.3,
    )
    return ResolveNYCDistilBertClassifier.from_pretrained(model_name, config=config)
