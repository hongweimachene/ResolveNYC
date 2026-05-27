"""Dataset utilities for DistilBERT-based NYC 311 training."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer, PreTrainedTokenizerBase

DEFAULT_TEXT_COL = "Problem Detail (formerly Descriptor)"
DEFAULT_TOKENIZER_NAME = "distilbert-base-uncased"


class NYC311Dataset(Dataset[dict[str, Tensor]]):
    """Prepare mixed text + tabular rows for the training pipeline."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        label_col: str,
        text_col: str = DEFAULT_TEXT_COL,
        tabular_cols: Sequence[str] | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        tokenizer_name: str = DEFAULT_TOKENIZER_NAME,
        max_len: int = 128,
        missing_text_value: str = "",
    ) -> None:
        """
        Build a dataset that converts processed NYC 311 rows into model-ready tensors.

        Preconditions:
        - ``dataframe`` contains ``text_col``, ``label_col``, and any ``tabular_cols``.
        - ``label_col`` contains integer-encoded class labels with no missing values.
        - ``tabular_cols`` are already numeric or encoded before reaching this class.
        - ``max_len`` is a positive integer.

        Postconditions:
        - Missing text values are replaced before tokenization.
        - Labels are stored as a ``torch.long`` tensor.
        - Tabular features are stored as a ``torch.float32`` tensor.
        - ``len(dataset)`` matches the number of rows in ``dataframe``.

        Raises:
        - ``ValueError`` if ``max_len`` is invalid or labels are not integer-like.
        - ``KeyError`` if required columns are missing.
        - ``TypeError`` if tabular columns are not numeric.
        """
        if max_len <= 0:
            raise ValueError("max_len must be a positive integer.")

        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.text_col = text_col
        self.label_col = label_col
        self.tabular_cols = list(tabular_cols or [])
        self.max_len = max_len
        self.tokenizer = tokenizer or DistilBertTokenizer.from_pretrained(
            tokenizer_name
        )

        self._validate_required_columns()
        self.texts = (
            self.dataframe[self.text_col]
            .fillna(missing_text_value)
            .astype(str)
            .tolist()
        )
        self.labels = self._build_labels()
        self.tabular_data = self._build_tabular_tensor()

    def _validate_required_columns(self) -> None:
        """Ensure the dataframe contains every column required by the dataset."""
        required_columns = [self.text_col, self.label_col, *self.tabular_cols]
        missing_columns = [
            col for col in required_columns if col not in self.dataframe.columns
        ]
        if missing_columns:
            raise KeyError(f"Missing required columns: {missing_columns}")

    def _build_labels(self) -> Tensor:
        """
        Convert the label column into a 1D ``torch.long`` tensor.

        Preconditions:
        - ``self.label_col`` exists.
        - Label values are present and whole-number encoded.

        Postconditions:
        - Returns one integer class label per row.

        Raises:
        - ``ValueError`` if labels are missing or non-integer.
        """
        raw_labels = pd.to_numeric(self.dataframe[self.label_col], errors="coerce")
        if raw_labels.isna().any():
            raise ValueError(
                f"Label column '{self.label_col}' must contain integer-encoded values "
                "with no missing entries."
            )

        if not ((raw_labels % 1) == 0).all():
            raise ValueError(
                f"Label column '{self.label_col}' must contain whole-number class labels."
            )

        return torch.tensor(raw_labels.astype("int64").to_numpy(), dtype=torch.long)

    def _build_tabular_tensor(self) -> Tensor:
        """
        Convert configured tabular columns into a 2D float tensor.

        Preconditions:
        - ``self.tabular_cols`` are present in the dataframe.
        - Tabular columns are already numeric or encoded.

        Postconditions:
        - Returns shape ``[num_rows, num_tabular_cols]`` with dtype ``torch.float32``.
        - Returns a zero-width tensor when no tabular columns are configured.

        Raises:
        - ``TypeError`` if any configured tabular column is non-numeric.
        """
        if not self.tabular_cols:
            return torch.zeros((len(self.dataframe), 0), dtype=torch.float32)

        tabular_frame = self.dataframe.loc[:, self.tabular_cols]
        non_numeric_columns = [
            col
            for col in tabular_frame.columns
            if not pd.api.types.is_numeric_dtype(tabular_frame[col])
        ]
        if non_numeric_columns:
            raise TypeError(
                "Tabular columns must already be numeric or encoded before they reach "
                f"NYC311Dataset. Non-numeric columns: {non_numeric_columns}"
            )

        return torch.tensor(
            tabular_frame.fillna(0.0).to_numpy(dtype="float32"),
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        """Return the number of rows available to the dataset."""
        return len(self.dataframe)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        """
        Return one model-ready example.

        Preconditions:
        - ``idx`` refers to a valid row in the dataset.

        Postconditions:
        - Returns a dict with ``input_ids``, ``attention_mask``, ``tabular``, and ``label``.
        - ``input_ids`` and ``attention_mask`` have shape ``[max_len]``.
        - ``tabular`` has shape ``[num_tabular_cols]``.
        - ``label`` is a scalar ``torch.long`` tensor.

        Raises:
        - ``IndexError`` if ``idx`` is outside the dataset bounds.
        """
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"Index {idx} is out of range for dataset of size {len(self)}."
            )

        encoded = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )

        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "tabular": self.tabular_data[idx],
            "label": self.labels[idx],
        }
