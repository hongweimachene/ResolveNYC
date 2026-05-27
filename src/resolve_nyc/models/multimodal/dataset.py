'''Dataset util for multimodal model - Hong Wei Chen'''

from __future__ import annotations

import torch
import pandas as pd
from torch import Tensor
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer, PreTrainedTokenizerBase
import json

TEXT_COL = "Problem Detail (formerly Descriptor)"
DEFAULT_TOKENIZER_NAME = "distilbert-base-uncased"

class MultimodalNYC311Dataset(Dataset):

    def __init__(self, 
                 dataframe : pd.DataFrame,
                 label_col : str,
                 text_col : str  = TEXT_COL,
                 categorical_cols : list = [],
                 numeric_cols : list = [],
                 tokenizer: PreTrainedTokenizerBase | None = None,
                 tokenizer_name = DEFAULT_TOKENIZER_NAME, 
                 max_len = 128, 
                 missing_value = ""
    ):
        if max_len <= 0:
            raise ValueError("max_len must be a positive integer.")
        

        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.text_col = text_col
        self.label_col = label_col
        self.categorical_cols = categorical_cols
        self.numeric_cols = numeric_cols 
        self.max_len = max_len
        self.tokenizer = tokenizer or DistilBertTokenizer.from_pretrained(
            tokenizer_name
        )

        self.max_len = max_len
        self.texts = (
            self.dataframe[self.text_col]
            .fillna(missing_value)
            .astype(str)
            .tolist()
        )

        self._validate_required_columns()

        self.labels = self._build_labels()
        self.categories, self.vocab = self._build_categories()
        self.numerics = self._build_numeric_tensor()


    def _validate_required_columns(self) -> None:
        """Ensure the dataframe contains every column required by the dataset."""
        required_columns = [self.text_col, self.label_col, *self.categorical_cols, *self.numeric_cols]
        missing_columns = [
            col for col in required_columns if col not in self.dataframe.columns
        ]
        if missing_columns:
            raise KeyError(f"Missing required columns: {missing_columns}")
        
    def _build_labels(self):
        ''' return a 1D torch.long tensor for the labels '''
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

    def _build_categories(self): 
        '''
        - Takes the data from the categorical cols and builds a vocab
        - Uses vocab to encode the data and return a 2d Tensor
        - Shape is num_rows by num_categories
        
        Preconditions:
        - Assumes ``self.categorical_cols`` is not empty and has the correct categories

        Postconditions:
        - Returns a 2d ``torch.long`` tensor of encoded values
        - Vocab of the categories
        '''
        df_categoricals = self.dataframe[self.categorical_cols]
        cat_series = df_categoricals.stack()
        cat_dicts = cat_series.groupby(level=1).apply(build_categorical_vocab)

        for cat in self.categorical_cols:
            vocab = cat_dicts[cat]
            df_categoricals[cat] = df_categoricals[cat].map(vocab).fillna(0).astype(int)
        
        return torch.tensor(df_categoricals.values, dtype=torch.long), cat_dicts
    
    def _get_vocab(self):
        # Group by 'Agency', 'Problem', etc., and map each group to a dict
        clean_dict={}
        for feature_name, group in self.vocab.groupby(level=0):
            inner_series = group.droplevel(0)
            # only include if the value is not NaN
            inner_dict = {str(label): int(val) for label, val in inner_series.items() if pd.notna(val)}
            clean_dict[str(feature_name)] = inner_dict
        return clean_dict
    
    def _build_numeric_tensor(self) -> Tensor:
        """
        - Convert numeric columns into a 2D float tensor.
        - Shape is num_rows by num_numeric_cols
        - Raises TypeError if any column is non-numeric

        Preconditions:
        - Numeric columns contain numeric data

        Postconditions:
        - Returns float tensor of numeric columns
        """
        if not self.numeric_cols:
            return torch.zeros((len(self.dataframe), 0), dtype=torch.float32)

        numeric_frame = self.dataframe.loc[:, self.numeric_cols]
        non_numeric_columns = [
            col
            for col in numeric_frame.columns
            if not pd.api.types.is_numeric_dtype(numeric_frame[col])
        ]
        if non_numeric_columns:
            raise TypeError(
                "Numeric columns must already be numeric or encoded before they reach "
                f"NYC311Dataset. Non-numeric columns: {non_numeric_columns}"
            )

        return torch.tensor(
            numeric_frame.fillna(0.0).to_numpy(dtype="float32"),
            dtype=torch.float32,
        )
    
    def __len__(self) -> int:
        """Return the number of rows available to the dataset."""
        return len(self.dataframe)
    
    def __getitem__(self, idx: int):
        """
        Return one model-ready example.

        Preconditions:
        - ``idx`` refers to a valid row in the dataset.

        Postconditions:
        - Returns a dict with ``input_ids``, ``attention_mask``, ``tabular_cat``, ``tabular_num``, and ``label``.
        - ``input_ids`` and ``attention_mask`` have shape ``[max_len]``.
        - ``tabular_cat`` has shape ``[num_category_cols]``.
        - ``tabular_num`` has shape ``[num_numeric_cols]``.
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

        # tokenize problem detail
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
            "tabular_cat": self.categories[idx],
            "tabular_num": self.numerics[idx],
            "label": self.labels[idx],
        }

def build_categorical_vocab(series: pd.Series) -> dict[str, int]:
    '''
    Expects a series (column data) and builds a vocab for it, reserving index 0 as unknown

    Precondition:
    - Accepts a ``pd.Series``, a column of data

    Postcondition:
    - Returns a dict as an encoded vocab for the column
    '''
    unique_vals = sorted(series.dropna().unique())
    return {"<UNK>": 0, **{v: i + 1 for i, v in enumerate(unique_vals)}}

def encode_categorical(value, vocab: dict) -> int:
    return vocab.get(value, 0)
    
def save_categorical_vocabs(vocabs, path):
    '''
    Save vocab to JSON file
    '''
    vocab_dict = vocabs
    with open(path, 'w') as f:
        json.dump(vocab_dict, f, indent=4)
    print(f"Vocabularies successfully saved to {path}")

def load_categorical_vocabs(path):
    '''
    loads categorical vocab
    '''
    loaded_dict={}
    with open(path, 'r') as f:
        loaded_dict = json.load(f)
    # can also return pd.Series(loaded_dict)
    return loaded_dict
        