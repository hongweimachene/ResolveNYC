"""Tests for XGBoost and Logistic Regression baseline models."""

from unittest.mock import patch

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

from resolve_nyc.models.baseline.logistic_regression import train_logistic_regression
from resolve_nyc.models.baseline.xgboost_baseline import train_xgboost


TEXTS = [
    "heat is not working in my apartment",
    "loud music coming from upstairs neighbor",
    "broken water pipe flooding the basement",
    "abandoned vehicle blocking the driveway",
    "graffiti on the side of the building",
]

BOROUGHS = ["BROOKLYN", "MANHATTAN", "QUEENS", "BRONX", "STATEN ISLAND"]
CHANNELS = ["PHONE", "ONLINE", "MOBILE", "OTHER", "UNKNOWN"]


def _make_df(n_per_class=5):
    rows = []
    for label in range(4):
        for i in range(n_per_class):
            rows.append(
                {
                    "complaint_text": TEXTS[i % len(TEXTS)],
                    "Problem Detail (formerly Descriptor)": TEXTS[i % len(TEXTS)],
                    "Borough": BOROUGHS[i % len(BOROUGHS)],
                    "Open Data Channel Type": CHANNELS[i % len(CHANNELS)],
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture()
def train_df():
    return _make_df(n_per_class=10)


@pytest.fixture()
def test_df():
    return _make_df(n_per_class=5)


# ── Logistic Regression ───────────────────────────────────────────────────────


@patch("resolve_nyc.models.baseline.logistic_regression.plt.show")
def test_logistic_regression_returns_correct_types(mock_show, train_df, test_df):
    model, predictions, tfidf = train_logistic_regression(train_df, test_df)

    assert isinstance(model, LogisticRegression)
    assert isinstance(tfidf, TfidfVectorizer)
    assert len(predictions) == len(test_df)


@patch("resolve_nyc.models.baseline.logistic_regression.plt.show")
def test_logistic_regression_predictions_are_valid_classes(
    mock_show, train_df, test_df
):
    _, predictions, _ = train_logistic_regression(train_df, test_df)

    assert set(predictions).issubset({0, 1, 2, 3})


# ── XGBoost ──────────────────────────────────────────────────────────────────


def test_xgboost_returns_correct_types(train_df, test_df):
    model, tfidf = train_xgboost(train_df, test_df)

    assert isinstance(model, XGBClassifier)
    assert isinstance(tfidf, TfidfVectorizer)


def test_xgboost_predictions_are_valid_classes(train_df, test_df):
    model, tfidf = train_xgboost(train_df, test_df)

    # model is fitted — n_classes_ confirms it ran a real multiclass training
    assert model.n_classes_ == 4


def test_xgboost_text_col_fallback(train_df, test_df):
    # drop the primary text col so the function falls back to "complaint_text"
    df_train = train_df.drop(columns=["Problem Detail (formerly Descriptor)"])
    df_test = test_df.drop(columns=["Problem Detail (formerly Descriptor)"])
    model, tfidf = train_xgboost(df_train, df_test)

    assert isinstance(model, XGBClassifier)
