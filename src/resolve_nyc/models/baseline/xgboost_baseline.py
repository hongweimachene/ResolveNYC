from xgboost import XGBClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from scipy.sparse import hstack, csr_matrix
from sklearn.utils.class_weight import compute_sample_weight
import pandas as pd


def train_xgboost(train_df, test_df):
    text_col = "Problem Detail (formerly Descriptor)"
    if text_col not in train_df.columns:
        text_col = "complaint_text"

    target_col = "label"

    tfidf = TfidfVectorizer(max_features=5000)

    X_train_text = tfidf.fit_transform(train_df[text_col].fillna(""))
    X_test_text = tfidf.transform(test_df[text_col].fillna(""))

    tabular_cols = [
        col for col in ["Borough", "Open Data Channel Type"] if col in train_df.columns
    ]

    if tabular_cols:
        train_dummies = pd.get_dummies(train_df[tabular_cols].fillna("unknown")).astype(
            float
        )
        test_dummies = pd.get_dummies(test_df[tabular_cols].fillna("unknown")).astype(
            float
        )
        # align test columns to train — fills unseen categories with 0
        test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0)

        X_train = hstack([csr_matrix(train_dummies.values), X_train_text])
        X_test = hstack([csr_matrix(test_dummies.values), X_test_text])
    else:
        X_train = X_train_text
        X_test = X_test_text

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    weights = compute_sample_weight(class_weight="balanced", y=y_train)

    model = XGBClassifier(
        objective="multi:softmax",
        eval_metric="mlogloss",
        num_class=len(train_df[target_col].unique()),
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
    )

    model.fit(X_train, y_train, sample_weight=weights)

    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))

    return model, tfidf
