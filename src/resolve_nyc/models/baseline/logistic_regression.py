from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion(
    y_true, y_pred, labels=None, normalize=False, title="Confusion Matrix"
):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title + (" (Normalized)" if normalize else ""))
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


def full_evaluation(y_true, y_pred, labels=None, model_name="Model"):
    print(f"\n===== {model_name} Evaluation =====")

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    plot_confusion(y_true, y_pred, labels=labels, normalize=False, title=model_name)
    plot_confusion(y_true, y_pred, labels=labels, normalize=True, title=model_name)

    return {"macro_f1": macro_f1}


def train_logistic_regression(train_df, test_df):
    text_col = "complaint_text"
    target_col = "label"

    tfidf = TfidfVectorizer(max_features=5000)

    X_train = tfidf.fit_transform(train_df[text_col].fillna(""))
    X_test = tfidf.transform(test_df[text_col].fillna(""))

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)


    full_evaluation(
        y_true=y_test,
        y_pred=predictions,
        labels=sorted(y_test.unique()),
        model_name="Logistic Regression Baseline",
    )

    return model, predictions, tfidf
