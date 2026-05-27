# %%
from google.colab import drive
drive.mount('/content/drive')


# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

def full_evaluation(y_true, y_pred, labels, model_name):
    print(f"\n--- Placeholder Evaluation for {model_name} ---")
    print(f"Model: {model_name}")
    print(f"Number of samples: {len(y_true)}")
    print(f"Number of classes (expected from labels): {len(labels)}")

    try:
        # Example: calculate accuracy if y_true and y_pred are compatible
        acc = accuracy_score(y_true, y_pred)
        print(f"Accuracy: {acc:.4f}")
    except Exception as e:
        print(f"Could not calculate accuracy (placeholder): {e}")

df = pd.read_csv("/content/drive/My Drive/ResolveNYC_Data/311Request.csv", low_memory=False)
print("Loaded data:", df.shape)
display(df.head())
print("DataFrame Columns:", df.columns.tolist())

cols = ["Problem (formerly Complaint Type)", "Agency", "Problem Detail (formerly Descriptor)"]
df = df[cols].dropna()

df = df.rename(columns={
    "Problem (formerly Complaint Type)": "label",
    "Agency": "agency",
    "Problem Detail (formerly Descriptor)": "text"
})

top_classes = df["label"].value_counts().nlargest(5).index
df = df[df["label"].isin(top_classes)]

print("\nClass distribution:")
print(df["label"].value_counts())

le = LabelEncoder()
df["y"] = le.fit_transform(df["label"])

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["y"]
)

vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(train_df["text"])
X_test = vectorizer.transform(test_df["text"])

y_train = train_df["y"]
y_test = test_df["y"]

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nRunning Evaluation...")

full_evaluation(
    y_true=y_test,
    y_pred=y_pred,
    labels=list(range(len(le.classes_))),
    model_name="Logistic Regression (TF-IDF)"
)

print("\nRunning Baseline...")

most_common = y_train.mode()[0]
baseline_pred = np.full_like(y_test, most_common)

full_evaluation(
    y_true=y_test,
    y_pred=baseline_pred,
    labels=list(range(len(le.classes_))),
    model_name="Baseline (Most Frequent)"
)

# %%
# Example of using the trained Logistic Regression model (TF-IDF)

new_complaint_text = "Loud music playing late at night from apartment above."
X_new = vectorizer.transform([new_complaint_text])

# using the Logistic Regression model
predicted_label_encoded = model.predict(X_new)
predicted_label_text = le.inverse_transform(predicted_label_encoded)

print(f"Input Complaint: '{new_complaint_text}'")
print(f"Predicted Category: **{predicted_label_text[0]}**")


