from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


print("=" * 60)
print("DOCUMENT CLASSIFIER - MODEL EVALUATION")
print("=" * 60)


# Load dataset
print("\nLoading dataset...")

train_data = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes")
)

test_data = fetch_20newsgroups(
    subset="test",
    remove=("headers", "footers", "quotes")
)


# TF-IDF
print("Creating TF-IDF features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

X_train = vectorizer.fit_transform(train_data.data)
X_test = vectorizer.transform(test_data.data)

y_train = train_data.target
y_test = test_data.target


# Train Logistic Regression
print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)


# Predictions
print("Generating predictions...")

predictions = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n" + "=" * 60)
print(f"Accuracy: {accuracy * 100:.2f}%")
print("=" * 60)


# Classification report
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=test_data.target_names,
        zero_division=0
    )
)


# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=test_data.target_names
)

fig, ax = plt.subplots(
    figsize=(14, 14)
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    colorbar=False
)

plt.title("Document Classification Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved as:")
print("confusion_matrix.png")