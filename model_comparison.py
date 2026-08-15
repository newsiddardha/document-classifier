from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


print("=" * 60)
print("DOCUMENT CLASSIFIER - MODEL COMPARISON")
print("=" * 60)


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

print("\nLoading dataset...")

train_data = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes")
)

test_data = fetch_20newsgroups(
    subset="test",
    remove=("headers", "footers", "quotes")
)

print("Training documents:", len(train_data.data))
print("Testing documents:", len(test_data.data))


# --------------------------------------------------
# 2. TF-IDF feature extraction
# --------------------------------------------------

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

X_train = vectorizer.fit_transform(train_data.data)
X_test = vectorizer.transform(test_data.data)

y_train = train_data.target
y_test = test_data.target

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)


# --------------------------------------------------
# 3. Define models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Naive Bayes": MultinomialNB(),

    "Linear SVM": LinearSVC(
        max_iter=5000
    )
}


# --------------------------------------------------
# 4. Train and evaluate
# --------------------------------------------------

results = []

for name, model in models.items():

    print("\n" + "-" * 50)
    print(f"Training: {name}")
    print("-" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")


# --------------------------------------------------
# 5. Display comparison
# --------------------------------------------------

print("\n")
print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

print(
    f"{'Model':<25}"
    f"{'Accuracy':<15}"
    f"{'Precision':<15}"
    f"{'Recall':<15}"
    f"{'F1 Score':<15}"
)

print("-" * 80)

for result in results:

    print(
        f"{result['Model']:<25}"
        f"{result['Accuracy'] * 100:<15.2f}"
        f"{result['Precision'] * 100:<15.2f}"
        f"{result['Recall'] * 100:<15.2f}"
        f"{result['F1 Score'] * 100:<15.2f}"
    )


# --------------------------------------------------
# 6. Find best model
# --------------------------------------------------

best_model = max(
    results,
    key=lambda x: x["F1 Score"]
)

print("\n")
print("=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Model:", best_model["Model"])
print(f"Accuracy: {best_model['Accuracy'] * 100:.2f}%")
print(f"F1 Score: {best_model['F1 Score'] * 100:.2f}%")