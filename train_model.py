# ==========================================
# Document Classifier - Model Training
# ==========================================

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ------------------------------------------
# 1. Load the dataset
# ------------------------------------------

print("Loading dataset...")

train_data = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes")
)

test_data = fetch_20newsgroups(
    subset="test",
    remove=("headers", "footers", "quotes")
)

print("Dataset loaded successfully!")
print("Training documents:", len(train_data.data))
print("Testing documents:", len(test_data.data))

# ------------------------------------------
# 2. Convert text into numerical features
# ------------------------------------------

print("\nConverting documents into TF-IDF features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

X_train = vectorizer.fit_transform(train_data.data)
X_test = vectorizer.transform(test_data.data)

y_train = train_data.target
y_test = test_data.target

print("TF-IDF conversion completed!")
print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)

# ------------------------------------------
# 3. Train Logistic Regression model
# ------------------------------------------

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)

print("Model training completed!")

# ------------------------------------------
# 4. Make predictions
# ------------------------------------------

print("\nMaking predictions...")

predictions = model.predict(X_test)

print("Predictions completed!")

# ------------------------------------------
# 5. Calculate accuracy
# ------------------------------------------

accuracy = accuracy_score(y_test, predictions)

print("\n==========================================")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("==========================================")

# ------------------------------------------
# 6. Classification report
# ------------------------------------------

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=test_data.target_names
    )
)

# ------------------------------------------
# 7. Save the trained model
# ------------------------------------------

print("\nSaving model...")

joblib.dump(model, "models/document_classifier.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
# Save category names as well
joblib.dump(train_data.target_names, "models/categories.pkl")



print("Model saved as: document_classifier.pkl")
print("Vectorizer saved as: tfidf_vectorizer.pkl")
print("Categories saved as: categories.pkl")

print("\n==========================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("==========================================")