import streamlit as st
import joblib

# ---------------------------------------
# Load trained model and supporting files
# ---------------------------------------

model = joblib.load("document_classifier.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
categories = joblib.load("categories.pkl")


# ---------------------------------------
# Page configuration
# ---------------------------------------

st.set_page_config(
    page_title="Document Classifier",
    page_icon="📄",
    layout="centered"
)


# ---------------------------------------
# Title
# ---------------------------------------

st.title("📄 Document Classifier")
st.write(
    "Enter a document below and the machine learning model "
    "will predict its category."
)


# ---------------------------------------
# Text input
# ---------------------------------------

document = st.text_area(
    "Enter your document:",
    height=250,
    placeholder="Paste your document text here..."
)


# ---------------------------------------
# Classification
# ---------------------------------------

if st.button("Classify Document"):

    if document.strip() == "":
        st.warning("Please enter some document text.")

    else:
        # Convert text into TF-IDF features
        document_vector = vectorizer.transform([document])

        # Predict category
        prediction = model.predict(document_vector)[0]

        # Get probability scores
        probabilities = model.predict_proba(document_vector)[0]

        predicted_category = categories[prediction]
        confidence = probabilities[prediction] * 100

        # Display result
        st.success(
            f"Predicted Category: {predicted_category}"
        )

        st.info(
            f"Confidence: {confidence:.2f}%"
        )

        # Show top 3 predictions
        top_indices = probabilities.argsort()[-3:][::-1]

        st.subheader("Top Predictions")

        for index in top_indices:
            st.write(
                f"**{categories[index]}** — "
                f"{probabilities[index] * 100:.2f}%"
            )