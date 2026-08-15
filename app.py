import streamlit as st
import pandas as pd
import joblib
import re


# =========================================================
# Load trained model
# =========================================================

@st.cache_resource
def load_models():
    model = joblib.load("models/document_classifier.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    categories = joblib.load("models/categories.pkl")

    return model, vectorizer, categories


model, vectorizer, categories = load_models()


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="AI Document Classifier",
    page_icon="📄",
    layout="wide"
)


# =========================================================
# Header
# =========================================================

st.title("📄 AI Document Classifier")

st.write(
    "Classify documents into one of 20 categories using "
    "TF-IDF feature extraction and Logistic Regression."
)

st.divider()


# =========================================================
# Sidebar
# =========================================================

with st.sidebar:

    st.header("🤖 Model Information")

    st.metric(
        "Test Accuracy",
        "69.01%"
    )

    st.write("**Algorithm:** Logistic Regression")

    st.write("**Feature Extraction:** TF-IDF")

    st.write("**Number of Categories:** 20")

    st.divider()

    st.info(
        "This application predicts the most likely "
        "category based on the text provided."
    )


# =========================================================
# Tabs
# =========================================================

tab1, tab2 = st.tabs(
    ["📝 Single Document", "📊 Batch Classification"]
)


# =========================================================
# TAB 1 — Single document
# =========================================================

with tab1:

    st.subheader("Enter Document")

    document = st.text_area(
        "Paste your document below:",
        height=250,
        placeholder=(
            "Example: The hockey team won the game "
            "after scoring three goals in the final period."
        )
    )

    classify_button = st.button(
        "🔍 Classify Document",
        type="primary"
    )

    if classify_button:

        if not document.strip():

            st.warning(
                "Please enter some document text before "
                "clicking Classify Document."
            )

        else:

            # ---------------------------------------------
            # Document statistics
            # ---------------------------------------------

            word_count = len(
                re.findall(r"\b\w+\b", document)
            )

            character_count = len(document)

            sentence_count = len(
                re.findall(
                    r"[.!?]+",
                    document
                )
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Words",
                    word_count
                )

            with col2:
                st.metric(
                    "Characters",
                    character_count
                )

            with col3:
                st.metric(
                    "Sentences",
                    sentence_count
                )

            st.divider()

            # ---------------------------------------------
            # Transform document
            # ---------------------------------------------

            document_vector = vectorizer.transform(
                [document]
            )

            # ---------------------------------------------
            # Prediction
            # ---------------------------------------------

            prediction = model.predict(
                document_vector
            )[0]

            probabilities = model.predict_proba(
                document_vector
            )[0]

            predicted_category = categories[
                prediction
            ]

            confidence = (
                probabilities[prediction] * 100
            )

            # ---------------------------------------------
            # Main prediction
            # ---------------------------------------------

            st.subheader("Prediction")

            st.success(
                f"📌 Predicted Category: "
                f"**{predicted_category}**"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            st.divider()

            # ---------------------------------------------
            # Top 3 predictions
            # ---------------------------------------------

            st.subheader("Top 3 Predictions")

            top_indices = probabilities.argsort()[
                -3:
            ][::-1]

            top_categories = [
                categories[index]
                for index in top_indices
            ]

            top_probabilities = [
                probabilities[index] * 100
                for index in top_indices
            ]

            probability_df = pd.DataFrame(
                {
                    "Category": top_categories,
                    "Probability (%)": top_probabilities
                }
            )

            st.bar_chart(
                probability_df.set_index(
                    "Category"
                )
            )

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )


# =========================================================
# TAB 2 — Batch classification
# =========================================================

with tab2:

    st.subheader("📊 Batch Document Classification")

    st.write(
        "Upload a CSV file containing a column named "
        "`text`. The application will classify every row."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(
                uploaded_file
            )

            st.write("Preview:")

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            if "text" not in df.columns:

                st.error(
                    "Your CSV must contain a column "
                    "named 'text'."
                )

            else:

                if st.button(
                    "🚀 Classify All Documents"
                ):

                    # Remove missing values
                    text_data = (
                        df["text"]
                        .fillna("")
                        .astype(str)
                    )

                    # Transform all documents
                    vectors = vectorizer.transform(
                        text_data
                    )

                    # Predictions
                    predictions = model.predict(
                        vectors
                    )

                    probabilities = model.predict_proba(
                        vectors
                    )

                    # Add predictions
                    df["predicted_category"] = [
                        categories[p]
                        for p in predictions
                    ]

                    df["confidence"] = [
                        f"{probabilities[i][predictions[i]] * 100:.2f}%"
                        for i in range(len(predictions))
                    ]

                    st.success(
                        f"Successfully classified "
                        f"{len(df)} documents."
                    )

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                    # ---------------------------------
                    # Download results
                    # ---------------------------------

                    csv_output = df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Predictions",
                        data=csv_output,
                        file_name="classified_documents.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(
                f"Unable to process the CSV file: {e}"
            )


# =========================================================
# Footer
# =========================================================

st.divider()

st.caption(
    "Document Classification System | "
    "Python • Scikit-learn • TF-IDF • Streamlit"
)