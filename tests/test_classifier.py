import sys
from pathlib import Path

import joblib


# Allow importing/loading files from the project root
ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))


MODEL_PATH = ROOT_DIR / "models" / "document_classifier.pkl"
VECTORIZER_PATH = ROOT_DIR / "models" / "tfidf_vectorizer.pkl"
CATEGORIES_PATH = ROOT_DIR / "models" / "categories.pkl"


def load_components():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    categories = joblib.load(CATEGORIES_PATH)

    return model, vectorizer, categories


def test_model_files_exist():
    assert MODEL_PATH.exists()
    assert VECTORIZER_PATH.exists()
    assert CATEGORIES_PATH.exists()


def test_model_can_make_prediction():
    model, vectorizer, categories = load_components()

    text = (
        "The hockey team scored three goals "
        "and won the game in the final period."
    )

    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]

    assert isinstance(prediction, (int, type(prediction)))
    assert 0 <= int(prediction) < len(categories)


def test_prediction_probability():
    model, vectorizer, categories = load_components()

    text = (
        "The computer processor provides "
        "better performance and faster memory."
    )

    features = vectorizer.transform([text])
    probabilities = model.predict_proba(features)[0]

    assert len(probabilities) == len(categories)
    assert abs(probabilities.sum() - 1.0) < 1e-6


def test_empty_text_does_not_crash():
    model, vectorizer, categories = load_components()

    features = vectorizer.transform([""])

    prediction = model.predict(features)[0]

    assert 0 <= prediction < len(categories)     