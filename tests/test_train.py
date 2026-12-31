"""Runs the training pipeline on a small made-up dataset. Everything is saved to a temporary folder."""

import json

import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.features.build_dataset import build_labeled_rows
from src.ml import train
from src.ml.predict import score_domain

BRANDS = ["paypal", "amazon", "netflix", "microsoft", "apple"]
WORDS = ["garden", "weather", "museum", "bakery", "cycling"]
PHISHING = [f"{brand}-verify-login{i}.tk" for brand in BRANDS for i in range(5)]
LEGIT = [f"{word}{suffix}.org" for word in WORDS for suffix in ["", "club", "news", "shop", "world"]]


class RecordingVectorizer(TfidfVectorizer):
    """Remembers which domains it was fitted on and which it only transformed."""

    fitted: list[str] = []
    transformed: list[str] = []

    def fit_transform(self, raw_documents, y=None):
        type(self).fitted = list(raw_documents)
        return super().fit_transform(raw_documents, y)

    def transform(self, raw_documents):
        type(self).transformed = list(raw_documents)
        return super().transform(raw_documents)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    # Two fast models and tiny grids: the test checks the pipeline, not the model quality.
    monkeypatch.setattr(
        train,
        "get_candidate_models",
        lambda: {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=0),
        },
    )
    monkeypatch.setattr(
        train, "PARAM_GRIDS", {"Logistic Regression": {"C": [1.0]}, "Decision Tree": {"max_depth": [3]}}
    )

    dataset_path = tmp_path / "dataset.csv"
    rows = build_labeled_rows(PHISHING, "phishing") + build_labeled_rows(LEGIT, "legit")
    pd.DataFrame(rows).to_csv(dataset_path, index=False)
    return {
        "dataset_path": dataset_path,
        "model_path": tmp_path / "model.joblib",
        "encoder_path": tmp_path / "encoder.joblib",
        "metrics_path": tmp_path / "metrics.json",
        "vectorizer_path": tmp_path / "vectorizer.joblib",
    }


def test_trained_model_can_be_loaded_and_used(paths):
    train.run_pipeline(**paths)

    model = joblib.load(paths["model_path"])
    encoder = joblib.load(paths["encoder_path"])
    vectorizer = joblib.load(paths["vectorizer_path"])
    assert score_domain("paypal-verify-login9.tk", model, encoder, vectorizer)["prediction"] == "phishing"
    assert score_domain("bakery.org", model, encoder, vectorizer)["prediction"] == "legit"

    metrics = json.loads(paths["metrics_path"].read_text(encoding="utf-8"))
    assert metrics["model_name"] in {"Logistic Regression", "Decision Tree"}
    assert 0 <= metrics["f1_phishing"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_vectorizer_is_fitted_on_training_domains_only(paths, monkeypatch):
    monkeypatch.setattr(train, "TfidfVectorizer", RecordingVectorizer)

    train.run_pipeline(**paths)

    fitted, transformed = set(RecordingVectorizer.fitted), set(RecordingVectorizer.transformed)
    assert len(fitted) == 40
    assert len(transformed) == 10
    assert fitted.isdisjoint(transformed)
    assert fitted | transformed == set(PHISHING + LEGIT)
