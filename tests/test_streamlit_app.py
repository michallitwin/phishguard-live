"""Runs the whole demo page, using small models trained here instead of the downloaded ones."""

import json

import joblib
import numpy as np
import pytest
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from streamlit.testing.v1 import AppTest

from src import config
from src.features.extractor import extract_features

APP_PATH = config.PROJECT_ROOT / "app" / "_streamlit_app.py"
PROFILE = "core6"
PHISHING = ["paypal-verify-login.tk", "secure-paypal-login.tk", "paypal-account-verify.tk"]
LEGIT = ["example.com", "garden.org", "weather.net"]


@pytest.fixture
def app(tmp_path, monkeypatch):
    columns = json.loads(config.FEATURE_PROFILES_PATH.read_text(encoding="utf-8"))[PROFILE]
    domains = PHISHING + LEGIT
    encoder = LabelEncoder()
    y = encoder.fit_transform(["phishing"] * len(PHISHING) + ["legit"] * len(LEGIT))
    structured = np.array([[extract_features(domain)[column] for column in columns] for domain in domains])
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 3))
    combined = np.hstack([structured, vectorizer.fit_transform(domains).toarray()])

    joblib.dump(encoder, tmp_path / "label_encoder.joblib")
    joblib.dump(vectorizer, tmp_path / f"vectorizer_{PROFILE}.joblib")
    for tag, X in {"tfidf": combined, "notfidf": structured}.items():
        model = LogisticRegression(C=100, max_iter=5000).fit(X, y)
        joblib.dump(model, tmp_path / f"xgboost_{PROFILE}_{tag}.joblib")

    def blocked(*args, **kwargs):
        raise requests.ConnectionError("network is blocked in tests")

    monkeypatch.setattr(requests.Session, "request", blocked)
    monkeypatch.setattr(config, "PROFILES_DIR", tmp_path)
    st.cache_resource.clear()
    yield AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    st.cache_resource.clear()


def check(app, domain):
    app.text_input[0].set_value(domain)
    app.button[0].click()
    app.run()
    assert not app.exception
    return app


@pytest.mark.parametrize("use_tfidf", [True, False])
def test_demo_labels_phishing_and_legit_domains(app, use_tfidf):
    app.checkbox[0].set_value(use_tfidf)

    check(app, PHISHING[0])
    assert "PHISHING" in app.error[0].value
    assert not app.success

    check(app, LEGIT[0])
    assert "LEGIT" in app.success[0].value
    assert not app.error


def test_demo_rejects_an_invalid_domain(app):
    check(app, "not_a_domain")

    assert "valid domain" in app.warning[0].value
    assert not app.error
    assert not app.success
