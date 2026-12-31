"""Web interface for checking domains for phishing indicators.
Dynamically loads models from models/profiles/ and feature profiles from config/.
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FEATURE_PROFILES_PATH as PROFILES_CONFIG
from src.config import MODEL_CONFIG, PROFILE_MODELS_URL, PROFILES_DIR
from src.features.extractor import DomainFeatureExtractor, normalize_domain

st.set_page_config(page_title="PhishGuard Live", page_icon="🛡️")
st.title("🛡️ PhishGuard Live")
st.caption("Phishing domain detection based on domain structure")


# Same decision threshold as the API, so both label a score the same way.
PHISHING_THRESHOLD = MODEL_CONFIG["phishing_threshold"]

MODEL_OPTIONS = {
    "XGBoost": "xgboost",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
}


@st.cache_resource
def ensure_profile_models() -> None:
    """Download the 18 demo models from the GitHub Release once, if they are missing locally."""
    if (PROFILES_DIR / "label_encoder.joblib").exists():
        return
    with st.spinner("Downloading demo models (first start only)..."):
        response = requests.get(PROFILE_MODELS_URL, timeout=60)
        response.raise_for_status()
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(PROFILES_DIR)


@st.cache_resource
def load_base_assets():
    """Loads profile definitions and label encoder (cached, read once)."""
    profiles = json.loads(PROFILES_CONFIG.read_text(encoding="utf-8"))
    le = joblib.load(PROFILES_DIR / "label_encoder.joblib")
    return profiles, le


@st.cache_resource
def load_model(model_slug: str, profile_name: str, tfidf_tag: str):
    """Loads one model: {model}_{profile}_{tfidf|notfidf}.joblib."""
    model_path = PROFILES_DIR / f"{model_slug}_{profile_name}_{tfidf_tag}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Cannot find model: {model_path.name}")
    return joblib.load(model_path)


@st.cache_resource
def load_vectorizer(profile_name: str):
    """Load the TF-IDF vectorizer fitted on the training data only; here it is used with transform(), never fit(), to avoid data leakage."""
    return joblib.load(PROFILES_DIR / f"vectorizer_{profile_name}.joblib")


ensure_profile_models()
profiles, le = load_base_assets()
extractor = DomainFeatureExtractor()
phishing_idx = list(le.classes_).index("phishing")

col1, col2, col3 = st.columns(3)
with col1:
    selected_model_label = st.selectbox("Pick Model", list(MODEL_OPTIONS.keys()))
with col2:
    selected_profile = st.selectbox("Feature Profile", list(profiles.keys()))
with col3:
    use_tfidf = st.checkbox("Use TF-IDF", value=True)

tfidf_tag = "tfidf" if use_tfidf else "notfidf"
model_slug = MODEL_OPTIONS[selected_model_label]
feature_cols = profiles[selected_profile]
model = load_model(model_slug, selected_profile, tfidf_tag)

domain = normalize_domain(st.text_input("Enter a domain to check", placeholder="e.g. paypal-verify-login.tk"))

if st.button("Check", type="primary") and domain:
    if not extractor.is_valid_domain(domain):
        st.warning("⚠️ Please enter a valid domain (e.g. example.com)")
    else:
        all_features = extractor.extract(domain)
        structured = np.array([[all_features[col] for col in feature_cols]])

        if use_tfidf:
            vectorizer = load_vectorizer(selected_profile)
            tfidf_vec = vectorizer.transform([domain]).toarray()
            X = np.hstack([structured, tfidf_vec])
        else:
            X = structured

        proba = model.predict_proba(X)[0][phishing_idx]

        if proba >= PHISHING_THRESHOLD:
            st.error(f"⚠️ PHISHING — probability: {proba:.1%}")
        else:
            st.success(f"✅ LEGIT — phishing probability: {proba:.1%}")

        st.progress(float(proba))
        st.caption(
            f"Engine: **{selected_model_label}** | Profile: **{selected_profile}** ({len(feature_cols)} features) | "
            f"Features: `{', '.join(feature_cols)}`"
        )

st.divider()
st.caption(
    f"Active Model: {selected_model_label} · Profile: {selected_profile} · TF-IDF: {'on' if use_tfidf else 'off'} · Data: OpenPhish + Tranco Top 1M"
)
