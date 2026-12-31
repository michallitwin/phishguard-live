<div align="center">

# 🛡️ PhishGuard Live

**Phishing-domain detection trained on snapshots of live public feeds, served through a REST API.**
A trained classifier with a full ML lifecycle, not an LLM wrapper.

![CI Pipeline](https://github.com/michallitwin/phishguard-live/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://phishguard-live.streamlit.app/)

</div>

## 📊 Results

| Metric | Value |
|---|---|
| ROC-AUC | **0.94** |
| F1 (phishing, threshold 0.25) | **0.79** |
| Manual regression test (19 domains) | **95% (18/19)** |
| Production model | XGBoost, 106 features |

Decision threshold is **0.25, not 0.5**: missing a phishing domain costs more than a false alarm.
Full EDA, PCA and DBSCAN analysis: [`notebooks/eda.ipynb`](notebooks/eda.ipynb)

## 🧩 How it works

```mermaid
flowchart LR
    A[OpenPhish<br/>phishing feed] --> C[Feature extraction<br/>6 structural + 100 TF-IDF]
    B[Tranco<br/>legit top sites] --> C
    C --> D[Model selection<br/>6 baselines + GridSearchCV]
    D --> E[(Production model)]
    E --> F[FastAPI<br/>/api/score]
    C --> G[18 exploratory models]
    G --> H[Streamlit comparison demo]
```

- **REST API**: one benchmarked production model, fixed threshold.
- **Streamlit**: 3 architectures × 3 feature profiles × with/without TF-IDF (18 variants) compared side by side. Not used by the API. Uses the same 0.25 threshold as the API.
- **Features (106)**: length, digits, hyphens, brand similarity, suspicious TLD, phishing keywords + 100 character n-grams (TF-IDF).

## 🖥️ Live demo

**Try it in your browser: [phishguard-live.streamlit.app](https://phishguard-live.streamlit.app/)** (no install needed; the app may take a few seconds to wake up).

![Streamlit demo](docs/streamlit-demo.png)

*Streamlit app: pick a model architecture, feature profile and TF-IDF on/off, then score any domain.*


## 🚀 Quick start

The trained production model is included in the repo, so the API runs right away:

```bash
docker compose up --build        # API docs: http://localhost:8000/docs
```

Retrain from fresh data (optional):

```bash
uv sync
uv run app/_build_dataset.py     # pulls live OpenPhish + Tranco data
uv run app/_train_models.py      # benchmarks, tunes and saves the production model
```

Streamlit demo (the 18 models are not stored in the repo; the app downloads them from the GitHub Release on first start):
```bash
uv run streamlit run app/_streamlit_app.py
```

Retrain the 18 demo models yourself (optional, needs the dataset from the retraining step above):
```bash
uv run app/_train_profiles.py
```

Collect a history of OpenPhish URLs (optional, not used for training yet):
```bash
uv run app/_collect_openphish.py
```
Each run adds URLs not seen before to `data/raw/openphish_domains.csv` (`url, domain, first_seen, source`). URLs without a valid domain are kept with an empty `domain`. If the download fails, the script exits with code 1 and leaves the history unchanged. The file is git-ignored because the [OpenPhish terms](https://openphish.com/terms.html) do not allow redistributing the feed.

In practice this runs on GitHub Actions: a workflow in a separate private repo checks out this code from `main` twice a day (07:17 and 19:17 UTC, or on demand) and commits new URLs there. The collected data is never stored in this repo. A failed download fails the workflow before the commit, so the history stays unchanged.

## 🔌 API usage

```bash
curl -X POST http://localhost:8000/api/score \
  -H "Content-Type: application/json" \
  -d '{"domain": "paypal-verify-login.tk"}'
```
```json
{"domain": "paypal-verify-login.tk", "prediction": "phishing", "phishing_probability": 0.75}
```

## 🔧 Engineering decisions

| Problem found | Fix | Outcome |
|---|---|---|
| **Shortcut learning**: model relied 66% on domain length alone | Expanded keyword/TLD config (crypto terms, free-hosting platforms) | TLD and keywords now contribute; in the current model (with TF-IDF) length is about 6% of feature importance |
| **Data artifact**: many phishing domains had a stray `www.` prefix, legit almost none, which inflated TF-IDF results | Stripped when the OpenPhish feed is loaded, and from every domain sent to the API or the demo | The model can no longer use the prefix as a shortcut |
| **False positive on a benign domain**: a Random Forest demo variant scored `google.com` as 63% phishing | Regularization added to the search grids: `max_features` (Random Forest, Gradient Boosting), `subsample` (Gradient Boosting), `reg_alpha`/`reg_lambda` (XGBoost) | The production XGBoost model scores `google.com` at 2%; several Random Forest and Gradient Boosting demo variants still flag it |
| **Multi-segment TLD bug**: `pages.dev` never matched | `endswith("." + tld)` instead of last segment | `ledger-login.pages.dev` now caught (98%) |
| **Campaign leakage**: near-duplicate domains from one automated campaign | Documented, not yet fixed (split is not grouped by campaign) | Test scores may be optimistic |

## ⚠️ Known limitations

- Domain structure only: no WHOIS, no page-content analysis.
- Weak on generic phishing with no brand match and a safe TLD (e.g. `googl3.com`).
- `crt.sh` module implemented but excluded: frequent upstream outages.
- Training data is a snapshot: it is refreshed only when `app/_build_dataset.py` is run, and the Tranco list is cached locally after the first download.
- Training data varies run to run (OpenPhish feed, ~200-360 phishing examples, plus a random sample of 2000 Tranco domains).

## 📚 Config sources

[TLDs](https://www.cybercrimeinfocenter.org/top-20-tlds-by-malicious-phishing-domains) ·
[Brands](https://blog.checkpoint.com/research/which-brands-are-impersonated-most-inside-the-q2-2026-brand-phishing-report/) ·
[Keywords](https://expel.com/blog/top-phishing-keywords/)

## 🗂️ Project structure

```
app/                     # entrypoint scripts
├── _build_dataset.py
├── _collect_openphish.py # adds new feed URLs to the local history
├── _train_models.py     # production model
├── _train_profiles.py   # 18 exploratory models
├── _predict.py          # quick scoring of sample domains
├── _test_websites.py    # manual regression test (19 domains)
└── _streamlit_app.py
src/                     # library code: data/ features/ ml/ api/
config/                  # features.json, feature_profiles.json, model_config.json
models/                  # production model, metrics.json, manual test log
notebooks/eda.ipynb
docs/                    # PLAN.md (next steps), README screenshot
tests/
lefthook.yml             # git hooks
AGENTS.md                # instructions for coding agents (CLAUDE.md imports it)
```

## ✅ Tests

37 tests: 8 unit tests for the feature extractor, 9 API tests with FastAPI `TestClient` (health check, valid domain, invalid domains → 422, input normalization, metrics), 15 offline tests for OpenPhish collection and dataset building, 3 tests that run the whole Streamlit page with small test models, and 2 tests that run the training pipeline on a made-up dataset. CI on GitHub Actions runs Ruff (lint and format), mypy and pytest on pushes to `main` and on pull requests targeting `main`.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -v
```

Optional git hooks run Ruff and mypy before each commit and the tests before each push. Enable them once per clone:

```bash
uv run lefthook install
```

## 👤 Author

**Michał Litwin** · [LinkedIn](https://www.linkedin.com/in/mlitwin1/) · [GitHub](https://github.com/michallitwin)

Also see [TechNova RAG Agent](https://github.com/michallitwin/technova-rag-agent), an LLM support agent with RAG, SQL tools and evaluation.

License: [MIT](LICENSE)
