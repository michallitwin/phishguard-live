# PhishGuard Live

Instructions for coding agents working in this repo.

## The project

PhishGuard Live scores how likely a domain is to be phishing, using only the domain name. A FastAPI service runs one production model, and a Streamlit demo compares 18 exploratory ones. The priorities are readable code, reproducible checks and honestly reported results.

## Start here

1. `README.md`: results, architecture, commands, past decisions and known limitations
2. `docs/PLAN.md`: what comes next, in order

Read both before you plan or change anything. If the documents and the code disagree, point it out and ask instead of guessing.

## Working agreement

- Outline the approach before a non-trivial change, and keep each change focused on one thing.
- Prefer simple, readable code over clever code. Explain the reason for a decision, not only the result.
- Write code, comments, commits and documents in English.

## Known pitfalls

- **The collector runs from `main`.** A workflow in a separate private repo checks out this repo twice a day, installs it with `uv sync --frozen --no-dev --python 3.13` and runs `app/_collect_openphish.py`. Renaming the script, moving `data/raw/openphish_domains.csv` or changing its columns breaks collection, and no test here checks the workflow itself. If a change needs the workflow or the stored CSV to change too, say so before it is merged.
- **`data/processed/dataset.csv` cannot be rebuilt.** The current model was trained on it, git ignores it, and `app/_build_dataset.py` overwrites it with a new feed and an unseeded random sample. A backup is in the private data repo. Never overwrite that backup.
- **Training overwrites the production model.** `app/_train_models.py` replaces the model, encoder, vectorizer and metrics in `models/`. For an experiment, call `run_pipeline()` with other output paths.
- **`config/` is shared by training and serving.** Changing brands, TLDs or keywords in `config/features.json` changes the inputs of a model that is already trained. Retrain after such a change. The same goes for the feature columns in `config/model_config.json`.
- **`score_domain()` does not normalize its input.** The API and the demo call `normalize_domain()` first. Any new caller must do the same.

## Data rules

- Never commit OpenPhish URLs or domains here, including in notebook outputs, tests, logs and documents. This repo is public and the [OpenPhish terms](https://openphish.com/terms.html) do not allow sharing the data. Counts and scores are fine.
- Use made-up domains in tests and examples.
- Never open or request the collected URLs. They are phishing links.

## Measuring results

- Choose models and settings by cross-validation on the training set. Use the test set only for the final score.
- Fit the TF-IDF vectorizer on training domains only.
- Report F1, precision and recall at the threshold in `config/model_config.json`, the one the API uses.
- Two places still use the default 0.5 cut-off: the cross-validated F1 that selects the model in `src/ml/train.py`, and the demo model metrics in `app/_train_profiles.py`. Don't compare those numbers with `models/metrics.json`.
- Compare two models only on the same test set.
- Report only numbers that a run in this repo produced. If a result is bad, report it as it is.

## Before every commit

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

CI runs the same checks. `uv run lefthook install` sets up git hooks that run Ruff and mypy before a commit and the tests before a push. Tests must not use the network. Never weaken a test to make it pass. Update the README when a change makes it wrong, including the number of tests.

## Requires approval

- Running `app/_build_dataset.py`, `app/_train_models.py` or `app/_train_profiles.py`. They overwrite local data or models.
- Replacing the production model or the demo models in the GitHub Release.
- Adding a dependency or a new data source.
- Pushing, merging or publishing anything.
