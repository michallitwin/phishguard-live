# Plan

The API, the demo and the daily collection of OpenPhish URLs already work. This plan is about using the collected data to answer two questions: how good is the model on phishing it has never seen, and does more data make it better?

| Phase | Result |
|---|---|
| 1. Test the current model on new data | An honest score, without training |
| 2. Build a better dataset | A training set and a test set separated by time |
| 3. Retrain and compare | A new production model, or a documented reason to keep the old one |

Work on one phase at a time. Tick a box only after running something that proves it.

## What we know

Checked on 2026-12-27, after four days of collection:

- The history has 1,170 URLs and 893 unique valid domains. Only 6 of them are among the 266 phishing domains in the current dataset, so almost all are new to the model.
- **The two classes have a different shape.** 82% of the collected domains have at least two dots, such as `name.pages.dev`. Among the legitimate training domains it is 10%, because Tranco lists mostly main domains.
- **Shared hosting appears in one class only.** 56% of the collected domains are on seven hosting platforms (`pages.dev`, `vercel.app`, `workers.dev`, `blogspot.com`, `github.io`, `gitbook.io`, `netlify.app`). None of the 2,000 legitimate training domains are. The model may be learning "hosted on a free platform" instead of "phishing", and the current test set cannot show it.
- Similar domains from one campaign can land in both the training and the test set, so the scores in the README may be too optimistic.

## Phase 1: Test the current model on new data

No training in this phase.

1. Copy the history from the private repo to `data/raw/openphish_domains.csv`, which git ignores.
2. Take the unique valid domains and remove those in the current dataset.
3. Score them with the production model and measure recall: the share of phishing it catches at the 0.25 threshold.
4. Measure the false positive rate on Tranco domains that are not in the current dataset.
5. Report recall separately for domains on shared hosting and for all others.
6. Collect a small set of legitimate sites on shared hosting, checked by hand, and measure how many are flagged.

- [ ] No scored domain is in the current dataset
- [ ] Recall and the false positive rate are reported with the number of domains behind each
- [ ] Shared hosting is reported separately, for phishing and for legitimate sites
- [ ] The README shows the new results next to the old ones, even if they are worse

## Phase 2: Build a better dataset

Start when the history covers at least four weeks, so that the training and test periods both contain many campaigns.

1. Build the phishing class from the history: one row per domain, with the earliest `first_seen`.
2. Split it by time: train on older domains, test on newer ones.
3. Define what counts as one campaign, for example names that differ only in digits or a random suffix. Keep each campaign on one side of the split.
4. Add legitimate sites on shared hosting to the training and test sets. Choose the source first and check its license.
5. Pass every domain in both classes through `normalize_domain()`. Today only the phishing class is normalized.
6. Use a fixed seed for the Tranco sample, and save the dataset under a new name.

- [ ] A test shows that no domain or campaign is on both sides of the split
- [ ] All phishing domains in the test set were first seen after those in the training set
- [ ] Building the dataset twice from the same input files gives the same result
- [ ] Both classes contain domains on shared hosting

## Phase 3: Retrain and compare

1. Train on the new training set and save the model outside the production paths.
2. Cross-validate with campaigns kept together, so that similar domains do not leak between folds.
3. Choose the model by ROC-AUC or by F1 at the serving threshold. Today cross-validation uses F1 at the default 0.5 cut-off, while the API uses 0.25.
4. Choose the threshold on the training set, using cross-validation. Keep 0.25 unless there is a clear reason to change it.
5. Score the old and the new model on the new test set, after removing any domain the old model was trained on.
6. Read the mistakes and group them by cause.

- [ ] Both models are compared on the same domains: ROC-AUC, F1, precision, recall and the false positive rate
- [ ] The manual regression test, now 18 of 19, is run for both models
- [ ] At least 20 mistakes are read and grouped by cause
- [ ] The README states which model goes to production and why

## Not planned

WHOIS data, page content and `crt.sh` stay out for now. They need slow or unreliable outside services, and the first question is how far the domain name alone can go.
