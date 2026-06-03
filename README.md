# Phishing URL Classifier

Detects phishing URLs from **lexical features of the URL string alone** — no need
to fetch the suspicious page first. A classic ML baseline (logistic regression →
random forest) wrapped in a FastAPI service and a Streamlit demo, with
interpretable features and security-appropriate evaluation.

> ⚠️ **Educational project.** This is a portfolio/learning tool, not production
> security software. Real phishing defenses combine many signals (reputation,
> WHOIS, page content, user reports) and are continuously retrained.

## Why URL-only?

There are two ways to build a phishing detector, and they have different threat
models:

- **URL-only (this repo):** features come from the raw link. Usable *before*
  anyone clicks. Harder, more useful, fully reproducible.
- **URL + content:** also uses page HTML/source. Easier and more accurate, but
  you have to visit the (possibly malicious) site to compute the features.

Stating this scope decision up front is deliberate — it's the kind of thing
reviewers and interviewers look for.

## Project layout

```
phishing-url-classifier/
├── src/
│   ├── features.py   # lexical feature extractor (the core security logic)
│   ├── data.py       # load PhiUSIIL dataset via ucimlrepo
│   ├── train.py      # train, evaluate, save model + metadata
│   ├── predict.py    # score a single URL
│   └── adversarial.py # robustness harness: perturb & measure evasion
├── app/
│   ├── api.py            # FastAPI service
│   └── streamlit_app.py  # interactive demo UI
├── tests/
│   └── test_features.py  # 11 unit tests for the extractor
├── notebooks/
│   └── 01_exploration.md # EDA starter notes
├── models/               # trained artifacts land here (gitignored)
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Smoke-test the whole pipeline offline (toy data, fake metrics):
python -m src.train --source synthetic
python -m src.predict "http://secure-login.paypal-confirm-42.tk/verify/8821"

# 2. Train for real on PhiUSIIL (downloads ~235k URLs via ucimlrepo):
python -m src.train --source uci --model rf

# 3. Run the tests:
pytest -q

# 4. Serve it:
uvicorn app.api:app --reload          # then open http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py    # interactive UI
```

The `--source synthetic` path generates trivially separable toy URLs so you can
verify train → save → predict works without a download. It will report perfect
scores — that's expected and meaningless; use `--source uci` for real numbers.

## Dataset

Primary: **PhiUSIIL Phishing URL Dataset** (UCI ML Repository, id=967) —
~235k labelled URLs, CC BY 4.0, pulled automatically via `ucimlrepo`.

> **Confirm label polarity before trusting metrics.** Don't assume which integer
> means "phishing". `python -m src.data` prints the class distribution; check it
> against the UCI dataset page. This repo uses `1 = phishing` by convention.

A good cross-dataset generalization test: train on PhiUSIIL, evaluate on the
Kaggle "Web page Phishing Detection Dataset" (or vice versa). Strong performance
on a *different* source is far more convincing than a single in-distribution split.

**Attribution (required by CC BY 4.0):** Prasad, A. & Chandra, S. (2024).
*PhiUSIIL Phishing URL (Website).* UCI Machine Learning Repository.

## Features

Twenty interpretable lexical features (see `src/features.py` for the full list
and rationale), including: URL/hostname/path length, dot & hyphen counts, `@`
presence, digit ratio, hostname Shannon entropy, raw-IP host, HTTPS usage,
explicit port, known URL shortener, suspicious TLD, suspicious-token count, and
`//` in the path. Each exists for a stated reason so any prediction is explainable.

## Evaluation

Phishing detection is **imbalanced and asymmetric** — a missed phishing URL
(false negative) is usually worse than a false alarm. So the training script
reports precision, recall, F1, ROC-AUC, and a confusion matrix — never accuracy
alone. When you write up results, discuss the false-negative / false-positive
tradeoff explicitly and pick an operating threshold to match.

## Ideas to take it further

- **Explainability:** add SHAP (already in requirements) to show top contributing
  features per prediction.
- **Cross-dataset test:** quantify how much performance drops on a second source.
- **Better domain parsing:** swap the dependency-free subdomain heuristic for
  `tldextract`.
- **Model decay:** phishing patterns drift, so a static model degrades. Note a
  retraining strategy.

## Adversarial robustness (the AI-security angle)

`src/adversarial.py` is a defensive harness: it perturbs phishing URLs the model
already catches and measures which transformations flip the verdict to
"legitimate". This probes where the feature set is brittle — understanding
attacks *against* ML is exactly what security-plus-AI work cares about.

```bash
python -m src.train --source synthetic   # need a model first
python -m src.adversarial                 # built-in samples, or pass urls.txt
```

It reports an evasion rate and average probability drop per transformation
(HTTPS upgrade, path padding, decoy subdomain, shortener wrapping, lookalike
characters, token stripping). On the synthetic model, shortener-wrapping is the
standout weakness — it strips away the path, tokens, and TLD the model relies on
— which directly motivates the defenses the script prints: adversarial training,
eTLD-aware parsing, lookalike detection, and resolving shorteners (in a sandbox)
before scoring.

> The transformations only rewrite strings to test a classifier's decision
> boundary; they don't create working phishing infrastructure. Use only against
> models you own.

## License

Code: MIT (see `LICENSE`). The PhiUSIIL dataset is CC BY 4.0 — attribute as above.
