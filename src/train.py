"""Train a phishing URL classifier on hand-built lexical features.

Two data sources:

  --source uci         Pull PhiUSIIL (UCI id=967), recompute OUR lexical
                       features from its raw-URL column, and train on those.
                       Requires network + `ucimlrepo`.

  --source synthetic   Generate a small labelled toy set of URLs so you can
                       smoke-test the full train -> save -> predict pipeline
                       offline. NOT for real evaluation -- numbers are toys.

The model is saved to models/model.joblib with a models/metadata.json that
records the mode, feature order, and metrics. predict.py refuses to score raw
URLs unless metadata says the model was trained on lexical features.

Security-appropriate evaluation: a missed phishing URL (false negative) is
usually worse than a false alarm, so we report precision, recall, F1 and
ROC-AUC -- never accuracy alone on imbalanced data.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data import find_url_column, load_raw
from src.features import FEATURE_NAMES, extract_features_vector

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
PHISHING_LABEL = 1  # convention used in this repo; confirm against your data


# --------------------------------------------------------------------------- #
# Data assembly
# --------------------------------------------------------------------------- #
def _vectorize_urls(urls) -> np.ndarray:
    return np.array([extract_features_vector(u) for u in urls], dtype=float)


def load_from_uci() -> tuple[np.ndarray, np.ndarray]:
    X_raw, y = load_raw()
    url_col = find_url_column(X_raw)
    if url_col is None:
        raise RuntimeError(
            "No raw-URL column found; cannot compute lexical features. "
            "Inspect the columns or use --source synthetic."
        )
    X = _vectorize_urls(X_raw[url_col].astype(str).tolist())
    return X, np.asarray(y).astype(int)


def make_synthetic(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Toy generator: legitimate-looking vs phishing-looking URLs."""
    rng = random.Random(seed)
    legit_hosts = ["example.com", "wikipedia.org", "github.com", "nytimes.com",
                   "python.org", "amazon.com", "bbc.co.uk", "stackoverflow.com"]
    legit_paths = ["", "/", "/about", "/wiki/Cybersecurity", "/search?q=python",
                   "/user/profile", "/products/123"]
    bad_tlds = ["tk", "ml", "xyz", "click", "top", "loan"]
    bad_tokens = ["secure-login", "verify-account", "update-billing",
                  "paypal-confirm", "bank-signin", "unlock-wallet"]

    urls, labels = [], []
    for _ in range(n // 2):
        urls.append("https://" + rng.choice(legit_hosts) + rng.choice(legit_paths))
        labels.append(0)
    for _ in range(n - n // 2):
        host = f"{rng.choice(bad_tokens)}-{rng.randint(10,9999)}.{rng.choice(bad_tlds)}"
        if rng.random() < 0.3:  # some use raw IPs
            host = f"{rng.randint(1,255)}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,255)}"
        scheme = "http" if rng.random() < 0.7 else "https"
        path = "/" + rng.choice(bad_tokens) + "/" + str(rng.randint(1, 9999))
        urls.append(f"{scheme}://{host}{path}")
        labels.append(1)

    combined = list(zip(urls, labels))
    rng.shuffle(combined)
    urls, labels = zip(*combined)
    return _vectorize_urls(urls), np.array(labels)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def build_model(kind: str):
    if kind == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1
        )
    raise ValueError(f"unknown model kind: {kind}")


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    try:
        proba = model.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, proba))
    except Exception:
        auc = None
    report = classification_report(
        y_test, pred, target_names=["legitimate", "phishing"], output_dict=True
    )
    cm = confusion_matrix(y_test, pred).tolist()
    return {"roc_auc": auc, "report": report, "confusion_matrix": cm}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["uci", "synthetic"], default="synthetic")
    ap.add_argument("--model", choices=["logreg", "rf"], default="rf")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    if args.source == "uci":
        X, y = load_from_uci()
    else:
        X, y = make_synthetic()
        print("WARNING: synthetic data -- metrics are a smoke test, not real.\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=0, stratify=y
    )
    model = build_model(args.model)
    model.fit(X_tr, y_tr)
    metrics = evaluate(model, X_te, y_te)

    print(classification_report(
        y_te, model.predict(X_te),
        target_names=["legitimate", "phishing"],
    ))
    print(f"ROC-AUC: {metrics['roc_auc']}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps({
        "mode": "url_lexical",
        "source": args.source,
        "model": args.model,
        "phishing_label": PHISHING_LABEL,
        "feature_names": list(FEATURE_NAMES),
        "metrics": metrics,
    }, indent=2))
    print(f"\nSaved model + metadata to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
