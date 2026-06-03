"""Score a single URL with the trained lexical model.

Usage:
    python -m src.predict "http://secure-login.example.tk/verify/123"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

from src.features import extract_features, extract_features_vector

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def load_model():
    model = joblib.load(MODEL_DIR / "model.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    if meta.get("mode") != "url_lexical":
        raise RuntimeError(
            "Saved model was not trained on lexical URL features and cannot "
            "score a raw URL. Retrain with `python -m src.train`."
        )
    return model, meta


def predict(url: str) -> dict:
    model, _ = load_model()
    vec = np.array(extract_features_vector(url), dtype=float).reshape(1, -1)
    label = int(model.predict(vec)[0])
    try:
        score = float(model.predict_proba(vec)[0, 1])
    except Exception:
        score = None
    return {
        "url": url,
        "prediction": "phishing" if label == 1 else "legitimate",
        "phishing_probability": score,
        "features": extract_features(url),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m src.predict "http://example.com/login"')
        raise SystemExit(1)
    print(json.dumps(predict(sys.argv[1]), indent=2))
