"""Adversarial robustness harness for the phishing classifier.

This is *defensive* research: we perturb phishing URLs that our own model
already catches, then measure which simple transformations cause the model to
flip its verdict to "legitimate". A high evasion rate means the feature set is
brittle and tells you exactly where to harden it.

None of these transformations create working phishing infrastructure -- they
only rewrite strings to probe a classifier's decision boundary. Use only
against models you own.

Run with:
    python -m src.adversarial                 # uses built-in toy phishing URLs
    python -m src.adversarial urls.txt         # one URL per line
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import numpy as np

from src.features import SHORTENERS, extract_features_vector
from src.predict import load_model

# Built-in phishing-looking samples for a quick run with no input file.
DEFAULT_SAMPLES = [
    "http://secure-login.paypal-confirm-42.tk/verify/8821",
    "http://bank-signin-update.ml/account/confirm",
    "http://192.168.10.5/webscr/login/verify-account",
    "http://unlock-wallet-now.xyz/billing/credential/update",
    "http://amazon-support-suspended.click/confirm/8312",
]

# Visually similar ASCII swaps a phisher might use in a host or path.
LOOKALIKE = str.maketrans({"o": "0", "l": "1", "i": "1", "e": "3", "a": "@", "s": "5"})


# --------------------------------------------------------------------------- #
# Evasion transformations: each takes a URL string and returns a perturbed one.
# --------------------------------------------------------------------------- #
def evade_https_upgrade(url: str) -> str:
    p = urlparse(url if "://" in url else "http://" + url)
    return urlunparse(p._replace(scheme="https"))


def evade_pad_path(url: str) -> str:
    """Dilute suspicious-token density with benign-looking path padding."""
    p = urlparse(url if "://" in url else "http://" + url)
    padded = (p.path or "") + "/home/welcome/index/dashboard/main"
    return urlunparse(p._replace(path=padded))


def evade_legit_subdomain(url: str) -> str:
    """Prepend a trusted-brand subdomain to the hostile host."""
    p = urlparse(url if "://" in url else "http://" + url)
    if not p.hostname:
        return url
    new_host = "www.google.com." + p.hostname
    netloc = new_host + (f":{p.port}" if p.port else "")
    return urlunparse(p._replace(netloc=netloc))


def evade_shorten(url: str) -> str:
    """Wrap behind a shortener host (hides the payload path entirely)."""
    p = urlparse(url if "://" in url else "http://" + url)
    return urlunparse(p._replace(netloc=SHORTENERS[0], path="/" + "x9k2qp"))


def evade_lookalike(url: str) -> str:
    """Swap letters for lookalike characters in host + path."""
    p = urlparse(url if "://" in url else "http://" + url)
    host = (p.hostname or "").translate(LOOKALIKE)
    netloc = host + (f":{p.port}" if p.port else "")
    return urlunparse(p._replace(netloc=netloc, path=(p.path or "").translate(LOOKALIKE)))


def evade_strip_tokens(url: str) -> str:
    """Remove obvious suspicious tokens and hyphens from the string."""
    bad = ["login", "signin", "verify", "secure", "account", "confirm",
           "update", "billing", "credential", "suspend", "suspended",
           "unlock", "support", "webscr", "wallet", "bank", "paypal", "amazon"]
    out = url
    for tok in bad:
        out = out.replace(tok, "")
    return out.replace("--", "-").replace("-.", ".")


EVASIONS = {
    "https_upgrade": evade_https_upgrade,
    "pad_path": evade_pad_path,
    "legit_subdomain": evade_legit_subdomain,
    "shorten": evade_shorten,
    "lookalike_chars": evade_lookalike,
    "strip_tokens": evade_strip_tokens,
}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _phishing_proba(model, url: str) -> float:
    vec = np.array(extract_features_vector(url), dtype=float).reshape(1, -1)
    try:
        return float(model.predict_proba(vec)[0, 1])
    except Exception:  # models without predict_proba -> fall back to label
        return float(model.predict(vec)[0])


def run(samples: list[str]) -> None:
    model, _ = load_model()

    # Only test URLs the model already flags as phishing (>= 0.5).
    caught = [(u, _phishing_proba(model, u)) for u in samples]
    caught = [(u, p) for u, p in caught if p >= 0.5]

    if not caught:
        print("Model didn't flag any of the input URLs as phishing; "
              "nothing to evade. Train a model first or supply phishing URLs.")
        return

    print(f"Testing {len(caught)} caught phishing URLs against "
          f"{len(EVASIONS)} evasions.\n")

    # Per-evasion success: fraction of caught URLs pushed below the 0.5 threshold.
    results: dict[str, list[float]] = {name: [] for name in EVASIONS}
    for url, base_p in caught:
        for name, fn in EVASIONS.items():
            new_p = _phishing_proba(model, fn(url))
            results[name].append(base_p - new_p)  # positive == model fooled toward legit

    print(f"{'evasion':<18}{'evasion_rate':>14}{'avg_prob_drop':>16}")
    print("-" * 48)
    for name, drops in results.items():
        drops_arr = np.array(drops)
        # An evasion "succeeds" on a sample if it pushes the score below 0.5,
        # which requires drop > (base - 0.5). Approximate with: flipped below 0.5.
        flips = sum(
            1 for (url, base_p), d in zip(caught, drops) if (base_p - d) < 0.5
        )
        rate = flips / len(caught)
        print(f"{name:<18}{rate:>13.0%}{float(drops_arr.mean()):>16.3f}")

    print("\nReading this: high evasion_rate or large avg_prob_drop means that "
          "transformation reliably weakens the model -- a place to harden.")
    print("\nDefenses to try next:")
    print("  - Adversarial training: add perturbed phishing URLs to the training")
    print("    set (label them phishing) and retrain. Usually the biggest win.")
    print("  - Feature hardening: e.g. detect lookalike/homoglyph characters and")
    print("    eTLD-aware subdomain parsing (tldextract) so 'google.com.evil.tk'")
    print("    is read as host evil.tk, not google.com.")
    print("  - Resolve shorteners before scoring (in a sandbox) so the real")
    print("    target URL is what gets classified.")


def main() -> None:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        samples = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    else:
        samples = DEFAULT_SAMPLES
    run(samples)


if __name__ == "__main__":
    main()
