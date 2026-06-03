"""Lexical feature extraction for URLs.

Every feature here is computed from the raw URL string alone, so the classifier
can score a link *before* anyone visits it. That is the high-value, harder case
(content-based features require fetching the suspicious page first, which changes
the threat model). If you later add host/content features, keep them as a
separate, clearly labelled model variant.

The design goal is interpretability: each column exists for a stated reason, so
you can explain any prediction. Keep `FEATURE_NAMES` as the single source of
truth for column order and import it everywhere instead of hardcoding lists.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

# Tokens that disproportionately appear in phishing URLs imitating trust/urgency.
# Not exhaustive on purpose -- extend it and measure the effect on recall.
SUSPICIOUS_TOKENS = (
    "login", "log-in", "signin", "sign-in", "verify", "verification",
    "secure", "account", "update", "confirm", "bank", "paypal", "webscr",
    "ebayisapi", "password", "credential", "billing", "invoice", "wallet",
    "unlock", "suspend", "suspended", "limited", "support",
)

# TLDs frequently abused for free/cheap throwaway phishing domains. Soft signal.
SUSPICIOUS_TLDS = (
    "zip", "review", "country", "kim", "cricket", "science", "work", "party",
    "gq", "link", "top", "tk", "ml", "ga", "cf", "xyz", "click", "loan",
)

# Legitimate shorteners -- but phishers use them to hide the real destination.
SHORTENERS = (
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly",
    "adf.ly", "tiny.cc", "shorte.st", "cutt.ly", "rebrand.ly",
)

IP_PATTERN = re.compile(
    r"^(?:\d{1,3}\.){3}\d{1,3}$"                          # IPv4
    r"|^(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{0,4}$"      # rough IPv6
)

# Single source of truth for column order. predict/train import this.
FEATURE_NAMES = (
    "url_length",
    "hostname_length",
    "path_length",
    "num_dots",
    "num_hyphens",
    "num_at",
    "num_question",
    "num_ampersand",
    "num_equals",
    "num_digits",
    "num_subdomains",
    "digit_ratio",
    "hostname_entropy",
    "has_ip",
    "uses_https",
    "has_port",
    "is_shortened",
    "suspicious_tld",
    "num_suspicious_tokens",
    "double_slash_in_path",
)


def _shannon_entropy(s: str) -> float:
    """Shannon entropy of a string; high values suggest random, generated hosts."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _normalize(url: str) -> str:
    """Prepend a scheme if missing so urlparse populates the hostname."""
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        url = "http://" + url
    return url


def extract_features(url: str) -> dict[str, float]:
    """Return a dict of lexical features for one URL (keys == FEATURE_NAMES).

    Booleans are returned as 0.0/1.0 so the whole vector is numeric.
    """
    raw = url
    parsed = urlparse(_normalize(url))

    hostname = parsed.hostname or ""
    path = parsed.path or ""

    # Subdomain count: registered_domain + TLD == 2 labels; extras are subdomains.
    # A real eTLD parser (tldextract) is more accurate; this is a dependency-free
    # approximation, which is fine as a first pass.
    labels = hostname.split(".") if hostname else []
    num_subdomains = max(len(labels) - 2, 0)
    tld = labels[-1].lower() if labels else ""

    num_digits = sum(ch.isdigit() for ch in raw)

    return {
        "url_length": float(len(raw)),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "num_dots": float(raw.count(".")),
        "num_hyphens": float(raw.count("-")),
        "num_at": float(raw.count("@")),
        "num_question": float(raw.count("?")),
        "num_ampersand": float(raw.count("&")),
        "num_equals": float(raw.count("=")),
        "num_digits": float(num_digits),
        "num_subdomains": float(num_subdomains),
        "digit_ratio": float(num_digits / len(raw)) if raw else 0.0,
        "hostname_entropy": _shannon_entropy(hostname),
        "has_ip": 1.0 if IP_PATTERN.match(hostname) else 0.0,
        "uses_https": 1.0 if parsed.scheme == "https" else 0.0,
        "has_port": 1.0 if parsed.port is not None else 0.0,
        "is_shortened": 1.0 if hostname.lower() in SHORTENERS else 0.0,
        "suspicious_tld": 1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        "num_suspicious_tokens": float(
            sum(tok in raw.lower() for tok in SUSPICIOUS_TOKENS)
        ),
        "double_slash_in_path": 1.0 if "//" in path else 0.0,
    }


def extract_features_vector(url: str) -> list[float]:
    """Return feature values in FEATURE_NAMES order, ready for a model."""
    feats = extract_features(url)
    return [feats[name] for name in FEATURE_NAMES]
