"""Tests for the adversarial evasion transforms.

These check the transformations produce valid, altered URLs -- not that they
succeed at evasion (that depends on a trained model).
"""

from src.adversarial import EVASIONS, evade_legit_subdomain, evade_shorten
from src.features import extract_features


SAMPLE = "http://secure-login.paypal-confirm.tk/verify/8821"


def test_all_evasions_return_nonempty_strings():
    for name, fn in EVASIONS.items():
        out = fn(SAMPLE)
        assert isinstance(out, str) and out, f"{name} produced empty output"


def test_evasions_change_the_url():
    # At least most transforms should alter the string.
    changed = sum(1 for fn in EVASIONS.values() if fn(SAMPLE) != SAMPLE)
    assert changed >= len(EVASIONS) - 1


def test_legit_subdomain_keeps_hostile_host():
    out = evade_legit_subdomain(SAMPLE)
    assert "google.com" in out          # decoy prepended
    assert "paypal-confirm.tk" in out   # but real host still present


def test_shorten_removes_suspicious_path():
    out = evade_shorten(SAMPLE)
    feats = extract_features(out)
    assert feats["is_shortened"] == 1.0
    assert feats["num_suspicious_tokens"] == 0.0
