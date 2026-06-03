"""Tests for the lexical feature extractor.

Run with:  pytest -q
"""

from src.features import (
    FEATURE_NAMES,
    extract_features,
    extract_features_vector,
)


def test_vector_length_matches_names():
    vec = extract_features_vector("https://example.com")
    assert len(vec) == len(FEATURE_NAMES)


def test_keys_match_feature_names():
    feats = extract_features("https://example.com/path")
    assert set(feats.keys()) == set(FEATURE_NAMES)


def test_https_detected():
    assert extract_features("https://example.com")["uses_https"] == 1.0
    assert extract_features("http://example.com")["uses_https"] == 0.0


def test_scheme_added_when_missing():
    # Bare host should still parse to a hostname (no scheme -> http assumed).
    feats = extract_features("example.com/login")
    assert feats["hostname_length"] > 0
    assert feats["uses_https"] == 0.0


def test_ip_host_detected():
    assert extract_features("http://192.168.0.1/login")["has_ip"] == 1.0
    assert extract_features("http://example.com/login")["has_ip"] == 0.0


def test_at_symbol_counted():
    assert extract_features("http://example.com@evil.com")["num_at"] == 1.0


def test_suspicious_tokens_counted():
    feats = extract_features("http://secure-login.example.com/verify-account")
    # "secure", "login", "verify", "account" all present
    assert feats["num_suspicious_tokens"] >= 3.0


def test_suspicious_tld_flagged():
    assert extract_features("http://free-stuff.tk")["suspicious_tld"] == 1.0
    assert extract_features("http://example.com")["suspicious_tld"] == 0.0


def test_shortener_flagged():
    assert extract_features("https://bit.ly/abc123")["is_shortened"] == 1.0


def test_entropy_non_negative():
    assert extract_features("http://aaaa.com")["hostname_entropy"] >= 0.0


def test_empty_string_does_not_crash():
    feats = extract_features("")
    assert feats["url_length"] == 0.0
    assert feats["digit_ratio"] == 0.0
