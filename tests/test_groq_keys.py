"""Tests for Groq multi-key pool and automatic rotation on quota/auth errors."""

import pytest
import requests

from llm.groq_keys import (
    GroqKeyPool,
    GroqQuotaExhaustedError,
    parse_groq_api_keys,
    run_with_groq_key_rotation,
)


class FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self):
        return self._payload


def test_parse_groq_api_keys_deduplicates_and_ignores_placeholders():
    keys = parse_groq_api_keys(
        "replace_with_new_groq_key, gsk_first, gsk_second",
        "gsk_first",
        ["gsk_third", ""],
    )
    assert keys == ["gsk_first", "gsk_second", "gsk_third"]


def test_rotation_switches_to_backup_key_on_429():
    pool = GroqKeyPool(["gsk_one", "gsk_two"])
    tried: list[str] = []

    def call_fn(key: str):
        tried.append(key)
        if key == "gsk_one":
            return FakeHttpResponse(429)
        return FakeHttpResponse(200, {"ok": True})

    response, used_key = run_with_groq_key_rotation(pool, call_fn)
    assert tried == ["gsk_one", "gsk_two"]
    assert used_key == "gsk_two"
    assert response.json()["ok"] is True
    assert pool.status_summary()["active_keys"] == 1
    assert pool.status_summary()["exhausted_keys"] == 1


def test_override_key_is_tried_first():
    pool = GroqKeyPool(["gsk_old"])
    tried: list[str] = []

    def call_fn(key: str):
        tried.append(key)
        return FakeHttpResponse(200, {"key": key})

    response, used_key = run_with_groq_key_rotation(
        pool, call_fn, override_key="gsk_new_email"
    )
    assert tried == ["gsk_new_email"]
    assert used_key == "gsk_new_email"
    assert response.json()["key"] == "gsk_new_email"


def test_all_keys_exhausted_raises_quota_error():
    pool = GroqKeyPool(["gsk_a", "gsk_b"])

    def always_limited(_key: str):
        return FakeHttpResponse(429)

    with pytest.raises(GroqQuotaExhaustedError):
        run_with_groq_key_rotation(pool, always_limited)
