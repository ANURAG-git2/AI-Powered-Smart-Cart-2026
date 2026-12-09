"""Groq API key pool with automatic rotation when credit/rate limits end."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable

import requests


ROTATABLE_STATUS_CODES = {401, 402, 403, 429}
DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class GroqQuotaExhaustedError(RuntimeError):
    """Raised when all configured Groq API keys hit rate/credit limits or fail auth."""


def parse_groq_api_keys(*sources: str | Iterable[str] | None) -> list[str]:
    """Parse one or more key strings/iterables into deduplicated valid keys."""

    ordered: list[str] = []
    seen: set[str] = set()
    for source in sources:
        if not source:
            continue
        items = (
            source.replace("\n", ",").split(",")
            if isinstance(source, str)
            else list(source)
        )
        for raw in items:
            cleaned = str(raw or "").strip()
            if not cleaned or cleaned.startswith("replace_with_") or cleaned in seen:
                continue
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def read_live_env_groq_keys(env_path: Path = DEFAULT_ENV_PATH) -> list[str]:
    """Read fresh GROQ_API_KEY / GROQ_API_KEYS from .env so swaps take effect without restart."""

    env_keys = parse_groq_api_keys(
        os.getenv("GROQ_API_KEYS", ""),
        os.getenv("GROQ_API_KEY", ""),
    )
    if not env_path.exists():
        return env_keys

    file_values: dict[str, str] = {}
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            k = k.strip()
            if k in {"GROQ_API_KEY", "GROQ_API_KEYS"}:
                file_values[k] = v.strip().strip('"').strip("'")
    except OSError:
        return env_keys

    # File entries come first so editing .env immediately prioritizes newly added keys.
    return parse_groq_api_keys(
        file_values.get("GROQ_API_KEYS", ""),
        file_values.get("GROQ_API_KEY", ""),
        env_keys,
    )


def _extract_status_code(response: Any = None, exc: Exception | None = None) -> int | None:
    if response is not None:
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    if exc is not None:
        resp = getattr(exc, "response", None)
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


class GroqKeyPool:
    """Thread-safe key pool that rotates on 401/402/403/429 and supports runtime override keys."""

    def __init__(self, keys: Iterable[str] = (), *, read_env_live: bool = False) -> None:
        self._lock = Lock()
        self._base_keys = parse_groq_api_keys(keys)
        self._exhausted: set[str] = set()
        self._cursor = 0
        self._read_env_live = bool(read_env_live)

    def _current_keys(self, override_key: str | None = None) -> list[str]:
        base = list(self._base_keys)
        if self._read_env_live:
            live = read_live_env_groq_keys()
            base = parse_groq_api_keys(live, base)
        if override_key:
            return parse_groq_api_keys(override_key, base)
        return base

    def ordered_candidates(self, override_key: str | None = None) -> list[str]:
        with self._lock:
            keys = self._current_keys(override_key)
            if not keys:
                return []
            # Drop stale exhausted flags if new keys were added.
            self._exhausted.intersection_update(keys)
            available = [k for k in keys if k not in self._exhausted]
            if not available:
                # Reset exhaustion once so keys can be retried after transient RPM limits.
                self._exhausted.clear()
                available = list(keys)
            if override_key and override_key.strip() in available:
                override_clean = override_key.strip()
                return [override_clean] + [k for k in available if k != override_clean]
            start = self._cursor % len(available)
            return available[start:] + available[:start]

    def mark_exhausted(self, api_key: str) -> None:
        with self._lock:
            self._exhausted.add(api_key)

    def mark_succeeded(self, api_key: str, override_key: str | None = None) -> None:
        with self._lock:
            self._exhausted.discard(api_key)
            keys = self._current_keys(override_key)
            if api_key in keys:
                self._cursor = keys.index(api_key)

    def status_summary(self, override_key: str | None = None) -> dict[str, Any]:
        with self._lock:
            keys = self._current_keys(override_key)
            active = [k for k in keys if k not in self._exhausted]
            return {
                "total_keys": len(keys),
                "active_keys": len(active),
                "exhausted_keys": len(keys) - len(active),
                "has_override": bool(override_key and override_key.strip()),
            }


def run_with_groq_key_rotation(
    pool: GroqKeyPool,
    call_fn: Callable[[str], Any],
    *,
    override_key: str | None = None,
) -> tuple[Any, str]:
    """Execute a Groq HTTP call across available keys, rotating on 401/402/403/429."""

    candidates = pool.ordered_candidates(override_key=override_key)
    if not candidates:
        raise GroqQuotaExhaustedError(
            "No Groq API key is configured. Add GROQ_API_KEY in .env or paste a new key."
        )

    last_exc: Exception | None = None
    last_rotatable_code: int | None = None

    for key in candidates:
        try:
            response = call_fn(key)
        except requests.HTTPError as exc:
            code = _extract_status_code(exc=exc)
            if code in ROTATABLE_STATUS_CODES:
                pool.mark_exhausted(key)
                last_exc = exc
                last_rotatable_code = code
                continue
            raise

        status_code = _extract_status_code(response=response)
        if status_code in ROTATABLE_STATUS_CODES:
            pool.mark_exhausted(key)
            last_rotatable_code = status_code
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                last_exc = exc
            continue

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            code = _extract_status_code(response=response, exc=exc)
            if code in ROTATABLE_STATUS_CODES:
                pool.mark_exhausted(key)
                last_exc = exc
                last_rotatable_code = code
                continue
            raise

        pool.mark_succeeded(key, override_key=override_key)
        return response, key

    raise GroqQuotaExhaustedError(
        "Groq API key limit reached or key rejected (HTTP "
        f"{last_rotatable_code or 429}). Paste a fresh Groq API key from another email or update .env."
    ) from last_exc
