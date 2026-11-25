"""Best-effort live merchant price verification for supported product pages.

Search-provider prices can be stale.  This module only fetches allow-listed
merchant hosts and only reads structured price data embedded in the page.
Unsupported stores remain explicitly unverified instead of being guessed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Callable
from urllib.parse import urlparse

import requests

from config import MERCHANT_TIMEOUT_SECONDS


HttpGet = Callable[..., Any]


def _myntra_price(page_html: str) -> float | None:
    match = re.search(
        r'"sizeSellerData"\s*:\s*\[\s*\{.{0,5000}?'
        r'"discountedPrice"\s*:\s*(\d+(?:\.\d+)?)',
        page_html,
        flags=re.DOTALL,
    )
    return float(match.group(1)) if match else None


def verify_merchant_price(
    url: str | None,
    *,
    http_get: HttpGet = requests.get,
    timeout: int = MERCHANT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Return a live price only when a supported merchant page proves it."""

    checked_at = datetime.now(timezone.utc).isoformat()
    try:
        parsed = urlparse(str(url or ""))
    except ValueError:
        parsed = urlparse("")
    host = (parsed.hostname or "").casefold()
    if parsed.scheme not in {"http", "https"} or host not in {
        "myntra.com",
        "www.myntra.com",
    }:
        return {
            "status": "UNSUPPORTED",
            "price": None,
            "checked_at": checked_at,
        }

    try:
        response = http_get(
            str(url),
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/124 Safari/537.36"
                ),
                "Accept-Language": "en-IN,en;q=0.9",
            },
            timeout=timeout,
            # Do not let an allow-listed merchant redirect this backend fetch
            # to a loopback/private/untrusted destination.
            allow_redirects=False,
        )
        if 300 <= int(getattr(response, "status_code", 200)) < 400:
            raise requests.HTTPError("Merchant redirect was not followed")
        if int(getattr(response, "status_code", 200)) >= 400:
            raise requests.HTTPError("Merchant page returned an error")
        price = _myntra_price(str(getattr(response, "text", "") or ""))
    except (requests.RequestException, TypeError, ValueError):
        return {
            "status": "CHECK_FAILED",
            "price": None,
            "checked_at": checked_at,
        }

    return {
        "status": "MERCHANT_VERIFIED" if price is not None else "PRICE_NOT_FOUND",
        "price": price,
        "checked_at": checked_at,
    }
