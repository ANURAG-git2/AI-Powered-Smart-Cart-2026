
# ============================================================
# REAL PRODUCT LINK FETCHER
# Fixes CRITICAL #2: broken Google Shopping redirect -> real merchant link
# ============================================================

import requests

from config import SERPAPI_KEY, SERPAPI_LINK_TIMEOUT_SECONDS
from difflib import SequenceMatcher
import re
from urllib.parse import urlparse
from services.merchant_price import verify_merchant_price

TITLE_MATCH_THRESHOLD = 0.55
SERPAPI_HOSTS = {"serpapi.com", "www.serpapi.com"}


def _trusted_serpapi_url(value):
    """Allow the API key to be sent only to SerpAPI over HTTPS."""

    try:
        parsed = urlparse(str(value or ""))
    except ValueError:
        return False
    return parsed.scheme == "https" and (parsed.hostname or "").casefold() in SERPAPI_HOSTS


def _similar(a, b):
    return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()


def _normalized_merchant(value):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).split())


def _title_matches(expected, candidate):
    if _similar(expected, candidate) >= TITLE_MATCH_THRESHOLD:
        return True
    expected_tokens = set(_normalized_merchant(expected).split())
    candidate_tokens = set(_normalized_merchant(candidate).split())
    shared = expected_tokens.intersection(candidate_tokens)
    smaller_title = min(len(expected_tokens), len(candidate_tokens))
    return len(shared) >= 3 and len(shared) / max(1, smaller_title) >= 0.65


def _merchant_matches(expected, candidate):
    expected_name = _normalized_merchant(expected)
    candidate_name = _normalized_merchant(candidate)
    if not expected_name or not candidate_name:
        return False
    return (
        expected_name in candidate_name
        or candidate_name in expected_name
        or _similar(expected_name, candidate_name) >= 0.72
    )


def _offer_price(store):
    value = store.get("extracted_price")
    if value not in (None, ""):
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"\d[\d,]*(?:\.\d+)?", str(store.get("price") or ""))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def resolve_real_link_evidence(product, payload):
    """Resolve only a title-matched offer from the card's original merchant."""

    original_title = product.get("title", "")
    original_source = product.get("source", "")
    fallback_link = product.get("product_link")
    product_results = payload.get("product_results", {})
    if not isinstance(product_results, dict):
        product_results = {}
    stores = product_results.get("stores") or product_results.get("offers") or []
    if not isinstance(stores, list) or not stores:
        return {
            "status": "FALLBACK_NO_OFFERS",
            "link": fallback_link,
            "matched_merchant": None,
            "offer_price": None,
        }

    matching_stores = [
        store
        for store in stores
        if isinstance(store, dict)
        and _title_matches(original_title, store.get("title", ""))
    ]
    same_merchant = [
        store
        for store in matching_stores
        if _merchant_matches(
            original_source,
            store.get("name") or store.get("source") or store.get("merchant"),
        )
    ]
    if same_merchant:
        best = max(
            same_merchant,
            key=lambda store: _similar(original_title, store.get("title", "")),
        )
        link = best.get("link")
        if link:
            return {
                "status": "MATCHED_MERCHANT",
                "link": link,
                "matched_merchant": (
                    best.get("name") or best.get("source") or best.get("merchant")
                ),
                "offer_price": _offer_price(best),
            }
        return {
            "status": "FALLBACK_MATCH_WITHOUT_LINK",
            "link": fallback_link,
            "matched_merchant": (
                best.get("name") or best.get("source") or best.get("merchant")
            ),
            "offer_price": _offer_price(best),
        }

    return {
        "status": (
            "FALLBACK_MERCHANT_MISMATCH"
            if matching_stores
            else "FALLBACK_NO_TITLE_MATCH"
        ),
        "link": fallback_link,
        "matched_merchant": None,
        "offer_price": None,
    }


def fetch_real_link_evidence(product):
    """
    Calls SerpAPI's immersive product API to get the real merchant URL.
    Resolves the same merchant offer shown on the card.  A trusted alternative
    merchant is not substituted because its price, delivery, and seller terms
    may differ from the selected listing.
    """

    api_url = product.get("serpapi_immersive_product_api")
    fallback_link = product.get("product_link")

    if not api_url:
        return {
            "status": "FALLBACK_NO_PRODUCT_API",
            "link": fallback_link,
            "matched_merchant": None,
            "offer_price": None,
            "merchant_price_verification": verify_merchant_price(None),
        }

    if not _trusted_serpapi_url(api_url):
        return {
            "status": "FALLBACK_UNTRUSTED_PRODUCT_API",
            "link": fallback_link,
            "matched_merchant": None,
            "offer_price": None,
            "merchant_price_verification": verify_merchant_price(None),
        }

    try:
        response = requests.get(
            api_url,
            params={"api_key": SERPAPI_KEY},
            timeout=SERPAPI_LINK_TIMEOUT_SECONDS
        )
        data = response.json()
    except Exception:
        return {
            "status": "FALLBACK_PRODUCT_API_ERROR",
            "link": fallback_link,
            "matched_merchant": None,
            "offer_price": None,
            "merchant_price_verification": verify_merchant_price(None),
        }
    evidence = resolve_real_link_evidence(product, data)
    evidence["merchant_price_verification"] = verify_merchant_price(
        evidence.get("link") if evidence.get("status") == "MATCHED_MERCHANT" else None
    )
    return evidence


def fetch_real_link(product):
    """Compatibility wrapper for callers that only need the URL."""

    return fetch_real_link_evidence(product)["link"]
