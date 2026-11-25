"""Explainable seller/offer verification signals.

The score is verification confidence, not a guarantee that a seller is honest.
It deliberately separates a missing trust signal from an observed risk signal.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


RETAILER_REGISTRY = {
    "Amazon": {
        "aliases": ("amazon", "amazon in"),
        "domains": ("amazon.in",),
    },
    "Flipkart": {
        "aliases": ("flipkart",),
        "domains": ("flipkart.com",),
    },
    "Croma": {
        "aliases": ("croma",),
        "domains": ("croma.com",),
    },
    "Reliance Digital": {
        "aliases": ("reliance digital",),
        "domains": ("reliancedigital.in",),
    },
    "Tata CLiQ": {
        "aliases": ("tata cliq", "tata neu"),
        "domains": ("tatacliq.com", "tataneu.com"),
    },
    "Myntra": {
        "aliases": ("myntra",),
        "domains": ("myntra.com",),
    },
    "AJIO": {
        "aliases": ("ajio",),
        "domains": ("ajio.com",),
    },
    "Vijay Sales": {
        "aliases": ("vijay sales",),
        "domains": ("vijaysales.com",),
    },
    "JioMart": {
        "aliases": ("jiomart", "jiomart electronics"),
        "domains": ("jiomart.com",),
    },
}

# Backwards-compatible export for modules and reports that still use this name.
TRUSTED_STORES = tuple(RETAILER_REGISTRY)

PLACEHOLDER_SOURCES = {
    "",
    "unknown",
    "unknown store",
    "store",
    "seller",
    "various",
    "various stores",
}

NON_MERCHANT_HOSTS = {
    "google.com",
    "www.google.com",
    "serpapi.com",
    "www.serpapi.com",
}


def _normalize(value: Any) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).split())


def _host(value: Any) -> str | None:
    try:
        parsed = urlparse(str(value or ""))
    except ValueError:
        return None
    if parsed.scheme != "https":
        return None
    return (parsed.hostname or "").casefold() or None


def _domain_matches(host: str | None, domain: str) -> bool:
    return bool(host and (host == domain or host.endswith(f".{domain}")))


def _registry_match(source: Any, link: Any = None) -> str | None:
    normalized_source = _normalize(source)
    host = _host(link)
    for retailer, entry in RETAILER_REGISTRY.items():
        for alias in entry["aliases"]:
            if (
                normalized_source == alias
                or normalized_source.startswith(f"{alias} ")
                or normalized_source.endswith(f" {alias}")
            ):
                return retailer
        if any(_domain_matches(host, domain) for domain in entry["domains"]):
            return retailer
    return None


def assess_seller_verification(
    product: dict[str, Any],
    resolution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return bounded seller/offer evidence without inventing reputation data."""

    resolution = resolution if isinstance(resolution, dict) else {}
    source = str(product.get("source") or "").strip()
    normalized_source = _normalize(source)
    matched_merchant = str(resolution.get("matched_merchant") or "").strip() or None
    link = resolution.get("link") or product.get("real_link")
    host = _host(link)
    registry_name = _registry_match(source, link)
    offer_matched = (
        resolution.get("status") == "MATCHED_MERCHANT"
        and matched_merchant is not None
        and host not in NON_MERCHANT_HOSTS
    )
    merchant_check = resolution.get("merchant_price_verification") or {}
    live_price_verified = (
        offer_matched
        and merchant_check.get("status") == "MERCHANT_VERIFIED"
        and merchant_check.get("price") not in (None, "")
    )
    named_source = bool(normalized_source and normalized_source not in PLACEHOLDER_SOURCES)

    evidence: list[str] = []
    evidence_gaps: list[str] = []
    if registry_name:
        status = "VERIFIED_RETAILER"
        score = 100.0
        evidence.append(f"Recognized retailer registry match: {registry_name}")
    elif live_price_verified:
        status = "OFFER_VERIFIED"
        score = 90.0
        evidence.append("Same-merchant offer and current merchant-page price verified")
    elif offer_matched:
        status = "OFFER_MATCHED"
        score = 65.0
        evidence.append("Same merchant and product offer matched in provider data")
        evidence_gaps.append("Seller reputation independently verified nahi hai")
    elif named_source:
        status = "UNVERIFIED"
        score = 30.0
        evidence.append("Seller name shopping provider se available hai")
        evidence_gaps.append("Independent seller or offer verification available nahi hai")
    else:
        status = "MISSING"
        score = 0.0
        evidence_gaps.append("Seller identity available nahi hai")

    return {
        "status": status,
        "score": score,
        "source": source or None,
        "registry_name": registry_name,
        "matched_merchant": matched_merchant,
        "merchant_domain": host,
        "offer_matched": offer_matched,
        "live_price_verified": live_price_verified,
        "evidence": evidence,
        "evidence_gaps": evidence_gaps,
        "note": (
            "Seller score verification confidence dikhata hai; seller honesty, "
            "product authenticity ya future service ki guarantee nahi hai."
        ),
    }
