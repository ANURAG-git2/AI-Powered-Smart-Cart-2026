"""Conservative listing-risk signals; never a product-authenticity guarantee."""

from __future__ import annotations

from typing import Any

from services.deal_score import extract_price, extract_reviews
from services.seller_verification import assess_seller_verification


CONDITION_WARNING_TERMS = (
    "open box",
    "open-box",
    "pre owned",
    "pre-owned",
    "refurbished",
    "renewed",
    "second hand",
    "used",
)


def assess_listing_risk(
    product: dict[str, Any],
    *,
    median_price: float,
) -> dict[str, Any]:
    seller = product.get("seller_verification") or assess_seller_verification(product)
    trusted_store = seller["status"] in {"VERIFIED_RETAILER", "OFFER_VERIFIED"}
    price = extract_price(product.get("price"))
    price_ratio = (
        price / median_price
        if price != 999999 and median_price > 0
        else None
    )
    title = str(product.get("title") or "").casefold()
    condition_terms = [term for term in CONDITION_WARNING_TERMS if term in title]
    reviews = extract_reviews(product.get("reviews"))
    try:
        rating = float(product.get("rating") or 0)
    except (TypeError, ValueError):
        rating = 0.0

    risk = 0.0
    signals = []
    evidence_gaps = []
    if price_ratio is not None and price_ratio < 0.55:
        risk += 0.40
        signals.append("Price peer median se unusually low hai")
        if seller["status"] in {"UNVERIFIED", "MISSING"}:
            risk += 0.25
            signals.append("Unverified seller aur unusually low price ka combined risk hai")
    elif price_ratio is not None and price_ratio < 0.70:
        risk += 0.20
        signals.append("Price peer median se kaafi low hai")
        if seller["status"] in {"UNVERIFIED", "MISSING"}:
            risk += 0.15
            signals.append("Unverified seller ke saath low-price signal mila")
    if condition_terms:
        risk += 0.25
        signals.append("Listing mein used/refurbished condition wording hai")
    if not rating:
        evidence_gaps.append("Rating evidence available nahi hai")
    elif rating < 3.5:
        risk += 0.10
        signals.append("Listing rating weak hai")
    if reviews < 5:
        evidence_gaps.append("Review-count evidence bahut kam hai")
    evidence_gaps.extend(seller.get("evidence_gaps") or [])

    risk = min(1.0, risk)
    if risk >= 0.65:
        status = "HIGH_RISK"
    elif risk >= 0.30 or seller["status"] in {"UNVERIFIED", "MISSING"}:
        status = "VERIFY"
    else:
        status = "LOW_RISK"

    if not signals:
        signals.append("Current listing data mein strong safety warning nahi mila")

    return {
        "status": status,
        "risk_score": round(risk * 100, 1),
        "trusted_store": trusted_store,
        "seller_verification": seller,
        "price_to_median_ratio": (
            round(price_ratio, 3) if price_ratio is not None else None
        ),
        "condition_terms": condition_terms,
        "signals": signals,
        "evidence_gaps": evidence_gaps,
        "note": (
            "Ye listing-risk signal hai; product ki physical authenticity ka "
            "proof nahi hai."
        ),
    }
