"""Evidence-aware, explainable product value scoring.

Deal Score V2 is a deterministic multi-criteria score. Hard relevance and
safety decisions remain outside the score; this module measures value while
shrinking ratings with little evidence and applying transparent risk penalties.
"""

from __future__ import annotations

import math
import re
from typing import Any

from services.seller_verification import TRUSTED_STORES, assess_seller_verification

DEAL_SCORE_VERSION = "v2.2-seller-evidence"

# Components total 100 before evidence/risk penalties. Preferences alter the
# trade-off without bypassing mandatory requirements or listing-safety gates.
SCORE_WEIGHTS = {
    "BALANCED": {
        "price": 30, "rating": 35, "review_volume": 15,
        "delivery": 5, "store_trust": 10, "data_confidence": 5,
    },
    "QUALITY": {
        "price": 20, "rating": 45, "review_volume": 20,
        "delivery": 3, "store_trust": 7, "data_confidence": 5,
    },
    "LOWEST_PRICE": {
        "price": 60, "rating": 20, "review_volume": 5,
        "delivery": 5, "store_trust": 5, "data_confidence": 5,
    },
}


def extract_price(price: Any) -> float:
    if price is None or isinstance(price, bool):
        return 999999
    if isinstance(price, (int, float)):
        value = float(price)
        return value if math.isfinite(value) and value > 0 else 999999
    text = str(price).strip()
    if not text or text.startswith("-"):
        return 999999
    match = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    if not match:
        return 999999
    try:
        value = float(match.group(0).replace(",", ""))
    except (TypeError, ValueError):
        return 999999
    return value if math.isfinite(value) and value > 0 else 999999


def extract_reviews(reviews: Any) -> int:
    if not reviews:
        return 0
    value = str(reviews).replace(",", "")
    match = re.search(r"\d+(?:\.\d+)?", value)
    if not match:
        return 0
    number = float(match.group(0))
    lowered = value.casefold()
    if "k" in lowered:
        number *= 1_000
    elif "m" in lowered:
        number *= 1_000_000
    return max(0, int(number))


def delivery_days(delivery: Any) -> int:
    value = str(delivery or "").casefold()
    if "today" in value:
        return 0
    if "tomorrow" in value or "1 day" in value:
        return 1
    match = re.search(r"\b(\d+)\s*days?\b", value)
    if match:
        return max(0, int(match.group(1)))
    # Unknown delivery is not treated as fast delivery.
    return 7


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _rating(product: dict[str, Any]) -> float | None:
    try:
        value = float(product.get("rating"))
    except (TypeError, ValueError):
        return None
    return value if 1 <= value <= 5 else None


def _bayesian_rating(
    rating: float | None,
    reviews: int,
    *,
    prior_rating: float,
    prior_strength: int = 20,
) -> float | None:
    """Shrink low-volume ratings toward the peer prior."""

    if rating is None:
        return None
    # Marketplace candidate ratings are often uniformly high. Keep the prior
    # conservative so one tiny 5-star sample cannot inherit an inflated peer
    # median and jump above established products.
    prior = _clamp(float(prior_rating), 3.5, 4.3)
    evidence = max(0, int(reviews))
    return (evidence * rating + prior_strength * prior) / (evidence + prior_strength)


def _price_utility(
    price: float,
    *,
    min_price: float,
    median_price: float,
    preference: str,
    query_understanding: dict[str, Any] | None,
) -> float:
    if price == 999999 or price <= 0:
        return 0.0

    context = query_understanding or {}
    intent = str(context.get("price_intent") or "NONE").upper()
    target = context.get("price_target")
    low = context.get("price_min")
    high = context.get("price_max") or context.get("budget_max")

    if intent in {"RANGE", "AROUND"} and (
        target or (low is not None and high is not None)
    ):
        center = float(
            target if target is not None else (float(low) + float(high)) / 2
        )
        span = max(
            center * 0.10,
            abs(float(high or center) - float(low or center)) / 2,
            1.0,
        )
        return _clamp(1.0 - abs(price - center) / (span * 2))

    if preference == "LOWEST_PRICE":
        return _clamp(min_price / price if min_price > 0 else 0.0)

    market_value = (
        _clamp((median_price / price) if median_price > 0 else 0.0, 0.55, 1.10)
        / 1.10
    )
    if intent == "MAXIMUM" and high:
        budget = float(high)
        if price > budget:
            return 0.0
        headroom = _clamp((budget - price) / budget)
        # Being far below budget is not automatically proof of a better product.
        return _clamp(0.80 * market_value + 0.20 * headroom)
    return _clamp(market_value)


def _risk_penalty(product: dict[str, Any]) -> tuple[float, list[str]]:
    """Penalize observed risk, never the mere absence of evidence."""

    penalty = 0.0
    reasons: list[str] = []

    listing = product.get("listing_risk") or {}
    listing_status = str(listing.get("status") or "")
    if listing_status == "HIGH_RISK":
        penalty += 35
        reasons.append("high listing risk")
    elif listing_status == "VERIFY" and float(listing.get("risk_score") or 0) >= 30:
        penalty += 12
        reasons.append("observed listing risk needs verification")

    match_status = str(
        (product.get("specification_match") or {}).get("status") or ""
    )
    if match_status == "MISMATCH":
        penalty += 35
        reasons.append("mandatory requirement mismatch")
    elif match_status == "NOT_VERIFIED":
        penalty += 10
        reasons.append("requirements not verified")
    elif match_status == "PARTIAL_MATCH":
        penalty += 6
        reasons.append("requirements partially verified")

    relevance = str(
        (product.get("generic_relevance") or {}).get("status") or ""
    )
    if relevance == "IRRELEVANT":
        penalty += 40
        reasons.append("irrelevant/accessory result")
    elif relevance == "POSSIBLE":
        penalty += 8
        reasons.append("weak relevance evidence")

    return min(70.0, penalty), reasons


def _evidence_assessment(product: dict[str, Any]) -> tuple[str, list[str]]:
    """Classify decision confidence separately from listing/product risk."""

    reasons: list[str] = []
    rating = _rating(product)
    reviews = extract_reviews(product.get("reviews"))
    if rating is None:
        reasons.append("rating unavailable")
    if reviews == 0:
        reasons.append("review evidence unavailable")
    elif reviews < 5:
        reasons.append("review sample too small")
    elif reviews < 20:
        reasons.append("review sample limited")

    if rating is None or reviews < 5:
        status = "INSUFFICIENT"
    elif reviews < 20:
        status = "LIMITED"
    else:
        status = "SUFFICIENT"
    return status, reasons


def calculate_deal_score_breakdown(
    product: dict[str, Any],
    min_price: float,
    max_reviews: int,
    preference: str = "BALANCED",
    *,
    median_price: float | None = None,
    peer_rating_prior: float = 4.0,
    review_reference: int | None = None,
    query_understanding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    preference = str(preference or "BALANCED").upper()
    if preference not in SCORE_WEIGHTS:
        preference = "BALANCED"
    weights = SCORE_WEIGHTS[preference]

    price = extract_price(product.get("price"))
    rating = _rating(product)
    reviews = extract_reviews(product.get("reviews"))
    days = delivery_days(product.get("delivery"))
    median = float(
        median_price or min_price or (price if price != 999999 else 0)
    )

    price_score = _price_utility(
        price,
        min_price=min_price,
        median_price=median,
        preference=preference,
        query_understanding=query_understanding,
    ) * weights["price"]

    adjusted_rating = _bayesian_rating(
        rating,
        reviews,
        prior_rating=peer_rating_prior,
    )
    rating_score = (
        _clamp((adjusted_rating - 2.5) / 2.5) * weights["rating"]
        if adjusted_rating is not None
        else 0.0
    )

    reference = max(10, int(review_reference or max_reviews or 10))
    review_utility = _clamp(math.log1p(reviews) / math.log1p(reference))
    review_score = review_utility * weights["review_volume"]

    if days <= 1:
        delivery_score = weights["delivery"]
    elif days <= 3:
        delivery_score = weights["delivery"] * 0.75
    elif days <= 5:
        delivery_score = weights["delivery"] * 0.45
    else:
        delivery_score = 0.0

    seller = product.get("seller_verification") or assess_seller_verification(product)
    seller_confidence = _clamp(float(seller.get("score") or 0) / 100)
    trust_score = weights["store_trust"] * seller_confidence

    evidence_fields = [
        price != 999999,
        rating is not None,
        reviews > 0,
        bool(str(product.get("source") or "").strip()),
        bool(str(product.get("delivery") or "").strip()),
    ]
    data_completeness = sum(evidence_fields) / len(evidence_fields)
    confidence_score = data_completeness * weights["data_confidence"]

    base_total = (
        price_score
        + rating_score
        + review_score
        + delivery_score
        + trust_score
        + confidence_score
    )
    risk_penalty, penalty_reasons = _risk_penalty(product)
    evidence_status, evidence_reasons = _evidence_assessment(product)
    total = _clamp(base_total - risk_penalty, 0.0, 100.0)

    return {
        "version": DEAL_SCORE_VERSION,
        "preference": preference,
        "weights": dict(weights),
        "price": round(price_score, 2),
        "rating": round(rating_score, 2),
        "review_volume": round(review_score, 2),
        "delivery": round(delivery_score, 2),
        "store_trust": round(trust_score, 2),
        "data_confidence": round(confidence_score, 2),
        "bayesian_rating": (
            round(adjusted_rating, 3) if adjusted_rating is not None else None
        ),
        "review_evidence_ratio": round(review_utility, 3),
        "data_completeness": round(data_completeness, 3),
        "evidence_status": evidence_status,
        "evidence_reasons": evidence_reasons,
        "base_total": round(base_total, 2),
        "risk_penalty": round(risk_penalty, 2),
        "penalty_reasons": penalty_reasons,
        "total": round(total, 2),
    }


def calculate_deal_score(
    product: dict[str, Any],
    min_price: float,
    max_reviews: int,
    preference: str = "BALANCED",
    **kwargs: Any,
) -> float:
    """Backward-compatible total score used by existing callers."""

    return calculate_deal_score_breakdown(
        product, min_price, max_reviews, preference, **kwargs
    )["total"]
