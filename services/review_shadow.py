"""Attach review-risk summaries without changing product recommendations."""

from __future__ import annotations

from typing import Any

from ai.review_detector import ReviewTrustDetector
from services.deal_score import extract_reviews
from services.immersive_reviews import ImmersiveReviewService


SHADOW_NOTE = (
    "Experimental shadow result: BUY / WAIT / AVOID recommendation mein "
    "review score abhi include nahi hai."
)


def _unavailable_summary(
    product: dict[str, Any],
    fetch_status: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "mode": "SHADOW",
        "fetch_status": fetch_status,
        "result": "UNAVAILABLE",
        "reported_review_count": extract_reviews(product.get("reviews")),
        "reviews_retrieved": 0,
        "reviews_analyzed": 0,
        "coverage": "NONE",
        "language_coverage": None,
        "languages_detected": {},
        "trust_score": None,
        "suspicious_probability": None,
        "promotion_risk": None,
        "defamation_risk": None,
        "duplicate_ratio": None,
        "burst_score": None,
        "incentivized_ratio": None,
        "reasons": [reason],
        "note": SHADOW_NOTE,
    }


def _analyzed_summary(
    product: dict[str, Any],
    reviews: list[dict[str, Any]],
    detector: ReviewTrustDetector,
) -> dict[str, Any]:
    try:
        analysis = detector.analyze_batch(reviews)
    except Exception:
        return _unavailable_summary(
            product,
            "ERROR",
            "Review model available data analyze nahi kar saka.",
        )

    risk = float(analysis["suspicious_probability"])
    if risk >= 65 and analysis["reviews_analyzed"] >= 3:
        result = "SUSPICIOUS"
    elif analysis["reviews_analyzed"] < 10:
        result = "UNCERTAIN"
    elif risk <= 35:
        result = "LOW_RISK"
    else:
        result = "UNCERTAIN"

    return {
        "mode": "SHADOW",
        "fetch_status": "ANALYZED",
        "result": result,
        "reported_review_count": extract_reviews(product.get("reviews")),
        "reviews_retrieved": len(reviews),
        "reviews_analyzed": analysis["reviews_analyzed"],
        "coverage": analysis["coverage"],
        "language_coverage": analysis["language_coverage"],
        "languages_detected": analysis["languages_detected"],
        "trust_score": analysis["trust_score"],
        "suspicious_probability": analysis["suspicious_probability"],
        "promotion_risk": analysis["promotion_risk"],
        "defamation_risk": analysis["defamation_risk"],
        "duplicate_ratio": analysis["duplicate_ratio"],
        "burst_score": analysis["burst_score"],
        "incentivized_ratio": analysis["incentivized_ratio"],
        "reasons": analysis["reasons"],
        "note": SHADOW_NOTE,
    }


def attach_review_shadow(
    products: list[dict[str, Any]],
    *,
    review_service: ImmersiveReviewService,
    detector: ReviewTrustDetector,
    product_limit: int = 3,
) -> list[dict[str, Any]]:
    """Return copied products with shadow summaries on the requested top items."""

    enriched = [dict(product) for product in products]
    candidates = enriched[: max(0, product_limit)]
    if not candidates:
        return enriched

    try:
        fetch_results = review_service.fetch_many(candidates)
    except Exception:
        fetch_results = [
            {
                "status": "ERROR",
                "reviews": [],
                "reason": "Review provider temporarily unavailable hai.",
            }
            for _ in candidates
        ]

    for product, fetched in zip(candidates, fetch_results):
        reviews = fetched.get("reviews", [])
        # Private hand-off for the product-level evidence collector.  It is
        # consumed and removed before API serialization.
        product["_review_evidence"] = {
            "fetch_status": str(fetched.get("status") or "ERROR"),
            "reviews": reviews if isinstance(reviews, list) else [],
        }
        if fetched.get("status") == "ANALYZED" and reviews:
            product["review_shadow"] = _analyzed_summary(
                product,
                reviews,
                detector,
            )
        else:
            product["review_shadow"] = _unavailable_summary(
                product,
                str(fetched.get("status") or "ERROR"),
                str(fetched.get("reason") or "Review data unavailable hai."),
            )

    return enriched
