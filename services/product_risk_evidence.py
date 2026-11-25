"""Build honest partial product-risk evidence from live shopping payloads.

The research model requires an exact 28-feature vector.  SerpAPI normally
exposes only a subset of those inputs, so this module records the compatible
features that can be computed without inventing or imputing the rest.
"""

from __future__ import annotations

from datetime import datetime, timezone
from statistics import mean, pstdev
from typing import Any

from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA
from services.deal_score import extract_reviews


def _number(value: Any) -> float | None:
    try:
        if value in (None, "") or isinstance(value, bool):
            return None
        parsed = float(value)
        return parsed
    except (TypeError, ValueError):
        return None


def _absolute_date(value: Any) -> datetime | None:
    """Parse only absolute dates; relative dates are not stable evidence."""

    text = str(value or "").strip()
    if not text or " ago" in text.casefold():
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        parsed = None
    if parsed is None:
        for pattern in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%Y/%m/%d"):
            try:
                parsed = datetime.strptime(text, pattern)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def collect_partial_product_features(
    product: dict[str, Any], reviews: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Return observed compatible features plus an explicit missing-feature list."""

    reviews = [item for item in (reviews or []) if isinstance(item, dict)]
    features: dict[str, float] = {}

    reported_reviews = extract_reviews(product.get("reviews"))
    observed_review_count = reported_reviews or len(reviews)
    if observed_review_count > 0:
        features["n_of_reviews"] = float(observed_review_count)

    listing_rating = _number(product.get("rating"))
    review_ratings = [
        rating
        for rating in (_number(item.get("rating")) for item in reviews)
        if rating is not None and 1 <= rating <= 5
    ]
    if listing_rating is not None and 1 <= listing_rating <= 5:
        features["avg_review_rating"] = listing_rating
    elif review_ratings:
        features["avg_review_rating"] = float(mean(review_ratings))

    if review_ratings:
        features["share_1star"] = sum(rating == 1 for rating in review_ratings) / len(review_ratings)
        features["share_5star"] = sum(rating == 5 for rating in review_ratings) / len(review_ratings)

    lengths = [len(str(item.get("text") or "")) for item in reviews if item.get("text")]
    if lengths:
        features["std_review_len"] = float(pstdev(lengths))

    # Normalization always records whether a review carried photo evidence.
    if reviews and all("has_photo" in item for item in reviews):
        features["share_photo"] = sum(bool(item["has_photo"]) for item in reviews) / len(reviews)

    helpful_observations = [
        _number(item.get("helpful_count"))
        for item in reviews
        if item.get("helpful_count") is not None
    ]
    if helpful_observations:
        features["share_helpful_reviews"] = (
            sum(value > 0 for value in helpful_observations if value is not None)
            / len(helpful_observations)
        )

    dates = sorted(
        parsed
        for parsed in (_absolute_date(item.get("date")) for item in reviews)
        if parsed is not None
    )
    if len(dates) >= 2:
        gaps = [
            max(0.0, (current - previous).total_seconds() / 86400)
            for previous, current in zip(dates, dates[1:])
        ]
        features.update(
            avg_days_between_reviews=float(mean(gaps)),
            stdev_days_between_reviews=float(pstdev(gaps)),
            max_days_between_reviews=float(max(gaps)),
            min_days_between_reviews=float(min(gaps)),
        )

    missing = [name for name in FEATURE_NAMES if name not in features]
    groups = {
        "review": sum(name in features for name in FEATURE_NAMES[:12]),
        "network": sum(name in features for name in FEATURE_NAMES[12:16]),
        "image": sum(name in features for name in FEATURE_NAMES[16:]),
    }
    return {
        "feature_schema": FEATURE_SCHEMA,
        "features": features,
        "available_feature_count": len(features),
        "missing_features": missing,
        "feature_group_counts": groups,
        "reviews_observed": len(reviews),
        "complete": not missing,
    }
