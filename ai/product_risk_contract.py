"""Versioned precomputed replication features; changes require retraining."""

import math
from typing import Any

FEATURE_SCHEMA = "pnas2022-product28-v1"
REVIEW_FEATURES = [
    "tfidf_review_body", "n_of_reviews", "avg_review_rating",
    "avg_days_between_reviews", "stdev_days_between_reviews",
    "max_days_between_reviews", "min_days_between_reviews",
    "share_helpful_reviews", "share_1star", "share_5star", "share_photo", "std_review_len",
]
NETWORK_FEATURES = ["pagerank", "w_degree", "clustering_coef", "eigenvector_cent"]
IMAGE_FEATURES = [
    "min_sim", "max_sim", "mean_sim", "std_sim",
    "min_sim_review", "max_sim_review", "mean_sim_review", "std_sim_review",
    "min_sim_product", "max_sim_product", "mean_sim_product", "std_sim_product",
]
FEATURE_NAMES = REVIEW_FEATURES + NETWORK_FEATURES + IMAGE_FEATURES


def validate_features(features: dict[str, Any]) -> tuple[dict[str, float], list[str], list[str]]:
    """Reject incomplete, non-finite and impossible input without imputation."""
    values, missing, invalid = {}, [], []
    for name in FEATURE_NAMES:
        raw = features.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            missing.append(name)
            continue
        try:
            if isinstance(raw, bool):
                raise ValueError("Boolean is not evidence")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError("Non-finite evidence")
            if name.startswith(("min_sim", "max_sim", "mean_sim")):
                valid = -1 <= value <= 1
            elif name.startswith("share_") or name in {"pagerank", "clustering_coef", "eigenvector_cent"}:
                valid = 0 <= value <= 1
            elif name == "avg_review_rating":
                valid = 1 <= value <= 5
            elif name in {"n_of_reviews", "w_degree"}:
                valid = value >= (1 if name == "n_of_reviews" else 0) and value.is_integer()
            else:
                valid = value >= 0
            if not valid:
                raise ValueError("Out of range")
            values[name] = value
        except (TypeError, ValueError, OverflowError):
            invalid.append(name)
    groups = [
        ("min_days_between_reviews", "avg_days_between_reviews", "max_days_between_reviews"),
        *[(f"min_sim{s}", f"mean_sim{s}", f"max_sim{s}") for s in ("", "_review", "_product")],
    ]
    for low, mean, high in groups:
        if all(name in values for name in (low, mean, high)):
            if not values[low] - 1e-8 <= values[mean] <= values[high] + 1e-8:
                invalid.extend((low, mean, high))
    if values.get("share_1star", 0) + values.get("share_5star", 0) > 1.00000001:
        invalid.extend(("share_1star", "share_5star"))
    return values, missing, sorted(set(invalid))
