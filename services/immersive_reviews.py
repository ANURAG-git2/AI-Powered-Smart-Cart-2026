"""Fetch public review data from SerpAPI's Immersive Product response."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import re
from time import monotonic
from typing import Any
from urllib.parse import parse_qs, urlparse

try:
    from serpapi import GoogleSearch
except ImportError:
    GoogleSearch = None

from config import (
    CACHE_HOURS,
    REVIEW_FETCH_MAX_REVIEWS,
    SERPAPI_KEY,
    SERPAPI_REVIEW_TIMEOUT_SECONDS,
)


SearchRunner = Callable[[dict[str, Any]], dict[str, Any]]


def _default_search_runner(params: dict[str, Any]) -> dict[str, Any]:
    if GoogleSearch is None:
        raise RuntimeError("google-search-results dependency is not installed.")
    search = GoogleSearch(params)
    search.timeout = SERPAPI_REVIEW_TIMEOUT_SECONDS
    return search.get_dict()


def _optional_rating(value: Any) -> float | None:
    if isinstance(value, str):
        match = re.search(r"(?<!\d)([1-5](?:\.\d+)?)(?!\d)", value)
        if match:
            value = match.group(1)
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return None
    return rating if 1 <= rating <= 5 else None


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _helpful_count(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0, int(value))
    match = re.search(r"\d[\d,]*", str(value))
    return int(match.group(0).replace(",", "")) if match else None


def _has_photo(review: dict[str, Any]) -> bool:
    for key in ("images", "photos", "photo", "image"):
        value = review.get(key)
        if isinstance(value, (list, dict)) and value:
            return True
        if isinstance(value, str) and value.strip():
            return True
    return False


class ImmersiveReviewService:
    """Retrieve and normalize available reviews without exposing the API key."""

    def __init__(
        self,
        *,
        api_key: str = SERPAPI_KEY,
        search_runner: SearchRunner = _default_search_runner,
        max_reviews: int = REVIEW_FETCH_MAX_REVIEWS,
        cache_hours: int = CACHE_HOURS,
    ):
        self.api_key = str(api_key).strip()
        self.search_runner = search_runner
        self.max_reviews = max(1, min(int(max_reviews), 100))
        self.cache_seconds = max(0, int(cache_hours)) * 60 * 60
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    @staticmethod
    def _page_token(product: dict[str, Any]) -> str:
        direct_token = str(product.get("immersive_product_page_token") or "").strip()
        if direct_token:
            return direct_token

        api_url = str(product.get("serpapi_immersive_product_api") or "").strip()
        if not api_url:
            return ""
        return str(parse_qs(urlparse(api_url).query).get("page_token", [""])[0]).strip()

    def _cached(self, token: str) -> dict[str, Any] | None:
        cached = self._cache.get(token)
        if not cached:
            return None
        saved_at, result = cached
        if self.cache_seconds and monotonic() - saved_at <= self.cache_seconds:
            return result
        self._cache.pop(token, None)
        return None

    @staticmethod
    def _review_candidates(product_results: dict[str, Any]) -> list[dict[str, Any]]:
        """Read the known flat and nested SerpAPI review response layouts."""

        def unpack(value: Any) -> list[dict[str, Any]]:
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
            if not isinstance(value, dict):
                return []
            for key in ("review", "reviews"):
                nested = value.get(key)
                if isinstance(nested, list):
                    return [item for item in nested if isinstance(item, dict)]
                if isinstance(nested, dict):
                    return [nested]
            return []

        candidates = unpack(product_results.get("user_reviews"))
        reviews_results = product_results.get("reviews_results")
        if isinstance(reviews_results, dict):
            candidates.extend(unpack(reviews_results.get("user_reviews")))
            candidates.extend(unpack(reviews_results.get("reviews")))
        return candidates

    @staticmethod
    def _normalize_review(review: dict[str, Any]) -> dict[str, Any] | None:
        title = str(review.get("title") or "").strip()
        text = str(
            review.get("text")
            or review.get("snippet")
            or review.get("review")
            or review.get("content")
            or ""
        ).strip()
        if title and title.lower() not in text.lower():
            text = f"{title}. {text}".strip()
        if len(text) < 10:
            return None

        return {
            "text": text[:10_000],
            "rating": _optional_rating(review.get("rating")),
            "date": str(review.get("date") or review.get("extracted_date") or "").strip()
            or None,
            "incentivized": _boolean(review.get("incentivized")),
            "source": str(review.get("source") or review.get("name") or "").strip()
            or None,
            "helpful_count": _helpful_count(
                review.get("helpful")
                or review.get("helpful_count")
                or review.get("helpful_votes")
            ),
            "has_photo": _has_photo(review),
            # Stored for future graph construction only.  A display name is
            # not treated as a stable reviewer ID.
            "reviewer_id": str(
                review.get("reviewer_id")
                or review.get("user_id")
                or review.get("author_id")
                or ""
            ).strip() or None,
        }

    def fetch_reviews(self, product: dict[str, Any]) -> dict[str, Any]:
        token = self._page_token(product)
        if not token:
            return {
                "status": "TOKEN_UNAVAILABLE",
                "reviews": [],
                "reason": "Is listing ke liye Immersive Product token available nahi hai.",
            }
        if not self.api_key:
            return {
                "status": "CONFIGURATION_ERROR",
                "reviews": [],
                "reason": "SERPAPI_KEY configure nahi hai.",
            }

        cached = self._cached(token)
        if cached is not None:
            return cached

        params = {
            "engine": "google_immersive_product",
            "page_token": token,
            "api_key": self.api_key,
        }
        try:
            payload = self.search_runner(params)
        except Exception:
            return {
                "status": "ERROR",
                "reviews": [],
                "reason": "Review provider request complete nahi hui.",
            }

        if payload.get("error"):
            result = {
                "status": "ERROR",
                "reviews": [],
                "reason": "Review provider ne product details return nahi ki.",
            }
        else:
            product_results = payload.get("product_results")
            if not isinstance(product_results, dict):
                product_results = {}
            normalized_reviews = []
            for review in self._review_candidates(product_results):
                normalized = self._normalize_review(review)
                if normalized is not None:
                    normalized_reviews.append(normalized)
                if len(normalized_reviews) >= self.max_reviews:
                    break
            result = {
                "status": "ANALYZED" if normalized_reviews else "NO_REVIEWS",
                "reviews": normalized_reviews,
                "reason": (
                    "Available public reviews retrieve ho gaye."
                    if normalized_reviews
                    else "Immersive Product response mein usable reviews nahi mile."
                ),
            }

        if self.cache_seconds:
            self._cache[token] = (monotonic(), result)
        return result

    def fetch_many(self, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not products:
            return []
        with ThreadPoolExecutor(max_workers=min(3, len(products))) as executor:
            return list(executor.map(self.fetch_reviews, products))
