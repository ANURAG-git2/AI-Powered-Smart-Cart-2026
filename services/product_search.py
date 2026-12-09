
try:
    from serpapi import GoogleSearch
except ImportError:
    GoogleSearch = None
import re
import requests
from time import monotonic, sleep
from urllib.parse import quote
from config import (
    SERPAPI_KEY,
    LOCATION,
    COUNTRY,
    LANGUAGE,
    RESULT_COUNT,
    SERPAPI_SEARCH_TIMEOUT_SECONDS,
)
from services.data_cleaner import clean_results


class SearchConfigurationError(RuntimeError):
    """Raised when live product search is not configured on this machine."""


class SearchProviderError(RuntimeError):
    """Raised when SerpAPI completed the request with an explicit failure."""


def _is_no_results_error(message):
    """Recognize provider messages that mean an empty search, not an outage."""

    normalized = str(message or "").strip().casefold()
    return any(
        marker in normalized
        for marker in (
            "hasn't returned any results",
            "has not returned any results",
            "no results for this query",
            "did not return any results",
        )
    )


class ProductSearchService:

    @staticmethod
    def _wait_for_async_result(initial: dict) -> dict:
        """Poll SerpAPI's archive instead of holding one fragile HTTP request open."""

        result = initial if isinstance(initial, dict) else {}
        metadata = result.get("search_metadata") or {}
        status = str(metadata.get("status") or "").casefold()
        search_id = str(metadata.get("id") or "").strip()
        if result.get("shopping_results") or status in {"success", "error"}:
            return result
        if not search_id or status not in {"queued", "processing"}:
            return result

        deadline = monotonic() + SERPAPI_SEARCH_TIMEOUT_SECONDS
        archive_url = f"https://serpapi.com/searches/{quote(search_id, safe='')}.json"
        while monotonic() < deadline:
            sleep(1)
            remaining = max(1, int(deadline - monotonic()))
            response = requests.get(
                archive_url,
                params={"api_key": SERPAPI_KEY},
                timeout=(5, min(10, remaining)),
            )
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise SearchProviderError("SerpAPI archive returned an invalid payload")
            metadata = result.get("search_metadata") or {}
            status = str(metadata.get("status") or "").casefold()
            if status == "success" or result.get("shopping_results"):
                return result
            if status == "error" or result.get("error"):
                return result

        raise requests.Timeout("SerpAPI async search did not finish before the deadline")
    CATEGORY_ACCESSORY_TERMS = {
        "laptop": {
            "cover", "case", "screen guard", "tempered", "battery",
            "charger", "cable", "earphone", "headphone", "laptop stand",
        },
        "phone": {
            "cover", "case", "back cover", "screen guard", "tempered",
            "battery", "charger", "cable",
        },
        "tablet": {
            "cover", "case", "screen guard", "tempered", "charger", "cable",
        },
        "television": {"remote", "wall mount", "cover", "screen protector"},
        "headphones": {"ear pad", "earpad", "replacement cable", "carry case"},
        "camera": {"camera bag", "battery", "charger", "lens cap", "strap"},
        "pants": {"belt", "buckle"},
        "shoes": {"shoe lace", "shoelace", "insole"},
    }

    def suggest_spelling(self, product_name):
        """Return Google's spelling suggestion without treating it as a product result."""

        product_name = str(product_name).strip()
        if not product_name:
            return None
        if not SERPAPI_KEY or GoogleSearch is None:
            return None

        params = {
            "engine": "google",
            "q": product_name,
            "location": LOCATION,
            "gl": COUNTRY,
            "hl": LANGUAGE,
            "nfpr": 0,
            "api_key": SERPAPI_KEY,
        }
        try:
            search = GoogleSearch(params)
            search.timeout = SERPAPI_SEARCH_TIMEOUT_SECONDS
            results = self._wait_for_async_result(search.get_dict())
        except (requests.RequestException, ValueError, TypeError):
            return None

        information = results.get("search_information") or {}
        raw_suggestions = (
            information.get("showing_results_for"),
            information.get("spelling_fix"),
        )
        original_key = product_name.casefold()
        for raw in raw_suggestions:
            for suggestion in str(raw or "").splitlines():
                cleaned = " ".join(suggestion.split()).strip()
                if 2 <= len(cleaned) <= 120 and cleaned.casefold() != original_key:
                    return cleaned
        return None

    def search(self, product_name, *, category=None):

        product_name = str(product_name).strip()

        if not product_name:
            raise ValueError("Product name is required.")

        if not SERPAPI_KEY:
            raise SearchConfigurationError(
                "SERPAPI_KEY is not configured. Add a rotated key to the local .env file."
            )

        if GoogleSearch is None:
            raise SearchConfigurationError(
                "google-search-results dependency is not installed."
            )

        params = {
            "engine": "google_shopping",
            "q": product_name,
            "location": LOCATION,
            "gl": COUNTRY,
            "hl": LANGUAGE,
            "num": RESULT_COUNT,
            "api_key": SERPAPI_KEY,
        }

        search = GoogleSearch(params)
        # Use the normal synchronous response first. Forced async searches can
        # remain queued even while the same provider request is already able to
        # return results. The bounded timeout still prevents an endless UI
        # spinner. _wait_for_async_result remains as a compatibility guard if
        # the provider ever returns a queued/processing response anyway.
        search.timeout = SERPAPI_SEARCH_TIMEOUT_SECONDS
        results = self._wait_for_async_result(search.get_dict())

        metadata = results.get("search_metadata") or {}
        provider_error = results.get("error")
        if _is_no_results_error(provider_error):
            # Google Shopping sometimes reports a valid zero-result search in
            # the payload's ``error`` field.  Returning an empty list lets the
            # agent try a corrected/fallback query instead of showing a false
            # service-outage message.
            return []
        if provider_error or str(metadata.get("status") or "").casefold() == "error":
            raise SearchProviderError("SerpAPI could not complete the shopping search")

        products = results.get("shopping_results", [])
        if not isinstance(products, list):
            raise SearchProviderError("SerpAPI returned invalid shopping results")

        # Accessory filtering is category-aware.  A global "headphone" block,
        # for example, would delete the exact products from a headphone search.
        provider_query_category = str(category or "").strip().casefold()
        blocked = self.CATEGORY_ACCESSORY_TERMS.get(provider_query_category, set())

        filtered = []

        for p in products:

            title = str(p.get("title", "")).lower()

            if any(
                re.search(rf"(?<!\w){re.escape(word)}s?(?!\w)", title)
                for word in blocked
            ):
                continue

            provider_evidence = {"search_provider": "serpapi"}
            if provider_query_category:
                # This is deliberately attached only after the category-aware
                # accessory gate above.  The specification matcher may use the
                # filtered Google Shopping context when a genuine model name
                # (for example "Infinix Smart 20") does not repeat the generic
                # word "phone" in its title.
                provider_evidence.update(
                    {
                        "_provider_query_category": provider_query_category,
                        "_provider_category_evidence": "FILTERED_SHOPPING_CONTEXT",
                    }
                )

            filtered.append({**p, **provider_evidence})

        # Clean once, after accessory filtering is fully done
        filtered = clean_results(filtered)

        return filtered

