import services.immersive_reviews as immersive_module
import services.product_search as search_module


class FakeGoogleSearch:
    instances = []

    def __init__(self, params):
        self.params = params
        self.timeout = 60000
        self.__class__.instances.append(self)

    def get_dict(self):
        if self.params["engine"] == "google_shopping":
            return {
                "shopping_results": [{
                    "title": "Demo Phone 128GB",
                    "source": "Amazon",
                    "price": "₹24,999",
                    "rating": 4.4,
                    "reviews": 120,
                }]
            }
        return {"product_results": {"user_reviews": []}}


def test_product_search_overrides_provider_library_timeout(monkeypatch):
    FakeGoogleSearch.instances.clear()
    monkeypatch.setattr(search_module, "GoogleSearch", FakeGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")

    results = search_module.ProductSearchService().search("phone", category="phone")

    assert results
    assert results[0]["_provider_query_category"] == "phone"
    assert (
        results[0]["_provider_category_evidence"]
        == "FILTERED_SHOPPING_CONTEXT"
    )
    assert "async" not in FakeGoogleSearch.instances[-1].params
    assert FakeGoogleSearch.instances[-1].timeout == search_module.SERPAPI_SEARCH_TIMEOUT_SECONDS
    assert FakeGoogleSearch.instances[-1].timeout <= 60


def test_product_search_stamps_context_only_after_accessory_filter(monkeypatch):
    class MixedGoogleSearch(FakeGoogleSearch):
        def get_dict(self):
            return {
                "shopping_results": [
                    {
                        "title": "Infinix Smart 20",
                        "source": "Amazon.in",
                        "price": "₹11,950",
                        "rating": 5.0,
                        "reviews": 7600,
                    },
                    {
                        "title": "Infinix Smart 20 protective phone case",
                        "source": "Amazon.in",
                        "price": "₹499",
                        "rating": 4.5,
                        "reviews": 300,
                    },
                ]
            }

    monkeypatch.setattr(search_module, "GoogleSearch", MixedGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")

    results = search_module.ProductSearchService().search(
        "smartphone under 20000",
        category="phone",
    )

    assert [item["title"] for item in results] == ["Infinix Smart 20"]
    assert results[0]["_provider_query_category"] == "phone"


def test_product_search_accessory_filter_uses_word_boundaries(monkeypatch):
    class BoundaryGoogleSearch(FakeGoogleSearch):
        def get_dict(self):
            return {
                "shopping_results": [
                    {
                        "title": "Lenovo Showcase Laptop 16GB RAM",
                        "source": "Amazon.in",
                        "price": "₹54,990",
                        "rating": 4.4,
                        "reviews": 120,
                    },
                    {
                        "title": "Laptop Protective Case",
                        "source": "Amazon.in",
                        "price": "₹499",
                        "rating": 4.2,
                        "reviews": 50,
                    },
                ]
            }

    monkeypatch.setattr(search_module, "GoogleSearch", BoundaryGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")

    results = search_module.ProductSearchService().search("laptop", category="laptop")

    assert [item["title"] for item in results] == ["Lenovo Showcase Laptop 16GB RAM"]


def test_product_search_polls_archive_until_async_result_is_ready(monkeypatch):
    class AsyncGoogleSearch(FakeGoogleSearch):
        def get_dict(self):
            return {"search_metadata": {"id": "safe-search-id", "status": "Processing"}}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "search_metadata": {"id": "safe-search-id", "status": "Success"},
                "shopping_results": [{
                    "title": "Demo Phone 128GB",
                    "source": "Amazon",
                    "price": "₹24,999",
                    "rating": 4.4,
                    "reviews": 120,
                }],
            }

    calls = []
    monkeypatch.setattr(search_module, "GoogleSearch", AsyncGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")
    monkeypatch.setattr(search_module, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        search_module.requests,
        "get",
        lambda url, **kwargs: calls.append((url, kwargs)) or FakeResponse(),
    )

    results = search_module.ProductSearchService().search("phone", category="phone")

    assert results[0]["title"] == "Demo Phone 128GB"
    assert calls[0][0].endswith("/safe-search-id.json")
    assert calls[0][1]["params"] == {"api_key": "test-key"}


def test_product_search_raises_on_explicit_provider_error(monkeypatch):
    class ErrorGoogleSearch(FakeGoogleSearch):
        def get_dict(self):
            return {
                "search_metadata": {"id": "failed", "status": "Error"},
                "error": "provider failed",
            }

    monkeypatch.setattr(search_module, "GoogleSearch", ErrorGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")

    try:
        search_module.ProductSearchService().search("phone", category="phone")
    except search_module.SearchProviderError as exc:
        assert "could not complete" in str(exc)
    else:
        raise AssertionError("provider errors must not be reported as empty results")


def test_product_search_treats_provider_no_results_as_empty_search(monkeypatch):
    class EmptyGoogleSearch(FakeGoogleSearch):
        def get_dict(self):
            return {
                "search_metadata": {"id": "empty", "status": "Success"},
                "error": "Google hasn't returned any results for this query.",
            }

    monkeypatch.setattr(search_module, "GoogleSearch", EmptyGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")

    assert search_module.ProductSearchService().search("misspelled product") == []


def test_product_search_returns_google_spelling_fix(monkeypatch):
    class SpellGoogleSearch(FakeGoogleSearch):
        def get_dict(self):
            return {
                "search_metadata": {"id": "spell", "status": "Success"},
                "search_information": {
                    "spelling_fix": "labubu doll in 10000",
                },
            }

    SpellGoogleSearch.instances.clear()
    monkeypatch.setattr(search_module, "GoogleSearch", SpellGoogleSearch)
    monkeypatch.setattr(search_module, "SERPAPI_KEY", "test-key")

    suggestion = search_module.ProductSearchService().suggest_spelling(
        "labubu toll in 10000"
    )

    assert suggestion == "labubu doll in 10000"
    params = SpellGoogleSearch.instances[-1].params
    assert params["engine"] == "google"
    assert params["nfpr"] == 0
    assert "async" not in params


def test_review_search_overrides_provider_library_timeout(monkeypatch):
    FakeGoogleSearch.instances.clear()
    monkeypatch.setattr(immersive_module, "GoogleSearch", FakeGoogleSearch)

    result = immersive_module._default_search_runner({
        "engine": "google_immersive_product", "page_token": "demo", "api_key": "test-key"
    })

    assert "product_results" in result
    assert FakeGoogleSearch.instances[-1].timeout == immersive_module.SERPAPI_REVIEW_TIMEOUT_SECONDS
    assert FakeGoogleSearch.instances[-1].timeout < 60
