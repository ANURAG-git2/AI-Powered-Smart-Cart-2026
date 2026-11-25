from services.immersive_reviews import ImmersiveReviewService


def test_immersive_service_maps_public_reviews_and_caches_response():
    calls = []

    def fake_search(params):
        calls.append(params)
        return {
            "product_results": {
                "user_reviews": [
                    {
                        "title": "Useful daily phone",
                        "text": "Battery lasts one day and the display remains clear outdoors.",
                        "rating": 4,
                        "date": "Aug 20, 2026",
                        "source": "Demo Store",
                        "incentivized": "false",
                        "helpful": "1,234 people found this helpful",
                        "images": ["https://example.com/review.jpg"],
                        "reviewer_id": "reviewer-1",
                    },
                    {
                        "text": "BEST PRODUCT EVER!!! Must buy this phone right now!!!",
                        "rating": 5,
                        "date": "7 months ago",
                        "source": "Demo Store",
                        "incentivized": True,
                    },
                ]
            }
        }

    service = ImmersiveReviewService(
        api_key="test-key",
        search_runner=fake_search,
        cache_hours=1,
    )
    product = {"immersive_product_page_token": "page-token-123"}

    first = service.fetch_reviews(product)
    second = service.fetch_reviews(product)

    assert first == second
    assert len(calls) == 1
    assert calls[0]["engine"] == "google_immersive_product"
    assert calls[0]["page_token"] == "page-token-123"
    assert first["status"] == "ANALYZED"
    assert len(first["reviews"]) == 2
    assert first["reviews"][0]["rating"] == 4
    assert first["reviews"][0]["incentivized"] is False
    assert first["reviews"][0]["helpful_count"] == 1234
    assert first["reviews"][0]["has_photo"] is True
    assert first["reviews"][0]["reviewer_id"] == "reviewer-1"
    assert first["reviews"][1]["incentivized"] is True


def test_immersive_service_handles_missing_token_without_network_call():
    def fail_if_called(_params):
        raise AssertionError("Search runner should not be called without a token")

    service = ImmersiveReviewService(
        api_key="test-key",
        search_runner=fail_if_called,
    )

    result = service.fetch_reviews({"title": "Product without token"})

    assert result["status"] == "TOKEN_UNAVAILABLE"
    assert result["reviews"] == []


def test_immersive_service_can_extract_token_from_serpapi_url():
    captured = {}

    def fake_search(params):
        captured.update(params)
        return {"product_results": {"user_reviews": []}}

    service = ImmersiveReviewService(
        api_key="test-key",
        search_runner=fake_search,
    )

    result = service.fetch_reviews(
        {
            "serpapi_immersive_product_api": (
                "https://serpapi.com/search.json?engine=google_immersive_product"
                "&page_token=url-token"
            )
        }
    )

    assert captured["page_token"] == "url-token"
    assert result["status"] == "NO_REVIEWS"


def test_immersive_service_reads_nested_product_api_reviews_and_snippets():
    def fake_search(_params):
        return {
            "product_results": {
                "reviews_results": {
                    "user_reviews": {
                        "review": [
                            {
                                "title": "Comfortable for daily use",
                                "snippet": "The fabric stayed soft after several washes.",
                                "rating": "4.0 out of 5",
                                "extracted_date": "2026-08-24",
                                "name": "Example Reviews",
                            }
                        ]
                    }
                }
            }
        }

    service = ImmersiveReviewService(
        api_key="test-key",
        search_runner=fake_search,
    )

    result = service.fetch_reviews({"immersive_product_page_token": "nested-token"})

    assert result["status"] == "ANALYZED"
    assert len(result["reviews"]) == 1
    assert result["reviews"][0]["text"].startswith("Comfortable for daily use.")
    assert result["reviews"][0]["rating"] == 4
    assert result["reviews"][0]["date"] == "2026-08-24"
    assert result["reviews"][0]["source"] == "Example Reviews"


def test_immersive_service_reads_user_reviews_object_with_reviews_list():
    def fake_search(_params):
        return {
            "product_results": {
                "user_reviews": {
                    "reviews": [
                        {
                            "content": "Build quality feels solid after two months of use.",
                            "rating": 5,
                        }
                    ]
                }
            }
        }

    service = ImmersiveReviewService(
        api_key="test-key",
        search_runner=fake_search,
    )

    result = service.fetch_reviews({"immersive_product_page_token": "object-token"})

    assert result["status"] == "ANALYZED"
    assert result["reviews"][0]["rating"] == 5
    assert "Build quality" in result["reviews"][0]["text"]
