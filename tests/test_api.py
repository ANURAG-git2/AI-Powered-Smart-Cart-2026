from fastapi.testclient import TestClient

import api.main as api_main
import database.database as database_module


class FakeSearchService:
    def search(self, query, *, category=None):
        assert query == "phone under 30000"
        assert category == "phone"
        return [
            {
                "title": "Demo Phone 128GB",
                "source": "Amazon",
                "price": "₹24,999",
                "rating": 4.4,
                "reviews": 1200,
                "delivery": "Tomorrow",
                "product_link": "https://example.com/demo-phone",
                "immersive_product_page_token": "demo-phone-token",
            },
            {
                "title": "Value Phone 128GB",
                "source": "Croma",
                "price": "₹22,999",
                "rating": 4.1,
                "reviews": 420,
                "delivery": "2 days",
                "product_link": "https://example.com/value-phone",
                "immersive_product_page_token": "value-phone-token",
            },
        ]


class FakeUnavailableReviewService:
    def fetch_many(self, products):
        return [
            {
                "status": "NO_REVIEWS",
                "reviews": [],
                "reason": "Mock response mein reviews nahi hain.",
            }
            for _ in products
        ]


class FakeReviewService:
    def fetch_many(self, products):
        reviews = [
            {
                "text": (
                    "Battery lasts one day and the display is clear, "
                    "but the camera is average at night."
                ),
                "rating": 4,
                "date": "2026-08-20",
                "source": "Demo Store",
                "incentivized": False,
            },
            {
                "text": "BEST PRODUCT EVER!!! Must buy this amazing phone right now!!!",
                "rating": 5,
                "date": "2026-08-21",
                "source": "Demo Store",
                "incentivized": True,
            },
            {
                "text": (
                    "After two weeks the speaker stopped working and support "
                    "replaced it under warranty."
                ),
                "rating": 3,
                "date": "2026-08-22",
                "source": "Demo Store",
                "incentivized": False,
            },
        ]
        return [
            {
                "status": "ANALYZED",
                "reviews": reviews,
                "reason": "Mock reviews retrieved.",
            }
            for _ in products
        ]


class FakeFallbackSearchService:
    def __init__(self):
        self.queries = []

    def search(self, query, *, category=None):
        self.queries.append((query, category))
        if query == "ihava pant":
            return []
        return [
            {
                "title": "Men Regular Fit Cotton Pants",
                "source": "Amazon",
                "price": "₹1,499",
                "rating": 4.3,
                "reviews": 240,
            }
        ]


class FakeOpenCategorySearchService:
    def search(self, query, *, category=None):
        assert query == "smartwatch under 10000"
        assert category is None
        return [
            {
                "title": "Noise ColorFit Smartwatch AMOLED GPS",
                "source": "Amazon.in",
                "price": "₹6,999",
                "rating": 4.4,
                "reviews": 1200,
            },
            {
                "title": "Smartwatch Charging Cable Replacement",
                "source": "Amazon.in",
                "price": "₹499",
                "rating": 4.5,
                "reviews": 300,
            },
        ]


def test_health_endpoint_reports_service_status():
    client = TestClient(api_main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "live_search_configured" in response.json()


def test_search_and_history_vertical_slice(monkeypatch, tmp_path):
    database_module.DATABASE_NAME = str(tmp_path / "shopping-test.db")
    monkeypatch.setattr(api_main, "get_search_service", FakeSearchService)
    monkeypatch.setattr(
        api_main,
        "get_review_service",
        lambda: FakeUnavailableReviewService(),
    )
    client = TestClient(api_main.app)

    search_response = client.post(
        "/api/v1/search",
        json={
            "query": "phone under 30000",
            "limit": 2,
            "include_links": False,
        },
    )

    assert search_response.status_code == 200
    payload = search_response.json()
    assert payload["query"] == "phone under 30000"
    assert payload["agent_status"] == "COMPLETED"
    assert [step["stage"] for step in payload["agent_trace"]] == [
        "UNDERSTAND",
        "AI_PLAN",
        "SEARCH",
        "ANALYZE",
        "REVIEW",
        "EXPLAIN",
        "FINALIZE",
    ]
    assert payload["interpreted_query"]["category"] == "phone"
    assert payload["interpreted_query"]["budget_max"] == 30000
    assert payload["total_results"] == 2
    assert payload["best_product"]["rank"] == 1
    assert payload["results"][0]["recommendation_reason"]
    assert payload["results"][0]["specification_match"]["status"] == "EXACT_MATCH"
    assert any(
        item["price_comparison"]["position"] == "LOWEST"
        for item in payload["results"]
    )
    assert payload["results"][0]["quality_signal"]["status"] in {"STRONG", "MODERATE"}
    assert "PRICE_COMPARISON" in payload["interpreted_query"]["activated_checks"]
    assert payload["results"][0]["review_shadow"]["result"] == "UNAVAILABLE"

    history_response = client.get("/api/v1/history?limit=10")

    assert history_response.status_code == 200
    history_payload = history_response.json()
    assert history_payload["total_records"] == 2
    assert history_payload["records"][0]["product_name"] == "phone under 30000"
    assert history_payload["records"][0]["query_text"] == "phone under 30000"
    assert {
        item["product_title"] for item in history_payload["records"]
    } == {"Demo Phone 128GB", "Value Phone 128GB"}

    record_id = history_payload["records"][0]["id"]
    record_response = client.get(f"/api/v1/history/{record_id}")
    assert record_response.status_code == 200
    assert record_response.json()["query_text"] == "phone under 30000"

    feedback_response = client.patch(
        f"/api/v1/history/{record_id}/feedback",
        json={"feedback": "INCORRECT", "note": "Top option query se match nahi hua."},
    )
    assert feedback_response.status_code == 200
    assert feedback_response.json()["user_feedback"] == "INCORRECT"
    assert feedback_response.json()["updated_at"] is not None

    delete_response = client.delete(f"/api/v1/history/{record_id}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {"deleted": True, "record_id": record_id}
    assert client.get(f"/api/v1/history/{record_id}").status_code == 404


def test_search_attaches_review_shadow_without_changing_recommendation(
    monkeypatch,
    tmp_path,
):
    database_module.DATABASE_NAME = str(tmp_path / "shopping-shadow-test.db")
    monkeypatch.setattr(api_main, "REVIEW_SHADOW_PRODUCT_LIMIT", 1)
    monkeypatch.setattr(api_main, "get_search_service", FakeSearchService)
    monkeypatch.setattr(api_main, "get_review_service", lambda: FakeReviewService())
    client = TestClient(api_main.app)

    without_shadow = client.post(
        "/api/v1/search",
        json={
            "query": "phone under 30000",
            "limit": 2,
            "include_links": False,
            "include_review_shadow": False,
        },
    ).json()
    with_shadow_response = client.post(
        "/api/v1/search",
        json={
            "query": "phone under 30000",
            "limit": 2,
            "include_links": False,
            "include_review_shadow": True,
        },
    )

    assert with_shadow_response.status_code == 200
    with_shadow = with_shadow_response.json()
    assert (
        with_shadow["results"][0]["recommendation"]
        == without_shadow["results"][0]["recommendation"]
    )
    assert (
        with_shadow["results"][0]["deal_score"]
        == without_shadow["results"][0]["deal_score"]
    )
    summary = with_shadow["results"][0]["review_shadow"]
    assert summary["mode"] == "SHADOW"
    assert summary["fetch_status"] == "ANALYZED"
    assert summary["reviews_analyzed"] == 3
    assert summary["coverage"] == "MEDIUM"
    assert summary["result"] == "UNCERTAIN"
    assert "recommendation mein" in summary["note"]

    shadow_events_response = client.get("/api/v1/review-shadow/events?limit=10")
    assert shadow_events_response.status_code == 200
    shadow_events = shadow_events_response.json()
    assert shadow_events["total_events"] == 1
    assert shadow_events["analyzed_events"] == 1
    assert shadow_events["recommendation_change_violations"] == 0
    assert shadow_events["result_counts"]["UNCERTAIN"] == 1
    assert shadow_events["events"][0]["reasons"]


def test_search_rejects_whitespace_query():
    client = TestClient(api_main.app)

    response = client.post(
        "/api/v1/search",
        json={"query": "  ", "limit": 5, "include_links": False},
    )

    assert response.status_code == 422


def test_search_results_survive_optional_history_write_failure(monkeypatch):
    monkeypatch.setattr(api_main, "get_search_service", FakeSearchService)
    monkeypatch.setattr(
        api_main,
        "get_review_service",
        lambda: FakeUnavailableReviewService(),
    )

    def fail_history(*_args, **_kwargs):
        raise OSError("database temporarily locked")

    monkeypatch.setattr(api_main, "_save_results", fail_history)
    client = TestClient(api_main.app)

    response = client.post(
        "/api/v1/search",
        json={
            "query": "phone under 30000",
            "limit": 2,
            "include_links": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["total_results"] == 2


def test_search_uses_safe_category_fallback_after_typo_query_returns_no_results(
    monkeypatch,
    tmp_path,
):
    database_module.DATABASE_NAME = str(tmp_path / "shopping-fallback-test.db")
    service = FakeFallbackSearchService()
    monkeypatch.setattr(api_main, "get_search_service", lambda: service)
    monkeypatch.setattr(
        api_main,
        "get_review_service",
        lambda: FakeUnavailableReviewService(),
    )
    client = TestClient(api_main.app)

    response = client.post(
        "/api/v1/search",
        json={"query": "ihava pent", "limit": 3, "include_links": False},
    )

    assert response.status_code == 200
    payload = response.json()
    assert service.queries == [("ihava pant", "pants"), ("pants", "pants")]
    assert payload["interpreted_query"]["fallback_used"] is True
    assert payload["interpreted_query"]["search_query_used"] == "pants"
    assert payload["results"][0]["specification_match"]["status"] == "EXACT_MATCH"


def test_search_supports_open_category_without_fabricating_schema(monkeypatch, tmp_path):
    database_module.DATABASE_NAME = str(tmp_path / "shopping-open-category.db")
    monkeypatch.setattr(
        api_main,
        "get_search_service",
        lambda: FakeOpenCategorySearchService(),
    )
    client = TestClient(api_main.app)

    response = client.post(
        "/api/v1/search",
        json={
            "query": "smartwatch under 10000",
            "limit": 2,
            "include_links": False,
            "include_review_shadow": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    interpretation = payload["interpreted_query"]
    assert interpretation["category"] is None
    assert interpretation["product_subject"] == "smartwatch"
    assert interpretation["subject_detection"] == "OPEN"
    assert payload["agent_status"] == "COMPLETED"
    assert payload["results"][0]["generic_relevance"]["status"] == "RELEVANT"
    accessory = next(
        item
        for item in payload["results"]
        if item["generic_relevance"]["status"] == "IRRELEVANT"
    )
    assert accessory["recommendation"] == "AVOID"


def test_review_trust_endpoint_returns_explainable_result():
    client = TestClient(api_main.app)

    response = client.post(
        "/api/v1/reviews/analyze",
        json={
            "reviews": [
                {
                    "text": (
                        "The battery lasts around one day and the display is clear, "
                        "but low-light photos are average."
                    ),
                    "rating": 4,
                    "incentivized": False,
                }
            ]
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reviews_analyzed"] == 1
    assert payload["coverage"] == "LOW"
    assert payload["review_results"][0]["reasons"]
    assert payload["review_results"][0]["evidence_strength"] in {
        "LOW", "MEDIUM", "HIGH"
    }
    assert payload["review_results"][0]["decision_basis"]
    assert "definitively" in payload["disclaimer"]


def test_search_persists_history_id_and_value_breakdown(monkeypatch, tmp_path):
    db_path = tmp_path / "ltr-history-test.db"
    database_module.DATABASE_NAME = str(db_path)
    monkeypatch.setattr(api_main, "get_search_service", FakeSearchService)
    monkeypatch.setattr(
        api_main,
        "get_review_service",
        lambda: FakeUnavailableReviewService(),
    )
    client = TestClient(api_main.app)

    response = client.post(
        "/api/v1/search",
        json={"query": "phone under 30000", "limit": 1, "include_links": False},
    )

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert isinstance(result["history_id"], int)
    with database_module.ShoppingDatabase(db_path) as db:
        row = db.get_history_record(result["history_id"])
    assert row is not None
    assert row["value_breakdown_json"] is not None
    stats_response = client.get("/api/v1/feedback/stats")
    assert stats_response.status_code == 200
    assert stats_response.json()["total_searches"] >= 1
    assert response.json()["feedback_stats"]["labeled_rows"] == 0
