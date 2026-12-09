from copy import deepcopy
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from ai.product_manipulation_detector import ProductManipulationDetector
from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA
from database.database import ShoppingDatabase
from scripts.import_product_risk_features import import_bundles
from services.product_risk import ProductRiskService, validate_bundle


@pytest.fixture
def detector():
    return ProductManipulationDetector()


@pytest.fixture
def feature_bundle(detector):
    # Synthetic smoke input: deliberately marked RESEARCH. It tests wiring,
    # never accuracy. The evaluation script uses genuine research CSV rows.
    return {
        "provider": "research", "product_id": "fixture-product",
        "feature_schema": FEATURE_SCHEMA, "data_kind": "RESEARCH",
        "source": "Synthetic integration fixture; not live shopping evidence",
        "observed_at": None, "features": dict(detector.artifact["feature_defaults"]),
    }


@pytest.fixture
def repository(tmp_path):
    with ShoppingDatabase(tmp_path / "shopping.db") as db:
        yield db


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, "wrong", [], {}])
def test_invalid_values_never_reach_prediction(detector, feature_bundle, value):
    feature_bundle["features"]["pagerank"] = value
    result = detector.analyze(feature_bundle["features"])
    assert result["status"] == "UNAVAILABLE"
    assert result["risk_probability"] is None
    assert "pagerank" in result["invalid_features"]


@pytest.mark.parametrize("name,value", [("share_photo", 2), ("n_of_reviews", -1),
                                       ("avg_review_rating", 9), ("w_degree", 1.5)])
def test_impossible_values_are_rejected(detector, feature_bundle, name, value):
    feature_bundle["features"][name] = value
    assert detector.analyze(feature_bundle["features"])["risk_probability"] is None


def test_missing_feature_and_model_corruption_degrade_safely(feature_bundle, repository, tmp_path):
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"not a pickle")
    for path in (broken, tmp_path / "missing.joblib"):
        service = ProductRiskService(ProductManipulationDetector(path))
        result = service.analyze("research", "fixture-product", database=repository)
        assert result["reason"] == "MODEL_UNAVAILABLE"
        assert result["risk_probability"] is None


def test_import_and_inference_persist_with_version(feature_bundle, repository, detector):
    assert import_bundles([feature_bundle], repository) == 1
    result = ProductRiskService(detector).analyze("research", "fixture-product", database=repository)
    assert result["risk_probability"] == detector.analyze(feature_bundle["features"])["risk_probability"]
    assert result["available_feature_count"] == 28
    assert result["data_kind"] == "RESEARCH"
    assert len(result["model_version"]) == 16
    assert result["ranking_affected"] is False
    event_id = repository.save_product_risk_event(result)
    stored = repository.get_product_risk_events()[0]
    assert stored["id"] == event_id
    assert stored["result"] == result


def test_import_validation_is_atomic_and_schema_exact(feature_bundle, repository):
    invalid = deepcopy(feature_bundle)
    invalid["product_id"] = "invalid"
    invalid["features"].pop("pagerank")
    with pytest.raises(ValueError):
        import_bundles([feature_bundle, invalid], repository)
    assert repository.get_product_risk_features("research", "fixture-product") is None
    for field, value in [("feature_schema", "another-pipeline"), ("provider", "unknown"),
                         ("data_kind", "LIVE")]:
        invalid = {**feature_bundle, field: value}
        with pytest.raises(ValueError):
            validate_bundle(invalid)


def test_identity_and_research_data_do_not_leak_into_search(feature_bundle, repository, detector):
    bundle = {**feature_bundle, "provider": "serpapi"}
    import_bundles([bundle], repository)
    service = ProductRiskService(detector)
    assert service.analyze("searchapi", bundle["product_id"], database=repository)["risk_probability"] is None
    assert service.analyze("serpapi", "different-id", database=repository)["risk_probability"] is None
    result = service.analyze("serpapi", bundle["product_id"], database=repository, live_only=True)
    assert result["reason"] == "RESEARCH_EVIDENCE_NOT_LIVE"


def test_live_evidence_requires_timestamp_and_expires(feature_bundle, repository, detector):
    bundle = {**feature_bundle, "provider": "serpapi", "data_kind": "LIVE"}
    with pytest.raises(ValueError):
        validate_bundle(bundle)
    for offset, expected in [(-25, "EVIDENCE_EXPIRED"), (-1, "FEATURES_VALIDATED")]:
        bundle["observed_at"] = (datetime.now(timezone.utc) + timedelta(hours=offset)).isoformat()
        import_bundles([bundle], repository)
        result = ProductRiskService(detector, max_age_hours=24).analyze("serpapi", bundle["product_id"], database=repository)
        assert result["reason"] == expected
    bundle["observed_at"] = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    with pytest.raises(ValueError):
        validate_bundle(bundle)


def test_shadow_respects_limit_and_preserves_products(feature_bundle, tmp_path, detector):
    database_path = tmp_path / "features.db"
    bundle = {**feature_bundle, "provider": "serpapi", "data_kind": "LIVE",
              "observed_at": datetime.now(timezone.utc).isoformat()}
    with ShoppingDatabase(database_path) as repository:
        import_bundles([bundle], repository)
    service = ProductRiskService(detector, lambda: ShoppingDatabase(database_path))
    products = [{"product_id": bundle["product_id"], "prediction": "BUY", "deal_score": 70},
                {"title": "missing ID", "prediction": "WAIT", "deal_score": 50},
                {"product_id": "unreviewed", "prediction": "AVOID", "deal_score": 25}]
    original = deepcopy(products)
    enriched = service.attach(products, product_limit=2)
    assert products == original
    assert enriched[0]["product_risk_shadow"]["risk_probability"] is not None
    assert enriched[1]["product_risk_shadow"]["reason"] == "PRODUCT_ID_UNAVAILABLE"
    assert "product_risk_shadow" not in enriched[2]
    assert [{k: v for k, v in p.items() if k != "product_risk_shadow"} for p in enriched] == original


def test_partial_live_evidence_is_persisted_but_never_scored(tmp_path, detector):
    database_path = tmp_path / "partial-features.db"
    service = ProductRiskService(detector, lambda: ShoppingDatabase(database_path))
    products = [{
        "product_id": "live-product-1",
        "search_provider": "serpapi",
        "title": "Demo Product",
        "rating": 4.5,
        "reviews": 200,
        "prediction": "BUY",
        "_review_evidence": {
            "fetch_status": "ANALYZED",
            "reviews": [
                {"text": "Detailed review one.", "rating": 5,
                 "date": "2026-08-01", "has_photo": True, "helpful_count": 2},
                {"text": "Detailed review two is longer.", "rating": 4,
                 "date": "2026-08-04", "has_photo": False, "helpful_count": 0},
            ],
        },
    }]

    enriched = service.attach(products, product_limit=1)
    result = enriched[0]["product_risk_shadow"]

    assert "_review_evidence" not in enriched[0]
    assert result["status"] == "UNAVAILABLE"
    assert result["risk_probability"] is None
    assert result["reason"] == "PARTIAL_LIVE_FEATURES_COLLECTED"
    assert 1 < result["available_feature_count"] < 28
    assert "pagerank" in result["missing_features"]
    assert result["ranking_affected"] is False
    with ShoppingDatabase(database_path) as repository:
        stored = repository.get_product_risk_partial_features("serpapi", "live-product-1")
    assert stored is not None
    assert stored["features"]["n_of_reviews"] == 200


def test_legacy_database_migration_preserves_history(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE search_history(id INTEGER PRIMARY KEY,product_name TEXT,searched_at TEXT)")
        conn.execute("INSERT INTO search_history VALUES(1,'old search','2025-01-01')")
    with ShoppingDatabase(path) as db:
        assert db.get_history_record(1)["product_name"] == "old search"
        assert db.get_product_risk_events() == []


def test_endpoints_use_stored_features_and_log_unavailable(monkeypatch, tmp_path, feature_bundle):
    path = tmp_path / "api.db"
    monkeypatch.setattr(api_main, "ShoppingDatabase", lambda: ShoppingDatabase(path))
    with ShoppingDatabase(path) as db:
        import_bundles([feature_bundle], db)
    client = TestClient(api_main.app)
    status = client.get("/api/v1/products/risk/model").json()
    assert status["available"] and not status["live_accuracy_validated"]
    known = client.post("/api/v1/products/risk/analyze", json={"provider": "research", "product_id": "fixture-product"})
    assert known.status_code == 200
    assert known.json()["risk_probability"] is not None
    unknown = client.post("/api/v1/products/risk/analyze", json={"product_id": "not-stored"})
    assert unknown.json()["status"] == "UNAVAILABLE"
    assert set(unknown.json()["missing_features"]) == set(FEATURE_NAMES)
    assert client.post("/api/v1/products/risk/analyze", json={"product_id": "  "}).status_code == 422
    assert client.post("/api/v1/products/risk/analyze", json={"product_id": "x", "features": {}}).status_code == 422
    events = client.get("/api/v1/products/risk/events").json()
    assert events["total_events"] == 2
    assert events["scored_events"] == events["unavailable_events"] == 1


def test_search_runs_product_risk_in_shadow_without_changing_ranking(
    monkeypatch, tmp_path, feature_bundle,
):
    path = tmp_path / "search-shadow.db"
    live_bundle = {
        **feature_bundle,
        "provider": "serpapi",
        "product_id": "stable-phone-1",
        "data_kind": "LIVE",
        "source": "Synthetic integration fixture; not production evidence",
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }
    with ShoppingDatabase(path) as db:
        import_bundles([live_bundle], db)

    class SearchWithStableIds:
        def search(self, query, *, category=None):
            assert query == "phone under 30000"
            return [
                {"product_id": "stable-phone-1", "title": "Demo Phone 128GB",
                 "source": "Amazon", "price": "₹24,999", "rating": 4.4,
                 "reviews": 1200, "search_provider": "serpapi"},
                {"product_id": "stable-phone-2", "title": "Value Phone 128GB",
                 "source": "Croma", "price": "₹22,999", "rating": 4.1,
                 "reviews": 420, "search_provider": "serpapi"},
            ]

    class NoReviews:
        def fetch_many(self, products):
            return [{"status": "NO_REVIEWS", "reviews": [], "reason": "No fixture reviews."}
                    for _ in products]

    monkeypatch.setattr(api_main, "ShoppingDatabase", lambda: ShoppingDatabase(path))
    monkeypatch.setattr(api_main, "REVIEW_SHADOW_PRODUCT_LIMIT", 1)
    monkeypatch.setattr(api_main, "get_search_service", SearchWithStableIds)
    monkeypatch.setattr(api_main, "get_review_service", lambda: NoReviews())
    client = TestClient(api_main.app)
    base_request = {"query": "phone under 30000", "limit": 2, "include_links": False}

    without = client.post(
        "/api/v1/search", json={**base_request, "include_review_shadow": False}
    ).json()
    with_risk_response = client.post(
        "/api/v1/search", json={**base_request, "include_review_shadow": True}
    )
    assert with_risk_response.status_code == 200
    with_risk = with_risk_response.json()

    assert [(p["title"], p["deal_score"], p["recommendation"]) for p in with_risk["results"]] == [
        (p["title"], p["deal_score"], p["recommendation"]) for p in without["results"]
    ]
    assert with_risk["results"][0]["product_risk_shadow"]["reason"] == "FEATURES_VALIDATED"
    assert with_risk["results"][0]["product_risk_shadow"]["ranking_affected"] is False
    assert with_risk["results"][1]["product_risk_shadow"] is None
    events = client.get("/api/v1/products/risk/events").json()
    assert events["total_events"] == 1
    assert events["scored_events"] == 1
