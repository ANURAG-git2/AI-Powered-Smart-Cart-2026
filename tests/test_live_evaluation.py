import json

from evaluation.run_live_shopping_evaluation import (
    LiveResponseCache,
    evaluate_live_cases,
    sanitize_product,
)


class FakeLiveSearchService:
    def search(self, query, *, category=None):
        assert category == "laptop"
        return [
            {
                "title": "HP 15 Laptop 16GB RAM 512GB SSD",
                "source": "Amazon.in",
                "price": "₹54,999",
                "rating": 4.4,
                "reviews": 1250,
                "product_link": "https://example.com/laptop?api_key=never-cache-this&item=1",
            },
            {
                "title": "Laptop charger replacement",
                "source": "Unknown Store",
                "price": "₹1,499",
                "rating": 4.5,
                "reviews": 50,
                "product_link": "https://example.com/charger",
            },
        ]


def _case():
    return {
        "id": "test-live",
        "query": "laptop 16GB RAM 512GB SSD under 60000",
        "expected_category": "laptop",
        "price_max": 60000,
        "relevant_any": ["laptop", "notebook"],
        "forbidden": ["charger", "cover"],
    }


def test_cache_sanitizes_api_key_query_parameter(tmp_path):
    product = sanitize_product(
        {
            "title": "Demo laptop",
            "api_key": "top-secret",
            "product_link": "https://example.com/item?api_key=top-secret&id=4",
            "unknown": "not persisted",
        }
    )
    assert "api_key" not in product
    assert product["product_link"] == "https://example.com/item?id=4"

    cache = LiveResponseCache(tmp_path)
    path = cache.save("demo laptop", "laptop", [product])
    serialized = path.read_text(encoding="utf-8")
    assert "top-secret" not in serialized
    assert "unknown" not in serialized


def test_live_evaluation_fetches_once_then_replays_without_provider(tmp_path):
    fetched = evaluate_live_cases(
        [_case()],
        service=FakeLiveSearchService(),
        cache_dir=tmp_path,
        mode="auto",
        max_live_calls=1,
    )
    assert fetched["provider_calls"] == 1
    assert fetched["metrics"]["case_coverage"] == 1
    assert fetched["metrics"]["precision_at_k"] == 0.5
    assert fetched["metrics"]["irrelevant_buy_violations"] == 0
    assert fetched["metrics"]["hard_safety_violations"] == 0

    replayed = evaluate_live_cases(
        [_case()],
        service=FakeLiveSearchService(),
        cache_dir=tmp_path,
        mode="replay",
        max_live_calls=0,
    )
    assert replayed["provider_calls"] == 0
    assert replayed["cache_hits"] == 1
    assert replayed["metrics"] == fetched["metrics"]

    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1
    assert "api_key" not in json.loads(cache_files[0].read_text(encoding="utf-8"))["products"][0]["product_link"]
