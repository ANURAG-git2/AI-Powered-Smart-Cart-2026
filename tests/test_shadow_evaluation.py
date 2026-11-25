from evaluation.run_shadow_evaluation import (
    ImmersivePayloadCache,
    evaluate_shadow_products,
    sanitize_immersive_payload,
)


class FakeDetector:
    def analyze_batch(self, reviews):
        return {
            "reviews_analyzed": len(reviews),
            "coverage": "MEDIUM",
            "language_coverage": "HIGH",
            "languages_detected": {"ENGLISH": len(reviews)},
            "trust_score": 72.0,
            "suspicious_probability": 28.0,
            "promotion_risk": 20.0,
            "defamation_risk": 10.0,
            "duplicate_ratio": 0.0,
            "burst_score": 0.0,
            "incentivized_ratio": 0.0,
            "reasons": ["Strong coordinated behaviour signal nahi mila"],
        }


def _candidate():
    return {
        "query": "phone under 30000",
        "category": "phone",
        "product": {
            "title": "Demo Phone 128GB",
            "source": "Demo Store",
            "price": "₹24,999",
            "rating": 4.4,
            "reviews": 120,
            "product_link": "https://google.example/original",
            "immersive_product_page_token": "shadow-token",
        },
    }


def _payload(_product):
    reviews = [
        {
            "text": f"Battery lasts one day and display is clear after week {index}.",
            "rating": 4,
            "date": f"Aug {20 + index}, 2026",
            "source": "Demo Store",
        }
        for index in range(3)
    ]
    return {
        "api_key": "must-not-be-cached",
        "product_results": {
            "user_reviews": reviews,
            "stores": [
                {
                    "name": "Demo Store",
                    "title": "Demo Phone 128GB",
                    "link": "https://demo.example/phone",
                }
            ],
        },
    }


def test_immersive_payload_cache_keeps_only_safe_evidence(tmp_path):
    safe = sanitize_immersive_payload(_payload({}))
    assert "api_key" not in safe
    cache = ImmersivePayloadCache(tmp_path)
    path = cache.save("token", safe)
    serialized = path.read_text(encoding="utf-8")
    assert "must-not-be-cached" not in serialized


def test_immersive_payload_sanitizer_flattens_nested_review_evidence():
    safe = sanitize_immersive_payload(
        {
            "product_results": {
                "reviews_results": {
                    "user_reviews": {
                        "review": [
                            {
                                "snippet": "The battery lasted throughout a full working day.",
                                "rating": 4,
                                "name": "Example Reviews",
                                "irrelevant_private_field": "drop-me",
                            }
                        ]
                    }
                }
            }
        }
    )

    assert safe["product_results"]["user_reviews"] == [
        {
            "snippet": "The battery lasted throughout a full working day.",
            "rating": 4,
            "name": "Example Reviews",
        }
    ]


def test_shadow_evaluation_fetches_then_replays_without_changing_recommendation(tmp_path):
    fetched = evaluate_shadow_products(
        [_candidate()],
        cache_dir=tmp_path,
        mode="auto",
        max_live_calls=1,
        payload_fetcher=_payload,
        detector=FakeDetector(),
    )
    assert fetched["provider_calls"] == 1
    assert fetched["metrics"]["review_availability_rate"] == 1
    assert fetched["metrics"]["recommendation_change_violations"] == 0
    assert fetched["metrics"]["merchant_match_rate"] == 1
    assert fetched["all_quality_gates_passed"] is True

    replayed = evaluate_shadow_products(
        [_candidate()],
        cache_dir=tmp_path,
        mode="replay",
        max_live_calls=0,
        payload_fetcher=lambda _product: (_ for _ in ()).throw(AssertionError()),
        detector=FakeDetector(),
    )
    assert replayed["provider_calls"] == 0
    assert replayed["cache_hits"] == 1
    assert replayed["metrics"] == fetched["metrics"]
