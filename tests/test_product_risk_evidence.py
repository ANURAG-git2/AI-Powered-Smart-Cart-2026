from services.product_risk_evidence import collect_partial_product_features


def test_live_evidence_collector_computes_only_observed_compatible_features():
    product = {"rating": 4.4, "reviews": 120}
    reviews = [
        {
            "text": "Battery life is reliable and the screen is bright.",
            "rating": 5,
            "date": "2026-08-01",
            "helpful_count": 3,
            "has_photo": True,
        },
        {
            "text": "Camera is average but charging is fast.",
            "rating": 4,
            "date": "2026-08-05",
            "helpful_count": 0,
            "has_photo": False,
        },
        {
            "text": "The body feels solid after daily use.",
            "rating": 1,
            "date": "2026-08-10",
            "helpful_count": 1,
            "has_photo": False,
        },
    ]

    evidence = collect_partial_product_features(product, reviews)

    assert evidence["features"]["n_of_reviews"] == 120
    assert evidence["features"]["avg_review_rating"] == 4.4
    assert evidence["features"]["share_1star"] == 1 / 3
    assert evidence["features"]["share_5star"] == 1 / 3
    assert evidence["features"]["share_photo"] == 1 / 3
    assert evidence["features"]["share_helpful_reviews"] == 2 / 3
    assert evidence["features"]["min_days_between_reviews"] == 4
    assert evidence["features"]["max_days_between_reviews"] == 5
    assert evidence["feature_group_counts"]["network"] == 0
    assert evidence["feature_group_counts"]["image"] == 0
    assert "pagerank" in evidence["missing_features"]
    assert "mean_sim" in evidence["missing_features"]
    assert evidence["complete"] is False


def test_relative_dates_and_absent_metadata_are_not_invented():
    evidence = collect_partial_product_features(
        {"title": "Sparse product"},
        [{"text": "Works as expected.", "date": "7 months ago", "has_photo": False}],
    )

    assert evidence["features"]["n_of_reviews"] == 1
    assert "avg_review_rating" not in evidence["features"]
    assert "avg_days_between_reviews" not in evidence["features"]
    assert evidence["features"]["share_photo"] == 0
