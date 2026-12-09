from services.deal_score import calculate_deal_score_breakdown, extract_reviews


def score(product, *, preference="BALANCED", context=None):
    return calculate_deal_score_breakdown(
        product,
        min_price=1000,
        max_reviews=10_000,
        preference=preference,
        median_price=1500,
        peer_rating_prior=4.2,
        review_reference=1_000,
        query_understanding=context,
    )


def test_bayesian_rating_prevents_one_review_five_star_from_winning():
    thin = score({
        "price": 1500, "rating": 5.0, "reviews": 1,
        "source": "Amazon", "delivery": "Tomorrow",
    }, preference="QUALITY")
    established = score({
        "price": 1500, "rating": 4.6, "reviews": 500,
        "source": "Amazon", "delivery": "Tomorrow",
    }, preference="QUALITY")

    assert thin["bayesian_rating"] < established["bayesian_rating"]
    assert thin["total"] < established["total"]


def test_listing_and_requirement_risk_reduce_the_visible_score():
    base = {
        "price": 1200, "rating": 4.7, "reviews": 900,
        "source": "Amazon", "delivery": "Tomorrow",
    }
    safe = score(base)
    unsafe = score({
        **base,
        "listing_risk": {"status": "HIGH_RISK"},
        "specification_match": {"status": "MISMATCH"},
    })

    assert safe["risk_penalty"] == 0
    assert unsafe["risk_penalty"] == 70
    assert unsafe["total"] < safe["total"]
    assert len(unsafe["penalty_reasons"]) == 2


def test_around_budget_rewards_target_proximity_not_absolute_cheapest():
    context = {
        "price_intent": "AROUND",
        "price_target": 5000,
        "price_min": 4500,
        "price_max": 5500,
    }
    near = calculate_deal_score_breakdown(
        {"price": 4900, "rating": 4.4, "reviews": 200,
         "source": "Amazon", "delivery": "2 days"},
        1000, 200, median_price=4900, peer_rating_prior=4.2,
        review_reference=200, query_understanding=context,
    )
    cheap = calculate_deal_score_breakdown(
        {"price": 1000, "rating": 4.4, "reviews": 200,
         "source": "Amazon", "delivery": "2 days"},
        1000, 200, median_price=4900, peer_rating_prior=4.2,
        review_reference=200, query_understanding=context,
    )

    assert near["price"] > cheap["price"]
    assert near["total"] > cheap["total"]


def test_review_counts_support_k_and_m_suffixes():
    assert extract_reviews("1.2K reviews") == 1200
    assert extract_reviews("2M") == 2_000_000


def test_breakdown_is_explainable_and_bounded():
    result = score({
        "price": 1200, "rating": None, "reviews": 0,
        "source": "Unknown", "delivery": None,
    })

    assert result["version"] == "v2.2-seller-evidence"
    assert 0 <= result["total"] <= 100
    assert result["bayesian_rating"] is None
    assert result["data_confidence"] < result["weights"]["data_confidence"]
    assert result["risk_penalty"] == 0
    assert result["evidence_status"] == "INSUFFICIENT"
    assert result["data_completeness"] < 1
    assert "rating unavailable" in result["evidence_reasons"]
    assert "review evidence unavailable" in result["evidence_reasons"]


def test_missing_seller_verification_is_not_itself_a_risk_penalty():
    result = score({
        "price": 1200,
        "rating": 4.5,
        "reviews": 200,
        "source": "Example Store",
        "delivery": "Tomorrow",
        "listing_risk": {"status": "VERIFY", "risk_score": 0},
    })

    assert result["risk_penalty"] == 0
    assert "seller/listing verification needed" not in result["penalty_reasons"]


def test_extract_price_ignores_currency_prefix_dots_and_invalid_values():
    from services.deal_score import extract_price

    assert extract_price("Rs. 1,299") == 1299.0
    assert extract_price("Rs. 1,299.50") == 1299.5
    assert extract_price("M.R.P.: ₹2,499") == 2499.0
    assert extract_price("0") == 999999
    assert extract_price(-100) == 999999
    assert extract_price(float("nan")) == 999999
