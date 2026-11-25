from services.product_analyzer import analyze_products


def sample_products():
    return [
        {
            "title": "Phone A 128GB",
            "source": "Amazon",
            "price": "₹20,000",
            "rating": 4.5,
            "reviews": 500,
            "delivery": "Tomorrow",
            "product_link": "https://example.com/a",
        },
        {
            "title": "Phone B 128GB",
            "source": "Example Store",
            "price": "₹18,000",
            "rating": 4.0,
            "reviews": 100,
            "delivery": "3 days",
            "product_link": "https://example.com/b",
        },
    ]


def test_analyzer_ranks_and_explains_products_without_mutating_input():
    products = sample_products()

    results = analyze_products(products, include_real_links=False)

    assert len(results) == 2
    assert results[0]["deal_score"] >= results[1]["deal_score"]
    assert results[0]["prediction"] in {"BUY", "WAIT", "AVOID"}
    assert results[0]["recommendation_reason"]
    assert "deal_score" not in products[0]


def test_analyzer_resolves_links_only_for_requested_top_results():
    resolved_titles = []

    def fake_link_resolver(product):
        resolved_titles.append(product["title"])
        return f"https://merchant.test/{len(resolved_titles)}"

    results = analyze_products(
        sample_products(),
        include_real_links=True,
        link_limit=1,
        link_resolver=fake_link_resolver,
    )

    assert len(resolved_titles) == 1
    assert results[0]["real_link"].startswith("https://merchant.test/")
    assert "real_link" not in results[1]


def test_analyzer_replaces_stale_listing_price_with_merchant_verified_price():
    def verified_offer(_product):
        return {
            "status": "MATCHED_MERCHANT",
            "link": "https://www.myntra.com/product/1",
            "offer_price": 629,
            "merchant_price_verification": {
                "status": "MERCHANT_VERIFIED",
                "price": 1049,
                "checked_at": "2026-09-11T00:00:00+00:00",
            },
        }

    products = sample_products()
    products[0]["price"] = "₹629"
    results = analyze_products(
        products,
        include_real_links=True,
        link_limit=1,
        link_resolver=verified_offer,
    )
    verified = next(item for item in results if item["title"] == "Phone A 128GB")

    assert verified["price"] == 1049
    assert verified["price_verification"]["listed_price"] == 629
    assert verified["price_verification"]["price_changed"] is True
    assert verified["real_link"] == "https://www.myntra.com/product/1"


def test_missing_rating_and_reviews_produce_wait_not_avoid():
    results = analyze_products(
        [
            {
                "title": "Unrated Cotton T-Shirt",
                "source": "Amazon.in",
                "price": "₹799",
                "rating": None,
                "reviews": 0,
                "delivery": None,
            }
        ],
        include_real_links=False,
    )

    result = results[0]
    assert result["prediction"] == "WAIT"
    assert result["listing_risk"]["status"] == "LOW_RISK"
    assert result["value_breakdown"]["risk_penalty"] == 0
    assert result["value_breakdown"]["evidence_status"] == "INSUFFICIENT"
    assert "Decision confidence low" in result["recommendation_reason"]


def test_explicit_high_risk_overrides_missing_evidence_to_avoid():
    results = analyze_products(
        [
            {
                "title": "Suspiciously Cheap Phone",
                "source": "Unknown Store",
                "price": "₹100",
                "rating": None,
                "reviews": 0,
                "delivery": None,
            },
            {
                "title": "Normal Phone",
                "source": "Amazon.in",
                "price": "₹1,000",
                "rating": 4.5,
                "reviews": 100,
                "delivery": "Tomorrow",
            },
        ],
        include_real_links=False,
    )

    unsafe = next(item for item in results if item["title"] == "Suspiciously Cheap Phone")
    assert unsafe["value_breakdown"]["evidence_status"] == "INSUFFICIENT"
    assert unsafe["listing_risk"]["status"] == "HIGH_RISK"
    assert unsafe["prediction"] == "AVOID"
    assert "Listing safety risk high hai" in unsafe["recommendation_reason"]


def test_unverified_seller_waits_until_same_merchant_offer_is_matched():
    product = {
        "title": "Reliable Wireless Mouse",
        "source": "Example Gadget Store",
        "price": "₹1,000",
        "rating": 4.7,
        "reviews": 500,
        "delivery": "Tomorrow",
        "product_link": "https://google.example/product",
    }
    before = analyze_products([product], include_real_links=False)[0]

    def matched_offer(_product):
        return {
            "status": "MATCHED_MERCHANT",
            "link": "https://example-gadgets.test/product/1",
            "matched_merchant": "Example Gadget Store",
            "offer_price": 1000,
            "merchant_price_verification": {"status": "UNSUPPORTED"},
        }

    after = analyze_products(
        [product],
        include_real_links=True,
        link_limit=1,
        link_resolver=matched_offer,
    )[0]

    assert before["seller_verification"]["status"] == "UNVERIFIED"
    assert before["prediction"] == "WAIT"
    assert after["seller_verification"]["status"] == "OFFER_MATCHED"
    assert after["listing_risk"]["status"] == "LOW_RISK"
    assert after["prediction"] == "BUY"
    assert after["price_verification"]["status"] == "PROVIDER_OFFER_MATCHED"


def test_recognized_retailer_can_buy_without_deep_link_lookup():
    result = analyze_products(
        [
            {
                "title": "Well Reviewed Laptop",
                "source": "Vijay Sales",
                "price": "₹50,000",
                "rating": 4.7,
                "reviews": 500,
                "delivery": "Tomorrow",
            }
        ],
        include_real_links=False,
    )[0]

    assert result["seller_verification"]["status"] == "VERIFIED_RETAILER"
    assert result["listing_risk"]["status"] == "LOW_RISK"
    assert result["prediction"] == "BUY"
