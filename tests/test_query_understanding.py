from agents.shopping_agent import _quoted_brand_query
from services.product_analyzer import analyze_products
from services.query_understanding import understand_query
from services.spec_matcher import match_product_requirements


def test_hinglish_typo_query_becomes_structured_requirements():
    result = understand_query(
        "HP Pavilion leptop 16GB rem, 1TB SSD 70k ke andar"
    )

    assert result["brand"] == "HP"
    assert result["category"] == "laptop"
    assert result["budget_max"] == 70000
    requirements = {item["key"]: item["value"] for item in result["requirements"]}
    assert requirements["ram_gb"] == 16
    assert requirements["storage_gb"] == 1024
    assert requirements["storage_type"] == "SSD"
    assert "pavilion" in result["search_query"]
    assert "laptop" in result["search_query"]


def test_common_devanagari_shopping_terms_are_preserved_and_mapped():
    result = understand_query(
        "एचपी लैपटॉप 16 gb रैम 1 tb एसएसडी 70000 के अंदर"
    )

    assert result["brand"] == "HP"
    assert result["category"] == "laptop"
    assert result["budget_max"] == 70000
    assert "hp laptop" in result["search_query"]


def test_unknown_multiword_brand_is_inferred_and_preserved_in_fallback():
    result = understand_query("US POLO t-shirt, best quality in 5000")

    assert result["brand"] == "US POLO"
    assert result["category"] == "tshirt"
    assert "us polo" in result["search_candidates"][0]
    assert "us polo" in result["search_candidates"][1]


def test_unknown_brand_is_quoted_for_exact_provider_search():
    query = _quoted_brand_query("us polo t-shirt under 5000", "US POLO")

    assert query == '"US POLO" t-shirt under 5000'


def test_inferred_brand_requirement_rejects_other_brands():
    understanding = understand_query("US POLO t-shirt under 5000")
    matching = match_product_requirements(
        {"title": "U.S. Polo Assn. Men Solid Polo T-Shirt", "price": "₹1,299"},
        understanding,
    )
    different = match_product_requirements(
        {"title": "Adidas Originals 3 Stripes T-Shirt", "price": "₹1,814"},
        understanding,
    )

    assert matching["status"] == "EXACT_MATCH"
    assert different["status"] == "MISMATCH"


def test_spec_matcher_distinguishes_exact_partial_and_mismatch():
    understanding = understand_query("HP laptop 16GB RAM 1TB SSD under 70000")

    exact = match_product_requirements(
        {
            "title": "HP Pavilion Laptop 16GB DDR4 RAM 1TB NVMe SSD",
            "price": "₹65,990",
        },
        understanding,
    )
    partial = match_product_requirements(
        {
            "title": "HP Pavilion Laptop 16GB DDR4 RAM",
            "price": "₹64,990",
        },
        understanding,
    )
    mismatch = match_product_requirements(
        {
            "title": "HP Pavilion Laptop 8GB RAM 512GB SSD",
            "price": "₹49,990",
        },
        understanding,
    )

    assert exact["status"] == "EXACT_MATCH"
    assert exact["mandatory_verified"] is True
    assert partial["status"] == "PARTIAL_MATCH"
    assert partial["mandatory_verified"] is False
    assert mismatch["status"] == "MISMATCH"


def test_verified_product_ranks_before_cheaper_mismatch_and_gate_is_applied():
    understanding = understand_query("HP laptop 16GB RAM 1TB SSD under 70000")
    products = [
        {
            "title": "HP Laptop 8GB RAM 512GB SSD",
            "source": "Amazon",
            "price": "₹39,990",
            "rating": 4.7,
            "reviews": 1000,
            "delivery": "Tomorrow",
        },
        {
            "title": "HP Laptop 16GB RAM 1TB SSD",
            "source": "Croma",
            "price": "₹65,990",
            "rating": 4.1,
            "reviews": 100,
            "delivery": "3 days",
        },
        {
            "title": "HP Laptop 16GB RAM",
            "source": "Flipkart",
            "price": "₹55,990",
            "rating": 4.4,
            "reviews": 500,
            "delivery": "Tomorrow",
        },
    ]

    results = analyze_products(
        products,
        query_understanding=understanding,
        include_real_links=False,
    )

    assert results[0]["specification_match"]["status"] == "EXACT_MATCH"
    partial = next(
        item for item in results if item["specification_match"]["status"] == "PARTIAL_MATCH"
    )
    mismatch = next(
        item for item in results if item["specification_match"]["status"] == "MISMATCH"
    )
    assert partial["prediction"] != "BUY"
    assert mismatch["prediction"] == "AVOID"


def test_filtered_provider_context_verifies_model_only_phone_title():
    understanding = understand_query("smartphone under 20000")
    product = {
        "title": "Infinix Smart 20",
        "source": "Amazon.in",
        "price": "₹11,950",
        "rating": 5.0,
        "reviews": 7600,
        "search_provider": "serpapi",
        "_provider_query_category": "phone",
        "_provider_category_evidence": "FILTERED_SHOPPING_CONTEXT",
    }
    result = match_product_requirements(product, understanding)

    assert result["status"] == "EXACT_MATCH"
    assert result["mandatory_verified"] is True
    category = next(item for item in result["details"] if item["key"] == "category")
    assert category["status"] == "MATCH"
    assert category["observed"] == "phone"

    analyzed = analyze_products(
        [product],
        query_understanding=understanding,
        include_real_links=False,
    )
    assert analyzed[0]["prediction"] == "BUY"


def test_provider_context_cannot_override_explicit_category_conflict():
    understanding = understand_query("smartphone under 20000")
    result = match_product_requirements(
        {
            "title": "Wireless Headphones with ANC",
            "source": "Amazon.in",
            "price": "₹1,999",
            "search_provider": "serpapi",
            "_provider_query_category": "phone",
            "_provider_category_evidence": "FILTERED_SHOPPING_CONTEXT",
        },
        understanding,
    )

    assert result["status"] == "MISMATCH"
    assert result["mandatory_verified"] is False


def test_unstamped_provider_result_does_not_inherit_query_category():
    understanding = understand_query("smartphone under 20000")
    result = match_product_requirements(
        {
            "title": "Unknown Smart 20",
            "source": "Unknown store",
            "price": "₹11,950",
            "search_provider": "serpapi",
        },
        understanding,
    )

    assert result["status"] == "PARTIAL_MATCH"
    assert result["mandatory_verified"] is False


def test_unknown_store_with_unusually_low_price_cannot_be_buy():
    understanding = understand_query("HP laptop 16GB RAM 1TB SSD under 70000")
    products = [
        {
            "title": "HP Laptop 16GB RAM 1TB SSD",
            "source": "Unknown Bargain Store",
            "price": "₹24,499",
            "rating": 4.8,
            "reviews": 500,
            "delivery": "Tomorrow",
        },
        {
            "title": "HP Laptop 16GB RAM 1TB SSD",
            "source": "Amazon",
            "price": "₹64,999",
            "rating": 4.2,
            "reviews": 100,
            "delivery": "2 days",
        },
        {
            "title": "HP Laptop 16GB RAM 1TB SSD",
            "source": "Croma",
            "price": "₹66,999",
            "rating": 4.1,
            "reviews": 80,
            "delivery": "3 days",
        },
    ]

    results = analyze_products(
        products,
        query_understanding=understanding,
        include_real_links=False,
    )

    risky = next(item for item in results if item["source"] == "Unknown Bargain Store")
    assert risky["listing_risk"]["status"] == "HIGH_RISK"
    assert risky["prediction"] == "AVOID"
    assert results[0]["source"] in {"Amazon", "Croma"}


def test_clothing_typo_uses_clothing_schema_without_laptop_fields():
    result = understand_query("ihava pent")

    assert result["category"] == "pants"
    assert result["category_detection"] == "FUZZY"
    assert result["search_candidates"] == ["ihava pant", "pants"]
    assert result["unparsed_terms"] == ["ihava"]
    keys = {item["key"] for item in result["requirements"]}
    assert keys == {"category"}
    assert "ram_gb" not in keys
    assert "storage_gb" not in keys
    assert "PRICE_COMPARISON" in result["activated_checks"]
    assert "REVIEW_TRUST_SHADOW" in result["activated_checks"]


def test_clothing_attributes_are_extracted_and_matched_dynamically():
    understanding = understand_query("black cotton jeans size xl under 2000")
    keys = {item["key"] for item in understanding["requirements"]}
    assert {"category", "color", "material", "clothing_size", "price"} <= keys
    assert "ram_gb" not in keys

    match = match_product_requirements(
        {
            "title": "Men Black Cotton Regular Fit Jeans Size XL",
            "price": "₹1,499",
        },
        understanding,
    )
    assert match["status"] == "EXACT_MATCH"


def test_each_category_activates_only_its_registered_attributes():
    phone = understand_query("phone 8GB RAM 256GB storage 5G under 30000")
    television = understand_query("55 inch 4K OLED tv under 80000")
    headphones = understand_query("wireless headphones ANC 30 hours")

    phone_keys = {item["key"] for item in phone["requirements"]}
    tv_keys = {item["key"] for item in television["requirements"]}
    headphone_keys = {item["key"] for item in headphones["requirements"]}
    assert {"ram_gb", "storage_gb", "network"} <= phone_keys
    assert {"screen_inches", "resolution", "panel_type"} <= tv_keys
    assert {"anc", "battery_hours", "connectivity"} <= headphone_keys
    assert "ram_gb" not in tv_keys | headphone_keys


def test_unknown_product_words_are_preserved_without_fabricated_specs():
    result = understand_query("gift for old person")

    assert result["category"] is None
    assert result["requirements"] == []
    assert result["search_query"] == "gift for old person"
    assert result["interpretation_confidence"] == "LOW"
    assert result["needs_clarification"] is True


def test_open_category_subjects_are_extracted_without_schema_fabrication():
    cases = {
        "smartwatch under 10000": "smartwatch",
        "best refrigerator around 40000": "refrigerator",
        "washing machine under 30000": "washing machine",
        "1.5 ton AC below 45000": "1.5 ton ac",
        "microwave oven in 15000": "microwave oven",
        "best quality mattress around 25000": "mattress",
        "kids bicycle under 8000": "kids bicycle",
        "perfume between 3000 and 5000": "perfume",
    }

    for query, expected_subject in cases.items():
        result = understand_query(query)
        assert result["category"] is None
        assert result["product_subject"] == expected_subject
        assert result["subject_detection"] == "OPEN"
        assert result["interpretation_confidence"] == "MEDIUM"
        assert result["needs_clarification"] is False
        assert "GENERIC_RELEVANCE" in result["activated_checks"]
        assert not set(expected_subject.split()).intersection(result["unparsed_terms"])
        assert not {
            "ram_gb",
            "storage_gb",
            "screen_inches",
            "clothing_size",
        }.intersection(item["key"] for item in result["requirements"])


def test_price_before_under_does_not_consume_ac_capacity():
    result = understand_query("60000 ke andar 1.5 ton AC dikhao")

    assert result["budget_max"] == 60000
    assert result["product_subject"] == "1.5 ton ac"


def test_open_category_relevance_blocks_accessory_and_weak_identity_buy():
    understanding = understand_query("best smartwatch under 10000")
    results = analyze_products(
        [
            {
                "title": "Noise ColorFit Smartwatch AMOLED GPS",
                "source": "Amazon.in",
                "price": "₹6,999",
                "rating": 4.4,
                "reviews": 1200,
            },
            {
                "title": "Fitness Wearable Series 5",
                "source": "Croma",
                "price": "₹7,999",
                "rating": 4.2,
                "reviews": 100,
            },
            {
                "title": "Smartwatch Charging Cable Replacement",
                "source": "Amazon.in",
                "price": "₹499",
                "rating": 4.5,
                "reviews": 300,
            },
        ],
        query_understanding=understanding,
        include_real_links=False,
    )

    assert results[0]["generic_relevance"]["status"] == "RELEVANT"
    possible = next(
        item for item in results if item["generic_relevance"]["status"] == "POSSIBLE"
    )
    accessory = next(
        item for item in results if item["generic_relevance"]["status"] == "IRRELEVANT"
    )
    assert possible["prediction"] != "BUY"
    assert accessory["prediction"] == "AVOID"
    assert "category-specific specifications available nahi hain" in results[0]["recommendation_reason"]
    assert "Requested specifications verified" not in results[0]["recommendation_reason"]


def test_open_category_connectivity_qualifier_rejects_wired_for_wireless_query():
    understanding = understand_query("wireless mouse under 1500")
    results = analyze_products(
        [
            {
                "title": "Bluetooth Optical Mouse 2.4GHz",
                "source": "Amazon.in",
                "price": "₹499",
                "rating": 4.3,
                "reviews": 200,
            },
            {
                "title": "Kreo Harpy Wired Mechanical Gaming Mouse",
                "source": "Amazon.in",
                "price": "₹799",
                "rating": 4.7,
                "reviews": 1000,
            },
        ],
        query_understanding=understanding,
        include_real_links=False,
    )

    assert results[0]["title"] == "Bluetooth Optical Mouse 2.4GHz"
    assert results[0]["generic_relevance"]["status"] == "RELEVANT"
    wired = next(item for item in results if "Wired" in item["title"])
    assert wired["generic_relevance"]["status"] == "IRRELEVANT"
    assert wired["generic_relevance"]["contradiction_terms"] == ["wired"]
    assert wired["prediction"] == "AVOID"


def test_analyzer_exposes_price_and_quality_evidence():
    understanding = understand_query("black jeans under 2500")
    results = analyze_products(
        [
            {"title": "Black Denim Jeans", "source": "Amazon", "price": "₹1,999", "rating": 4.4, "reviews": 850},
            {"title": "Black Denim Jeans", "source": "Croma", "price": "₹2,299", "rating": 4.0, "reviews": 120},
        ],
        query_understanding=understanding,
        include_real_links=False,
    )

    assert results[0]["price_comparison"]["position"] == "LOWEST"
    assert results[0]["quality_signal"]["status"] in {"STRONG", "MODERATE"}
    assert results[0]["value_breakdown"]["total"] == results[0]["deal_score"]


def test_recognized_fashion_marketplaces_do_not_trigger_blanket_verify_gate():
    understanding = understand_query("men bootcut pants under 1000")
    products = [
        {
            "title": "Men Blue Bootcut Jeans",
            "source": "Myntra",
            "price": "₹799",
            "rating": 4.5,
            "reviews": 250,
            "delivery": "2 days",
        },
        {
            "title": "Men Grey Bootcut Jeans",
            "source": "ajio.com",
            "price": "₹899",
            "rating": 4.4,
            "reviews": 180,
            "delivery": "3 days",
        },
    ]

    results = analyze_products(
        products,
        query_understanding=understanding,
        include_real_links=False,
    )

    assert {item["source"] for item in results} == {"Myntra", "ajio.com"}
    assert all(item["listing_risk"]["trusted_store"] for item in results)
    assert all(item["listing_risk"]["status"] == "LOW_RISK" for item in results)
    assert all(item["prediction"] == "BUY" for item in results)


def test_quality_tshirt_query_detects_subtype_budget_and_ranking_intent():
    result = understand_query("t-shirt, best quality in 5000")

    assert result["category"] == "tshirt"
    assert result["budget_max"] == 5000
    assert result["ranking_preference"] == "QUALITY"
    assert result["unparsed_terms"] == []
    assert {item["key"] for item in result["requirements"]} == {"category", "price"}


def test_quality_mode_ranks_rating_evidence_over_cheapest_unrated_listing():
    understanding = understand_query("t-shirt, best quality in 5000")
    results = analyze_products(
        [
            {
                "title": "Basic Cotton T-Shirt",
                "source": "Amazon",
                "price": "₹699",
                "rating": None,
                "reviews": 0,
            },
            {
                "title": "Premium Cotton T-Shirt",
                "source": "Flipkart",
                "price": "₹956.25",
                "rating": 4.8,
                "reviews": 300,
            },
        ],
        query_understanding=understanding,
        include_real_links=False,
    )

    assert results[0]["title"] == "Premium Cotton T-Shirt"
    assert results[0]["value_breakdown"]["preference"] == "QUALITY"
    unrated = next(item for item in results if item["rating"] is None)
    assert unrated["prediction"] != "BUY"


def test_around_price_becomes_visible_range_and_rejects_out_of_range_products():
    understanding = understand_query("best quality t-shirt around 5000")

    assert understanding["price_intent"] == "AROUND"
    assert understanding["price_target"] == 5000
    assert understanding["price_min"] == 4500
    assert understanding["price_max"] == 5500
    assert understanding["search_query"] == "best quality tshirt between 4500 and 5500"
    price_requirements = [
        item for item in understanding["requirements"] if item["key"] == "price"
    ]
    assert [(item["operator"], item["value"]) for item in price_requirements] == [
        (">=", 4500),
        ("<=", 5500),
    ]

    results = analyze_products(
        [
            {
                "title": "Premium Cotton T-Shirt",
                "source": "Amazon",
                "price": "₹4,999",
                "rating": 4.6,
                "reviews": 500,
            },
            {
                "title": "Luxury Cotton T-Shirt",
                "source": "Amazon",
                "price": "₹9,490",
                "rating": 4.8,
                "reviews": 1000,
            },
        ],
        query_understanding=understanding,
        include_real_links=False,
    )

    assert results[0]["price"] == "₹4,999"
    expensive = next(item for item in results if item["price"] == "₹9,490")
    assert expensive["specification_match"]["status"] == "MISMATCH"
    assert expensive["prediction"] == "AVOID"


def test_single_letter_clothing_sizes_are_extracted():
    medium = understand_query("red silk dress size M under 5000")
    large = understand_query("white linen shirt size L under 3000")

    assert any(
        item["key"] == "clothing_size" and item["value"] == "M"
        for item in medium["requirements"]
    )
    assert any(
        item["key"] == "clothing_size" and item["value"] == "L"
        for item in large["requirements"]
    )


def test_in_spec_units_are_not_misread_as_budget():
    phone_5g = understand_query("mobile phone in 5g")
    laptop_ram = understand_query("laptop in 16gb ram")
    tv_inch = understand_query("tv in 55 inch")

    assert phone_5g["price_max"] is None
    assert phone_5g["price_intent"] == "NONE"
    assert laptop_ram["price_max"] is None
    assert tv_inch["price_max"] is None
