from services.seller_verification import assess_seller_verification


def test_recognized_retailer_name_is_verified():
    result = assess_seller_verification({"source": "JioMart Electronics"})

    assert result["status"] == "VERIFIED_RETAILER"
    assert result["score"] == 100
    assert result["registry_name"] == "JioMart"


def test_unknown_named_seller_is_not_promoted_to_verified():
    result = assess_seller_verification({"source": "Example Gadget Store"})

    assert result["status"] == "UNVERIFIED"
    assert result["score"] == 30
    assert result["registry_name"] is None


def test_retailer_word_in_unrelated_name_does_not_match_registry():
    result = assess_seller_verification({"source": "Fake Amazon Store"})

    assert result["status"] == "UNVERIFIED"


def test_same_merchant_offer_match_adds_bounded_evidence_not_reputation_claim():
    result = assess_seller_verification(
        {"source": "Example Gadget Store"},
        {
            "status": "MATCHED_MERCHANT",
            "matched_merchant": "Example Gadget Store",
            "link": "https://example-gadgets.test/product/1",
            "merchant_price_verification": {"status": "UNSUPPORTED"},
        },
    )

    assert result["status"] == "OFFER_MATCHED"
    assert result["score"] == 65
    assert result["offer_matched"] is True
    assert result["live_price_verified"] is False
    assert result["evidence_gaps"]


def test_missing_seller_identity_stays_missing():
    result = assess_seller_verification({"source": "Unknown store"})

    assert result["status"] == "MISSING"
    assert result["score"] == 0

