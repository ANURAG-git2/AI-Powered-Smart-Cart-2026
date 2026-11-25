from services.merchant_price import _myntra_price, verify_merchant_price


class FakeResponse:
    status_code = 200
    text = (
        '"sizeSellerData":[{"mrp":1499,"availableCount":86,'
        '"discountedPrice":1049,"countryOfOrigin":["Bangladesh"]}]'
    )


def test_myntra_parser_reads_current_sellable_variant_price():
    assert _myntra_price(FakeResponse.text) == 1049


def test_supported_merchant_returns_verified_price():
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    result = verify_merchant_price(
        "https://www.myntra.com/tshirts/brand/product/33242180/buy",
        http_get=fake_get,
    )

    assert result["status"] == "MERCHANT_VERIFIED"
    assert result["price"] == 1049
    assert len(calls) == 1
    assert calls[0][1]["allow_redirects"] is False


def test_unsupported_store_is_not_fetched_or_guessed():
    def fail_if_called(*args, **kwargs):
        raise AssertionError("unsupported hosts must not be fetched")

    result = verify_merchant_price(
        "https://example.com/product",
        http_get=fail_if_called,
    )

    assert result["status"] == "UNSUPPORTED"
    assert result["price"] is None


def test_supported_merchant_redirect_is_not_followed_or_trusted():
    class RedirectResponse:
        status_code = 302
        text = ""

    result = verify_merchant_price(
        "https://www.myntra.com/tshirts/brand/product/33242180/buy",
        http_get=lambda *_args, **_kwargs: RedirectResponse(),
    )

    assert result["status"] == "CHECK_FAILED"
    assert result["price"] is None
