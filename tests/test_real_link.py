from services import real_link


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


def test_real_link_keeps_card_merchant_instead_of_substituting_trusted_store(monkeypatch):
    payload = {
        "product_results": {
            "stores": [
                {
                    "name": "Amazon.in",
                    "title": "Gildan Heavy Cotton T-Shirt",
                    "link": "https://amazon.example/item",
                },
                {
                    "name": "Apparel Giant",
                    "title": "Gildan Heavy Cotton T-Shirt",
                    "link": "https://apparel.example/item",
                },
            ]
        }
    }
    monkeypatch.setattr(real_link.requests, "get", lambda *args, **kwargs: FakeResponse(payload))
    product = {
        "title": "Gildan Heavy Cotton T-Shirt",
        "source": "Apparel Giant",
        "product_link": "https://google.example/original",
        "serpapi_immersive_product_api": "https://serpapi.com/product",
    }

    assert real_link.fetch_real_link(product) == "https://apparel.example/item"
    evidence = real_link.resolve_real_link_evidence(product, payload)
    assert evidence["status"] == "MATCHED_MERCHANT"
    assert evidence["matched_merchant"] == "Apparel Giant"


def test_real_link_falls_back_when_only_a_different_merchant_matches(monkeypatch):
    payload = {
        "product_results": {
            "stores": [
                {
                    "name": "Amazon.in",
                    "title": "Gildan Heavy Cotton T-Shirt",
                    "link": "https://amazon.example/item",
                }
            ]
        }
    }
    monkeypatch.setattr(real_link.requests, "get", lambda *args, **kwargs: FakeResponse(payload))
    product = {
        "title": "Gildan Heavy Cotton T-Shirt",
        "source": "Apparel Giant",
        "product_link": "https://google.example/original",
        "serpapi_immersive_product_api": "https://serpapi.com/product",
    }

    assert real_link.fetch_real_link(product) == "https://google.example/original"
    evidence = real_link.resolve_real_link_evidence(product, payload)
    assert evidence["status"] == "FALLBACK_MERCHANT_MISMATCH"
    assert evidence["matched_merchant"] is None


def test_real_link_accepts_longer_offer_title_for_same_model_and_merchant():
    payload = {
        "product_results": {
            "stores": [
                {
                    "name": "Amazon.in",
                    "title": (
                        "boAt Rockerz 512 ANC 40dB Hybrid ANC 80H Battery "
                        "40mm Drivers Bluetooth Wireless Headphones"
                    ),
                    "link": "https://amazon.example/rockerz-512",
                }
            ]
        }
    }
    product = {
        "title": "boAt Rockerz 512 ANC 40dB Hybrid ANC 80H Battery",
        "source": "Amazon.in",
        "product_link": "https://google.example/original",
    }

    evidence = real_link.resolve_real_link_evidence(product, payload)

    assert evidence["status"] == "MATCHED_MERCHANT"
    assert evidence["link"] == "https://amazon.example/rockerz-512"


def test_real_link_never_sends_api_key_to_untrusted_product_api(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("untrusted product API must not be fetched")

    monkeypatch.setattr(real_link.requests, "get", fail_if_called)
    product = {
        "title": "Demo Product",
        "source": "Store",
        "product_link": "https://google.example/original",
        "serpapi_immersive_product_api": "http://127.0.0.1/private",
    }

    evidence = real_link.fetch_real_link_evidence(product)

    assert evidence["status"] == "FALLBACK_UNTRUSTED_PRODUCT_API"
    assert evidence["link"] == "https://google.example/original"
