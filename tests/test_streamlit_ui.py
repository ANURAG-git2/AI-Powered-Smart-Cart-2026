"""UI flow regressions. All network responses are isolated from live providers."""

import json
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def app_test():
    """Allow enough time for Streamlit's first-run module cache to warm up."""
    return AppTest.from_file(str(APP), default_timeout=10)


class Response:
    ok = True
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def result_payload():
    return {
        "query": "pants under 1000",
        "results": [{
            "title": '<script>alert("test")</script> Cotton pants',
            "recommendation": "WAIT",
            "price": 799,
            "price_display": "₹799",
            "source": "Demo store",
            "thumbnail": None,
            "product_link": "javascript:alert(1)",
            "quality_signal": {"status": "WEAK", "review_count": 0},
        }],
    }


def search(app, query):
    app.text_input[0].set_value(query)
    click(app, "Search")


@pytest.mark.parametrize("failure", ["blank", "connection", "timeout", "bad_json", "wrong_shape"])
def test_failed_search_never_leaves_previous_recommendation_visible(monkeypatch, failure):
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(result_payload()))
    app = app_test().run()
    assert not app.exception
    search(app, "pants under 1000")
    assert app.session_state["latest_search"]["results"]

    def fail(*args, **kwargs):
        if failure == "connection":
            raise requests.ConnectionError("offline")
        if failure == "timeout":
            raise requests.Timeout("timeout")
        return Response(ValueError("bad JSON") if failure == "bad_json" else [])

    monkeypatch.setattr(requests, "request", fail)
    search(app, " " if failure == "blank" else "shoes under 2000")
    assert "latest_search" not in app.session_state
    assert app.toast
    app.run()
    assert not app.toast
    assert not any("Cotton pants" in node.proto.body for node in app.get("html"))


def test_result_html_escapes_provider_text_and_handles_missing_assets(monkeypatch):
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(result_payload()))
    app = app_test().run()
    search(app, "pants under 1000")
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "&lt;script&gt;" in body
    assert '<script>' not in body
    assert "javascript:" not in body
    assert "Image unavailable" in body
    assert "Product link unavailable" in body
    assert not app.json


def test_search_input_and_results_survive_navigation(monkeypatch):
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(result_payload()))
    app = app_test().run()
    search(app, "pants under 1000")
    click(app, "History")
    click(app, "Shopping")
    assert app.text_input[0].value == "pants under 1000"
    assert app.session_state["latest_search"]["query"] == "pants under 1000"


def test_malformed_image_url_and_resolved_link_use_safe_fallback(monkeypatch):
    payload = result_payload()
    payload["results"][0].update({"thumbnail": "https://[invalid", "real_link": "https://[invalid",
                                  "product_link": "https://example.com/item"})
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(payload))
    app = app_test().run()
    search(app, "pants under 1000")
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "Image unavailable" in body
    assert 'href="https://example.com/item"' in body
    assert not app.exception


def test_removed_review_page_falls_back_to_shopping():
    app = app_test()
    app.session_state["page"] = "review"
    app.run()
    assert not app.exception
    assert app.session_state["page"] == "shop"
    assert not app.text_area
    assert not any(button.label == "Review checker" for button in app.button)
    assert app.text_input[0].label == "Product search"


def test_history_uses_paginated_cards_without_table(monkeypatch):
    records = [{"query_text": f"Search {i}", "product_title": f"Product {i}",
                "store": "Store", "price": 700, "ai_prediction": "WAIT"} for i in range(15)]
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response({"records": records}))
    app = app_test().run()
    click(app, "History")
    assert not app.dataframe
    assert not app.tabs
    assert any(node.value == "Search 0" for node in app.markdown)
    app.selectbox[0].select(2).run()
    assert not app.exception
    assert any(node.value == "Search 14" for node in app.markdown)


def test_history_refreshes_on_each_entry(monkeypatch):
    calls = []

    def respond(method, url, **kwargs):
        calls.append(url)
        if "/history" in url:
            return Response({"records": []})
        return Response({"records": []})

    monkeypatch.setattr(requests, "request", respond)
    app = app_test().run()
    click(app, "History")
    assert app.toast
    click(app, "Shopping")
    click(app, "History")
    assert sum("/history" in url for url in calls) == 2


def test_home_hides_technical_status_and_shows_guided_empty_state():
    app = app_test().run()
    labels = [button.label for button in app.button]
    assert "System status" not in labels
    assert "More" not in labels
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "Smart Cart" in body
    assert "Compare products before you buy" in body
    assert "View at store" not in body
    assert not app.get("audio_input")
    voice_components = app.get("bidi_component")
    assert len(voice_components) == 1
    assert voice_components[0].proto.component_name == "smart_cart_voice_recorder"
    assert "finishRecording(\"silence\")" in voice_components[0].proto.js_content
    assert app.session_state["voice_reset_token"] == 0
    assert not app.exception


def test_supplied_brand_logo_is_used_in_header_and_favicon():
    app_source = APP.read_text(encoding="utf-8")
    css = (APP.parent / "ui" / "styles.css").read_text(encoding="utf-8")
    dark_css = (APP.parent / "ui" / "dark.css").read_text(encoding="utf-8")
    logo = APP.parent / "ui" / "assets" / "smart-cart-logo.png"

    assert logo.is_file()
    assert logo.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "page_icon=LOGO_PATH" in app_source
    assert 'class="brand-logo"' in app_source
    assert "LOGO_DATA_URI" in app_source
    assert "🛒" not in app_source
    assert ".brand-logo" in css
    assert "drop-shadow" not in dark_css


def test_dark_mode_toggle_preserves_page_state_and_updates_voice_component():
    app = app_test().run()
    assert app.session_state["color_theme"] == "light"
    assert any(button.label == "Dark" for button in app.button)

    click(app, "Dark")
    assert app.session_state["color_theme"] == "dark"
    assert any(button.label == "Light" for button in app.button)
    dark_css = "\n".join(node.proto.body for node in app.get("html"))
    assert "color-scheme: dark" in dark_css
    voice_component = app.get("bidi_component")[0]
    assert json.loads(voice_component.proto.json)["theme"] == "dark"

    click(app, "About")
    assert app.session_state["color_theme"] == "dark"
    assert any(button.label == "Light" for button in app.button)
    assert not app.exception


def test_dark_theme_uses_neutral_black_surfaces_instead_of_blue_canvas():
    css = (APP.parent / "ui" / "dark.css").read_text(encoding="utf-8")
    assert "--canvas: #070707;" in css
    assert "--surface: #131313;" in css
    assert "--blue: #2f6fc9;" in css
    assert '[data-testid="stHeader"] { background: transparent; }' in css
    assert "background: #1a1a1a;" in css
    assert "--canvas: #0b1220;" not in css
    assert "--blue: #5b94f5;" not in css
    assert "background: #172338;" not in css


def test_search_header_uses_joined_pill_and_icon_only_action():
    app_source = APP.read_text(encoding="utf-8")
    css = (APP.parent / "ui" / "styles.css").read_text(encoding="utf-8")
    dark_css = (APP.parent / "ui" / "dark.css").read_text(encoding="utf-8")
    voice_source = (APP.parent / "ui" / "voice_recorder.py").read_text(encoding="utf-8")

    assert 'icon=":material/search:"' in app_source
    assert "border-radius: 999px 0 0 999px;" in css
    assert "border-radius: 0 999px 999px 0;" in css
    assert '[data-baseweb="base-input"]' in css
    assert "background: var(--search-bg) !important;" in css
    assert '[data-testid="InputInstructions"] { display: none !important; }' in css
    assert "--search-bg: #111111;" in dark_css
    assert "--search-action: #292929;" in dark_css
    assert "--search-ring: rgb(255 255 255 / 14%);" in dark_css
    assert "color: #ffffff !important;" in dark_css
    assert 'background: #292929;' in voice_source


def test_header_css_has_desktop_tablet_and_mobile_layouts():
    css = (APP.parent / "ui" / "styles.css").read_text(encoding="utf-8")
    assert "@media (max-width: 1750px)" in css
    assert "@media (max-width: 1100px)" in css
    assert "@media (max-width: 760px)" in css
    assert '.st-key-app_header > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]' in css
    assert '[data-testid="stBidiComponentIsolated"]' in css
    assert 'overflow: visible !important;' in css
    assert 'grid-template-areas:' in css
    assert '"brand nav"' in css
    assert '"search search"' in css
    assert "grid-template-columns: minmax(185px,1fr) auto;" in css
    assert ".st-key-nav_actions { width: max-content; }" in css
    assert '"brand"\n            "search"\n            "nav"' in css
    assert ".st-key-nav_actions { width: 100%; justify-content: flex-start; }" in css
    assert ".st-key-theme_toggle button" in css
    assert "min-width: 76px;" in css
    assert css.index("@media (max-width: 1750px)") < css.index(
        "@media (max-width: 1100px) {\n    .ranked-head"
    )


def test_category_shortcut_only_fills_query_until_search_is_submitted(monkeypatch):
    calls = []

    def respond(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return Response(result_payload())

    monkeypatch.setattr(requests, "request", respond)
    app = app_test().run()
    click(app, "Fashion")
    assert app.text_input[0].value == "cotton t-shirt under 1500"
    assert calls == []
    click(app, "Search")
    assert calls[0][2]["json"]["query"] == "cotton t-shirt under 1500"
    assert calls[0][2]["json"]["limit"] == 20
    assert calls[0][2]["json"]["include_links"] is False
    assert calls[0][2]["json"]["include_review_shadow"] is True
    assert not any(button.label == "Fashion" for button in app.button)


def test_history_replay_fills_search_without_calling_provider(monkeypatch):
    calls = []

    def respond(method, url, **kwargs):
        calls.append(method)
        return Response({"records": [{"query_text": "desk lamp under 2000"}]})

    monkeypatch.setattr(requests, "request", respond)
    app = app_test().run()
    click(app, "History")
    click(app, "Search again")
    assert app.session_state["page"] == "shop"
    assert app.text_input[0].value == "desk lamp under 2000"
    assert calls == ["GET"]


def test_ranked_results_reveal_more_without_another_provider_call(monkeypatch):
    calls = []
    products = []
    for index in range(18):
        product = result_payload()["results"][0].copy()
        product.update({
            "title": f"Cotton t-shirt {index + 1}",
            "price": 300 + index * 25,
            "price_display": f"₹{300 + index * 25}",
            "deal_score": 90 - index,
        })
        products.append(product)

    def respond(method, url, **kwargs):
        calls.append((method, url))
        return Response({"query": "cotton t-shirt", "results": products})

    monkeypatch.setattr(requests, "request", respond)
    app = app_test().run()
    search(app, "cotton t-shirt")
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "Cotton t-shirt 15" in body
    assert "Cotton t-shirt 16" not in body
    click(app, "Show 3 more products (3 remaining)")
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "Cotton t-shirt 18" in body
    assert calls == [("POST", "http://127.0.0.1:8000/api/v1/search")]


@pytest.mark.parametrize("payload", [
    {"query": "pants", "results": []},
    {"agent_status": "NEEDS_CLARIFICATION", "clarification_question": "Kaunsa product?"},
])
def test_empty_and_clarification_search_states(monkeypatch, payload):
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(payload))
    app = app_test().run()
    search(app, "pants")
    assert app.toast
    assert not app.exception


def test_ai_verdict_banner_escapes_html_and_feedback_submits_patch(monkeypatch):
    calls = []
    payload = result_payload()
    payload["results"][0]["history_id"] = 42
    payload["ai_explanation"] = {
        "status": "GENERATED",
        "headline": "<b>Best Value Pick</b>",
        "explanation": "<script>alert(1)</script>Within budget and rated well.",
        "caution": "Verify seller warranty.",
    }

    def respond(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if method == "PATCH":
            return Response({"id": 42, "user_feedback": "HELPFUL"})
        return Response(payload)

    monkeypatch.setattr(requests, "request", respond)
    app = app_test().run()
    search(app, "pants under 1000")
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "AI VERDICT" in body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "<script>" not in body

    click(app, "Helpful")
    patch_calls = [call for call in calls if call[0] == "PATCH"]
    assert len(patch_calls) == 1
    assert patch_calls[0][1].endswith("/api/v1/history/42/feedback")
    assert patch_calls[0][2]["json"] == {"feedback": "HELPFUL"}


def test_review_signal_shows_scores_for_analyzed_and_high_volume_products(monkeypatch):
    payload = {
        "query": "gaming keyboard",
        "results": [
            {
                "rank": 1,
                "history_id": 1,
                "title": "Keyboard With 6 Analyzed Reviews",
                "recommendation": "BUY",
                "price": 2999,
                "price_display": "₹2,999",
                "rating": 4.4,
                "reviews": 286,
                "deal_score": 82,
                "source": "Amazon",
                "quality_signal": {"status": "STRONG", "score": 85.6, "review_count": 286},
                "review_shadow": {
                    "fetch_status": "ANALYZED",
                    "result": "LOW_RISK",
                    "reviews_analyzed": 6,
                    "trust_score": 70.0,
                },
            },
            {
                "rank": 2,
                "history_id": 2,
                "title": "Keyboard With 17k Reviews",
                "recommendation": "BUY",
                "price": 2499,
                "price_display": "₹2,499",
                "rating": 4.5,
                "reviews": 17000,
                "deal_score": 88,
                "source": "Flipkart",
                "quality_signal": {"status": "STRONG", "score": 93.0, "review_count": 17000},
                "review_shadow": None,
            },
        ],
        "feedback_stats": {
            "total_searches": 83,
            "labeled_rows": 5,
            "helpful_count": 5,
            "not_helpful_count": 0,
            "incorrect_count": 0,
            "unique_queries": 5,
            "min_rows_required": 20,
            "min_queries_required": 3,
            "ready_to_train": False,
            "missing_requirements": ["Need 15 more rating(s)"],
        },
    }
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(payload))
    app = app_test().run()
    search(app, "gaming keyboard")
    body = "\n".join(node.proto.body for node in app.get("html"))
    assert "Review trust: 70% · Low risk (6)" in body
    assert "Review score: 93% · 17,000+ reviews" in body
    assert "Review check: not available" not in body
    assert "Review check: limited data" not in body
    assert "AI Training Data: 5/20 ratings collected" in body
