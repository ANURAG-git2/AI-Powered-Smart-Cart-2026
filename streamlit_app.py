"""Simple, non-technical Streamlit UI for the Smart Shopping Assistant."""

from __future__ import annotations

import base64
import html
import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import streamlit as st

from config import API_BASE_URL
from ui.voice_recorder import decode_recorded_audio, render_voice_recorder


APP_DIR = Path(__file__).parent
UI_DIR = APP_DIR / "ui"
LOGO_PATH = UI_DIR / "assets" / "smart-cart-logo.png"

st.set_page_config(
    page_title="Smart Shopping Assistant",
    page_icon=LOGO_PATH,
    layout="wide",
    initial_sidebar_state="collapsed",
)

LOGO_DATA_URI = "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
if st.session_state.get("color_theme") not in {"light", "dark"}:
    st.session_state["color_theme"] = "light"

ui_css = (UI_DIR / "styles.css").read_text(encoding="utf-8")
if st.session_state["color_theme"] == "dark":
    ui_css += "\n" + (UI_DIR / "dark.css").read_text(encoding="utf-8")
st.html(f"<style>{ui_css}</style>")

# Remember notices for as long as their condition remains on this page.
# Widget reruns should not restart a notification's timer.
current_notices: set[str] = set()


def notify(message: str, icon: str = "ℹ️", *, persistent_condition: bool = False) -> None:
    if persistent_condition:
        current_notices.add(message)
        if message in st.session_state.get("previous_notices", ()):
            return
    st.toast(message, icon=icon, duration=3)


def api_request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    try:
        response = requests.request(
            method,
            f"{API_BASE_URL.rstrip('/')}{path}",
            timeout=(5, 120) if method.upper() == "POST" else (3, 10),
            **kwargs,
        )
    except requests.Timeout as exc:
        raise RuntimeError("This search is taking longer than expected. Please try again.") from exc
    except requests.ConnectionError as exc:
        raise RuntimeError(
            "We couldn't connect to the shopping service. Please try again in a moment."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError("We couldn't complete your request. Please try again.") from exc

    if response.ok:
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("We couldn't read the search response. Please try again.") from exc
        if not isinstance(data, dict):
            raise RuntimeError("The shopping service returned an unexpected response. Please try again.")
        return data

    if path.startswith("/api/v1/voice/") and response.status_code >= 500:
        raise RuntimeError("Voice search is temporarily unavailable. You can continue by typing.")
    if path.startswith("/api/v1/voice/") and response.status_code == 422:
        try:
            voice_detail = str(response.json().get("detail") or "")
        except ValueError:
            voice_detail = ""
        raise RuntimeError(
            voice_detail or "We could not hear a clear product search. Please record again."
        )
    if response.status_code >= 500:
        raise RuntimeError("The shopping service is temporarily unavailable. Please try again.")
    if response.status_code == 422:
        raise RuntimeError("Please enter a product search between 2 and 120 characters.")

    try:
        detail = response.json().get("detail", "Request failed.")
    except ValueError:
        detail = "Request failed."
    raise RuntimeError("This search could not be completed. Check your product name and budget, then try again.")


def navigate(page: str) -> None:
    st.session_state["page"] = page
    if page == "history":
        st.session_state.pop("search_history", None)
    st.rerun()


def toggle_color_theme() -> None:
    """Switch visual theme without discarding search or navigation state."""

    current = st.session_state.get("color_theme", "light")
    st.session_state["color_theme"] = "light" if current == "dark" else "dark"


def choose_query(query: str) -> None:
    """Fill a shortcut without spending a search request until the user submits."""
    st.session_state["page"] = "shop"
    st.session_state["query_input"] = query
    st.session_state["search_query_draft"] = query
    st.session_state.pop("latest_search", None)
    st.session_state.pop("search_error", None)
    st.session_state["visible_results"] = 15
    st.session_state.pop("result_sort", None)
    st.session_state.pop("result_filter", None)


def render_header() -> tuple[str, bool]:
    pending_voice_query = st.session_state.pop("pending_voice_query", None)
    if pending_voice_query:
        st.session_state["query_input"] = pending_voice_query
        st.session_state["search_query_draft"] = pending_voice_query
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = st.session_state.get("search_query_draft", "")
    if "voice_reset_token" not in st.session_state:
        st.session_state["voice_reset_token"] = 0

    voice_events: Any = None
    with st.container(key="app_header"):
        brand_col, search_col, nav_col = st.columns(
            [1.55, 4.8, 1.65], gap="medium", vertical_alignment="center"
        )
        with brand_col:
            st.html(
                f'<div class="app-brand"><img class="brand-logo" src="{LOGO_DATA_URI}" '
                'alt="" aria-hidden="true">'
                '<span><strong>Smart Cart</strong>'
                '<small>AI-POWERED SHOPPING ASSISTANT</small></span></div>'
            )
        with search_col:
            with st.container(key="search_controls"):
                form_col, voice_col = st.columns([1, 0.07], gap="small", vertical_alignment="center")
                with form_col:
                    with st.form("header_product_search", clear_on_submit=False):
                        input_col, button_col = st.columns([1, 0.1], gap=None, vertical_alignment="center")
                        with input_col:
                            query = st.text_input(
                                "Product search",
                                placeholder="Search any product, brand or budget",
                                label_visibility="collapsed",
                                max_chars=120,
                                key="query_input",
                            )
                        with button_col:
                            submitted = st.form_submit_button(
                                "Search",
                                icon=":material/search:",
                                help="Search products",
                                type="primary",
                                width="stretch",
                            )
                with voice_col:
                    voice_events = render_voice_recorder(
                        key="voice_search_recorder",
                        reset_token=st.session_state["voice_reset_token"],
                        theme=st.session_state["color_theme"],
                    )
        with nav_col:
            with st.container(horizontal=True, key="nav_actions", gap="small"):
                page = st.session_state.get("page", "shop")
                if page != "shop" and st.button("Shopping", icon=":material/storefront:", key="nav_shop"):
                    navigate("shop")
                if st.button("History", icon=":material/history:", key="nav_history"):
                    navigate("history")
                if st.button("About", icon=":material/info:", key="nav_about"):
                    navigate("about")
                dark_theme = st.session_state["color_theme"] == "dark"
                st.button(
                    "Light" if dark_theme else "Dark",
                    icon=":material/light_mode:" if dark_theme else ":material/dark_mode:",
                    help=f"Switch to {'light' if dark_theme else 'dark'} mode",
                    key="theme_toggle",
                    on_click=toggle_color_theme,
                )

    voice_error_event = getattr(voice_events, "error", None)
    if isinstance(voice_error_event, dict):
        message = str(voice_error_event.get("message") or "Voice recording failed. Please try again.")
        st.session_state["voice_error"] = message[:240]
        st.session_state.pop("voice_notice", None)

    voice_audio_event = getattr(voice_events, "audio", None)
    if voice_audio_event:
        try:
            recording = decode_recorded_audio(voice_audio_event)
            audio_digest = hashlib.sha256(recording.content).hexdigest()
            if st.session_state.get("last_voice_digest") != audio_digest:
                st.session_state["last_voice_digest"] = audio_digest
                voice_result = api_request(
                    "POST",
                    "/api/v1/voice/transcribe",
                    files={
                        "file": (
                            recording.filename,
                            recording.content,
                            recording.content_type,
                        )
                    },
                )
                transcript = str(voice_result.get("transcript") or "").strip()
                if len(transcript) < 2:
                    raise RuntimeError("We could not hear a product name clearly. Please record again.")
                st.session_state["pending_voice_query"] = transcript
                st.session_state["voice_notice"] = (
                    "Voice converted to text. Review it carefully, then press Search."
                    if voice_result.get("quality") == "REVIEW"
                    else "Voice converted to text. Review or edit it, then press Search."
                )
                st.session_state.pop("voice_error", None)
                st.session_state["voice_reset_token"] += 1
                st.rerun()
        except (RuntimeError, ValueError) as exc:
            st.session_state["voice_error"] = str(exc)
            st.session_state["voice_reset_token"] += 1
            st.rerun()

    if voice_error := st.session_state.pop("voice_error", None):
        notify(voice_error, "🎙️")
    if voice_notice := st.session_state.pop("voice_notice", None):
        notify(voice_notice, "🎙️")
    return query, submitted


def run_search(query: str) -> None:
    st.session_state.pop("previous_notices", None)
    st.session_state.pop("latest_search", None)
    st.session_state.pop("search_error", None)
    st.session_state.pop("voice_notice", None)
    st.session_state.pop("voice_error", None)
    st.session_state["search_query_draft"] = query
    st.session_state["visible_results"] = 15
    st.session_state.pop("result_sort", None)
    st.session_state.pop("result_filter", None)
    cleaned_query = query.strip()
    st.session_state["page"] = "shop"
    if len(cleaned_query) < 2:
        st.session_state["search_error"] = (
            "Enter a product name, for example: cotton t-shirt under ₹2,000."
        )
        return
    with st.spinner("Searching, ranking and checking available review signals…"):
        try:
            st.session_state["latest_search"] = api_request(
                "POST",
                "/api/v1/search",
                json={
                    "query": cleaned_query,
                    "limit": 20,
                    # Shopping results already include a safe provider link.
                    # Resolving three Immersive Product links automatically
                    # spends extra SerpAPI credits before the user clicks View.
                    "include_links": False,
                    "include_review_shadow": True,
                    "include_ai_assistant": True,
                },
            )
        except RuntimeError as exc:
            st.session_state["search_error"] = str(exc)


def recommendation_meta(recommendation: str) -> tuple[str, str]:
    safe_value = recommendation if recommendation in {"BUY", "WAIT", "AVOID"} else "WAIT"
    return safe_value, {
        "BUY": "status-buy",
        "WAIT": "status-wait",
        "AVOID": "status-avoid",
    }[safe_value]


def safe_web_url(value: Any) -> str | None:
    if not value:
        return None
    url = str(value).strip()
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return html.escape(url, quote=True)


def image_markup(product: dict[str, Any], *, compact: bool = False) -> str:
    css_class = "alt-image" if compact else "product-image-shell"
    image_url = safe_web_url(product.get("thumbnail"))
    title = html.escape(str(product.get("title") or "Product"), quote=True)
    if not image_url:
        return (
            f'<div class="{css_class}"><span class="image-fallback">'
            "Image unavailable</span></div>"
        )
    loading = "lazy" if compact else "eager"
    return (f'<div class="{css_class}"><img src="{image_url}" alt="{title}" '
            f'loading="{loading}" decoding="async" referrerpolicy="no-referrer"></div>')


def product_link_markup(product: dict[str, Any], *, compact: bool = False) -> str:
    merchant_url = safe_web_url(product.get("real_link")) or safe_web_url(product.get("product_link"))
    if not merchant_url:
        return '<div class="cta-disabled">Product link unavailable</div>'
    css_class = "secondary-cta" if compact else "primary-cta"
    label = "View" if compact else "View at store ↗"
    return (
        f'<a class="{css_class}" href="{merchant_url}" target="_blank" '
        f'rel="noopener noreferrer">{label}</a>'
    )


def simple_reason(product: dict[str, Any], interpretation: dict[str, Any]) -> str:
    recommendation = product.get("recommendation", "WAIT")
    if recommendation == "AVOID":
        return "This listing has a requirement, value or safety concern."
    if recommendation == "WAIT":
        listing = product.get("listing_risk") or {}
        quality = product.get("quality_signal") or {}
        specification = product.get("specification_match") or {}
        relevance = product.get("generic_relevance") or {}

        if listing.get("status") == "HIGH_RISK":
            return "A strong listing risk signal was found. Verify the seller before buying."
        if specification.get("status") in {"PARTIAL_MATCH", "NOT_VERIFIED"}:
            return "Some of your requested details could not be verified from this listing."
        if relevance.get("status") == "POSSIBLE":
            return "This could be a match, but the listing does not confirm every detail."
        if quality.get("status") == "WEAK" or int(quality.get("review_count") or 0) < 5:
            return "There is limited rating or review evidence. Check the product page before buying."
        if listing.get("status") == "VERIFY":
            return "Check the seller and listing details before buying."
        return "More evidence is needed before recommending this purchase."

    reasons: list[str] = []
    price = product.get("price")
    budget = interpretation.get("price_max") or interpretation.get("budget_max")
    if price is not None and budget is not None and float(price) <= float(budget):
        reasons.append("within your budget")
    if float(product.get("rating") or 0) >= 4.2:
        reasons.append("well rated")
    seller = product.get("seller_verification") or {}
    if seller.get("status") == "VERIFIED_RETAILER":
        reasons.append("recognized marketplace")
    elif seller.get("status") == "OFFER_VERIFIED":
        reasons.append("merchant offer verified")
    elif seller.get("status") == "OFFER_MATCHED":
        reasons.append("same-seller offer matched")
    if not reasons:
        return "A promising option based on the available shopping data."
    return ", ".join(reasons).capitalize() + "."


def rating_line(product: dict[str, Any]) -> str:
    rating = product.get("rating")
    reviews = int(product.get("reviews") or 0)
    rating_text = f"{float(rating):.1f} ★" if rating else "Rating unavailable"
    review_text = f"{reviews:,} reviews" if reviews else "review count unavailable"
    return f"{rating_text}  •  {review_text}"


def check_summary_markup(product: dict[str, Any]) -> str:
    price = product.get("price_comparison") or {}
    quality = product.get("quality_signal") or {}
    listing = product.get("listing_risk") or {}
    seller = product.get("seller_verification") or listing.get("seller_verification") or {}

    price_labels = {
        "LOWEST": "Lowest among these options",
        "BELOW_MEDIAN": "Below similar options",
        "NEAR_MEDIAN": "Near similar options",
        "ABOVE_MEDIAN": "Above similar options",
        "UNAVAILABLE": "Comparison unavailable",
    }
    quality_labels = {
        "STRONG": "Strong rating evidence",
        "MODERATE": "Moderate rating evidence",
        "WEAK": "Limited evidence",
    }
    seller_labels = {
        "VERIFIED_RETAILER": "Recognized retailer",
        "OFFER_VERIFIED": "Offer and price verified",
        "OFFER_MATCHED": "Same-seller offer matched",
        "UNVERIFIED": "Seller not independently verified",
        "MISSING": "Seller information missing",
    }
    checks = (
        ("Price", price_labels.get(price.get("position"), "Data unavailable")),
        ("Quality", quality_labels.get(quality.get("status"), "Data unavailable")),
        ("Seller", seller_labels.get(seller.get("status"), "Check before buying")),
    )
    return "".join(
        '<div class="check-item">'
        f"<strong>{html.escape(label)}</strong>"
        f"{html.escape(str(value))}</div>"
        for label, value in checks
    )


def review_signal(product: dict[str, Any]) -> tuple[str, str]:
    shadow = product.get("review_shadow") or {}
    result = str(shadow.get("result") or "UNAVAILABLE")
    labels = {
        "LOW_RISK": ("Review check: low risk", "review-low"),
        "UNCERTAIN": ("Review check: limited data", "review-uncertain"),
        "SUSPICIOUS": ("Review check: risk signal", "review-risk"),
        "UNAVAILABLE": ("Review check: not available", "review-unavailable"),
    }
    return labels.get(result, labels["UNAVAILABLE"])


def ranked_image_markup(product: dict[str, Any]) -> str:
    image_url = safe_web_url(product.get("thumbnail"))
    title = html.escape(str(product.get("title") or "Product"), quote=True)
    if not image_url:
        return '<div class="ranked-thumb"><span>Image unavailable</span></div>'
    return (
        '<div class="ranked-thumb">'
        f'<img src="{image_url}" alt="{title}" loading="lazy" decoding="async" '
        'referrerpolicy="no-referrer"></div>'
    )


def ranked_product_markup(
    product: dict[str, Any],
    interpretation: dict[str, Any],
    display_rank: int,
) -> str:
    recommendation, status_class = recommendation_meta(
        str(product.get("recommendation") or "WAIT")
    )
    raw_title = str(product.get("title") or "Product")
    title = html.escape(raw_title)
    title_attribute = html.escape(raw_title, quote=True)
    store = html.escape(str(product.get("source") or "Store unavailable"))
    seller = product.get("seller_verification") or {}
    seller_status = str(seller.get("status") or "MISSING")
    seller_labels = {
        "VERIFIED_RETAILER": ("Verified retailer", "seller-verified"),
        "OFFER_VERIFIED": ("Offer verified", "seller-verified"),
        "OFFER_MATCHED": ("Offer matched", "seller-matched"),
        "UNVERIFIED": ("Seller unverified", "seller-unverified"),
        "MISSING": ("Seller info missing", "seller-unverified"),
    }
    seller_label, seller_class = seller_labels.get(
        seller_status,
        seller_labels["MISSING"],
    )
    price = html.escape(str(product.get("price_display") or "Price unavailable"))
    price_check = product.get("price_verification") or {}
    price_status = str(price_check.get("status") or "")
    if price_status == "MERCHANT_VERIFIED":
        if price_check.get("price_changed") and price_check.get("listed_price") is not None:
            listed = f"₹{float(price_check['listed_price']):,.0f}"
            price_note = f"Updated from {listed} · store checked"
        else:
            price_note = "Store price checked"
        price_note_class = "price-verified"
    elif price_status == "PROVIDER_OFFER_MATCHED":
        price_note = "Provider offer · verify at store"
        price_note_class = "price-provider"
    else:
        price_note = "Verify final price at store"
        price_note_class = "price-unverified"
    rating = product.get("rating")
    reviews = int(product.get("reviews") or 0)
    rating_value = f"{float(rating):.1f}" if rating else "Not rated"
    reviews_value = f"{reviews:,} reviews" if reviews else "No review count"
    score = max(0.0, min(100.0, float(product.get("deal_score") or 0)))
    reason = html.escape(simple_reason(product, interpretation))
    review_label, review_class = review_signal(product)
    rank_class = " rank-top" if display_rank <= 3 else ""
    return (
        '<article class="ranked-row">'
        f'<div class="rank-badge{rank_class}">{display_rank}</div>'
        f'{ranked_image_markup(product)}'
        '<div class="ranked-product">'
        f'<div class="ranked-title" title="{title_attribute}">{title}</div>'
        f'<div class="ranked-store">{store}</div>'
        f'<span class="seller-chip {seller_class}">{seller_label}</span></div>'
        f'<div class="ranked-price" data-label="Price"><strong>{price}</strong>'
        f'<small class="{price_note_class}">{html.escape(price_note)}</small></div>'
        '<div class="ranked-rating" data-label="Rating">'
        f'<strong>{html.escape(rating_value)}</strong></div>'
        f'<div class="ranked-reviews" data-label="Reviews">{html.escape(reviews_value)}</div>'
        '<div class="ranked-score" data-label="Deal Score">'
        f'<strong>{score:.0f}<small>/100</small></strong>'
        f'<div class="score-track"><span style="width:{score:.1f}%"></span></div>'
        f'<span class="review-chip {review_class}">{html.escape(review_label)}</span></div>'
        '<div class="ranked-decision" data-label="Decision">'
        f'<span class="status-pill {status_class}">{recommendation}</span></div>'
        f'<div class="ranked-reason" data-label="Why it ranked">{reason}</div>'
        f'<div class="ranked-action">{product_link_markup(product, compact=True)}</div>'
        '</article>'
    )


def render_ranked_products(response: dict[str, Any]) -> None:
    interpretation = response.get("interpreted_query") or {}
    products = list(response.get("results") or [])
    with st.container(key="result_controls"):
        controls_left, controls_right = st.columns([1.05, 2.3], gap="medium")
        with controls_left:
            result_filter = st.segmented_control(
                "Recommendation",
                ("All", "BUY", "WAIT", "AVOID"),
                default="All",
                key="result_filter",
            ) or "All"
        with controls_right:
            result_sort = st.segmented_control(
                "Sort products",
                (
                    "Best match",
                    "Price: low to high",
                    "Price: high to low",
                    "Top rated",
                    "Best deal",
                ),
                default="Best match",
                key="result_sort",
            ) or "Best match"

    if result_filter != "All":
        products = [item for item in products if item.get("recommendation") == result_filter]
    if result_sort == "Best deal":
        products.sort(key=lambda item: float(item.get("deal_score") or 0), reverse=True)
    elif result_sort == "Price: low to high":
        products.sort(key=lambda item: float(item.get("price") or float("inf")))
    elif result_sort == "Price: high to low":
        products.sort(key=lambda item: float(item.get("price") or 0), reverse=True)
    elif result_sort == "Top rated":
        products.sort(key=lambda item: float(item.get("rating") or 0), reverse=True)

    visible_count = int(st.session_state.get("visible_results", 15))
    visible_products = products[:visible_count]
    effective_query = (
        interpretation.get("corrected_query")
        if interpretation.get("query_repaired")
        else response.get("query")
    )
    result_query = html.escape(str(effective_query or "your search"))
    st.html(
        '<div class="ranking-summary"><div>'
        f'<strong>Top {len(visible_products)} Products for ‘{result_query}’</strong>'
        '<span>Ranked using relevance, price, rating, reviews and AI Deal Score</span></div>'
        f'<span>Showing {len(visible_products)} of {len(products)}</span></div>'
    )
    if not visible_products:
        notify("No products match this decision filter.", persistent_condition=True)
        return

    st.html(
        '<div class="ranked-head"><span>#</span><span></span><span>Product</span><span>Price</span>'
        '<span>Rating</span><span>Reviews</span><span>Deal Score</span><span>AI Recommendation</span>'
        '<span>AI Explanation</span><span>Action</span></div>'
    )
    rows = "".join(
        ranked_product_markup(product, interpretation, index)
        for index, product in enumerate(visible_products, start=1)
    )
    st.html(f'<div class="ranked-list">{rows}</div>')

    remaining = len(products) - len(visible_products)
    if remaining > 0:
        reveal = min(5, remaining)
        if st.button(
            f"Show {reveal} more products ({remaining} remaining)",
            key="show_more_products",
            width="stretch",
        ):
            st.session_state["visible_results"] = visible_count + reveal
            st.rerun()

    with st.expander("How the ranking works"):
        st.html(
            '<div class="ranking-note"><strong>Deal Score</strong> combines relevance, price, '
            'rating volume and listing quality. <strong>Review check</strong> is shown as a separate '
            'experimental signal while it remains in shadow validation; it does not change the '
            'ranking yet.</div>'
        )


def render_shop_page() -> None:
    response = st.session_state.get("latest_search")
    if search_error := st.session_state.pop("search_error", None):
        notify(search_error, "⚠️")
    if not response:
        st.html(
            '<section class="empty-state">'
            '<div class="empty-icon">⌕</div>'
            '<h1>Compare products before you buy</h1>'
            '<p>Search any product in English, Hindi or Hinglish. We will rank up to 20 options '
            'using price, ratings, reviews, listing quality and Deal Score.</p>'
            '</section>'
        )
        st.html('<div class="quick-title">Popular searches</div>')
        with st.container(key="category_shortcuts"):
            cols = st.columns(4, gap="small")
            shortcuts = (
                ("Laptops", "laptop for college under 60000", ":material/laptop_mac:"),
                ("Fashion", "cotton t-shirt under 1500", ":material/checkroom:"),
                ("Phones", "smartphone under 20000", ":material/smartphone:"),
                ("Shoes", "running shoes under 5000", ":material/steps:"),
            )
            for col, (label, query, icon) in zip(cols, shortcuts):
                with col:
                    st.button(
                        label,
                        icon=icon,
                        key=f"category_{label}",
                        width="stretch",
                        on_click=choose_query,
                        args=(query,),
                    )
        return

    if response.get("agent_status") == "NEEDS_CLARIFICATION":
        notify(
            str(response.get("clarification_question") or "").strip()
            or "Tell us which product you want, along with your budget or any must-have details.",
            "⚠️", persistent_condition=True,
        )
        return
    if not response.get("results"):
        notify("We couldn’t find a reliable match. Try a more specific product name or adjust your budget.", persistent_condition=True)
        return
    interpretation = response.get("interpreted_query") or {}
    if interpretation.get("query_repaired") and interpretation.get("corrected_query"):
        notify(f"We corrected your search to: {interpretation['corrected_query']}", persistent_condition=True)
    render_ranked_products(response)
    st.html('<div class="quiet-note">Based on available shopping data. Confirm the final price, specifications '
            'and availability at the store.</div>')


def render_about_page() -> None:
    st.html(
        '<section class="about-page"><div class="page-kicker">ABOUT</div>'
        '<h1>How Smart Cart helps</h1>'
        '<p>Smart Cart collects shopping listings, checks relevance and value, and ranks the '
        'strongest options so users can compare them in one place.</p>'
        '<div class="about-grid">'
        '<div><strong>Search</strong><span>Understands product, budget and preferences.</span></div>'
        '<div><strong>Compare</strong><span>Uses price, rating, reviews and seller signals.</span></div>'
        '<div><strong>Decide</strong><span>Explains BUY, WAIT or AVOID recommendations.</span></div>'
        '</div></section>'
    )


def render_history_page() -> None:
    st.html('<div class="history-heading"><div class="eyebrow">PICK UP WHERE YOU LEFT OFF</div>'
            '<h1>Your recent finds.</h1><p>A little less searching the second time around.</p></div>')
    refresh = st.button("Refresh", type="primary")
    if refresh:
        st.session_state.pop("previous_notices", None)
    if refresh or "search_history" not in st.session_state:
        try:
            st.session_state["search_history"] = api_request(
                "GET", "/api/v1/history?limit=30"
            )
        except RuntimeError as exc:
            notify(str(exc), "❌", persistent_condition=True)
            return
    history = st.session_state.get("search_history") or {}
    records = history.get("records") or []
    if not records:
        notify("Your history is empty. Search for a product to start your first shortlist.", persistent_condition=True)
        return
    with st.container(key="history_list"):
        page_count = max(1, (len(records) + 9) // 10)
        page = st.selectbox("History page", range(1, page_count + 1),
                            format_func=lambda value: f"Page {value} of {page_count}") if page_count > 1 else 1
        for index, item in enumerate(records[(page - 1) * 10:page * 10], start=(page - 1) * 10):
            with st.container(border=True):
                st.write(str(item.get("query_text") or item.get("product_name") or "Search"))
                st.caption(str(item.get("product_title") or "Product unavailable"))
                left, right = st.columns([3, 1])
                left.write(str(item.get("store") or "Store unavailable"))
                amount = item.get("price")
                right.write(f"₹{float(amount):,.0f}" if amount else "Price unavailable")
                result, css_class = recommendation_meta(str(item.get("ai_prediction") or "WAIT"))
                st.html(f'<span class="status-pill {css_class}">{result}</span>')
                history_query = str(item.get("query_text") or item.get("product_name") or "")
                if history_query:
                    st.button("Search again", key=f"history_repeat_{index}",
                              on_click=choose_query, args=(history_query,))
        st.caption(f"{len(records)} recent entries · Page {page} of {page_count}")


if st.session_state.get("page") not in {"shop", "history", "about"}:
    st.session_state["page"] = "shop"

header_query, header_submitted = render_header()
if header_submitted:
    run_search(header_query)
    st.rerun()

current_page = st.session_state.get("page", "shop")
if current_page == "history":
    render_history_page()
elif current_page == "about":
    render_about_page()
else:
    render_shop_page()

st.session_state["previous_notices"] = current_notices



st.html('<div class="app-footer"><span>Smart Shopping Assistant</span>'
        '<span>Thoughtful choices start here.</span><span>INDIA · INR ₹</span></div>')
