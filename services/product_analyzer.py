"""Shared product analysis pipeline used by CLI, API, and future agents."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import math
import statistics
from typing import Any

from ai.recommender import recommend
from services.deal_score import (
    calculate_deal_score_breakdown,
    extract_price,
    extract_reviews,
)
from services.real_link import fetch_real_link_evidence
from services.spec_matcher import match_product_requirements
from services.listing_risk import assess_listing_risk
from services.generic_relevance import assess_generic_relevance
from services.seller_verification import assess_seller_verification


LinkResolver = Callable[[dict[str, Any]], str | dict[str, Any] | None]


def _price_comparison(product: dict[str, Any], *, min_price: float, median_price: float) -> dict[str, Any]:
    price = extract_price(product.get("price"))
    if price == 999999:
        return {
            "position": "UNAVAILABLE",
            "peer_lowest": min_price,
            "peer_median": median_price,
            "difference_from_median_percent": None,
            "above_lowest_percent": None,
        }
    median_difference = ((price - median_price) / median_price * 100) if median_price else 0.0
    above_lowest = ((price - min_price) / min_price * 100) if min_price else 0.0
    if abs(price - min_price) < 0.01:
        position = "LOWEST"
    elif price < median_price * 0.90:
        position = "BELOW_MEDIAN"
    elif price <= median_price * 1.10:
        position = "NEAR_MEDIAN"
    else:
        position = "ABOVE_MEDIAN"
    return {
        "position": position,
        "peer_lowest": round(min_price, 2),
        "peer_median": round(median_price, 2),
        "difference_from_median_percent": round(median_difference, 1),
        "above_lowest_percent": round(above_lowest, 1),
    }


def _quality_signal(product: dict[str, Any]) -> dict[str, Any]:
    try:
        rating = float(product.get("rating") or 0)
    except (TypeError, ValueError):
        rating = 0.0
    reviews = extract_reviews(product.get("reviews"))
    rating_points = max(0.0, min(70.0, rating / 5 * 70))
    if reviews >= 1000:
        evidence_points = 30.0
    elif reviews >= 100:
        evidence_points = 24.0
    elif reviews >= 20:
        evidence_points = 16.0
    elif reviews >= 5:
        evidence_points = 8.0
    else:
        evidence_points = 0.0
    score = round(rating_points + evidence_points, 1)
    status = "STRONG" if score >= 75 else ("MODERATE" if score >= 55 else "WEAK")
    reasons = []
    if not rating:
        reasons.append("Rating available nahi hai")
    elif rating >= 4.3:
        reasons.append("Rating strong hai")
    elif rating >= 3.8:
        reasons.append("Rating acceptable hai")
    else:
        reasons.append("Rating weak hai")
    if reviews >= 100:
        reasons.append("Rating ke piche useful review volume hai")
    elif reviews >= 5:
        reasons.append("Review volume limited hai")
    else:
        reasons.append("Review evidence bahut kam hai")
    return {
        "status": status,
        "score": score,
        "rating": rating or None,
        "review_count": reviews,
        "reasons": reasons,
        "note": "Ye listing rating evidence hai; physical product quality ka proof nahi hai.",
    }


def analyze_products(
    products: list[dict[str, Any]],
    *,
    query_understanding: dict[str, Any] | None = None,
    include_real_links: bool = True,
    link_limit: int = 3,
    link_resolver: LinkResolver = fetch_real_link_evidence,
) -> list[dict[str, Any]]:
    """Score and rank products without tying the logic to a specific UI.

    Input dictionaries are copied so callers do not get unexpected mutations.
    Link resolution is injectable to keep automated tests offline and fast.
    """

    if not products:
        return []

    analyzed = [dict(product) for product in products]
    valid_prices = [
        extract_price(product.get("price"))
        for product in analyzed
        if extract_price(product.get("price")) != 999999
    ]

    if not valid_prices:
        return []

    min_price = min(valid_prices)
    median_price = statistics.median(valid_prices)
    review_counts = sorted(
        extract_reviews(product.get("reviews")) for product in analyzed
    )
    max_reviews = max(review_counts)
    review_reference = max(
        10,
        review_counts[
            min(len(review_counts) - 1, math.ceil(len(review_counts) * 0.80) - 1)
        ],
    )
    peer_ratings = []
    for product in analyzed:
        try:
            peer_rating = float(product.get("rating"))
        except (TypeError, ValueError):
            continue
        if 1 <= peer_rating <= 5:
            peer_ratings.append(peer_rating)
    peer_rating_prior = statistics.median(peer_ratings) if peer_ratings else 4.0
    ranking_preference = str(
        (query_understanding or {}).get("ranking_preference") or "BALANCED"
    ).upper()
    open_category_mode = bool(
        (query_understanding or {}).get("category") is None
        and (query_understanding or {}).get("subject_detection") == "OPEN"
    )

    for product in analyzed:
        product["seller_verification"] = assess_seller_verification(
            product,
            product.get("_seller_resolution"),
        )
        product["generic_relevance"] = assess_generic_relevance(
            product,
            query_understanding,
        )
        product["specification_match"] = match_product_requirements(
            product,
            query_understanding,
        )
        product["listing_risk"] = assess_listing_risk(
            product,
            median_price=median_price,
        )
        product["price_comparison"] = _price_comparison(
            product,
            min_price=min_price,
            median_price=median_price,
        )
        product["quality_signal"] = _quality_signal(product)
        product["value_breakdown"] = calculate_deal_score_breakdown(
            product,
            min_price,
            max_reviews,
            ranking_preference,
            median_price=median_price,
            peer_rating_prior=peer_rating_prior,
            review_reference=review_reference,
            query_understanding=query_understanding,
        )
        product["deal_score"] = product["value_breakdown"]["total"]
        prediction, reason = recommend(product)
        if ranking_preference == "QUALITY":
            quality = product["quality_signal"]
            if quality["status"] == "WEAK" or quality["review_count"] < 5:
                if prediction == "BUY":
                    prediction = "WAIT"
                reason = f"{reason} • Quality preference ke liye rating evidence weak hai"
        match_status = product["specification_match"]["status"]
        if match_status == "MISMATCH":
            prediction = "AVOID"
            reason = f"{reason} • Mandatory specification mismatch"
        elif match_status in {"PARTIAL_MATCH", "NOT_VERIFIED"}:
            if prediction == "BUY":
                prediction = "WAIT"
            reason = f"{reason} • Kuch mandatory specifications verify nahi hui"
        elif match_status == "EXACT_MATCH":
            if open_category_mode:
                reason = (
                    f"{reason} • Budget/general constraints verified; "
                    "category-specific specifications available nahi hain"
                )
            else:
                reason = f"{reason} • Requested specifications verified"

        listing_status = product["listing_risk"]["status"]
        if listing_status == "HIGH_RISK":
            prediction = "AVOID"
            reason = f"{reason} • Listing safety risk high hai"
        elif listing_status == "VERIFY":
            if prediction == "BUY":
                prediction = "WAIT"
            reason = f"{reason} • Seller/listing verification required"

        relevance_status = product["generic_relevance"]["status"]
        if relevance_status == "IRRELEVANT":
            prediction = "AVOID"
            reason = f"{reason} • Open-category check mein accessory/irrelevant result mila"
        elif relevance_status == "POSSIBLE":
            if prediction == "BUY":
                prediction = "WAIT"
            reason = f"{reason} • Product relevance title se fully verify nahi hui"
        elif relevance_status == "RELEVANT":
            reason = (
                f"{reason} • Open-category product subject title se match hua; "
                "specialized specifications verify nahi ki gayi"
            )
        product["prediction"] = prediction
        product["recommendation_reason"] = reason

    match_priority = {
        "EXACT_MATCH": 4,
        "PARTIAL_MATCH": 3,
        "NOT_VERIFIED": 2,
        "NOT_REQUESTED": 1,
        "MISMATCH": 0,
    }
    recommendation_priority = {"BUY": 2, "WAIT": 1, "AVOID": 0}
    generic_relevance_priority = {
        "RELEVANT": 3,
        "POSSIBLE": 2,
        "NOT_APPLICABLE": 1,
        "IRRELEVANT": 0,
    }
    analyzed.sort(
        key=lambda item: (
            recommendation_priority.get(item["prediction"], 0),
            generic_relevance_priority.get(
                item["generic_relevance"]["status"],
                0,
            ),
            match_priority.get(item["specification_match"]["status"], 0),
            item["specification_match"].get("score") or 0,
            item["deal_score"],
        ),
        reverse=True,
    )

    if include_real_links:
        evidence_changed = False
        link_candidates = analyzed[: max(0, link_limit)]
        # Link and merchant checks are independent. Resolve the shortlisted
        # products concurrently so three slow stores do not block one another.
        with ThreadPoolExecutor(max_workers=max(1, min(3, len(link_candidates)))) as executor:
            resolved_links = list(executor.map(link_resolver, link_candidates))
        for product, resolved in zip(link_candidates, resolved_links):
            if not isinstance(resolved, dict):
                product["real_link"] = resolved
                continue

            product["_seller_resolution"] = resolved
            evidence_changed = True
            product["real_link"] = resolved.get("link")
            listed_price = extract_price(product.get("price"))
            listed_price = None if listed_price == 999999 else listed_price
            merchant_check = resolved.get("merchant_price_verification") or {}
            merchant_price = merchant_check.get("price")
            offer_price = resolved.get("offer_price")
            verification = {
                "status": "SEARCH_PROVIDER_ONLY",
                "listed_price": listed_price,
                "current_price": listed_price,
                "price_changed": False,
                "checked_at": merchant_check.get("checked_at"),
            }
            if merchant_check.get("status") == "MERCHANT_VERIFIED" and merchant_price:
                current_price = float(merchant_price)
                changed = listed_price is None or abs(current_price - listed_price) > max(
                    1.0, current_price * 0.01
                )
                verification.update({
                    "status": "MERCHANT_VERIFIED",
                    "current_price": current_price,
                    "price_changed": changed,
                })
                if changed:
                    product["price"] = current_price
            elif resolved.get("status") == "MATCHED_MERCHANT" and offer_price:
                verification.update({
                    "status": "PROVIDER_OFFER_MATCHED",
                    "current_price": float(offer_price),
                })
            product["price_verification"] = verification

        if evidence_changed:
            return analyze_products(
                analyzed,
                query_understanding=query_understanding,
                include_real_links=False,
            )

    for product in analyzed:
        product.pop("_seller_resolution", None)
    return analyzed
