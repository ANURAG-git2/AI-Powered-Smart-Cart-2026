
# ============================================================
# AI PRODUCT RECOMMENDER (deal_score based, calibrated)
# ============================================================

from services.deal_score import extract_reviews


def recommend(product):

    score = product.get("deal_score", 0)
    try:
        rating = float(product.get("rating") or 0)
    except (TypeError, ValueError):
        rating = 0

    reviews = extract_reviews(product.get("reviews"))
    seller = product.get("seller_verification") or {}
    seller_status = str(seller.get("status") or "")
    evidence_status = str(
        (product.get("value_breakdown") or {}).get("evidence_status") or ""
    ).upper()

    if score >= 60:
        prediction = "BUY"
    elif score >= 35:
        prediction = "WAIT"
    else:
        prediction = "AVOID"

    # Missing evidence means uncertainty, not proof that a product is unsafe.
    # Explicit mismatch/listing/relevance gates run later in product_analyzer
    # and can still force AVOID.
    if evidence_status in {"INSUFFICIENT", "LIMITED"} or not rating or reviews < 5:
        prediction = "WAIT"

    reasons = []

    if seller_status == "VERIFIED_RETAILER":
        reasons.append("Recognized retailer")
    elif seller_status == "OFFER_VERIFIED":
        reasons.append("Merchant offer verified")
    elif seller_status == "OFFER_MATCHED":
        reasons.append("Same-seller offer matched")

    if rating >= 4.3:
        reasons.append("Excellent rating")
    elif rating >= 3.8:
        reasons.append("Decent rating")

    if reviews >= 50:
        reasons.append("Sufficient reviews")

    if not rating:
        reasons.append("No rating available")

    if reviews < 5:
        reasons.append("Insufficient review evidence")
    elif reviews < 20:
        reasons.append("Limited review evidence")

    if evidence_status == "INSUFFICIENT":
        reasons.append("Decision confidence low")
    elif evidence_status == "LIMITED":
        reasons.append("More evidence recommended")

    reason_text = " • ".join(reasons) if reasons else "Limited data"

    return prediction, reason_text
