import json
from pathlib import Path

from ai.review_detector import ReviewTrustDetector
from ai.text_normalization import normalize_review_text


def test_review_model_is_non_ann_and_reports_honest_metrics():
    metrics_path = (
        Path(__file__).resolve().parents[1]
        / "ml"
        / "models"
        / "review_model_metrics.json"
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert metrics["model_type"] == "TF-IDF + Logistic Regression"
    assert metrics["ann_used"] is False
    assert metrics["selected_candidate"] in metrics["candidate_validation_metrics"]
    assert "typo_robustness" in metrics
    assert metrics["dataset_rows_after_deduplication"] == 15000
    assert 0 <= metrics["f1_suspicious"] <= 1
    assert metrics["train_products"] > 0
    assert metrics["test_products"] > 0


def test_single_review_returns_explainable_risk_signal():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "BEST PRODUCT EVER!!! Must buy this amazing product right now!!!",
        rating=5,
    )

    assert result["status"] == "SUSPICIOUS"
    assert 0 <= result["suspicious_probability"] <= 100
    assert 0 <= result["trust_score"] <= 100
    assert result["status"] != "LIKELY_GENUINE"
    assert any("promotional" in reason.lower() for reason in result["reasons"])
    assert result["evidence_strength"] == "HIGH"
    assert result["decision_basis"] == "TEXT_AND_BEHAVIOUR"


def test_short_generic_review_is_sent_to_uncertain_band():
    detector = ReviewTrustDetector()

    result = detector.analyze_review("Very good product nice quality.", rating=5)

    assert result["status"] == "UNCERTAIN"
    assert result["behaviour_risk"] > 0


def test_generic_positive_false_positive_needs_supporting_evidence():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "this product quality was nice it's very good in affordable price",
        rating=5,
    )

    assert result["model_probability"] >= 65
    assert result["status"] == "UNCERTAIN"
    assert result["decision_basis"] == "TEXT_PATTERN_ONLY"
    assert result["suspicious_probability"] < result["model_probability"]
    assert any("supporting behaviour" in reason.lower() for reason in result["reasons"])


def test_detailed_balanced_review_stays_low_risk():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "The battery lasts one day and the display is clear, but the camera struggles at night.",
        rating=4,
    )

    assert result["status"] == "LIKELY_GENUINE"
    assert result["evidence_strength"] == "LOW"
    assert result["behaviour_signals"]["specific_detail_count"] >= 2


def test_rating_text_mismatch_changes_final_risk_and_explanation():
    detector = ReviewTrustDetector()
    text = "The product is terrible, the screen is broken and I want a refund."

    result = detector.analyze_review(text, rating=5)

    assert result["status"] == "UNCERTAIN"
    assert result["suspicious_probability"] > result["model_probability"]
    assert result["behaviour_signals"]["rating_text_mismatch"] is True


def test_single_generic_negative_claim_is_flagged_but_not_called_defamation():
    detector = ReviewTrustDetector()
    text = "I dont like this bad product, do not buy from this seller."

    result = detector.analyze_batch([{"text": text, "rating": 1}])

    assert result["coverage"] == "LOW"
    assert result["review_results"][0]["status"] == "UNCERTAIN"
    assert result["negative_attack_ratio"] == 100
    assert 0 < result["defamation_risk"] < 50


def test_batch_detects_near_duplicate_review_behaviour():
    detector = ReviewTrustDetector()
    repeated = "Excellent battery and camera quality. Highly recommended product."
    reviews = [
        {"text": repeated, "rating": 5, "date": "2026-08-20"},
        {"text": repeated, "rating": 5, "date": "2026-08-20"},
        {
            "text": "Excellent battery and camera quality, highly recommended product!",
            "rating": 5,
            "date": "2026-08-20",
        },
    ]

    result = detector.analyze_batch(reviews)

    assert result["reviews_analyzed"] == 3
    assert result["coverage"] == "MEDIUM"
    assert result["duplicate_ratio"] > 0
    assert result["burst_score"] == 100
    assert result["promotion_risk"] >= result["defamation_risk"]


def test_relative_review_dates_do_not_create_false_burst_signal():
    detector = ReviewTrustDetector()
    reviews = [
        {
            "text": "Battery lasts one full day and charging takes about one hour.",
            "rating": 4,
            "date": "7 months ago",
        },
        {
            "text": "Display is bright outdoors but the speaker volume is average.",
            "rating": 4,
            "date": "7 months ago",
        },
        {
            "text": "Camera works well in daylight and struggles slightly at night.",
            "rating": 4,
            "date": "7 months ago",
        },
    ]

    result = detector.analyze_batch(reviews)

    assert result["burst_score"] == 0


def test_hinglish_normalizer_handles_common_human_mistakes():
    profile = normalize_review_text(
        "ye prodct bhot acha hai but battery bekar hai, mt lena"
    )

    assert profile["language"] == "HINGLISH"
    assert profile["language_coverage"] == "MEDIUM"
    assert "very good" in profile["normalized_text"]
    assert "bad" in profile["normalized_text"]
    assert "do not buy" in profile["normalized_text"]


def test_review_domain_typos_are_normalized_before_prediction():
    profile = normalize_review_text(
        "Amazng prodct, mst buy and highly recomended to evryone"
    )

    assert "amazing product" in profile["normalized_text"]
    assert "must buy" in profile["normalized_text"]
    assert "highly recommended" in profile["normalized_text"]


def test_typo_promotional_review_keeps_strong_warning_signal():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "Amazng prodct ever!!! mst buy, highly recomended to evryone!!!",
        rating=5,
    )

    assert result["status"] == "SUSPICIOUS"
    assert result["evidence_strength"] == "HIGH"


def test_typo_detailed_review_is_not_penalized_as_generic():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "Battry lasts one ful day and the scren is clear, but speker volume is averge.",
        rating=4,
    )

    assert result["status"] == "LIKELY_GENUINE"
    assert result["behaviour_signals"]["specific_detail_count"] >= 2


def test_hindi_rating_mismatch_is_detected_but_low_risk_is_not_claimed():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "बैटरी खराब है और स्क्रीन टूटा हुआ है",
        rating=5,
    )

    assert result["language"] == "HINDI"
    assert result["language_coverage"] == "MEDIUM"
    assert result["behaviour_signals"]["rating_text_mismatch"] is True
    assert result["status"] != "LIKELY_GENUINE"


def test_unsupported_script_forces_uncertain_result():
    detector = ReviewTrustDetector()

    result = detector.analyze_review(
        "この商品はとても良いですが、電池がすぐ切れます",
        rating=4,
    )

    assert result["language"] == "OTHER"
    assert result["language_coverage"] == "LOW"
    assert result["status"] == "UNCERTAIN"
    assert any("coverage low" in reason.lower() for reason in result["reasons"])
