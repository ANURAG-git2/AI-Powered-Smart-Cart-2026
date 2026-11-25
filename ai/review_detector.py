"""Explainable, non-ANN review trust analysis.

The text model estimates whether a review resembles suspicious training
examples. Behaviour, duplicate, burst, and incentivized-review signals are kept
separate and combined only in the product-level summary.
"""

import re
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import REVIEW_MODEL_PATH
from ai.text_normalization import normalize_review_text


LIKELY_GENUINE_MAX = 0.35
CORROBORATED_SUSPICIOUS_MIN = 0.65
TEXT_ONLY_SUSPICIOUS_MIN = 0.80
STRONG_BEHAVIOUR_MIN = 0.75
STRONG_BEHAVIOUR_COMBINED_MIN = 0.55
TEXT_LED_TEXT_WEIGHT = 0.80
TEXT_LED_BEHAVIOUR_WEIGHT = 0.20
BEHAVIOUR_LED_TEXT_WEIGHT = 0.35
BEHAVIOUR_LED_BEHAVIOUR_WEIGHT = 0.65
PROMOTIONAL_PHRASES = (
    "best product ever",
    "must buy",
    "highly recommended",
    "buy now",
    "five stars",
    "amazing product",
    "worth every penny",
)
NEGATIVE_ATTACK_PHRASES = (
    "do not buy",
    "dont buy",
    "not buy",
    "scam seller",
    "worst seller",
)
POSITIVE_WORDS = {
    "amazing", "best", "excellent", "fantastic", "good", "great",
    "love", "perfect", "recommended", "satisfied", "superb", "worth",
}
NEGATIVE_WORDS = {
    "awful", "bad", "broken", "disappointed", "fake", "hate", "poor",
    "refund", "scam", "terrible", "useless", "worst",
}
DETAIL_WORDS = {
    "adapter", "battery", "camera", "charger", "charging", "delivery",
    "display", "fit", "keyboard", "material", "month", "months", "night",
    "packaging", "screen", "size", "sound", "speaker", "week", "weeks",
    "warranty", "year", "years",
}
EXPLANATION_STOPWORDS = {
    "and", "are", "can", "for", "has", "have", "is", "it", "my", "of",
    "so", "that", "the", "this", "to", "very", "was", "with",
}
WEAK_EXPLANATION_TOKENS = {
    "affordable", "amazing", "awesome", "best", "good", "great", "love",
    "must", "nice", "now", "price", "product", "quality", "really",
    "right", "very",
}


class ReviewModelUnavailable(RuntimeError):
    """Raised when the trained text-risk pipeline cannot be loaded."""


def _normalize_text(value: str) -> str:
    return str(normalize_review_text(value)["normalized_text"])


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class ReviewTrustDetector:
    def __init__(self, model_path: str | Path = REVIEW_MODEL_PATH):
        self.model_path = Path(model_path)
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            if not self.model_path.exists():
                raise ReviewModelUnavailable(
                    "Review trust model is not trained. Run ml/train_review_model.py."
                )
            try:
                self._pipeline = joblib.load(self.model_path)
            except Exception as exc:
                raise ReviewModelUnavailable(
                    "Review trust model could not be loaded."
                ) from exc
        return self._pipeline

    def _model_probability(self, text: str) -> float:
        classes = list(self.pipeline.named_steps["classifier"].classes_)
        suspicious_index = classes.index(1)
        probability = self.pipeline.predict_proba([text])[0][suspicious_index]
        return round(float(probability), 4)

    def _model_terms(self, text: str, limit: int = 3) -> list[str]:
        vectorizer = self.pipeline.named_steps.get(
            "features",
            self.pipeline.named_steps.get("tfidf"),
        )
        classifier = self.pipeline.named_steps["classifier"]
        vector = vectorizer.transform([text])
        contributions = vector.multiply(classifier.coef_[0]).tocoo()
        if not contributions.nnz:
            return []

        feature_names = vectorizer.get_feature_names_out()
        ranked = sorted(
            zip(contributions.col, contributions.data),
            key=lambda item: item[1],
            reverse=True,
        )
        terms = []
        for index, contribution in ranked:
            if contribution <= 0:
                continue
            term = str(feature_names[index])
            if term.startswith("char__"):
                continue
            term = term.removeprefix("word__")
            if term in EXPLANATION_STOPWORDS:
                continue
            term_tokens = set(term.split())
            if term_tokens and term_tokens.issubset(
                EXPLANATION_STOPWORDS | WEAK_EXPLANATION_TOKENS
            ):
                continue
            terms.append(term)
            if len(terms) == limit:
                break
        return terms

    @staticmethod
    def _behaviour_signals(text: str, rating: float | None) -> dict[str, Any]:
        language_profile = normalize_review_text(text)
        normalized = str(language_profile["normalized_text"])
        words = normalized.split()
        word_counts = Counter(words)
        letters = [character for character in text if character.isalpha()]
        uppercase_ratio = (
            sum(character.isupper() for character in letters) / len(letters)
            if letters
            else 0
        )
        positive_count = sum(word in POSITIVE_WORDS for word in words)
        negative_count = sum(word in NEGATIVE_WORDS for word in words)

        rating_mismatch = False
        if rating is not None:
            rating_mismatch = (
                (rating >= 4 and negative_count > positive_count)
                or (rating <= 2 and positive_count > negative_count)
            )

        promotional = [
            phrase for phrase in PROMOTIONAL_PHRASES if phrase in normalized
        ]
        repeated_word = any(
            count >= 3 and len(word) >= 4 for word, count in word_counts.items()
        )
        unique_word_ratio = len(set(words)) / max(1, len(words))
        all_caps_tokens = sum(
            1 for word in text.split() if len(word) > 3 and word.isupper()
        )
        detail_terms = sorted(set(words).intersection(DETAIL_WORDS))
        numeric_details = re.findall(r"\b\d+(?:\.\d+)?\b", normalized)
        contrast_words = sorted(set(words).intersection({"but", "however", "although"}))
        specific_detail_count = len(detail_terms) + len(numeric_details) + len(contrast_words)
        negative_attack_language = (
            negative_count > 0
            and specific_detail_count == 0
            and any(phrase in normalized for phrase in NEGATIVE_ATTACK_PHRASES)
        )

        return {
            "word_count": len(words),
            "promotional_phrases": promotional,
            "excessive_punctuation": bool(re.search(r"[!?]{3,}", text)),
            "exclamation_count": text.count("!"),
            "all_caps_tokens": all_caps_tokens,
            "uppercase_ratio": round(uppercase_ratio, 3),
            "unique_word_ratio": round(unique_word_ratio, 3),
            "repeated_word_pattern": repeated_word,
            "rating_text_mismatch": rating_mismatch,
            "specific_detail_count": specific_detail_count,
            "detail_terms": detail_terms[:5],
            "negative_attack_language": negative_attack_language,
            "language": language_profile["language"],
            "language_coverage": language_profile["language_coverage"],
            "normalized_text": normalized,
            "mapped_term_count": language_profile["mapped_term_count"],
        }

    @staticmethod
    def _behaviour_risk(signals: dict[str, Any]) -> float:
        risk = 0.0
        promotional_count = len(signals["promotional_phrases"])
        if promotional_count:
            risk += min(0.90, 0.65 + 0.15 * (promotional_count - 1))
        if signals["word_count"] < 6:
            risk += 0.50
        elif signals["word_count"] < 10 and signals["specific_detail_count"] == 0:
            risk += 0.20
        if signals["excessive_punctuation"]:
            risk += 0.25
        if signals["uppercase_ratio"] >= 0.35:
            risk += 0.25
        if signals["repeated_word_pattern"]:
            risk += 0.25
        if signals["word_count"] >= 8 and signals["unique_word_ratio"] < 0.55:
            risk += 0.20
        if signals["rating_text_mismatch"]:
            risk += 0.70
        if signals["negative_attack_language"]:
            risk += 0.35
        if signals["specific_detail_count"] >= 2:
            risk -= 0.15
        return round(_clamp(risk), 4)

    @staticmethod
    def _risk_signal_count(signals: dict[str, Any]) -> int:
        return sum(
            (
                bool(signals["promotional_phrases"]),
                signals["excessive_punctuation"],
                signals["uppercase_ratio"] >= 0.35,
                signals["repeated_word_pattern"],
                signals["rating_text_mismatch"],
                signals["negative_attack_language"],
            )
        )

    @staticmethod
    def _apply_decision_policy(
        model_probability: float,
        behaviour_risk: float,
        risk_signal_count: int,
    ) -> dict[str, Any]:
        text_led_risk = (
            model_probability * TEXT_LED_TEXT_WEIGHT
            + behaviour_risk * TEXT_LED_BEHAVIOUR_WEIGHT
        )
        behaviour_led_risk = (
            model_probability * BEHAVIOUR_LED_TEXT_WEIGHT
            + behaviour_risk * BEHAVIOUR_LED_BEHAVIOUR_WEIGHT
        )
        suspicious_probability = round(
            _clamp(max(text_led_risk, behaviour_led_risk)), 4
        )
        has_supporting_behaviour = risk_signal_count > 0 or behaviour_risk >= 0.25
        strong_behaviour_case = (
            behaviour_risk >= STRONG_BEHAVIOUR_MIN
            and suspicious_probability >= STRONG_BEHAVIOUR_COMBINED_MIN
        )
        corroborated_case = (
            suspicious_probability >= CORROBORATED_SUSPICIOUS_MIN
            and has_supporting_behaviour
        )
        text_only_high_confidence_case = (
            model_probability >= TEXT_ONLY_SUSPICIOUS_MIN
            and suspicious_probability >= CORROBORATED_SUSPICIOUS_MIN
        )

        if strong_behaviour_case or corroborated_case or text_only_high_confidence_case:
            status = "SUSPICIOUS"
        elif suspicious_probability <= LIKELY_GENUINE_MAX and risk_signal_count == 0:
            status = "LIKELY_GENUINE"
        else:
            status = "UNCERTAIN"

        if risk_signal_count >= 2 or behaviour_risk >= STRONG_BEHAVIOUR_MIN:
            evidence_strength = "HIGH"
        elif (
            risk_signal_count == 1
            or behaviour_risk >= 0.25
            or model_probability >= CORROBORATED_SUSPICIOUS_MIN
        ):
            evidence_strength = "MEDIUM"
        else:
            evidence_strength = "LOW"

        if has_supporting_behaviour:
            decision_basis = "TEXT_AND_BEHAVIOUR"
        elif model_probability >= CORROBORATED_SUSPICIOUS_MIN:
            decision_basis = "TEXT_PATTERN_ONLY"
        else:
            decision_basis = "LIMITED_SIGNALS"

        return {
            "suspicious_probability": suspicious_probability,
            "status": status,
            "evidence_strength": evidence_strength,
            "decision_basis": decision_basis,
            "has_supporting_behaviour": has_supporting_behaviour,
        }

    def analyze_review(
        self,
        text: str,
        *,
        rating: float | None = None,
    ) -> dict[str, Any]:
        cleaned_text = str(text).strip()
        if len(cleaned_text) < 10:
            raise ValueError("Review text must contain at least 10 characters.")

        signals = self._behaviour_signals(cleaned_text, rating)
        normalized_text = signals["normalized_text"] or cleaned_text
        model_probability = self._model_probability(normalized_text)
        behaviour_risk = self._behaviour_risk(signals)
        risk_signal_count = self._risk_signal_count(signals)
        decision = self._apply_decision_policy(
            model_probability,
            behaviour_risk,
            risk_signal_count,
        )
        suspicious_probability = decision["suspicious_probability"]
        status = decision["status"]
        evidence_strength = decision["evidence_strength"]
        decision_basis = decision["decision_basis"]
        has_supporting_behaviour = decision["has_supporting_behaviour"]

        if signals["language_coverage"] == "LOW":
            status = "UNCERTAIN"
            evidence_strength = "LOW"
            decision_basis = "LIMITED_SIGNALS"
        elif (
            signals["language_coverage"] == "MEDIUM"
            and status == "LIKELY_GENUINE"
        ):
            # Limited Hindi/Hinglish normalization can surface strong warning
            # signals, but cannot safely prove a low-risk pattern yet.
            status = "UNCERTAIN"
            evidence_strength = "LOW"
            decision_basis = "LIMITED_SIGNALS"

        reasons = []
        if signals["word_count"] < 8:
            reasons.append("Review bahut short aur low-detail hai")
        if signals["promotional_phrases"]:
            reasons.append("Strong promotional language mila")
        if signals["excessive_punctuation"]:
            reasons.append("Excessive punctuation use hua hai")
        if signals["uppercase_ratio"] >= 0.35:
            reasons.append("Unusually high ALL-CAPS text mila")
        if signals["repeated_word_pattern"]:
            reasons.append("Repeated wording pattern mila")
        if signals["rating_text_mismatch"]:
            reasons.append("Star rating aur review tone match nahi karte")
        if signals["negative_attack_language"]:
            reasons.append(
                "Seller ke against strong negative claim hai, lekin product detail kam hai"
            )
        if signals["language_coverage"] == "LOW":
            reasons.append(
                "Is language/script ke liye model coverage low hai; result uncertain rakha gaya"
            )
        elif signals["language"] in {"HINDI", "HINGLISH"}:
            reasons.append(
                "Hindi/Hinglish normalization apply hui; model coverage abhi limited hai"
            )

        model_terms = self._model_terms(normalized_text)
        if status == "SUSPICIOUS" and model_terms:
            reasons.append(
                "Model ko suspicious examples jaise terms mile: "
                + ", ".join(model_terms)
            )
        elif status == "LIKELY_GENUINE" and signals["specific_detail_count"] >= 2:
            reasons.append("Review mein product-specific details aur context hai")

        if (
            status == "UNCERTAIN"
            and model_probability >= CORROBORATED_SUSPICIOUS_MIN
            and not has_supporting_behaviour
        ):
            reasons.append(
                "Text-model risk high hai, lekin supporting behaviour signal nahi mila"
            )

        if not reasons:
            if status == "LIKELY_GENUINE":
                reasons.append("Strong suspicious language signal nahi mila")
            else:
                reasons.append("Model confidence borderline hai; manual context useful hoga")

        return {
            "status": status,
            "suspicious_probability": round(suspicious_probability * 100, 2),
            "trust_score": round((1 - suspicious_probability) * 100, 2),
            "model_probability": round(model_probability * 100, 2),
            "behaviour_risk": round(behaviour_risk * 100, 2),
            "evidence_strength": evidence_strength,
            "decision_basis": decision_basis,
            "language": signals["language"],
            "language_coverage": signals["language_coverage"],
            "risk_signal_count": risk_signal_count,
            "reasons": reasons,
            "behaviour_signals": signals,
        }

    @staticmethod
    def _duplicate_ratio(texts: list[str]) -> float:
        if len(texts) < 2:
            return 0.0

        try:
            vectors = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=1,
            ).fit_transform(texts)
        except ValueError:
            return 0.0

        similarity = cosine_similarity(vectors)
        np.fill_diagonal(similarity, 0)
        duplicate_reviews = np.any(similarity >= 0.86, axis=1)
        return round(float(np.mean(duplicate_reviews)), 4)

    @staticmethod
    def _burst_score(reviews: list[dict[str, Any]]) -> float:
        dates = []
        supported_formats = (
            "%Y-%m-%d",
            "%b %d, %Y",
            "%B %d, %Y",
            "%d %b %Y",
            "%d %B %Y",
        )
        for review in reviews:
            raw_date = str(review.get("date") or "").strip()
            for date_format in supported_formats:
                try:
                    dates.append(datetime.strptime(raw_date, date_format).date().isoformat())
                    break
                except ValueError:
                    continue
        if len(dates) < 3:
            return 0.0

        max_same_date = max(Counter(dates).values())
        return round(_clamp((max_same_date - 1) / (len(dates) - 1)), 4)

    def analyze_batch(self, reviews: list[dict[str, Any]]) -> dict[str, Any]:
        usable_reviews = [
            review for review in reviews if len(str(review.get("text", "")).strip()) >= 10
        ]
        if not usable_reviews:
            raise ValueError("At least one usable review is required.")

        analyses = [
            self.analyze_review(
                str(review["text"]),
                rating=(
                    float(review["rating"])
                    if review.get("rating") not in (None, "")
                    else None
                ),
            )
            for review in usable_reviews
        ]
        suspicious_values = [
            analysis["suspicious_probability"] / 100 for analysis in analyses
        ]
        duplicate_ratio = self._duplicate_ratio(
            [_normalize_text(review["text"]) for review in usable_reviews]
        )
        burst_score = self._burst_score(usable_reviews)
        incentivized_ratio = round(
            sum(bool(review.get("incentivized")) for review in usable_reviews)
            / len(usable_reviews),
            4,
        )
        mismatch_ratio = round(
            sum(
                analysis["behaviour_signals"]["rating_text_mismatch"]
                for analysis in analyses
            )
            / len(analyses),
            4,
        )
        negative_attack_ratio = round(
            sum(
                analysis["behaviour_signals"]["negative_attack_language"]
                for analysis in analyses
            )
            / len(analyses),
            4,
        )

        product_risk = _clamp(
            np.mean(suspicious_values) * 0.50
            + duplicate_ratio * 0.20
            + burst_score * 0.10
            + incentivized_ratio * 0.10
            + mismatch_ratio * 0.10
        )

        positive_risks = [
            suspicious_values[index]
            for index, review in enumerate(usable_reviews)
            if float(review.get("rating") or 0) >= 4
        ]
        negative_risks = [
            suspicious_values[index]
            for index, review in enumerate(usable_reviews)
            if float(review.get("rating") or 5) <= 2
        ]
        promotion_risk = _clamp(
            (float(np.mean(positive_risks)) if positive_risks else 0) * 0.65
            + duplicate_ratio * 0.15
            + burst_score * 0.10
            + incentivized_ratio * 0.10
        )
        defamation_risk = _clamp(
            (float(np.mean(negative_risks)) if negative_risks else 0) * 0.65
            + duplicate_ratio * 0.15
            + burst_score * 0.10
            + negative_attack_ratio * 0.10
        )

        summary_reasons = []
        if duplicate_ratio >= 0.25:
            summary_reasons.append("Multiple reviews mein near-duplicate wording mila")
        if burst_score >= 0.35:
            summary_reasons.append("Same date/time period mein review burst signal mila")
        if incentivized_ratio > 0:
            summary_reasons.append("Kuch reviews incentivized marked hain")
        if mismatch_ratio >= 0.25:
            summary_reasons.append("Rating aur text tone mismatch recurring hai")
        if negative_attack_ratio >= 0.25:
            summary_reasons.append("Generic negative seller-attack language recurring hai")
        if not summary_reasons:
            summary_reasons.append("Strong coordinated behaviour signal nahi mila")

        review_count = len(usable_reviews)
        coverage = "HIGH" if review_count >= 10 else "MEDIUM" if review_count >= 3 else "LOW"
        language_counts = Counter(analysis["language"] for analysis in analyses)
        coverage_counts = Counter(analysis["language_coverage"] for analysis in analyses)
        if coverage_counts["HIGH"] / review_count >= 0.80:
            language_coverage = "HIGH"
        elif (coverage_counts["HIGH"] + coverage_counts["MEDIUM"]) / review_count >= 0.80:
            language_coverage = "MEDIUM"
        else:
            language_coverage = "LOW"

        return {
            "reviews_analyzed": review_count,
            "coverage": coverage,
            "language_coverage": language_coverage,
            "languages_detected": dict(language_counts),
            "trust_score": round((1 - product_risk) * 100, 2),
            "suspicious_probability": round(product_risk * 100, 2),
            "promotion_risk": round(promotion_risk * 100, 2),
            "defamation_risk": round(defamation_risk * 100, 2),
            "duplicate_ratio": round(duplicate_ratio * 100, 2),
            "burst_score": round(burst_score * 100, 2),
            "incentivized_ratio": round(incentivized_ratio * 100, 2),
            "rating_mismatch_ratio": round(mismatch_ratio * 100, 2),
            "negative_attack_ratio": round(negative_attack_ratio * 100, 2),
            "reasons": summary_reasons,
            "review_results": analyses,
            "disclaimer": (
                "Risk signals decision support ke liye hain; ye kisi review ko "
                "definitively fake ya genuine prove nahi karte."
            ),
        }


@lru_cache(maxsize=1)
def get_review_detector() -> ReviewTrustDetector:
    return ReviewTrustDetector()
