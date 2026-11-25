"""Open-category relevance evidence for products without a registered schema."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any


GENERIC_ACCESSORY_TERMS = {
    "adapter",
    "bag",
    "cable",
    "case",
    "charger",
    "cover",
    "filter",
    "holder",
    "insole",
    "lens cap",
    "mount",
    "refill",
    "remote",
    "replacement",
    "screen protector",
    "sleeve",
    "stand",
    "strap",
}

# Open-category products do not have a fixed attribute schema.  These small,
# high-confidence vocabularies let the relevance gate understand common
# connectivity wording without asking the language model to guess.
GENERIC_TERM_EQUIVALENTS = {
    "wireless": {"bluetooth", "cordless", "2.4g", "2.4ghz"},
    "wired": {"corded"},
}

GENERIC_OPPOSITE_TERMS = {
    "wireless": {"wired", "corded"},
    "wired": {"wireless", "bluetooth", "cordless"},
}


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = "".join(character if character.isalnum() else " " for character in text)
    return re.sub(r"\s+", " ", text).strip()


def _product_text(product: dict[str, Any]) -> str:
    fields = ("title", "snippet", "description")
    return _normalize(" ".join(str(product.get(field) or "") for field in fields))


def _phrase_present(text: str, phrase: str) -> bool:
    normalized = _normalize(phrase)
    return bool(
        normalized
        and re.search(rf"(?<!\w){re.escape(normalized)}(?!\w)", text)
    )


def _token_matches(token: str, title_tokens: set[str], compact_title: str) -> bool:
    if token in title_tokens or token in compact_title:
        return True
    aliases = GENERIC_TERM_EQUIVALENTS.get(token, set())
    if any(_normalize(alias).replace(" ", "") in compact_title for alias in aliases):
        return True
    if len(token) < 4:
        return False
    return any(
        len(candidate) >= 4
        and SequenceMatcher(None, token, candidate).ratio() >= 0.84
        for candidate in title_tokens
    )


def assess_generic_relevance(
    product: dict[str, Any],
    understanding: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return explainable relevance without inventing a product category."""

    context = understanding or {}
    if context.get("category") or context.get("subject_detection") != "OPEN":
        return {
            "mode": "NOT_APPLICABLE",
            "status": "NOT_APPLICABLE",
            "score": None,
            "product_subject": context.get("product_subject"),
            "matched_terms": [],
            "missing_terms": [],
            "accessory_terms": [],
            "contradiction_terms": [],
            "reasons": [],
        }

    subject = _normalize(context.get("product_subject"))
    subject_tokens = [
        token for token in subject.split() if len(token) >= 2 or token.isdigit()
    ]
    text = _product_text(product)
    title_tokens = set(text.split())
    compact_title = "".join(title_tokens)
    matched = [
        token
        for token in subject_tokens
        if _token_matches(token, title_tokens, compact_title)
    ]
    missing = [token for token in subject_tokens if token not in matched]
    subject_accessories = {
        term for term in GENERIC_ACCESSORY_TERMS if _phrase_present(subject, term)
    }
    accessory_hits = sorted(
        term
        for term in GENERIC_ACCESSORY_TERMS - subject_accessories
        if _phrase_present(text, term)
    )
    contradiction_hits = sorted({
        opposite
        for token in subject_tokens
        for opposite in GENERIC_OPPOSITE_TERMS.get(token, set())
        if _phrase_present(text, opposite)
    })
    coverage = len(matched) / max(1, len(subject_tokens))
    phrase_match = bool(subject and subject.replace(" ", "") in text.replace(" ", ""))
    score = min(100.0, 40.0 + coverage * 50.0 + (10.0 if phrase_match else 0.0))
    if accessory_hits or contradiction_hits:
        score = max(0.0, score - 70.0)
        status = "IRRELEVANT"
    elif phrase_match or coverage == 1.0:
        status = "RELEVANT"
    else:
        status = "POSSIBLE"

    reasons = []
    if matched:
        reasons.append("Product subject ke matching title terms mile")
    if missing:
        reasons.append("Kuch subject terms listing title mein verify nahi hue")
    if accessory_hits:
        reasons.append("Main product ke badle accessory signal mila")
    if contradiction_hits:
        reasons.append("Listing mein requested feature ka opposite signal mila")
    if status == "POSSIBLE":
        reasons.append("Provider result relevant ho sakta hai, lekin title evidence weak hai")
    return {
        "mode": "OPEN_CATEGORY",
        "status": status,
        "score": round(score, 1),
        "product_subject": context.get("product_subject"),
        "matched_terms": matched,
        "missing_terms": missing,
        "accessory_terms": accessory_hits,
        "contradiction_terms": contradiction_hits,
        "reasons": reasons,
    }
