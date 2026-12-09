"""Category-aware deterministic query understanding for the non-LLM flow.

The parser is intentionally fail-soft: it corrects only high-confidence
shopping vocabulary, preserves unknown words for provider search, and exposes
assumptions instead of pretending that every free-form query was understood.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any

from services.attribute_extraction import extract_category_attributes
from services.product_schemas import (
    ATTRIBUTE_METADATA,
    BRANDS,
    CATEGORY_TERM_TO_NAME,
    CATEGORY_VOCABULARY,
    category_search_term,
)


TOKEN_ALIASES = {
    "leptop": "laptop",
    "laptap": "laptop",
    "labtop": "laptop",
    "notbook": "notebook",
    "mobail": "mobile",
    "mobil": "mobile",
    "fone": "phone",
    "phne": "phone",
    "rem": "ram",
    "stroage": "storage",
    "storge": "storage",
    "headfone": "headphone",
    "hedphone": "headphone",
    "pent": "pant",
    "trouserr": "trouser",
    "shooes": "shoes",
}

PHRASE_ALIASES = {
    "एचपी": "hp",
    "लैपटॉप": "laptop",
    "मोबाइल": "mobile",
    "फोन": "phone",
    "टैबलेट": "tablet",
    "टीवी": "tv",
    "हेडफोन": "headphone",
    "कैमरा": "camera",
    "कपड़े": "clothing",
    "कपड़ा": "clothing",
    "पैंट": "pant",
    "पतलून": "trouser",
    "जीन्स": "jeans",
    "जूते": "shoes",
    "टी शर्ट": "tshirt",
    "शर्ट": "shirt",
    "ड्रेस": "dress",
    "रैम": "ram",
    "एसएसडी": "ssd",
    "काला": "black",
    "नीला": "blue",
    "सफेद": "white",
    "लाल": "red",
    "के अंदर": "under",
    "से कम": "under",
    "तक": "under",
    "ke andar": "under",
    "se kam": "under",
    "se niche": "under",
    "tak": "under",
    "lakh": "lakh",
    "lac": "lakh",
}

STOPWORDS = {
    "a", "an", "and", "best", "buy", "chahiye", "dikhao", "find", "for",
    "good", "hai", "ka", "ke", "ki", "ko", "koi", "me", "mein", "mujhe",
    "of", "please", "product", "quality", "the", "with", "wala", "wali",
}

CONTROL_TOKENS = {
    "under", "below", "within", "upto", "up", "to", "max", "maximum",
    "budget", "rs", "k", "lakh", "lakhs", "gb", "tb", "ram", "ssd",
    "hdd", "storage", "inch", "inches", "mah", "mp", "hour", "hours", "size",
    "anc", "wireless", "wired", "color", "material", "fit", "network", "panel",
    "resolution", "battery", "camera", "screen", "processor", "in", "around",
    "near", "approximately", "approx", "between", "from",
}

AUTOMATIC_CHECKS = [
    "PRODUCT_SEARCH",
    "REQUIREMENT_MATCH",
    "PRICE_COMPARISON",
    "QUALITY_SIGNAL",
    "LISTING_SAFETY",
    "REVIEW_TRUST_SHADOW",
]

QUALITY_TERMS = (
    "best quality",
    "high quality",
    "premium quality",
    "premium",
    "durable",
    "long lasting",
)

LOWEST_PRICE_TERMS = (
    "cheapest",
    "lowest price",
    "low price",
    "sasta",
    "sabse sasta",
)

OPEN_SUBJECT_NOISE = STOPWORDS | {
    "acha", "achha", "acchi", "accha", "browse", "dekhna", "dikha",
    "do", "give", "help", "looking", "need", "search", "show", "want",
    "under", "below", "within", "upto", "up", "to", "maximum", "max",
    "budget", "rs", "rupee", "rupees", "inr", "around", "near",
    "approximately", "approx", "between", "from", "range", "sasta",
    "sabse", "lowest", "price", "premium", "durable", "long", "lasting",
}
VAGUE_SUBJECT_TERMS = {
    "gift", "item", "old", "person", "product", "something", "thing",
}


def normalize_query_text(value: str) -> str:
    """Normalize Unicode and safe known typos without dropping scripts."""

    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.replace("₹", " rs ")
    for source, target in sorted(PHRASE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(source)}(?!\w)", target, text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = "".join(
        character
        if character.isspace()
        or unicodedata.category(character)[0] in {"L", "M", "N"}
        or character == "."
        else " "
        for character in text
    )
    tokens = [TOKEN_ALIASES.get(token, token) for token in text.split()]
    normalized = re.sub(r"\s+", " ", " ".join(tokens)).strip()
    normalized = re.sub(r"\bt\s+shirts?\b", "tshirt", normalized)
    return normalized


def _money_value(number: str, suffix: str | None) -> int:
    value = float(number.replace(",", ""))
    normalized_suffix = (suffix or "").casefold()
    if normalized_suffix in {"k", "thousand"}:
        value *= 1_000
    elif normalized_suffix in {"lakh", "lakhs"}:
        value *= 100_000
    return int(round(value))


def _budget_before_numeric_spec(text: str) -> tuple[int, tuple[int, int]] | None:
    pattern = (
        r"(?:rs\s*)?(?P<budget>\d[\d,]*(?:\.\d+)?)\s*"
        r"(?P<budget_suffix>k|thousand|lakh|lakhs)?\s*"
        r"(?P<connector>under|below|within)\s*"
        r"(?:rs\s*)?(?P<spec>\d+(?:\.\d+)?)\s*"
        r"(?P<unit>ton|inch|inches|gb|tb|mah|mp|hour|hours)\b"
    )
    match = re.search(pattern, text)
    if not match:
        return None
    budget = _money_value(match.group("budget"), match.group("budget_suffix"))
    spec_value = float(match.group("spec"))
    if budget < 1_000 or spec_value >= 1_000:
        return None
    return budget, (match.start(), match.end("connector"))


_NON_BUDGET_UNITS = (
    r"day|days|hour|hours|hrs|hr|month|months|year|years|"
    r"gb|tb|mb|g|mah|mp|inch|inches|cm|mm|w|hz|pcs|pc|"
    r"size|uk|us|eu|ton|tons|l|litre|litres|liter|liters|kg|gm|ml|"
    r"ram|ssd|hdd"
)


def _extract_budget(text: str) -> int | None:
    budget_before_spec = _budget_before_numeric_spec(text)
    if budget_before_spec:
        return budget_before_spec[0]
    amount = r"(?:rs\s*)?(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|lakh|lakhs)?\b"
    patterns = (
        rf"(?:under|below|within|upto|up\s+to|max(?:imum)?(?:\s+budget)?)\s*{amount}",
        rf"{amount}\s*(?:under|below|within)",
        rf"(?:in|mein)\s*{amount}(?!\s*(?:{_NON_BUDGET_UNITS})\b)",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return _money_value(match.group(1), match.group(2))
    return None


def _extract_price_intent(text: str) -> dict[str, int | str | None]:
    amount = r"(?:rs\s*)?(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|lakh|lakhs)?"
    range_match = re.search(
        rf"(?:between|from)\s*{amount}\s*(?:and|to)\s*{amount}",
        text,
    )
    if range_match:
        first = _money_value(range_match.group(1), range_match.group(2))
        second = _money_value(range_match.group(3), range_match.group(4))
        return {
            "kind": "RANGE",
            "target": None,
            "minimum": min(first, second),
            "maximum": max(first, second),
        }

    around_match = re.search(
        rf"(?:around|near|approximately|approx)\s*{amount}",
        text,
    )
    if around_match:
        target = _money_value(around_match.group(1), around_match.group(2))
        tolerance = max(100, int(round(target * 0.10)))
        return {
            "kind": "AROUND",
            "target": target,
            "minimum": max(0, target - tolerance),
            "maximum": target + tolerance,
        }

    maximum = _extract_budget(text)
    return {
        "kind": "MAXIMUM" if maximum is not None else "NONE",
        "target": None,
        "minimum": None,
        "maximum": maximum,
    }


def _structured_price_search(text: str, price_intent: dict[str, Any]) -> str:
    if price_intent["kind"] != "AROUND":
        return text
    without_around = re.sub(
        r"(?:around|near|approximately|approx)\s*(?:rs\s*)?\d[\d,]*(?:\.\d+)?\s*(?:k|thousand|lakh|lakhs)?",
        " ",
        text,
    )
    without_around = re.sub(r"\s+", " ", without_around).strip()
    return (
        f"{without_around} between {price_intent['minimum']} and "
        f"{price_intent['maximum']}"
    ).strip()


def _fuzzy_category_term(token: str) -> tuple[str, float] | None:
    if len(token) < 4:
        return None
    ranked = sorted(
        ((term, SequenceMatcher(None, token, term).ratio()) for term in CATEGORY_VOCABULARY),
        key=lambda item: item[1],
        reverse=True,
    )
    best_term, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score >= 0.74 and best_score - second_score >= 0.08:
        return best_term, best_score
    return None


def _resolve_category(text: str) -> tuple[str | None, str, float, str, list[str]]:
    compound_categories = {
        "camera phone": "phone",
        "phone camera": "phone",
        "smart tv": "television",
    }
    for phrase, category in compound_categories.items():
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
            return category, text, 0.98, "EXACT", []

    tokens = text.split()
    for token in tokens:
        category = CATEGORY_TERM_TO_NAME.get(token)
        if category:
            return category, text, 0.98, "EXACT", []

    for index, token in enumerate(tokens):
        fuzzy = _fuzzy_category_term(token)
        if not fuzzy:
            continue
        corrected, score = fuzzy
        tokens[index] = corrected
        category = CATEGORY_TERM_TO_NAME[corrected]
        assumption = f"'{token}' ko '{corrected}' maana gaya"
        return category, " ".join(tokens), round(score, 2), "FUZZY", [assumption]

    return None, text, 0.0, "UNKNOWN", []


def _extract_brand(text: str) -> str | None:
    for brand in sorted(BRANDS, key=len, reverse=True):
        normalized_brand = normalize_query_text(brand)
        if re.search(rf"(?<!\w){re.escape(normalized_brand)}(?!\w)", text):
            return brand
    return None


BRAND_PREFIX_DESCRIPTORS = {
    "active", "casual", "college", "formal", "gaming", "gym", "hiking",
    "office", "original", "running", "sports", "student", "travel",
    "waterproof", "winter", "work",
}


def _infer_brand_prefix(
    text: str,
    category: str | None,
    attributes: dict[str, Any],
) -> str | None:
    """Infer an unknown brand placed before an explicit product category.

    This keeps the parser open to brands outside the static vocabulary while
    excluding recognized product attributes and common use-case descriptors.
    """

    if not category:
        return None
    tokens = _strip_price_phrases(text).split()
    category_index = next(
        (
            index
            for index, token in enumerate(tokens)
            if CATEGORY_TERM_TO_NAME.get(token) == category
        ),
        None,
    )
    if category_index is None or category_index == 0:
        return None

    excluded = set(OPEN_SUBJECT_NOISE) | BRAND_PREFIX_DESCRIPTORS
    for value in attributes.values():
        excluded.update(str(value).casefold().split())
    for phrase in (*QUALITY_TERMS, *LOWEST_PRICE_TERMS):
        excluded.update(phrase.split())
    candidates = [
        token
        for token in tokens[:category_index]
        if token not in excluded and not re.fullmatch(r"\d+(?:\.\d+)?", token)
    ]
    if not candidates or len(candidates) > 3:
        return None
    return " ".join(candidates)


def _ranking_preference(text: str) -> str:
    if any(term in text for term in QUALITY_TERMS):
        return "QUALITY"
    if any(term in text for term in LOWEST_PRICE_TERMS):
        return "LOWEST_PRICE"
    return "BALANCED"


def _strip_price_phrases(text: str) -> str:
    amount = r"(?:rs\s*)?\d[\d,]*(?:\.\d+)?\s*(?:k|thousand|lakh|lakhs)?\b"
    cleaned = text
    budget_before_spec = _budget_before_numeric_spec(cleaned)
    if budget_before_spec:
        start, end = budget_before_spec[1]
        cleaned = f"{cleaned[:start]} {cleaned[end:]}"
    patterns = (
        rf"(?:between|from)\s*{amount}\s*(?:and|to)\s*{amount}",
        rf"(?:around|near|approximately|approx)\s*{amount}",
        rf"(?:under|below|within|upto|up\s+to|max(?:imum)?(?:\s+budget)?)\s*{amount}",
        rf"{amount}\s*(?:under|below|within)",
        rf"(?:in|mein)\s*{amount}(?!\s*(?:{_NON_BUDGET_UNITS})\b)",
    )
    for pattern in patterns:
        cleaned = re.sub(pattern, " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _product_subject(
    text: str,
    category: str | None,
    brand: str | None,
) -> tuple[str, str, float]:
    if category:
        return category_search_term(category) or category, "SCHEMA", 0.98

    cleaned = _strip_price_phrases(text)
    for phrase in sorted(
        (*QUALITY_TERMS, *LOWEST_PRICE_TERMS),
        key=len,
        reverse=True,
    ):
        cleaned = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", cleaned)
    tokens = []
    for token in cleaned.split():
        if token in OPEN_SUBJECT_NOISE:
            continue
        if brand and token == brand:
            continue
        if token not in tokens:
            tokens.append(token)
    subject = " ".join(tokens).strip()
    meaningful = [token for token in tokens if token not in VAGUE_SUBJECT_TERMS]
    if not subject or not meaningful:
        return subject, "VAGUE", 0.25
    confidence = 0.75 if len(tokens) <= 4 else 0.60
    return subject, "OPEN", confidence


def _requirement(
    key: str,
    label: str,
    operator: str,
    value: str | int | float,
    unit: str | None = None,
    *,
    category_scope: str = "common",
    confidence: float = 1.0,
    source_text: str | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "operator": operator,
        "value": value,
        "unit": unit,
        "mandatory": True,
        "category_scope": category_scope,
        "confidence": round(confidence, 2),
        "source_text": source_text,
    }


def _fallback_query(
    *,
    category: str | None,
    product_subject: str,
    brand: str | None,
    attributes: dict[str, Any],
    price_min: int | None,
    price_max: int | None,
) -> str | None:
    category_term = category_search_term(category) or product_subject
    if not category_term:
        return None
    parts: list[str | None] = [brand, category_term]
    for key, value in attributes.items():
        if key == "storage_gb" and isinstance(value, int) and value >= 1024 and value % 1024 == 0:
            parts.append(f"{value // 1024}TB storage")
        elif key == "ram_gb":
            parts.append(f"{value}GB RAM")
        elif key == "storage_type":
            parts.append(str(value))
        elif key == "screen_inches":
            parts.append(f"{value:g} inch")
        elif key == "battery_mah":
            parts.append(f"{value}mAh battery")
        elif key == "camera_mp":
            parts.append(f"{value:g}MP camera")
        elif key == "battery_hours":
            parts.append(f"{value:g} hours battery")
        elif key == "clothing_size":
            parts.append(f"size {value}")
        elif key in {"anc", "network", "resolution", "panel_type", "connectivity"}:
            parts.append("ANC" if key == "anc" else str(value))
        else:
            parts.append(str(value))
    if price_min is not None and price_max is not None:
        parts.append(f"between {price_min} and {price_max}")
    elif price_max is not None:
        parts.append(f"under {price_max}")
    return " ".join(str(part) for part in parts if part).strip()


def _token_alias_assumptions(original: str) -> list[str]:
    raw = unicodedata.normalize("NFKC", original).casefold()
    raw_tokens = re.findall(r"[\w]+", raw, flags=re.UNICODE)
    return [
        f"'{token}' ko '{TOKEN_ALIASES[token]}' maana gaya"
        for token in raw_tokens
        if token in TOKEN_ALIASES
    ]


def _category_alias_used(original: str) -> bool:
    raw = unicodedata.normalize("NFKC", original).casefold()
    raw_tokens = re.findall(r"[\w]+", raw, flags=re.UNICODE)
    return any(TOKEN_ALIASES.get(token) in CATEGORY_VOCABULARY for token in raw_tokens)


def _unparsed_terms(
    text: str,
    category: str | None,
    brand: str | None,
    attributes: dict[str, Any],
) -> list[str]:
    known = set(STOPWORDS) | set(CONTROL_TOKENS) | set(CATEGORY_VOCABULARY)
    if category:
        known.add(category)
    if brand:
        known.update(brand.casefold().split())
    for value in attributes.values():
        known.update(str(value).casefold().split())
    terms = []
    for token in text.split():
        if token in known or re.fullmatch(r"\d+(?:\.\d+)?(?:gb|tb|g|mah|mp)?", token):
            continue
        if token not in terms:
            terms.append(token)
    return terms


def understand_query(query: str) -> dict[str, Any]:
    """Return a serializable, open-category shopping interpretation."""

    original = str(query).strip()
    normalized = normalize_query_text(original)
    category, corrected, category_confidence, detection, assumptions = _resolve_category(normalized)
    alias_assumptions = _token_alias_assumptions(original)
    assumptions = [*alias_assumptions, *assumptions]
    if category and _category_alias_used(original) and detection == "EXACT":
        detection = "FUZZY"
        category_confidence = min(category_confidence, 0.85)
    attributes = extract_category_attributes(corrected, category)
    brand = _extract_brand(corrected) or (
        _infer_brand_prefix(corrected, category, attributes)
        if detection == "EXACT"
        else None
    )
    price_intent = _extract_price_intent(corrected)
    price_min = price_intent["minimum"]
    price_max = price_intent["maximum"]
    price_target = price_intent["target"]
    budget_max = price_max
    ranking_preference = _ranking_preference(corrected)
    product_subject, subject_detection, subject_confidence = _product_subject(
        corrected,
        category,
        brand,
    )
    if category is None and subject_detection == "OPEN":
        assumptions.append(
            f"Open-category mode mein '{product_subject}' product subject maana gaya"
        )

    requirements: list[dict[str, Any]] = []
    if category:
        requirements.append(
            _requirement(
                "category", "Category", "=", category,
                category_scope="common", confidence=category_confidence,
                source_text=category_search_term(category),
            )
        )
    if brand:
        requirements.append(_requirement("brand", "Brand", "=", brand.upper(), source_text=brand))
    for key, value in attributes.items():
        metadata = ATTRIBUTE_METADATA[key]
        requirements.append(
            _requirement(
                key, str(metadata["label"]), str(metadata["operator"]), value,
                metadata.get("unit"), category_scope=category or "unknown",
                source_text=str(value),
            )
        )
    if price_min is not None:
        requirements.append(
            _requirement(
                "price", "Minimum price", ">=", int(price_min), "INR",
                source_text=str(price_min),
            )
        )
    if price_max is not None:
        requirements.append(
            _requirement(
                "price",
                "Budget" if price_min is None else "Maximum price",
                "<=",
                int(price_max),
                "INR",
                source_text=str(price_max),
            )
        )

    fallback = _fallback_query(
        category=category,
        product_subject=product_subject,
        brand=brand,
        attributes=attributes,
        price_min=int(price_min) if price_min is not None else None,
        price_max=int(price_max) if price_max is not None else None,
    )
    primary_search = _structured_price_search(corrected or original, price_intent)
    search_candidates = [primary_search]
    if fallback and fallback.casefold() != search_candidates[0].casefold():
        search_candidates.append(fallback)

    unparsed = _unparsed_terms(corrected, category, brand, attributes)
    if product_subject:
        subject_terms = set(product_subject.casefold().split())
        unparsed = [term for term in unparsed if term.casefold() not in subject_terms]
    if category and detection == "EXACT":
        confidence = "HIGH"
    elif category:
        confidence = "MEDIUM"
    elif subject_detection == "OPEN":
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    activated_checks = list(AUTOMATIC_CHECKS)
    if category is None and subject_detection == "OPEN":
        activated_checks.append("GENERIC_RELEVANCE")

    return {
        "original_query": original,
        "normalized_query": normalized,
        "search_query": search_candidates[0],
        "search_candidates": search_candidates,
        "search_query_used": search_candidates[0],
        "fallback_used": False,
        "query_repaired": False,
        "corrected_query": None,
        "repair_source": None,
        "category": category,
        "category_detection": detection,
        "product_subject": product_subject,
        "subject_detection": subject_detection,
        "subject_confidence": round(subject_confidence, 2),
        "brand": brand.upper() if brand else None,
        "budget_max": budget_max,
        "price_min": price_min,
        "price_max": price_max,
        "price_target": price_target,
        "price_intent": price_intent["kind"],
        "ranking_preference": ranking_preference,
        "requirements": requirements,
        "unparsed_terms": unparsed,
        "assumptions": assumptions,
        "interpretation_confidence": confidence,
        "needs_clarification": detection == "FUZZY" or subject_detection == "VAGUE",
        "activated_checks": activated_checks,
        "limitations": (
            "Rule-based baseline English, Hindi aur common Hinglish shopping words ko "
            "handle karta hai. Open-category mode unknown product subject ko generic "
            "relevance se rank karta hai; category-specific specifications fabricate "
            "nahi ki jaati."
        ),
    }
