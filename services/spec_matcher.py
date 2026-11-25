"""Extract category-aware product evidence and compare user requirements."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from services.attribute_extraction import extract_category_attributes
from services.deal_score import extract_price
from services.product_schemas import BRANDS, CATEGORY_TERM_TO_NAME


def _flatten_text(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, dict):
        return [part for key, item in value.items() for part in (*_flatten_text(key), *_flatten_text(item))]
    if isinstance(value, (list, tuple, set)):
        return [part for item in value for part in _flatten_text(item)]
    return [str(value)]


def _product_text(product: dict[str, Any]) -> str:
    fields = (
        "title", "snippet", "description", "extensions", "details",
        "product_highlights", "about_the_product",
    )
    raw = " ".join(part for field in fields for part in _flatten_text(product.get(field)))
    text = unicodedata.normalize("NFKC", raw).casefold()
    text = re.sub(r"[^\w\s./\-\"]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _brand_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def product_matches_brand(product: dict[str, Any], expected_brand: str) -> bool:
    """Match known or inferred brands without allowing substring accidents."""

    title = _brand_text(_product_text(product))
    expected = _brand_text(expected_brand)
    if not title or not expected:
        return False
    if re.search(rf"(?<!\w){re.escape(expected)}(?!\w)", title):
        return True
    compact_expected = expected.replace(" ", "")
    compact_title = title.replace(" ", "")
    return len(compact_expected) >= 4 and compact_expected in compact_title


def _detect_category(text: str) -> str | None:
    text = re.sub(r"\bt[\s-]+shirts?\b", "tshirt", text)
    tokens = set(text.split())
    for token in tokens:
        if token in CATEGORY_TERM_TO_NAME:
            return CATEGORY_TERM_TO_NAME[token]
    return None


def _category_from_filtered_provider_context(
    product: dict[str, Any],
    *,
    expected_category: Any,
    detected_category: str | None,
) -> str | None:
    """Use provider context only when the search layer explicitly vetted it.

    Product model names often omit their generic category.  A title such as
    ``Infinix Smart 20`` is still useful phone evidence when it came from a
    phone-specific Shopping search *after* accessory filtering.  An explicit
    category found in the listing always wins, so conflicting products cannot
    inherit the requested category from query context.
    """

    if detected_category is not None:
        return None
    expected = str(expected_category or "").strip().casefold()
    provider_category = str(
        product.get("_provider_query_category") or ""
    ).strip().casefold()
    evidence = str(
        product.get("_provider_category_evidence") or ""
    ).strip().upper()
    if (
        expected
        and provider_category == expected
        and evidence == "FILTERED_SHOPPING_CONTEXT"
    ):
        return provider_category
    return None


def extract_product_specs(
    product: dict[str, Any],
    *,
    category_hint: str | None = None,
) -> dict[str, Any]:
    """Return generic evidence plus fields registered for the relevant category."""

    text = _product_text(product)
    tokens = set(text.split())
    detected_category = _detect_category(text)
    extraction_category = detected_category or category_hint
    brand = next(
        (brand.upper() for brand in BRANDS if product_matches_brand(product, brand)),
        None,
    )
    price = extract_price(product.get("price"))
    attributes = extract_category_attributes(text, extraction_category)

    return {
        "category": detected_category,
        "brand": brand,
        "price": None if price == 999999 else int(round(price)),
        **attributes,
    }


def _display_value(key: str, value: Any, unit: str | None = None) -> str:
    if value is None:
        return "Not found in listing data"
    if key == "price":
        return f"₹{int(value):,}"
    if key == "storage_gb" and int(value) >= 1024 and int(value) % 1024 == 0:
        return f"{int(value) // 1024}TB"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if unit:
        return f"{value}{unit}"
    return str(value)


def _matches(actual: Any, expected: Any, operator: str) -> bool | None:
    if actual is None:
        return None
    if isinstance(actual, (list, tuple, set)):
        actual_values = {str(item).casefold() for item in actual}
        return str(expected).casefold() in actual_values if operator == "=" else None
    if operator == "=":
        return str(actual).casefold() == str(expected).casefold()
    try:
        if operator == ">=":
            return float(actual) >= float(expected)
        if operator == "<=":
            return float(actual) <= float(expected)
    except (TypeError, ValueError):
        return None
    return None


def match_product_requirements(
    product: dict[str, Any],
    understanding: dict[str, Any] | None,
) -> dict[str, Any]:
    requirements = list((understanding or {}).get("requirements") or [])
    category_hint = (understanding or {}).get("category")
    observed = extract_product_specs(product, category_hint=category_hint)
    if not requirements:
        return {
            "status": "NOT_REQUESTED",
            "score": None,
            "mandatory_verified": True,
            "matched_count": 0,
            "total_count": 0,
            "details": [],
            "observed": observed,
        }

    details = []
    for requirement in requirements:
        key = str(requirement["key"])
        expected = requirement["value"]
        actual = observed.get(key)
        operator = str(requirement.get("operator") or "=")
        if key == "brand":
            match = product_matches_brand(product, str(expected))
            actual = str(expected).upper() if match else (actual or "Different brand")
        elif key == "category" and actual is None:
            provider_category = _category_from_filtered_provider_context(
                product,
                expected_category=expected,
                detected_category=observed.get("category"),
            )
            actual = provider_category
            match = _matches(actual, expected, operator)
        else:
            match = _matches(actual, expected, operator)
        status = "NOT_VERIFIED" if match is None else ("MATCH" if match else "MISMATCH")
        unit = requirement.get("unit")
        details.append(
            {
                "key": key,
                "label": requirement["label"],
                "status": status,
                "required": f"{operator} {_display_value(key, expected, unit)}",
                "observed": _display_value(key, actual, unit),
                "mandatory": bool(requirement.get("mandatory", True)),
            }
        )

    matched = sum(item["status"] == "MATCH" for item in details)
    mismatched = sum(item["status"] == "MISMATCH" for item in details)
    unverified = sum(item["status"] == "NOT_VERIFIED" for item in details)
    if mismatched:
        overall = "MISMATCH"
    elif matched == len(details):
        overall = "EXACT_MATCH"
    elif matched:
        overall = "PARTIAL_MATCH"
    else:
        overall = "NOT_VERIFIED"

    return {
        "status": overall,
        "score": round(matched / len(details) * 100, 1),
        "mandatory_verified": mismatched == 0 and unverified == 0,
        "matched_count": matched,
        "total_count": len(details),
        "details": details,
        "observed": observed,
    }
