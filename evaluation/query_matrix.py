"""Generate broad shopping-query coverage from category-level configuration.

This module deliberately stores category knowledge once and produces hundreds
of deterministic cases. Adding a category or alias expands the matrix without
hand-writing individual test queries.
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any

from services.product_schemas import CATEGORY_SCHEMAS
from services.product_search import ProductSearchService
from services.query_understanding import PHRASE_ALIASES, TOKEN_ALIASES
from services.generic_relevance import GENERIC_ACCESSORY_TERMS


CATEGORY_PRICE_BANDS: dict[str, tuple[int, int, int]] = {
    "laptop": (40_000, 60_000, 80_000),
    "phone": (15_000, 30_000, 45_000),
    "tablet": (15_000, 25_000, 35_000),
    "television": (25_000, 40_000, 55_000),
    "headphones": (2_000, 5_000, 10_000),
    "camera": (30_000, 50_000, 70_000),
    "pants": (1_000, 2_000, 3_000),
    "tshirt": (1_000, 3_000, 5_000),
    "shirt": (1_000, 3_000, 5_000),
    "dress": (2_000, 5_000, 8_000),
    "shoes": (2_000, 5_000, 8_000),
    "clothing": (1_000, 3_000, 5_000),
}

CATEGORY_ATTRIBUTE_EXAMPLES: dict[str, tuple[str, list[str]]] = {
    "laptop": ("16GB RAM 512GB SSD", ["ram_gb", "storage_gb", "storage_type"]),
    "phone": ("8GB RAM 256GB storage 5G", ["ram_gb", "storage_gb", "network"]),
    "tablet": ("10 inch 128GB storage 5G", ["screen_inches", "storage_gb", "network"]),
    "television": ("55 inch 4K OLED", ["screen_inches", "resolution", "panel_type"]),
    "headphones": ("wireless ANC 30 hours battery", ["connectivity", "anc", "battery_hours"]),
    "camera": ("24MP 4K", ["camera_mp", "resolution"]),
    "pants": ("black cotton slim fit waist 32", ["color", "material", "fit", "waist_inches"]),
    "tshirt": ("blue cotton oversized size XL", ["color", "material", "fit", "clothing_size"]),
    "shirt": ("white linen regular fit size L", ["color", "material", "fit", "clothing_size"]),
    "dress": ("red silk size M", ["color", "material", "clothing_size"]),
    "shoes": ("black leather size 9", ["color", "material", "shoe_size"]),
    "clothing": ("blue cotton size XL", ["color", "material", "clothing_size"]),
}

# Some product titles use model-family names instead of the category noun.
# This is category-level evidence, not a list tied to individual test queries.
CATEGORY_MODEL_TERMS: dict[str, set[str]] = {
    "laptop": {
        "aspire", "chromebook", "ideapad", "inspiron", "macbook",
        "pavilion", "thinkpad", "vivobook",
    },
    "phone": {
        "galaxy", "iphone", "iqoo", "moto", "motorola", "nothing",
        "oneplus", "oppo", "pixel", "realme", "redmi", "vivo",
    },
    "tablet": {"galaxy tab", "ipad", "oneplus pad", "redmi pad"},
    "television": {"bravia", "hisense", "tcl"},
    "camera": {"alpha", "canon", "eos", "lumix", "nikon", "olympus"},
    "tshirt": {"polo"},
}

OPEN_CATEGORY_SUBJECTS: dict[str, tuple[int, int, int]] = {
    "smartwatch": (5_000, 10_000, 15_000),
    "refrigerator": (25_000, 40_000, 55_000),
    "washing machine": (20_000, 30_000, 45_000),
    "1.5 ton ac": (30_000, 45_000, 60_000),
    "microwave oven": (10_000, 15_000, 25_000),
    "mattress": (15_000, 25_000, 40_000),
    "kids bicycle": (5_000, 8_000, 12_000),
    "perfume": (3_000, 5_000, 8_000),
}


def _around_bounds(target: int) -> tuple[int, int]:
    tolerance = max(100, int(round(target * 0.10)))
    return max(0, target - tolerance), target + tolerance


def _append_case(
    cases: list[dict[str, Any]],
    seen: set[str],
    *,
    query: str,
    category: str,
    dimension: str,
    price: list[Any] | None = None,
    preference: str = "BALANCED",
    required: list[str] | None = None,
) -> None:
    normalized = " ".join(query.casefold().split())
    if normalized in seen:
        return
    seen.add(normalized)
    case: dict[str, Any] = {
        "id": f"matrix-{len(cases) + 1:04d}",
        "query": query,
        "category": category,
        "preference": preference,
        "required": required or [],
        "dimension": dimension,
    }
    if price is not None:
        case["price"] = price
    cases.append(case)


def _append_open_case(
    cases: list[dict[str, Any]],
    seen: set[str],
    *,
    query: str,
    subject: str,
    dimension: str,
    price: list[Any] | None = None,
    preference: str = "BALANCED",
) -> None:
    normalized = " ".join(query.casefold().split())
    if normalized in seen:
        return
    seen.add(normalized)
    case: dict[str, Any] = {
        "id": f"matrix-{len(cases) + 1:04d}",
        "query": query,
        "category": None,
        "subject": subject,
        "preference": preference,
        "required": [],
        "dimension": dimension,
    }
    if price is not None:
        case["price"] = price
    cases.append(case)


def generate_query_matrix() -> list[dict[str, Any]]:
    """Return a deterministic combinatorial query-understanding corpus."""

    cases: list[dict[str, Any]] = []
    seen: set[str] = set()

    for category, schema in sorted(CATEGORY_SCHEMAS.items()):
        minimum, target, maximum = CATEGORY_PRICE_BANDS[category]
        around_minimum, around_maximum = _around_bounds(target)
        for term in sorted(schema["terms"]):
            _append_case(
                cases, seen,
                query=f"{term} under {maximum}",
                category=category,
                dimension="english-maximum",
                price=["MAXIMUM", None, maximum],
            )
            _append_case(
                cases, seen,
                query=f"best quality {term} around {target}",
                category=category,
                dimension="english-quality-around",
                price=["AROUND", around_minimum, around_maximum],
                preference="QUALITY",
            )
            _append_case(
                cases, seen,
                query=f"cheapest {term} between {minimum} and {maximum}",
                category=category,
                dimension="english-lowest-range",
                price=["RANGE", minimum, maximum],
                preference="LOWEST_PRICE",
            )
            _append_case(
                cases, seen,
                query=f"{maximum} ke andar {term} dikhao",
                category=category,
                dimension="hinglish-maximum",
                price=["MAXIMUM", None, maximum],
            )
            _append_case(
                cases, seen,
                query=f"mujhe {term} chahiye",
                category=category,
                dimension="hinglish-no-price",
            )

        attribute_text, required = CATEGORY_ATTRIBUTE_EXAMPLES[category]
        _append_case(
            cases, seen,
            query=f"{schema['search_term']} {attribute_text} under {maximum}",
            category=category,
            dimension="category-attributes",
            price=["MAXIMUM", None, maximum],
            required=required,
        )

    term_to_category = {
        term: category
        for category, schema in CATEGORY_SCHEMAS.items()
        for term in schema["terms"]
    }
    for typo, corrected in sorted(TOKEN_ALIASES.items()):
        category = term_to_category.get(corrected)
        if category is None:
            continue
        maximum = CATEGORY_PRICE_BANDS[category][2]
        _append_case(
            cases, seen,
            query=f"{typo} under {maximum}",
            category=category,
            dimension="typo-maximum",
            price=["MAXIMUM", None, maximum],
        )

    for phrase, corrected in sorted(PHRASE_ALIASES.items()):
        category = term_to_category.get(corrected)
        if category is None:
            continue
        maximum = CATEGORY_PRICE_BANDS[category][2]
        _append_case(
            cases, seen,
            query=f"{phrase} {maximum} के अंदर",
            category=category,
            dimension="hindi-maximum",
            price=["MAXIMUM", None, maximum],
        )

    for subject, (minimum, target, maximum) in OPEN_CATEGORY_SUBJECTS.items():
        around_minimum, around_maximum = _around_bounds(target)
        _append_open_case(
            cases, seen,
            query=f"{subject} under {maximum}",
            subject=subject,
            dimension="open-maximum",
            price=["MAXIMUM", None, maximum],
        )
        _append_open_case(
            cases, seen,
            query=f"best quality {subject} around {target}",
            subject=subject,
            dimension="open-quality-around",
            price=["AROUND", around_minimum, around_maximum],
            preference="QUALITY",
        )
        _append_open_case(
            cases, seen,
            query=f"cheapest {subject} between {minimum} and {maximum}",
            subject=subject,
            dimension="open-lowest-range",
            price=["RANGE", minimum, maximum],
            preference="LOWEST_PRICE",
        )
        _append_open_case(
            cases, seen,
            query=f"{maximum} ke andar {subject} dikhao",
            subject=subject,
            dimension="open-hinglish-maximum",
            price=["MAXIMUM", None, maximum],
        )

    return cases


def live_case_from_matrix(case: dict[str, Any]) -> dict[str, Any]:
    category = case["category"]
    price = case.get("price") or ["NONE", None, None]
    if category is None:
        subject = case["subject"]
        subject_terms = {subject, *subject.split()}
        return {
            "id": case["id"],
            "query": case["query"],
            "expected_category": None,
            "expected_subject": subject,
            "expected_preference": case.get("preference", "BALANCED"),
            "price_min": price[1],
            "price_max": price[2],
            "relevant_any": sorted(subject_terms),
            "forbidden": sorted(GENERIC_ACCESSORY_TERMS),
            "dimension": case.get("dimension"),
        }
    schema = CATEGORY_SCHEMAS[category]
    return {
        "id": case["id"],
        "query": case["query"],
        "expected_category": category,
        "expected_preference": case.get("preference", "BALANCED"),
        "price_min": price[1],
        "price_max": price[2],
        "relevant_any": sorted(set(schema["terms"]) | CATEGORY_MODEL_TERMS.get(category, set())),
        "forbidden": sorted(
            ProductSearchService.CATEGORY_ACCESSORY_TERMS.get(category, set())
        ),
        "dimension": case.get("dimension"),
    }


def stratified_live_sample(
    cases: list[dict[str, Any]],
    sample_size: int,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample categories round-robin so one popular category cannot dominate."""

    if sample_size <= 0:
        return []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        group = case["category"] or f"open:{case['subject']}"
        grouped[group].append(case)
    randomizer = random.Random(seed)
    for category_cases in grouped.values():
        randomizer.shuffle(category_cases)

    selected: list[dict[str, Any]] = []
    categories = sorted(grouped)
    while len(selected) < sample_size:
        added = False
        for category in categories:
            if grouped[category] and len(selected) < sample_size:
                selected.append(live_case_from_matrix(grouped[category].pop()))
                added = True
        if not added:
            break
    return selected
