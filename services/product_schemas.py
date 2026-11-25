"""Config-driven product categories and attributes for the shopping pipeline.

This module is deliberately separate from the query parser.  A test query must
not turn one product type (for example laptops) into the application's global
schema.  Unknown categories still go through provider search and generic value,
seller, and review checks; only category-specific specification extraction is
skipped.
"""

from __future__ import annotations

from typing import Any


CATEGORY_SCHEMAS: dict[str, dict[str, Any]] = {
    "laptop": {
        "label": "Laptop",
        "search_term": "laptop",
        "terms": {"laptop", "notebook", "ultrabook"},
        "attributes": {
            "ram_gb",
            "storage_gb",
            "storage_type",
            "processor",
            "screen_inches",
        },
    },
    "phone": {
        "label": "Phone",
        "search_term": "smartphone",
        "terms": {"phone", "mobile", "smartphone"},
        "attributes": {
            "ram_gb",
            "storage_gb",
            "battery_mah",
            "camera_mp",
            "network",
        },
    },
    "tablet": {
        "label": "Tablet",
        "search_term": "tablet",
        "terms": {"tablet", "tab", "ipad"},
        "attributes": {"ram_gb", "storage_gb", "screen_inches", "network"},
    },
    "television": {
        "label": "TV",
        "search_term": "television",
        "terms": {"tv", "television", "smarttv"},
        "attributes": {"screen_inches", "resolution", "panel_type"},
    },
    "headphones": {
        "label": "Headphones",
        "search_term": "headphones",
        "terms": {
            "headphone",
            "headphones",
            "earphone",
            "earphones",
            "earbud",
            "earbuds",
            "headset",
        },
        "attributes": {"anc", "battery_hours", "connectivity", "form_factor"},
    },
    "camera": {
        "label": "Camera",
        "search_term": "camera",
        "terms": {"camera", "dslr", "mirrorless"},
        "attributes": {"camera_mp", "resolution"},
    },
    "pants": {
        "label": "Pants",
        "search_term": "pants",
        "terms": {
            "pant",
            "pants",
            "trouser",
            "trousers",
            "jean",
            "jeans",
            "jogger",
            "joggers",
            "cargo",
            "chino",
            "chinos",
        },
        "attributes": {"color", "clothing_size", "waist_inches", "fit", "material", "audience"},
    },
    "tshirt": {
        "label": "T-shirt",
        "search_term": "t-shirt",
        "terms": {"tshirt", "tee"},
        "attributes": {"color", "clothing_size", "fit", "material", "audience"},
    },
    "shirt": {
        "label": "Shirt",
        "search_term": "shirt",
        "terms": {"shirt", "shirts"},
        "attributes": {"color", "clothing_size", "fit", "material", "audience"},
    },
    "dress": {
        "label": "Dress",
        "search_term": "dress",
        "terms": {"dress", "kurti", "kurta", "saree", "lehenga"},
        "attributes": {"color", "clothing_size", "fit", "material", "audience"},
    },
    "shoes": {
        "label": "Shoes",
        "search_term": "shoes",
        "terms": {"shoe", "shoes", "sneaker", "sneakers", "sandals", "slippers"},
        "attributes": {"color", "shoe_size", "material", "audience"},
    },
    "clothing": {
        "label": "Clothing",
        "search_term": "clothing",
        "terms": {"cloth", "clothes", "clothing", "wear"},
        "attributes": {"color", "clothing_size", "fit", "material", "audience"},
    },
}


CATEGORY_TERMS = {
    category: set(schema["terms"])
    for category, schema in CATEGORY_SCHEMAS.items()
}

CATEGORY_TERM_TO_NAME = {
    term: category
    for category, schema in CATEGORY_SCHEMAS.items()
    for term in schema["terms"]
}

CATEGORY_VOCABULARY = set(CATEGORY_TERM_TO_NAME)


BRANDS = (
    "acer",
    "adidas",
    "amazon",
    "apple",
    "asus",
    "boat",
    "canon",
    "croma",
    "dell",
    "google",
    "h&m",
    "hp",
    "iqoo",
    "levis",
    "lenovo",
    "lg",
    "motorola",
    "nike",
    "nikon",
    "nothing",
    "oneplus",
    "oppo",
    "puma",
    "realme",
    "redmi",
    "samsung",
    "sony",
    "vivo",
    "xiaomi",
    "zara",
)


ATTRIBUTE_METADATA: dict[str, dict[str, Any]] = {
    "ram_gb": {"label": "RAM", "unit": "GB", "operator": ">="},
    "storage_gb": {"label": "Storage", "unit": "GB", "operator": ">="},
    "storage_type": {"label": "Storage type", "unit": None, "operator": "="},
    "processor": {"label": "Processor", "unit": None, "operator": "="},
    "screen_inches": {"label": "Screen", "unit": "inch", "operator": ">="},
    "battery_mah": {"label": "Battery", "unit": "mAh", "operator": ">="},
    "camera_mp": {"label": "Camera", "unit": "MP", "operator": ">="},
    "network": {"label": "Network", "unit": None, "operator": "="},
    "resolution": {"label": "Resolution", "unit": None, "operator": "="},
    "panel_type": {"label": "Panel", "unit": None, "operator": "="},
    "anc": {"label": "Noise cancellation", "unit": None, "operator": "="},
    "battery_hours": {"label": "Battery life", "unit": "hours", "operator": ">="},
    "connectivity": {"label": "Connectivity", "unit": None, "operator": "="},
    "form_factor": {"label": "Form", "unit": None, "operator": "="},
    "color": {"label": "Color", "unit": None, "operator": "="},
    "clothing_size": {"label": "Size", "unit": None, "operator": "="},
    "waist_inches": {"label": "Waist", "unit": "inch", "operator": "="},
    "shoe_size": {"label": "Shoe size", "unit": None, "operator": "="},
    "fit": {"label": "Fit", "unit": None, "operator": "="},
    "material": {"label": "Material", "unit": None, "operator": "="},
    "audience": {"label": "For", "unit": None, "operator": "="},
}


COLORS = {
    "black",
    "blue",
    "brown",
    "beige",
    "cream",
    "green",
    "grey",
    "gray",
    "maroon",
    "navy",
    "orange",
    "pink",
    "purple",
    "red",
    "white",
    "yellow",
}

MATERIALS = {"cotton", "denim", "linen", "leather", "polyester", "silk", "wool"}
FITS = {"skinny", "slim", "regular", "relaxed", "loose", "oversized", "straight"}
AUDIENCES = {
    "men": "men",
    "mens": "men",
    "man": "men",
    "women": "women",
    "womens": "women",
    "woman": "women",
    "boy": "boys",
    "boys": "boys",
    "girl": "girls",
    "girls": "girls",
    "child": "kids",
    "children": "kids",
    "kid": "kids",
    "kids": "kids",
}


def category_attributes(category: str | None) -> set[str]:
    if not category:
        return set()
    return set(CATEGORY_SCHEMAS.get(category, {}).get("attributes", set()))


def category_search_term(category: str | None) -> str | None:
    if not category:
        return None
    value = CATEGORY_SCHEMAS.get(category, {}).get("search_term")
    return str(value) if value else None
