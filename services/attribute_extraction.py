"""Reusable category-aware attribute extraction for queries and listings."""

from __future__ import annotations

import re
from typing import Any

from services.product_schemas import AUDIENCES, COLORS, FITS, MATERIALS, category_attributes


def _capacity_to_gb(value: str, unit: str) -> int:
    capacity = float(value)
    if unit.casefold() == "tb":
        capacity *= 1024
    return int(round(capacity))


def _first_match(text: str, patterns: tuple[str, ...]) -> re.Match[str] | None:
    return next((match for pattern in patterns if (match := re.search(pattern, text))), None)


def _first_token(text: str, values: set[str]) -> str | None:
    tokens = set(text.split())
    return next((value for value in values if value in tokens), None)


def extract_category_attributes(text: str, category: str | None) -> dict[str, Any]:
    """Extract only attributes registered for ``category``.

    The same function is used for user queries and provider listing text, which
    keeps matching rules symmetric and prevents laptop fields from leaking into
    clothing or other product categories.
    """

    normalized = re.sub(r"\s+", " ", str(text).casefold()).strip()
    allowed = category_attributes(category)
    found: dict[str, Any] = {}

    if "ram_gb" in allowed:
        match = _first_match(
            normalized,
            (
                r"(\d+(?:\.\d+)?)\s*(gb|tb)\s*(?:ddr\d?\s*)?ram\b",
                r"\bram\s*(\d+(?:\.\d+)?)\s*(gb|tb)\b",
                r"(\d+(?:\.\d+)?)\s*(gb|tb)\s*(?:ddr[345])\b",
            ),
        )
        if match:
            found["ram_gb"] = _capacity_to_gb(match.group(1), match.group(2))

    if "storage_gb" in allowed:
        match = _first_match(
            normalized,
            (
                r"(\d+(?:\.\d+)?)\s*(gb|tb)\s*(?:pcie\s*)?(?:nvme\s*)?(?:ssd|hdd|storage|rom|solid state)",
                r"(?:ssd|hdd|storage|rom|solid state|nvme)\s*(\d+(?:\.\d+)?)\s*(gb|tb)",
            ),
        )
        if not match and category in {"phone", "tablet"}:
            candidates = re.findall(r"\b(\d+(?:\.\d+)?)\s*(gb|tb)\b", normalized)
            plausible = [
                (value, unit)
                for value, unit in candidates
                if _capacity_to_gb(value, unit) >= 32
            ]
            if plausible:
                value, unit = plausible[-1]
                found["storage_gb"] = _capacity_to_gb(value, unit)
        elif match:
            found["storage_gb"] = _capacity_to_gb(match.group(1), match.group(2))

    if "storage_type" in allowed:
        if re.search(r"\b(?:ssd|solid state|nvme)\b", normalized):
            found["storage_type"] = "SSD"
        elif re.search(r"\bhdd\b|hard disk", normalized):
            found["storage_type"] = "HDD"

    if "processor" in allowed:
        match = _first_match(
            normalized,
            (
                r"\b(intel\s+(?:core\s+)?(?:ultra\s+)?[i3579]\s*[- ]?\d{0,5}[a-z]{0,2})\b",
                r"\b(ryzen\s+[3579]\s*[- ]?\d{0,5}[a-z]{0,2})\b",
                r"\b(apple\s+m[1-4](?:\s+(?:pro|max|ultra))?)\b",
                r"\b(snapdragon\s+[\w+ -]+?)(?=\s+(?:processor|mobile|phone|with|$))",
            ),
        )
        if match:
            found["processor"] = re.sub(r"\s+", " ", match.group(1)).strip().upper()

    if "screen_inches" in allowed:
        match = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:inch|inches|\")", normalized)
        if match:
            found["screen_inches"] = float(match.group(1))

    if "battery_mah" in allowed:
        match = re.search(r"\b(\d{3,5})\s*mah\b", normalized)
        if match:
            found["battery_mah"] = int(match.group(1))

    if "camera_mp" in allowed:
        match = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*mp\b", normalized)
        if match:
            found["camera_mp"] = float(match.group(1))

    if "network" in allowed:
        match = re.search(r"\b([45]g)\b", normalized)
        if match:
            found["network"] = match.group(1).upper()

    if "resolution" in allowed:
        resolution_patterns = (
            (r"\b8k\b", "8K"),
            (r"\b4k\b|\buhd\b|3840\s*[x×]\s*2160", "4K"),
            (r"\bqhd\b|2560\s*[x×]\s*1440", "QHD"),
            (r"\bfhd\b|full\s*hd|1920\s*[x×]\s*1080", "FHD"),
            (r"\bhd\b|1280\s*[x×]\s*720", "HD"),
        )
        for pattern, value in resolution_patterns:
            if re.search(pattern, normalized):
                found["resolution"] = value
                break

    if "panel_type" in allowed:
        for panel in ("oled", "qled", "mini led", "led", "lcd"):
            if panel in normalized:
                found["panel_type"] = panel.upper()
                break

    if "anc" in allowed and re.search(r"\banc\b|active noise cancellation|noise cancelling", normalized):
        found["anc"] = "Yes"

    if "battery_hours" in allowed:
        match = re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:hours|hour|hrs|hr)\b", normalized)
        if match:
            found["battery_hours"] = float(match.group(1))

    if "connectivity" in allowed:
        if re.search(r"\bbluetooth\b|\bwireless\b", normalized):
            found["connectivity"] = "Wireless"
        elif re.search(r"\bwired\b|3\.5\s*mm", normalized):
            found["connectivity"] = "Wired"

    if "form_factor" in allowed:
        forms = {
            "over ear": "Over-ear",
            "over-ear": "Over-ear",
            "on ear": "On-ear",
            "on-ear": "On-ear",
            "in ear": "In-ear",
            "in-ear": "In-ear",
            "earbud": "Earbuds",
            "earbuds": "Earbuds",
        }
        for phrase, value in forms.items():
            if phrase in normalized:
                found["form_factor"] = value
                break

    if "color" in allowed:
        color = _first_token(normalized, COLORS)
        if color:
            found["color"] = "grey" if color == "gray" else color

    if "material" in allowed:
        material = _first_token(normalized, MATERIALS)
        if material:
            found["material"] = material

    if "fit" in allowed:
        fit = _first_token(normalized, FITS)
        if fit:
            found["fit"] = fit

    if "audience" in allowed:
        tokens = set(normalized.split())
        for token, audience in AUDIENCES.items():
            if token in tokens:
                found["audience"] = audience
                break

    if "clothing_size" in allowed:
        match = re.search(
            r"\b(?:size\s*)?(xxxl|xxl|xl|xs|s|m|l|small|medium|large)\b",
            normalized,
        )
        if match:
            size_aliases = {
                "s": "S",
                "m": "M",
                "l": "L",
                "small": "S",
                "medium": "M",
                "large": "L",
            }
            found["clothing_size"] = size_aliases.get(match.group(1), match.group(1).upper())

    if "waist_inches" in allowed:
        match = _first_match(
            normalized,
            (
                r"\bwaist\s*(\d{2})\s*(?:inch|inches)?\b",
                r"\b(\d{2})\s*(?:inch|inches)?\s*waist\b",
                r"\b(\d{2})w\b",
            ),
        )
        if match:
            found["waist_inches"] = int(match.group(1))

    if "shoe_size" in allowed:
        match = re.search(r"\b(?:uk\s*)?size\s*(\d{1,2}(?:\.5)?)\b", normalized)
        if match:
            found["shoe_size"] = float(match.group(1))

    return found
