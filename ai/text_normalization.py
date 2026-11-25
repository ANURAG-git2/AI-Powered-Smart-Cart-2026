"""Unicode-safe normalization and honest language coverage for reviews."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


PHRASE_ALIASES = {
    "don't buy": "do not buy",
    "dont buy": "do not buy",
    "not buy": "do not buy",
    "mt lena": "do not buy",
    "mat lena": "do not buy",
    "mat kharidna": "do not buy",
    "मत लेना": "do not buy",
    "मत खरीदना": "do not buy",
    "जरूर खरीदो": "must buy",
    "ज़रूर खरीदो": "must buy",
    "zarur kharido": "must buy",
    "jarur kharido": "must buy",
    "पैसा बर्बाद": "waste money",
    "paisa waste": "waste money",
    "bahut accha": "very good",
    "bahut acha": "very good",
    "bohot acha": "very good",
    "bhot acha": "very good",
    "बहुत अच्छा": "very good",
    "बहुत बढ़िया": "very good",
}

TOKEN_ALIASES = {
    "amazng": "amazing",
    "amzing": "amazing",
    "acha": "good",
    "achha": "good",
    "accha": "good",
    "acchi": "good",
    "badiya": "great",
    "badhiya": "great",
    "mast": "great",
    "zabardast": "great",
    "gud": "good",
    "prodct": "product",
    "prdct": "product",
    "mst": "must",
    "recomended": "recommended",
    "recomend": "recommend",
    "evryone": "everyone",
    "battry": "battery",
    "battrey": "battery",
    "scren": "screen",
    "speker": "speaker",
    "averge": "average",
    "ful": "full",
    "bekar": "bad",
    "bekaar": "bad",
    "bakwas": "bad",
    "bakwaas": "bad",
    "kharab": "bad",
    "wahiyat": "awful",
    "tuta": "broken",
    "toota": "broken",
    "refund": "refund",
    "अच्छा": "good",
    "अच्छी": "good",
    "बढ़िया": "great",
    "बेकार": "bad",
    "खराब": "bad",
    "टूटा": "broken",
    "बैटरी": "battery",
    "कैमरा": "camera",
    "स्क्रीन": "screen",
    "डिस्प्ले": "display",
    "चार्जिंग": "charging",
    "वारंटी": "warranty",
}

HINGLISH_MARKERS = {
    "acha",
    "achha",
    "accha",
    "badiya",
    "badhiya",
    "bekar",
    "bekaar",
    "bakwas",
    "bakwaas",
    "bhot",
    "bohot",
    "kharab",
    "lena",
    "mat",
    "mt",
    "paisa",
    "tuta",
    "toota",
    "zabardast",
    "zarur",
    "kharido",
}


def _script_counts(text: str) -> tuple[int, int, int]:
    latin = 0
    devanagari = 0
    other = 0
    for character in text:
        if not character.isalpha():
            continue
        codepoint = ord(character)
        if "LATIN" in unicodedata.name(character, ""):
            latin += 1
        elif 0x0900 <= codepoint <= 0x097F:
            devanagari += 1
        else:
            other += 1
    return latin, devanagari, other


def normalize_review_text(value: str) -> dict[str, Any]:
    """Return normalized text plus a conservative model-coverage profile."""

    raw = unicodedata.normalize("NFKC", str(value)).casefold()
    raw = re.sub(r"(.)\1{2,}", r"\1\1", raw, flags=re.UNICODE)
    raw_tokens = set(re.findall(r"\w+", raw, flags=re.UNICODE))
    latin, devanagari, other = _script_counts(raw)

    mapped = raw
    mapped_count = 0
    for source, target in PHRASE_ALIASES.items():
        if source in mapped:
            mapped_count += mapped.count(source)
            mapped = mapped.replace(source, target)

    mapped = "".join(
        character
        if character.isspace()
        or unicodedata.category(character)[0] in {"L", "M", "N"}
        else " "
        for character in mapped
    )
    tokens = []
    for token in mapped.split():
        canonical = TOKEN_ALIASES.get(token, token)
        if canonical != token:
            mapped_count += 1
        tokens.append(canonical)
    normalized = re.sub(r"\s+", " ", " ".join(tokens)).strip()

    if other > max(latin, devanagari):
        language = "OTHER"
        coverage = "LOW"
    elif devanagari and latin:
        language = "HINGLISH"
        coverage = "MEDIUM" if mapped_count else "LOW"
    elif devanagari:
        language = "HINDI"
        coverage = "MEDIUM" if mapped_count else "LOW"
    elif raw_tokens.intersection(HINGLISH_MARKERS):
        language = "HINGLISH"
        coverage = "MEDIUM"
    elif latin:
        language = "ENGLISH"
        coverage = "HIGH"
    else:
        language = "UNKNOWN"
        coverage = "LOW"

    return {
        "normalized_text": normalized,
        "language": language,
        "language_coverage": coverage,
        "mapped_term_count": mapped_count,
        "script_counts": {
            "latin": latin,
            "devanagari": devanagari,
            "other": other,
        },
    }
