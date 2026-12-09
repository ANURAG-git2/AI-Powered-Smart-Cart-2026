
# ============================================================
# DATA CLEANER
# Fixes CRITICAL #1: duplicates, price outliers, low-signal listings
# ============================================================

import re
import statistics
from difflib import SequenceMatcher
from services.deal_score import extract_price, extract_reviews, TRUSTED_STORES

MIN_RATING = 3.5
MIN_REVIEWS = 5

PRICE_LOWER_MULT = 0.40   # reject below 40% of median price
PRICE_UPPER_MULT = 2.50   # reject above 250% of median price

TITLE_SIMILARITY_THRESHOLD = 0.85


def is_trusted_store(store):
    store = str(store).lower()
    return any(trusted.lower() in store for trusted in TRUSTED_STORES)


def normalize_title(title):
    title = str(title).lower()
    title = "".join(c if c.isalnum() or c == " " else " " for c in title)
    return " ".join(title.split())


def remove_duplicates(products):

    deduped = []
    seen = []  # list of (normalized_title, store)

    for p in products:

        title_norm = normalize_title(p.get("title", ""))
        store = str(p.get("source", "")).lower()

        is_dupe = False

        for seen_title, seen_store in seen:
            if store == seen_store:
                similarity = SequenceMatcher(None, title_norm, seen_title).ratio()
                if similarity >= TITLE_SIMILARITY_THRESHOLD:
                    is_dupe = True
                    break

        if not is_dupe:
            seen.append((title_norm, store))
            deduped.append(p)

    return deduped


def clean_results(products):

    if not products:
        return []

    # Step 1: drop items with no usable price (extract_price returns 999999 for junk)
    priced = [p for p in products if extract_price(p.get("price")) != 999999]

    if not priced:
        return []

    # Step 2: remove near-duplicate listings
    priced = remove_duplicates(priced)

    # Step 3: reject price outliers vs. median
    prices = [extract_price(p.get("price")) for p in priced]
    median_price = statistics.median(prices)

    lower_bound = median_price * PRICE_LOWER_MULT
    upper_bound = median_price * PRICE_UPPER_MULT

    priced = [
        p for p in priced
        if lower_bound <= extract_price(p.get("price")) <= upper_bound
    ]

    # Step 4: rating / reviews / trust gate
    final = []

    for p in priced:

        rating = p.get("rating")
        reviews = extract_reviews(p.get("reviews"))
        store = p.get("source", "")

        # No rating at all -> only keep if trusted store
        if not rating:
            if is_trusted_store(store):
                final.append(p)
            continue

        if isinstance(rating, str):
            match = re.search(r"\d+(?:\.\d+)?", rating)
            rating = match.group(0) if match else None
        if rating is None:
            if is_trusted_store(store):
                final.append(p)
            continue

        try:
            rating = float(rating)
        except (TypeError, ValueError):
            continue

        if rating < MIN_RATING:
            continue

        if reviews < MIN_REVIEWS and not is_trusted_store(store):
            continue

        final.append(p)

    # Fallback: strict gate wiped out almost everything (common for niche
    # products with few listings). Relax rating/review gate but keep
    # dedupe + price-outlier filtering, since bad prices are worse than
    # missing ratings.
    if len(final) < 3 and len(priced) >= 3:
        return priced

    return final
