"""Deterministic tool-orchestrating agent for safe shopping search."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from math import ceil
import re
from typing import Any
import unicodedata

from ai.review_detector import ReviewTrustDetector
from llm.groq_helper import GroqShoppingAssistant
from services.immersive_reviews import ImmersiveReviewService
from services.product_analyzer import analyze_products
from services.product_search import ProductSearchService, SearchProviderError
from services.query_understanding import understand_query
from services.review_shadow import attach_review_shadow
from services.product_risk import ProductRiskService
from services.spec_matcher import product_matches_brand


_NON_BRAND_WORDS = {
    "best", "budget", "cheap", "cheapest", "good", "item", "premium",
    "product", "quality", "sale", "thing",
}

_TITLE_SUBJECT_NOISE = {
    "and", "best", "black", "blue", "by", "combo", "for", "from",
    "green", "high", "in", "men", "new", "of", "official", "original",
    "pack", "quality", "red", "set", "the", "with", "women", "white",
}


def _brand_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[^a-z0-9]+", "", text)


def _ai_brand_is_grounded(user_query: str, brand: str) -> bool:
    """Accept an AI-found brand only when it is visibly grounded in the query."""

    brand_words = re.findall(r"[a-z0-9]+", str(brand).casefold())
    if not brand_words or set(brand_words) <= _NON_BRAND_WORDS:
        return False
    brand_key = _brand_key(brand)
    query_key = _brand_key(user_query)
    if len(brand_key) < 2:
        return False
    if brand_key in query_key or query_key.find(brand_key) >= 0:
        return True

    query_words = re.findall(
        r"[a-z0-9]+",
        unicodedata.normalize("NFKC", str(user_query)).casefold(),
    )
    window_size = max(1, len(brand_words))
    windows = (
        "".join(query_words[index : index + window_size])
        for index in range(max(1, len(query_words) - window_size + 1))
    )
    return any(
        len(window) >= 4 and SequenceMatcher(None, brand_key, window).ratio() >= 0.82
        for window in windows
    )


def _query_has_brand(query: str, brand: str) -> bool:
    brand_key = _brand_key(brand)
    return bool(brand_key and brand_key in _brand_key(query))


def _dedupe_queries(queries: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for query in queries:
        cleaned = re.sub(r"\s+", " ", str(query or "")).strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


def _infer_grounded_subject(
    product_subject: str,
    products: list[dict[str, Any]],
) -> tuple[str, float, int] | None:
    """Infer a corrected product phrase only when several result titles agree."""

    original_tokens = re.findall(r"[a-z0-9]+", str(product_subject).casefold())
    original_compact = "".join(original_tokens)
    if len(original_compact) < 4 or len(products) < 2:
        return None

    phrase_counts: Counter[str] = Counter()
    max_words = min(3, max(1, len(original_tokens) + 1))
    for product in products[:8]:
        title_tokens = [
            token
            for token in re.findall(
                r"[a-z0-9]+", str(product.get("title") or "").casefold()
            )
            if len(token) >= 3 and token not in _TITLE_SUBJECT_NOISE
        ]
        title_phrases: set[str] = set()
        for size in range(1, max_words + 1):
            for index in range(0, len(title_tokens) - size + 1):
                title_phrases.add(" ".join(title_tokens[index : index + size]))
        phrase_counts.update(title_phrases)

    minimum_support = max(2, ceil(min(len(products), 8) * 0.4))
    candidates: list[tuple[float, float, str, int]] = []
    for phrase, support in phrase_counts.items():
        if support < minimum_support:
            continue
        compact = phrase.replace(" ", "")
        similarity = SequenceMatcher(None, original_compact, compact).ratio()
        if similarity < 0.72:
            continue
        support_ratio = support / min(len(products), 8)
        length_balance = min(len(original_compact), len(compact)) / max(
            len(original_compact), len(compact)
        )
        score = similarity * 0.75 + support_ratio * 0.2 + length_balance * 0.05
        candidates.append((score, similarity, phrase, support))

    if not candidates:
        return None
    score, _similarity, phrase, support = max(candidates)
    return phrase, round(min(score, 0.95), 2), support


def _quoted_brand_query(query: str, brand: str) -> str:
    """Turn an inferred brand into an exact provider phrase without hardcoding it."""

    words = re.findall(r"[a-z0-9]+", str(brand).casefold())
    if not words:
        return str(query)
    pattern = r"(?<!\w)" + r"[^a-z0-9]+".join(map(re.escape, words)) + r"(?!\w)"
    quoted = re.sub(pattern, f'"{brand}"', str(query), count=1, flags=re.IGNORECASE)
    if quoted == str(query):
        quoted = f'"{brand}" {query}'
    return quoted[:120]


def _guard_repaired_query(
    candidate: str,
    interpretation: dict[str, Any],
) -> str | None:
    """Preserve deterministic constraints while accepting an AI typo repair."""

    cleaned = re.sub(r"\s+", " ", str(candidate or "")).strip()
    if not 2 <= len(cleaned) <= 120:
        return None

    required_brand = str(interpretation.get("brand") or "").strip()
    if required_brand and not _query_has_brand(cleaned, required_brand):
        cleaned = f"{required_brand} {cleaned}"

    # Google can return a useful spelling fix while preserving the user's
    # informal budget phrase (for example, "doll in 10000").  Canonicalize
    # only the already-parsed amount so the repaired search expresses the
    # original maximum budget unambiguously.
    price_intent = str(interpretation.get("price_intent") or "NONE")
    price_min = interpretation.get("price_min")
    price_max = interpretation.get("price_max")
    price_target = interpretation.get("price_target")
    if price_intent == "MAXIMUM" and price_max is not None:
        amount = str(int(price_max))
        amount_forms = rf"(?:{re.escape(amount)}|{re.escape(f'{int(price_max):,}')})"
        cleaned = re.sub(
            rf"\b(?:in|at|for)\s+(?:(?:rs\.?|inr)\s*)?{amount_forms}\b",
            f"under {amount}",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            rf"\b(?:price\s*)?<=\s*(?:(?:rs\.?|inr)\s*)?{amount_forms}\b",
            f"under {amount}",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )

    repaired_interpretation = understand_query(cleaned)
    original_category = interpretation.get("category")
    repaired_category = repaired_interpretation.get("category")
    if original_category and repaired_category and original_category != repaired_category:
        return None

    repaired_min = repaired_interpretation.get("price_min")
    repaired_max = repaired_interpretation.get("price_max")
    repaired_target = repaired_interpretation.get("price_target")

    if price_min is not None and repaired_min is not None and int(price_min) != int(repaired_min):
        return None
    if price_max is not None and repaired_max is not None and int(price_max) != int(repaired_max):
        return None
    if (
        price_target is not None
        and repaired_target is not None
        and int(price_target) != int(repaired_target)
    ):
        return None

    if price_intent == "RANGE" and price_min is not None and price_max is not None:
        if repaired_min != price_min or repaired_max != price_max:
            cleaned = f"{cleaned} between {int(price_min)} and {int(price_max)}"
    elif price_intent == "AROUND" and price_target is not None:
        if repaired_target != price_target:
            cleaned = f"{cleaned} around {int(price_target)}"
    elif price_max is not None and repaired_max != price_max:
        cleaned = f"{cleaned} under {int(price_max)}"
    elif price_min is not None and repaired_min != price_min:
        cleaned = f"{cleaned} above {int(price_min)}"

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not 2 <= len(cleaned) <= 120:
        return None
    return _quoted_brand_query(cleaned, required_brand) if required_brand else cleaned


class ShoppingAgent:
    """Run a bounded search-analysis loop and expose every decision stage."""

    def __init__(
        self,
        *,
        search_service: ProductSearchService,
        review_service: ImmersiveReviewService,
        detector: ReviewTrustDetector,
        groq_assistant: GroqShoppingAssistant | None = None,
        review_product_limit: int = 3,
        product_risk_service: ProductRiskService | None = None,
    ):
        self.search_service = search_service
        self.review_service = review_service
        self.detector = detector
        self.groq_assistant = groq_assistant
        self.review_product_limit = max(0, int(review_product_limit))
        self.product_risk_service = product_risk_service

    @staticmethod
    def _step(
        stage: str,
        tool: str,
        status: str,
        message: str,
        **evidence: Any,
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "tool": tool,
            "status": status,
            "message": message,
            "evidence": evidence,
        }

    def run(
        self,
        query: str,
        *,
        limit: int = 5,
        include_links: bool = True,
        include_review_shadow: bool = True,
        use_ai_assistant: bool = False,
    ) -> dict[str, Any]:
        trace: list[dict[str, Any]] = []
        interpretation = understand_query(query)
        if not include_review_shadow:
            interpretation["activated_checks"] = [
                check
                for check in interpretation["activated_checks"]
                if check != "REVIEW_TRUST_SHADOW"
            ]

        trace.append(
            self._step(
                "UNDERSTAND",
                "query_understanding",
                "COMPLETED",
                "Product subject, budget aur preference interpret kiye gaye.",
                product_subject=interpretation.get("product_subject"),
                subject_detection=interpretation.get("subject_detection"),
                confidence=interpretation.get("interpretation_confidence"),
            )
        )

        ai_plan: dict[str, Any] | None = None
        if use_ai_assistant:
            if self.groq_assistant is None:
                ai_plan = {"status": "DISABLED", "reason": "Groq helper unavailable hai."}
            else:
                ai_plan = self.groq_assistant.plan_query(query, interpretation)

            plan_status = ai_plan.get("status")
            trace.append(
                self._step(
                    "AI_PLAN",
                    "groq_query_planner",
                    (
                        "COMPLETED"
                        if plan_status == "GENERATED"
                        else "DEGRADED"
                        if plan_status == "ERROR"
                        else "SKIPPED"
                    ),
                    (
                        "Groq ne query correction ka structured plan return kiya."
                        if plan_status == "GENERATED"
                        else str(ai_plan.get("reason") or "Groq planning skip hui.")
                    ),
                    model=ai_plan.get("model"),
                )
            )

            subject = str(ai_plan.get("product_subject") or "").strip()
            search_query = str(ai_plan.get("search_query") or "").strip()
            ai_brand = str(ai_plan.get("brand") or "").strip()
            confidence = float(ai_plan.get("confidence") or 0)
            deterministic_brand = str(interpretation.get("brand") or "").strip()
            brand_conflict = bool(
                deterministic_brand
                and ai_brand
                and _brand_key(deterministic_brand) != _brand_key(ai_brand)
            )
            grounded_ai_brand = bool(
                not deterministic_brand
                and ai_brand
                and _ai_brand_is_grounded(query, ai_brand)
            )
            planned_min = max(0, int(ai_plan.get("budget_min") or 0))
            planned_max = max(0, int(ai_plan.get("budget_max") or 0))
            deterministic_min = interpretation.get("price_min")
            deterministic_max = interpretation.get("price_max")
            budget_conflict = bool(
                (deterministic_min is not None and planned_min not in {0, int(deterministic_min)})
                or (deterministic_max is not None and planned_max not in {0, int(deterministic_max)})
            )
            generic_subjects = {"gift", "item", "thing", "product", "something"}
            usable_plan = bool(
                plan_status == "GENERATED"
                and not ai_plan.get("needs_clarification")
                and 2 <= len(subject) <= 60
                and 2 <= len(search_query) <= 120
                and confidence >= 0.65
                and subject.casefold() not in generic_subjects
                and not brand_conflict
                and not budget_conflict
            )
            if usable_plan:
                if interpretation.get("price_min") is None and planned_min:
                    interpretation["price_min"] = planned_min
                    interpretation["requirements"].append(
                        {
                            "key": "price",
                            "label": "Minimum price",
                            "operator": ">=",
                            "value": planned_min,
                            "unit": "INR",
                            "mandatory": True,
                            "category_scope": "common",
                            "confidence": round(min(confidence, 0.9), 2),
                            "source_text": str(planned_min),
                        }
                    )
                if interpretation.get("price_max") is None and planned_max:
                    interpretation["price_max"] = planned_max
                    interpretation["budget_max"] = planned_max
                    interpretation["requirements"].append(
                        {
                            "key": "price",
                            "label": "Budget" if not planned_min else "Maximum price",
                            "operator": "<=",
                            "value": planned_max,
                            "unit": "INR",
                            "mandatory": True,
                            "category_scope": "common",
                            "confidence": round(min(confidence, 0.9), 2),
                            "source_text": str(planned_max),
                        }
                    )
                if interpretation.get("price_min") is not None and interpretation.get(
                    "price_max"
                ) is not None:
                    interpretation["price_intent"] = "RANGE"
                elif interpretation.get("price_max") is not None:
                    interpretation["price_intent"] = "MAXIMUM"
                planned_preference = str(
                    ai_plan.get("ranking_preference") or "BALANCED"
                ).upper()
                if (
                    interpretation.get("ranking_preference") == "BALANCED"
                    and planned_preference in {"BALANCED", "QUALITY", "LOWEST_PRICE"}
                ):
                    interpretation["ranking_preference"] = planned_preference

                required_brand = deterministic_brand or (ai_brand if grounded_ai_brand else "")
                if required_brand:
                    interpretation["brand"] = required_brand.upper()
                    if not any(
                        requirement.get("key") == "brand"
                        for requirement in interpretation["requirements"]
                    ):
                        interpretation["requirements"].append(
                            {
                                "key": "brand",
                                "label": "Brand",
                                "operator": "=",
                                "value": required_brand.upper(),
                                "unit": None,
                                "mandatory": True,
                                "category_scope": "common",
                                "confidence": round(min(confidence, 0.9), 2),
                                "source_text": required_brand,
                            }
                        )
                    if not _query_has_brand(search_query, required_brand):
                        search_query = f"{required_brand} {search_query}"[:120]

                budget_max = interpretation.get("budget_max")
                if budget_max and str(int(budget_max)) not in search_query:
                    search_query = f"{search_query} under {int(budget_max)}"[:120]
                original_candidates = list(interpretation.get("search_candidates") or [])
                guarded_candidates = _dedupe_queries([search_query, *original_candidates])
                if required_brand:
                    guarded_candidates = [
                        candidate
                        if _query_has_brand(candidate, required_brand)
                        else f"{required_brand} {candidate}"[:120]
                        for candidate in guarded_candidates
                    ]
                    guarded_candidates = _dedupe_queries(guarded_candidates)

                was_open = interpretation.get("subject_detection") in {"VAGUE", "OPEN"}
                interpretation.update(
                    {
                        "needs_clarification": False,
                        "search_query": guarded_candidates[0],
                        "search_candidates": guarded_candidates,
                        "search_query_used": guarded_candidates[0],
                    }
                )
                if (
                    original_candidates
                    and guarded_candidates[0].casefold()
                    != original_candidates[0].casefold()
                ):
                    interpretation.update(
                        {
                            "query_repaired": True,
                            "corrected_query": guarded_candidates[0],
                            "repair_source": "AI_QUERY_PLANNER",
                        }
                    )
                if was_open:
                    interpretation.update(
                        {
                            "product_subject": subject.casefold(),
                            "subject_detection": "OPEN",
                            "subject_confidence": round(min(confidence, 0.9), 2),
                            "interpretation_confidence": "MEDIUM",
                        }
                    )
                    if "GENERIC_RELEVANCE" not in interpretation["activated_checks"]:
                        interpretation["activated_checks"].append("GENERIC_RELEVANCE")
                    interpretation["assumptions"] = [
                        assumption
                        for assumption in interpretation["assumptions"]
                        if not str(assumption).startswith("Open-category mode")
                    ]
                    interpretation["assumptions"].append(
                        f"Groq planner ne '{subject.casefold()}' product subject identify kiya"
                    )
            elif plan_status == "GENERATED" and (brand_conflict or budget_conflict):
                trace.append(
                    self._step(
                        "GUARD",
                        "constraint_guard",
                        "DEGRADED",
                        "AI correction ne explicit brand ya budget badla; original constraints preserve kiye gaye.",
                        brand_conflict=brand_conflict,
                        budget_conflict=budget_conflict,
                    )
                )
        else:
            trace.append(
                self._step(
                    "AI_PLAN",
                    "groq_query_planner",
                    "SKIPPED",
                    (
                        "Deterministic interpretation sufficient thi."
                        if use_ai_assistant
                        else "AI assistance request mein disable thi."
                    ),
                )
            )

        spelling_method = getattr(self.search_service, "suggest_spelling", None)
        provider_spellcheck_attempted = False

        def apply_provider_spelling() -> str | None:
            """Apply Google's own spelling signal without changing constraints."""

            nonlocal provider_spellcheck_attempted
            provider_spellcheck_attempted = True
            try:
                suggestion = spelling_method(query) if callable(spelling_method) else None
            except SearchProviderError:
                suggestion = None

            corrected = (
                _guard_repaired_query(str(suggestion or ""), interpretation)
                if suggestion
                else None
            )
            # Re-parse Google's corrected sentence and prefer its concise
            # product-only fallback.  This removes conversational filler while
            # the guard below still locks the original budget/brand/category.
            if corrected:
                parsed_suggestion = understand_query(corrected)
                concise_candidates = list(
                    parsed_suggestion.get("search_candidates") or []
                )
                for concise in reversed(concise_candidates):
                    guarded_concise = _guard_repaired_query(concise, interpretation)
                    if guarded_concise:
                        corrected = guarded_concise
                        break
            current_query = str(interpretation.get("search_query") or "")
            if not corrected or corrected.casefold() == current_query.casefold():
                trace.append(
                    self._step(
                        "AI_PLAN",
                        "google_spelling_fix",
                        "DEGRADED",
                        "Google se safe spelling correction available nahi hui.",
                    )
                )
                return None

            corrected_interpretation = understand_query(corrected)
            corrected_subject = str(
                corrected_interpretation.get("product_subject") or ""
            ).strip()
            corrected_detection = str(
                corrected_interpretation.get("subject_detection") or "VAGUE"
            )
            existing_candidates = list(interpretation.get("search_candidates") or [])
            interpretation.update(
                {
                    "search_query": corrected,
                    "search_candidates": _dedupe_queries(
                        [corrected, *existing_candidates]
                    ),
                    "search_query_used": corrected,
                    "query_repaired": True,
                    "corrected_query": corrected,
                    "repair_source": "PROVIDER_SPELLCHECK",
                }
            )
            if corrected_subject and corrected_detection != "VAGUE":
                interpretation.update(
                    {
                        "product_subject": corrected_subject,
                        "subject_detection": corrected_detection,
                        "subject_confidence": max(
                            float(interpretation.get("subject_confidence") or 0),
                            0.9,
                        ),
                        "interpretation_confidence": "MEDIUM",
                        "needs_clarification": False,
                    }
                )
            if (
                not interpretation.get("category")
                and corrected_interpretation.get("category")
            ):
                interpretation.update(
                    {
                        "category": corrected_interpretation.get("category"),
                        "category_detection": corrected_interpretation.get(
                            "category_detection", "FUZZY"
                        ),
                    }
                )
            if "GENERIC_RELEVANCE" not in interpretation["activated_checks"]:
                interpretation["activated_checks"].append("GENERIC_RELEVANCE")
            interpretation["assumptions"].append(
                f"Google spelling signal se query '{corrected}' banayi gayi"
            )
            trace.append(
                self._step(
                    "AI_PLAN",
                    "google_spelling_fix",
                    "COMPLETED",
                    "Google spelling signal ko original constraints ke saath apply kiya gaya.",
                    corrected_query=corrected,
                )
            )
            return corrected

        should_precheck_spelling = bool(
            use_ai_assistant
            and callable(spelling_method)
            and interpretation.get("subject_detection") == "OPEN"
            and ai_plan
            and (
                str(ai_plan.get("status") or "") != "GENERATED"
                or bool(ai_plan.get("needs_clarification"))
            )
        )
        if should_precheck_spelling:
            apply_provider_spelling()

        if interpretation.get("needs_clarification") and interpretation.get(
            "subject_detection"
        ) == "VAGUE":
            trace.append(
                self._step(
                    "GUARD",
                    "query_safety_gate",
                    "NEEDS_CLARIFICATION",
                    "Product type clear nahi hai; provider search intentionally roki gayi.",
                )
            )
            return {
                "status": "NEEDS_CLARIFICATION",
                "clarification_question": (
                    str((ai_plan or {}).get("clarification_question") or "").strip()
                    or "Aap kis type ka product chahte hain? Product name ke saath "
                    "budget ya main preference likhein."
                ),
                "interpreted_query": interpretation,
                "products": [],
                "trace": trace,
                "ai_explanation": None,
            }

        products: list[dict[str, Any]] = []
        attempted_queries: list[str] = []
        provider_errors: list[SearchProviderError] = []
        search_candidates = interpretation.get("search_candidates") or [
            interpretation["search_query"]
        ]
        if interpretation.get("subject_detection") == "OPEN":
            broad_subject = " ".join(
                str(part).strip()
                for part in (
                    interpretation.get("brand"),
                    interpretation.get("product_subject"),
                )
                if str(part or "").strip()
            )
            # Budget is enforced again during analysis.  One final subject-only
            # candidate lets Google use its semantic product index instead of
            # failing because a noisy sentence or budget phrase was too strict.
            search_candidates = _dedupe_queries([*search_candidates, broad_subject])
        required_brand = interpretation.get("brand")
        if required_brand:
            # Google Shopping can interpret e.g. "US POLO" as a generic polo
            # query. The deterministic fallback is the most compact canonical
            # query (brand + category + specs + budget), so try it before the
            # user's noisier wording or an AI-expanded variation. The
            # post-search brand gate still rejects wrong-brand listings.
            canonical_first = list(reversed(search_candidates))
            search_candidates = _dedupe_queries([
                *[
                    _quoted_brand_query(candidate, str(required_brand))
                    for candidate in canonical_first
                ],
                *search_candidates,
            ])
        for index, candidate in enumerate(search_candidates[:3]):
            attempted_queries.append(candidate)
            try:
                candidate_products = self.search_service.search(
                    candidate,
                    category=interpretation.get("category"),
                )
            except SearchProviderError as exc:
                # A provider can reject one expanded query while accepting the
                # compact deterministic fallback. Do not discard the whole user
                # request until every bounded candidate has failed.
                provider_errors.append(exc)
                continue
            products = (
                [
                    product
                    for product in candidate_products
                    if product_matches_brand(product, str(required_brand))
                ]
                if required_brand
                else candidate_products
            )
            interpretation["search_query_used"] = candidate
            interpretation["fallback_used"] = index > 0
            if products:
                break

        repair_plan: dict[str, Any] | None = None
        if (
            not products
            and provider_errors
            and len(provider_errors) == len(attempted_queries)
        ):
            raise provider_errors[-1]

        # If the initial AI plan looked valid but still returned zero products,
        # consult Google's spelling signal once before asking Groq to guess
        # again.  This remains bounded to one extra provider lookup.
        if (
            not products
            and use_ai_assistant
            and callable(spelling_method)
            and not provider_spellcheck_attempted
        ):
            provider_repaired_query = apply_provider_spelling()
            if provider_repaired_query and provider_repaired_query.casefold() not in {
                item.casefold() for item in attempted_queries
            }:
                attempted_queries.append(provider_repaired_query)
                interpretation["fallback_used"] = True
                try:
                    candidate_products = self.search_service.search(
                        provider_repaired_query,
                        category=interpretation.get("category"),
                    )
                except SearchProviderError as exc:
                    provider_errors.append(exc)
                    candidate_products = []
                products = (
                    [
                        product
                        for product in candidate_products
                        if product_matches_brand(product, str(required_brand))
                    ]
                    if required_brand
                    else candidate_products
                )

        repair_method = (
            getattr(self.groq_assistant, "repair_query_after_no_results", None)
            if use_ai_assistant and self.groq_assistant is not None
            else None
        )
        if not products and callable(repair_method):
            repair_plan = repair_method(query, interpretation, attempted_queries)
            repair_status = str(repair_plan.get("status") or "")
            repair_subject = str(repair_plan.get("product_subject") or "").strip()
            repair_brand = str(repair_plan.get("brand") or "").strip()
            repair_confidence = float(repair_plan.get("confidence") or 0)
            brand_conflict = bool(
                required_brand
                and repair_brand
                and _brand_key(required_brand) != _brand_key(repair_brand)
            )
            invented_brand = bool(
                not required_brand
                and repair_brand
                and not _ai_brand_is_grounded(query, repair_brand)
            )
            generic_subjects = {"gift", "item", "product", "something", "thing"}
            repaired_query = None
            if (
                repair_status == "GENERATED"
                and repair_confidence >= 0.65
                and repair_subject.casefold() not in generic_subjects
                and not brand_conflict
                and not invented_brand
            ):
                repaired_query = _guard_repaired_query(
                    str(repair_plan.get("corrected_query") or ""),
                    interpretation,
                )
                if repaired_query and repaired_query.casefold() in {
                    item.casefold() for item in attempted_queries
                }:
                    repaired_query = None

            if repaired_query:
                attempted_queries.append(repaired_query)
                interpretation.update(
                    {
                        "search_query": repaired_query,
                        "search_query_used": repaired_query,
                        "fallback_used": True,
                        "query_repaired": True,
                        "corrected_query": repaired_query,
                        "repair_source": "AI_NO_RESULT_RECOVERY",
                    }
                )
                if (
                    repair_subject
                    and interpretation.get("subject_detection") in {"OPEN", "VAGUE"}
                ):
                    interpretation.update(
                        {
                            "product_subject": repair_subject.casefold(),
                            "subject_detection": "OPEN",
                            "subject_confidence": round(min(repair_confidence, 0.9), 2),
                            "interpretation_confidence": "MEDIUM",
                            "needs_clarification": False,
                        }
                    )
                interpretation["assumptions"].append(
                    f"Zero-result query ko '{repaired_query}' ke roop mein repair kiya gaya"
                )
                try:
                    candidate_products = self.search_service.search(
                        repaired_query,
                        category=interpretation.get("category"),
                    )
                except SearchProviderError as exc:
                    provider_errors.append(exc)
                    candidate_products = []
                products = (
                    [
                        product
                        for product in candidate_products
                        if product_matches_brand(product, str(required_brand))
                    ]
                    if required_brand
                    else candidate_products
                )

            trace.append(
                self._step(
                    "AI_PLAN",
                    "groq_no_result_query_repair",
                    "COMPLETED" if repaired_query else "DEGRADED",
                    (
                        "Zero-result query ko constraints preserve karke repair kiya gaya."
                        if repaired_query
                        else str(
                            repair_plan.get("reason")
                            or "Safe corrected query available nahi hui."
                        )
                    ),
                    model=repair_plan.get("model"),
                    corrected_query=repaired_query,
                    confidence=repair_confidence,
                )
            )

        plan_was_uncertain = bool(
            ai_plan
            and (
                str(ai_plan.get("status") or "") != "GENERATED"
                or bool(ai_plan.get("needs_clarification"))
                or float(ai_plan.get("confidence") or 0) < 0.65
                or not str(ai_plan.get("search_query") or "").strip()
            )
        )
        if (
            products
            and interpretation.get("subject_detection") == "OPEN"
            and not interpretation.get("query_repaired")
            and plan_was_uncertain
        ):
            grounded_subject = _infer_grounded_subject(
                str(interpretation.get("product_subject") or ""),
                products,
            )
            if grounded_subject:
                subject, confidence, support = grounded_subject
                corrected = _guard_repaired_query(subject, interpretation)
                if corrected:
                    interpretation.update(
                        {
                            "product_subject": subject,
                            "subject_confidence": confidence,
                            "interpretation_confidence": "MEDIUM",
                            "needs_clarification": False,
                            "search_query": corrected,
                            "query_repaired": True,
                            "corrected_query": corrected,
                            "repair_source": "RESULT_GROUNDED",
                        }
                    )
                    interpretation["assumptions"].append(
                        f"Provider titles se product subject '{subject}' verify hua"
                    )
                    trace.append(
                        self._step(
                            "AI_PLAN",
                            "result_grounded_intent",
                            "COMPLETED",
                            "Repeated product-title evidence se unclear subject normalize hua.",
                            product_subject=subject,
                            title_support=support,
                            confidence=confidence,
                        )
                    )

        trace.append(
            self._step(
                "SEARCH",
                "product_search",
                "COMPLETED" if products else "NO_RESULTS",
                (
                    f"Provider se {len(products)} candidate listings mili."
                    if products
                    else "Provider se usable product listings nahi mili."
                ),
                attempted_queries=attempted_queries,
                fallback_used=interpretation.get("fallback_used", False),
                candidates_found=len(products),
            )
        )

        if not products:
            clarification_question = None
            if repair_plan and repair_plan.get("needs_clarification"):
                clarification_question = str(
                    repair_plan.get("clarification_question") or ""
                ).strip() or None
            return {
                "status": "NEEDS_CLARIFICATION" if clarification_question else "NO_RESULTS",
                "clarification_question": clarification_question,
                "interpreted_query": interpretation,
                "products": [],
                "trace": trace,
                "ai_explanation": None,
            }

        analyzed = analyze_products(
            products,
            query_understanding=interpretation,
            include_real_links=include_links,
            link_limit=min(3, limit),
        )
        trace.append(
            self._step(
                "ANALYZE",
                "ranking_and_safety",
                "COMPLETED",
                "Relevance, price, quality aur listing safety evaluate ki gayi.",
                candidates_ranked=len(analyzed),
                buy_count=sum(item.get("prediction") == "BUY" for item in analyzed),
                wait_count=sum(item.get("prediction") == "WAIT" for item in analyzed),
                avoid_count=sum(item.get("prediction") == "AVOID" for item in analyzed),
            )
        )

        if include_review_shadow and analyzed:
            analyzed = attach_review_shadow(
                analyzed,
                review_service=self.review_service,
                detector=self.detector,
                product_limit=min(self.review_product_limit, limit),
            )
            if self.product_risk_service is not None:
                analyzed = self.product_risk_service.attach(
                    analyzed, product_limit=min(self.review_product_limit, limit))
            else:
                for item in analyzed:
                    item.pop("_review_evidence", None)
            reviewed = [
                item.get("review_shadow", {})
                for item in analyzed[: self.review_product_limit]
                if item.get("review_shadow")
            ]
            trace.append(
                self._step(
                    "REVIEW",
                    "review_trust_shadow",
                    "COMPLETED",
                    "Available public reviews shadow mode mein analyze kiye gaye.",
                    products_checked=len(reviewed),
                    products_with_reviews=sum(
                        item.get("fetch_status") == "ANALYZED" for item in reviewed
                    ),
                    recommendation_changed=False,
                    product_risk_results=[
                        {"status": item["product_risk_shadow"]["status"],
                         "reason": item["product_risk_shadow"]["reason"]}
                        for item in analyzed if item.get("product_risk_shadow")
                    ],
                )
            )
        else:
            trace.append(
                self._step(
                    "REVIEW",
                    "review_trust_shadow",
                    "SKIPPED",
                    "Review shadow request mein disable tha ya result available nahi tha.",
                )
            )

        ai_explanation: dict[str, Any] | None = None
        if use_ai_assistant and self.groq_assistant is not None:
            ai_explanation = self.groq_assistant.explain_results(
                query,
                interpretation,
                analyzed,
            )
            explanation_status = ai_explanation.get("status")
            trace.append(
                self._step(
                    "EXPLAIN",
                    "groq_result_explainer",
                    (
                        "COMPLETED"
                        if explanation_status == "GENERATED"
                        else "DEGRADED"
                        if explanation_status == "ERROR"
                        else "SKIPPED"
                    ),
                    (
                        "Groq ne evidence-bound Hinglish explanation generate ki."
                        if explanation_status == "GENERATED"
                        else str(
                            ai_explanation.get("reason")
                            or "Groq explanation available nahi hai."
                        )
                    ),
                    model=ai_explanation.get("model"),
                )
            )
        else:
            trace.append(
                self._step(
                    "EXPLAIN",
                    "groq_result_explainer",
                    "SKIPPED",
                    "Groq explanation request mein disable thi.",
                )
            )

        trace.append(
            self._step(
                "FINALIZE",
                "recommendation_policy",
                "COMPLETED",
                "Evidence gates ke baad ranked options finalize kiye gaye.",
                top_recommendation=(analyzed[0].get("prediction") if analyzed else None),
            )
        )
        return {
            "status": "COMPLETED",
            "clarification_question": None,
            "interpreted_query": interpretation,
            "products": analyzed[:limit],
            "trace": trace,
            "ai_explanation": ai_explanation,
        }
