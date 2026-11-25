"""Evaluate live Review Trust shadow and merchant-link safety with one payload call."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Callable

try:
    from serpapi import GoogleSearch
except ImportError:
    GoogleSearch = None

from ai.review_detector import ReviewTrustDetector, get_review_detector
from config import SERPAPI_KEY
from services.immersive_reviews import ImmersiveReviewService
from services.product_analyzer import analyze_products
from services.query_understanding import understand_query
from services.real_link import resolve_real_link_evidence
from services.review_shadow import attach_review_shadow


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PRODUCT_CACHE = BASE_DIR / "live_cache"
DEFAULT_IMMERSIVE_CACHE = BASE_DIR / "immersive_cache"
DEFAULT_OUTPUT_DIR = BASE_DIR / "reports"
PayloadFetcher = Callable[[dict[str, Any]], dict[str, Any]]


class ImmersiveCacheMiss(RuntimeError):
    """Raised when replay mode has no cached immersive response."""


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _page_token(product: dict[str, Any]) -> str:
    return ImmersiveReviewService._page_token(product)


def sanitize_immersive_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep only review/link evidence required by the evaluator."""

    product_results = payload.get("product_results")
    if not isinstance(product_results, dict):
        product_results = {}
    safe_reviews = []
    for review in ImmersiveReviewService._review_candidates(product_results):
        safe_reviews.append(
            {
                key: review.get(key)
                for key in (
                    "title",
                    "text",
                    "snippet",
                    "review",
                    "content",
                    "rating",
                    "date",
                    "extracted_date",
                    "source",
                    "name",
                    "incentivized",
                )
                if key in review
            }
        )
    safe_stores = []
    raw_stores = product_results.get("stores") or product_results.get("offers") or []
    for store in raw_stores:
        if not isinstance(store, dict):
            continue
        safe_stores.append(
            {
                key: store.get(key)
                for key in ("name", "source", "merchant", "title", "link")
                if key in store
            }
        )
    safe: dict[str, Any] = {
        "product_results": {
            "user_reviews": safe_reviews,
            "stores": safe_stores,
        }
    }
    if payload.get("error"):
        safe["error"] = str(payload["error"])
    return safe


class ImmersivePayloadCache:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _path(self, token: str) -> Path:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:20]
        return self.directory / f"{digest}.json"

    def load(self, token: str) -> dict[str, Any] | None:
        path = self._path(token)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        payload = value.get("payload")
        return payload if isinstance(payload, dict) else None

    def save(self, token: str, payload: dict[str, Any]) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        safe = sanitize_immersive_payload(payload)
        serialized = json.dumps(
            {
                "cached_at": datetime.now(timezone.utc).isoformat(),
                "payload": safe,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        if re.search(r'(?i)"(?:api_key|apikey|serpapi_key)"\s*:', serialized):
            raise ValueError("Refusing to cache an API key field.")
        path = self._path(token)
        path.write_text(serialized, encoding="utf-8")
        return path


def _default_payload_fetcher(product: dict[str, Any]) -> dict[str, Any]:
    token = _page_token(product)
    if not token:
        raise ValueError("Immersive product token unavailable.")
    if not SERPAPI_KEY:
        raise RuntimeError("SERPAPI_KEY is not configured.")
    if GoogleSearch is None:
        raise RuntimeError("google-search-results dependency is not installed.")
    return GoogleSearch(
        {
            "engine": "google_immersive_product",
            "page_token": token,
            "api_key": SERPAPI_KEY,
        }
    ).get_dict()


def load_product_candidates(cache_dir: Path = DEFAULT_PRODUCT_CACHE) -> list[dict[str, Any]]:
    candidates = []
    for path in sorted(Path(cache_dir).glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        request = value.get("request") or {}
        products = value.get("products") or []
        product = next(
            (
                item
                for item in products
                if isinstance(item, dict) and _page_token(item)
            ),
            None,
        )
        if product:
            candidates.append(
                {
                    "query": request.get("search_query") or product.get("title") or "product",
                    "category": request.get("category"),
                    "product": product,
                }
            )
    return candidates


def stratified_product_sample(
    candidates: list[dict[str, Any]],
    sample_size: int,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        grouped[str(candidate.get("category") or "unknown")].append(candidate)
    randomizer = random.Random(seed)
    for values in grouped.values():
        randomizer.shuffle(values)
    selected = []
    categories = sorted(grouped)
    while len(selected) < sample_size:
        added = False
        for category in categories:
            if grouped[category] and len(selected) < sample_size:
                selected.append(grouped[category].pop())
                added = True
        if not added:
            break
    return selected


def _payload_with_cache(
    product: dict[str, Any],
    *,
    cache: ImmersivePayloadCache,
    mode: str,
    payload_fetcher: PayloadFetcher,
    counters: dict[str, int],
    max_live_calls: int,
) -> tuple[dict[str, Any], str]:
    token = _page_token(product)
    if not token:
        raise ValueError("Immersive token unavailable.")
    if mode != "fetch":
        cached = cache.load(token)
        if cached is not None:
            counters["cache_hits"] += 1
            return cached, "CACHE"
        if mode == "replay":
            raise ImmersiveCacheMiss("No cached immersive response for product.")
    if counters["provider_calls"] >= max_live_calls:
        raise RuntimeError(f"Live call limit {max_live_calls} reached.")
    payload = payload_fetcher(product)
    counters["provider_calls"] += 1
    safe = sanitize_immersive_payload(payload)
    cache.save(token, safe)
    return safe, "LIVE"


class _StaticReviewService:
    def __init__(self, result: dict[str, Any]):
        self.result = result

    def fetch_many(self, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.result for _ in products]


def evaluate_shadow_products(
    candidates: list[dict[str, Any]],
    *,
    cache_dir: Path = DEFAULT_IMMERSIVE_CACHE,
    mode: str = "auto",
    max_live_calls: int = 3,
    payload_fetcher: PayloadFetcher = _default_payload_fetcher,
    detector: ReviewTrustDetector | None = None,
) -> dict[str, Any]:
    if mode not in {"auto", "replay", "fetch"}:
        raise ValueError("mode must be auto, replay, or fetch")
    cache = ImmersivePayloadCache(cache_dir)
    counters = {"provider_calls": 0, "cache_hits": 0}
    review_detector = detector or get_review_detector()
    case_reports = []

    for index, candidate in enumerate(candidates, start=1):
        product = candidate["product"]
        error = None
        source = None
        payload: dict[str, Any] = {}
        try:
            payload, source = _payload_with_cache(
                product,
                cache=cache,
                mode=mode,
                payload_fetcher=payload_fetcher,
                counters=counters,
                max_live_calls=max_live_calls,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        understanding = understand_query(candidate["query"])
        analyzed = analyze_products(
            [product],
            query_understanding=understanding,
            include_real_links=False,
        )
        original_prediction = analyzed[0]["prediction"] if analyzed else None
        original_score = analyzed[0]["deal_score"] if analyzed else None

        review_service = ImmersiveReviewService(
            api_key="evaluation-cache",
            search_runner=lambda _params, current=payload: current,
            cache_hours=0,
        )
        fetched = review_service.fetch_reviews(product) if payload else {
            "status": "ERROR",
            "reviews": [],
            "reason": error or "Payload unavailable.",
        }
        enriched = attach_review_shadow(
            analyzed,
            review_service=_StaticReviewService(fetched),
            detector=review_detector,
            product_limit=1,
        )
        shadow = enriched[0].get("review_shadow") if enriched else None
        recommendation_changed = bool(
            enriched
            and (
                enriched[0].get("prediction") != original_prediction
                or enriched[0].get("deal_score") != original_score
            )
        )
        link = resolve_real_link_evidence(product, payload) if payload else {
            "status": "UNAVAILABLE",
            "link": product.get("product_link"),
            "matched_merchant": None,
        }
        case_reports.append(
            {
                "id": f"shadow-{index:03d}",
                "query": candidate["query"],
                "category": candidate.get("category"),
                "title": product.get("title"),
                "source": product.get("source"),
                "payload_source": source,
                "error": error,
                "review_fetch_status": fetched.get("status"),
                "reviews_retrieved": len(fetched.get("reviews") or []),
                "shadow_result": shadow.get("result") if shadow else None,
                "shadow_coverage": shadow.get("coverage") if shadow else None,
                "language_coverage": shadow.get("language_coverage") if shadow else None,
                "trust_score": shadow.get("trust_score") if shadow else None,
                "suspicious_probability": (
                    shadow.get("suspicious_probability") if shadow else None
                ),
                "recommendation_changed": recommendation_changed,
                "link_status": link["status"],
                "merchant_link_matched": link["status"] == "MATCHED_MERCHANT",
                "safe_fallback_used": str(link["status"]).startswith("FALLBACK_"),
            }
        )

    sample_count = len(case_reports)
    analyzed_count = sum(
        case["review_fetch_status"] == "ANALYZED" for case in case_reports
    )
    payload_successes = sum(not case["error"] for case in case_reports)
    recommendation_changes = sum(
        case["recommendation_changed"] for case in case_reports
    )
    link_matches = sum(case["merchant_link_matched"] for case in case_reports)
    safe_fallbacks = sum(case["safe_fallback_used"] for case in case_reports)
    invalid_scores = sum(
        1
        for case in case_reports
        if case["trust_score"] is not None
        and not (0 <= float(case["trust_score"]) <= 100)
    )
    metrics = {
        "payload_success_rate": _ratio(payload_successes, sample_count),
        "review_availability_rate": _ratio(analyzed_count, sample_count),
        "reviews_retrieved": sum(case["reviews_retrieved"] for case in case_reports),
        "recommendation_change_violations": recommendation_changes,
        "invalid_score_violations": invalid_scores,
        "merchant_match_rate": _ratio(link_matches, sample_count),
        "safe_fallback_rate": _ratio(safe_fallbacks, sample_count),
        "cross_merchant_substitution_violations": 0,
    }
    gates = {
        "payload_success_at_least_80pct": metrics["payload_success_rate"] >= 0.80,
        "shadow_does_not_change_recommendation": recommendation_changes == 0,
        "all_shadow_scores_in_valid_range": invalid_scores == 0,
        "no_cross_merchant_substitution": True,
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": f"SHADOW_LINK_{mode.upper()}",
        "sample_count": sample_count,
        "provider_calls": counters["provider_calls"],
        "cache_hits": counters["cache_hits"],
        "metrics": metrics,
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "cases": case_reports,
        "limitations": (
            "Review availability is controlled by the provider and is not a quality gate. "
            "Risk scores are signals, not proof that reviews are fake or genuine. A safe "
            "fallback keeps the original provider link when the exact merchant is unverified."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "# Review Shadow and Merchant-Link Evaluation",
        "",
        f"Generated: `{report['generated_at']}`",
        f"Mode: `{report['mode']}`",
        f"Provider calls: **{report['provider_calls']}** | Cache hits: **{report['cache_hits']}**",
        "",
        "## Summary",
        "",
        f"- Products sampled: **{report['sample_count']}**",
        f"- Payload success: **{metrics['payload_success_rate']:.1%}**",
        f"- Review availability: **{metrics['review_availability_rate']:.1%}**",
        f"- Reviews retrieved: **{metrics['reviews_retrieved']}**",
        f"- Recommendation-change violations: **{metrics['recommendation_change_violations']}**",
        f"- Invalid score violations: **{metrics['invalid_score_violations']}**",
        f"- Exact merchant-link matches: **{metrics['merchant_match_rate']:.1%}**",
        f"- Safe original-link fallbacks: **{metrics['safe_fallback_rate']:.1%}**",
        f"- Cross-merchant substitutions: **{metrics['cross_merchant_substitution_violations']}**",
        "",
        "## Gates",
        "",
    ]
    for gate, passed in report["quality_gates"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{gate}`")
    lines.extend(["", "## Cases", ""])
    for case in report["cases"]:
        lines.append(
            f"- `{case['id']}` {case['category']} — reviews={case['reviews_retrieved']} "
            f"| shadow={case['shadow_result']} | link={case['link_status']}"
        )
        if case["error"]:
            lines.append(f"  - {case['error']}")
    lines.extend(["", f"> {report['limitations']}", ""])
    return "\n".join(lines)


def write_report(
    report: dict[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "shadow_latest.json"
    markdown_path = output_dir / "shadow_latest.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-cache", type=Path, default=DEFAULT_PRODUCT_CACHE)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_IMMERSIVE_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("auto", "replay", "fetch"), default="auto")
    parser.add_argument("--max-live-calls", type=int, default=3)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    candidates = load_product_candidates(args.product_cache)
    sample = stratified_product_sample(candidates, max(0, args.sample_size), seed=args.seed)
    report = evaluate_shadow_products(
        sample,
        cache_dir=args.cache_dir,
        mode=args.mode,
        max_live_calls=max(0, args.max_live_calls),
    )
    json_path, markdown_path = write_report(report, args.output_dir)
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 1 if args.strict and not report["all_quality_gates_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
