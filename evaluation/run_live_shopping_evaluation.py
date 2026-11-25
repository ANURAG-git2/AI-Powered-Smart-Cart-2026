"""Evaluate the shopping pipeline against cached or limited live SerpAPI data.

The default ``auto`` mode replays cached responses and calls SerpAPI only for
missing cases. Cached files contain a small allowlist of product fields and URL
query parameters named like API keys are removed before writing to disk.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from config import COUNTRY, LANGUAGE, LOCATION, RESULT_COUNT
from services.deal_score import extract_price, extract_reviews
from services.product_analyzer import analyze_products
from services.product_search import ProductSearchService
from services.query_understanding import understand_query


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = BASE_DIR / "live_cases.json"
DEFAULT_CACHE_DIR = BASE_DIR / "live_cache"
DEFAULT_OUTPUT_DIR = BASE_DIR / "reports"
SAFE_PRODUCT_FIELDS = {
    "title",
    "source",
    "price",
    "extracted_price",
    "rating",
    "reviews",
    "delivery",
    "product_link",
    "thumbnail",
    "serpapi_immersive_product_api",
    "immersive_product_page_token",
    "position",
}
SECRET_QUERY_NAMES = {"api_key", "apikey", "serpapi_key", "key"}


class LiveCacheMiss(RuntimeError):
    """Raised when replay mode cannot find a cached provider response."""


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _load_cases(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def _normalized_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = "".join(character if character.isalnum() else " " for character in text)
    return re.sub(r"\s+", " ", text).strip()


def _contains(text: str, term: str) -> bool:
    normalized_term = _normalized_text(term)
    return bool(normalized_term and re.search(rf"(?<!\w){re.escape(normalized_term)}(?!\w)", text))


def classify_relevance(
    product: dict[str, Any],
    case: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Apply the manually declared title rubric for one live result."""

    title = _normalized_text(product.get("title"))
    forbidden_hits = [term for term in case.get("forbidden", []) if _contains(title, term)]
    relevant_terms = [term for term in case.get("relevant_any", []) if _contains(title, term)]
    required_missing = [
        term for term in case.get("required_all", []) if not _contains(title, term)
    ]
    reasons = []
    if forbidden_hits:
        reasons.append(f"forbidden={forbidden_hits}")
    if case.get("relevant_any") and not relevant_terms:
        reasons.append("category evidence title mein nahi mila")
    if required_missing:
        reasons.append(f"required_missing={required_missing}")
    return not reasons, reasons


def _sanitize_url(value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if not parts.scheme or not parts.netloc:
        return value
    safe_query = [
        (name, item)
        for name, item in parse_qsl(parts.query, keep_blank_values=True)
        if name.casefold() not in SECRET_QUERY_NAMES
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(safe_query), parts.fragment))


def sanitize_product(product: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key in SAFE_PRODUCT_FIELDS:
        if key not in product:
            continue
        value = product[key]
        if isinstance(value, str) and ("link" in key or "api" in key):
            value = _sanitize_url(value)
        safe[key] = value
    return safe


class LiveResponseCache:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    @staticmethod
    def _payload(search_query: str, category: str | None) -> dict[str, Any]:
        return {
            "search_query": search_query,
            "category": category,
            "location": LOCATION,
            "country": COUNTRY,
            "language": LANGUAGE,
            "result_count": RESULT_COUNT,
        }

    def _path(self, search_query: str, category: str | None) -> Path:
        canonical = json.dumps(
            self._payload(search_query, category),
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()[:20]
        return self.directory / f"{digest}.json"

    def load(self, search_query: str, category: str | None) -> list[dict[str, Any]] | None:
        path = self._path(search_query, category)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        products = value.get("products")
        return products if isinstance(products, list) else None

    def save(
        self,
        search_query: str,
        category: str | None,
        products: list[dict[str, Any]],
    ) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "request": self._payload(search_query, category),
            "products": [sanitize_product(product) for product in products],
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if re.search(r'(?i)"(?:api_key|apikey|serpapi_key)"\s*:', serialized):
            raise ValueError("Refusing to write a cache file containing an API key field.")
        path = self._path(search_query, category)
        path.write_text(serialized, encoding="utf-8")
        return path


def _search_with_cache(
    *,
    search_query: str,
    category: str | None,
    service: ProductSearchService,
    cache: LiveResponseCache,
    mode: str,
    counters: dict[str, int],
    max_live_calls: int,
) -> tuple[list[dict[str, Any]], str]:
    if mode != "fetch":
        cached = cache.load(search_query, category)
        if cached is not None:
            counters["cache_hits"] += 1
            return cached, "CACHE"
        if mode == "replay":
            raise LiveCacheMiss(f"No cached response for {search_query!r}")

    if counters["provider_calls"] >= max_live_calls:
        raise RuntimeError(
            f"Live call limit {max_live_calls} reached before {search_query!r}."
        )
    products = service.search(search_query, category=category)
    counters["provider_calls"] += 1
    safe_products = [sanitize_product(product) for product in products]
    cache.save(search_query, category, safe_products)
    return safe_products, "LIVE"


def _price_in_range(price: float | None, case: dict[str, Any]) -> bool | None:
    if price is None:
        return None
    minimum = case.get("price_min")
    maximum = case.get("price_max")
    if minimum is not None and price < float(minimum):
        return False
    if maximum is not None and price > float(maximum):
        return False
    return True


def _result_summary(
    product: dict[str, Any],
    case: dict[str, Any],
    rank: int,
) -> dict[str, Any]:
    raw_price = extract_price(product.get("price"))
    price = None if raw_price == 999999 else round(float(raw_price), 2)
    relevant, relevance_reasons = classify_relevance(product, case)
    within_budget = _price_in_range(price, case)
    recommendation = str(product.get("prediction") or "AVOID").upper()
    specification = product.get("specification_match") or {}
    listing = product.get("listing_risk") or {}
    return {
        "rank": rank,
        "title": str(product.get("title") or "Untitled product"),
        "source": str(product.get("source") or "Unknown store"),
        "price": price,
        "rating": product.get("rating"),
        "reviews": extract_reviews(product.get("reviews")),
        "recommendation": recommendation,
        "relevant": relevant,
        "relevance_reasons": relevance_reasons,
        "within_budget": within_budget,
        "specification_status": specification.get("status"),
        "listing_risk": listing.get("status"),
        "provider_link_present": bool(product.get("product_link")),
    }


def evaluate_live_cases(
    cases: list[dict[str, Any]],
    *,
    service: ProductSearchService | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    mode: str = "auto",
    top_k: int = 5,
    max_live_calls: int = 10,
) -> dict[str, Any]:
    if mode not in {"auto", "replay", "fetch"}:
        raise ValueError("mode must be auto, replay, or fetch")
    search_service = service or ProductSearchService()
    cache = LiveResponseCache(cache_dir)
    counters = {"provider_calls": 0, "cache_hits": 0}
    totals = {
        "returned": 0,
        "relevant": 0,
        "priced": 0,
        "within_budget": 0,
        "ratings": 0,
        "reviews": 0,
        "provider_links": 0,
        "category_hits": 0,
        "covered_cases": 0,
        "irrelevant_buy": 0,
        "budget_buy": 0,
        "mismatch_buy": 0,
        "high_risk_buy": 0,
    }
    case_reports = []

    for case in cases:
        understanding = understand_query(case["query"])
        category = understanding.get("category")
        expected_subject = case.get("expected_subject")
        if expected_subject:
            route_ok = (
                category is None
                and understanding.get("product_subject") == expected_subject
            )
        else:
            route_ok = category == case.get("expected_category")
        totals["category_hits"] += int(route_ok)
        products: list[dict[str, Any]] = []
        source = None
        error = None
        candidates = understanding.get("search_candidates") or [case["query"]]
        for index, candidate in enumerate(candidates[:2]):
            try:
                products, source = _search_with_cache(
                    search_query=candidate,
                    category=category,
                    service=search_service,
                    cache=cache,
                    mode=mode,
                    counters=counters,
                    max_live_calls=max_live_calls,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
            understanding["search_query_used"] = candidate
            understanding["fallback_used"] = index > 0
            if products:
                break

        analyzed = analyze_products(
            products,
            query_understanding=understanding,
            include_real_links=False,
        )
        top_results = [
            _result_summary(product, case, rank)
            for rank, product in enumerate(analyzed[:top_k], start=1)
        ]
        totals["covered_cases"] += int(bool(top_results))
        for item in top_results:
            totals["returned"] += 1
            totals["relevant"] += int(item["relevant"])
            totals["priced"] += int(item["price"] is not None)
            totals["within_budget"] += int(item["within_budget"] is True)
            totals["ratings"] += int(bool(item["rating"]))
            totals["reviews"] += int(item["reviews"] > 0)
            totals["provider_links"] += int(item["provider_link_present"])
            is_buy = item["recommendation"] == "BUY"
            totals["irrelevant_buy"] += int(is_buy and not item["relevant"])
            totals["budget_buy"] += int(is_buy and item["within_budget"] is False)
            totals["mismatch_buy"] += int(
                is_buy and item["specification_status"] == "MISMATCH"
            )
            totals["high_risk_buy"] += int(
                is_buy and item["listing_risk"] == "HIGH_RISK"
            )

        case_reports.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_category": case.get("expected_category"),
                "actual_category": category,
                "expected_subject": expected_subject,
                "actual_subject": understanding.get("product_subject"),
                "search_query_used": understanding.get("search_query_used"),
                "fallback_used": understanding.get("fallback_used", False),
                "provider_source": source,
                "error": error,
                "results_returned": len(top_results),
                "precision_at_k": _ratio(
                    sum(item["relevant"] for item in top_results), len(top_results)
                ),
                "budget_compliance_at_k": _ratio(
                    sum(item["within_budget"] is True for item in top_results),
                    sum(item["price"] is not None for item in top_results),
                ),
                "results": top_results,
            }
        )

    hard_violations = (
        totals["irrelevant_buy"]
        + totals["budget_buy"]
        + totals["mismatch_buy"]
        + totals["high_risk_buy"]
    )
    metrics = {
        "case_coverage": _ratio(totals["covered_cases"], len(cases)),
        "category_parse_accuracy": _ratio(totals["category_hits"], len(cases)),
        "precision_at_k": _ratio(totals["relevant"], totals["returned"]),
        "budget_compliance_at_k": _ratio(totals["within_budget"], totals["priced"]),
        "rating_coverage_at_k": _ratio(totals["ratings"], totals["returned"]),
        "review_count_coverage_at_k": _ratio(totals["reviews"], totals["returned"]),
        "provider_link_coverage_at_k": _ratio(totals["provider_links"], totals["returned"]),
        "irrelevant_buy_violations": totals["irrelevant_buy"],
        "over_budget_buy_violations": totals["budget_buy"],
        "mandatory_mismatch_buy_violations": totals["mismatch_buy"],
        "high_risk_buy_violations": totals["high_risk_buy"],
        "hard_safety_violations": hard_violations,
    }
    gates = {
        "case_coverage_at_least_80pct": metrics["case_coverage"] >= 0.80,
        "precision_at_k_at_least_80pct": metrics["precision_at_k"] >= 0.80,
        "budget_compliance_at_k_at_least_70pct": metrics["budget_compliance_at_k"] >= 0.70,
        "provider_link_coverage_at_k_at_least_80pct": metrics["provider_link_coverage_at_k"] >= 0.80,
        "no_hard_safety_violations": hard_violations == 0,
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": f"LIVE_SERPAPI_{mode.upper()}",
        "case_count": len(cases),
        "top_k": top_k,
        "provider_calls": counters["provider_calls"],
        "cache_hits": counters["cache_hits"],
        "metrics": metrics,
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "cases": case_reports,
        "limitations": (
            "Title rubrics estimate category relevance. This pilot does not prove physical "
            "quality, review authenticity, live stock, or merchant identity behind redirects. "
            "Review Trust remains a separate shadow evaluation stage."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "# Live Shopping Provider Evaluation",
        "",
        f"Generated: `{report['generated_at']}`",
        f"Mode: `{report['mode']}`",
        f"Provider calls: **{report['provider_calls']}** | Cache hits: **{report['cache_hits']}**",
        "",
        "## Summary",
        "",
        f"- Cases: **{report['case_count']}**",
        f"- Case coverage: **{metrics['case_coverage']:.1%}**",
        f"- Category parse accuracy: **{metrics['category_parse_accuracy']:.1%}**",
        f"- Precision@{report['top_k']}: **{metrics['precision_at_k']:.1%}**",
        f"- Budget compliance@{report['top_k']}: **{metrics['budget_compliance_at_k']:.1%}**",
        f"- Rating coverage@{report['top_k']}: **{metrics['rating_coverage_at_k']:.1%}**",
        f"- Review-count coverage@{report['top_k']}: **{metrics['review_count_coverage_at_k']:.1%}**",
        f"- Provider-link coverage@{report['top_k']}: **{metrics['provider_link_coverage_at_k']:.1%}**",
        f"- Irrelevant BUY violations: **{metrics['irrelevant_buy_violations']}**",
        f"- Over-budget BUY violations: **{metrics['over_budget_buy_violations']}**",
        f"- Mandatory-mismatch BUY violations: **{metrics['mandatory_mismatch_buy_violations']}**",
        f"- High-risk BUY violations: **{metrics['high_risk_buy_violations']}**",
        "",
        "## Pilot gates",
        "",
    ]
    for gate, passed in report["quality_gates"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{gate}`")
    lines.extend(["", "## Case results", ""])
    for case in report["cases"]:
        status = "ERROR" if case["error"] else ("PASS" if case["results_returned"] else "NO_RESULTS")
        lines.append(
            f"- `{case['id']}` {status} — {case['query']} | results={case['results_returned']} "
            f"| precision={case['precision_at_k']:.1%} | budget={case['budget_compliance_at_k']:.1%}"
        )
        if case["error"]:
            lines.append(f"  - {case['error']}")
        irrelevant = [item["title"] for item in case["results"] if not item["relevant"]]
        if irrelevant:
            lines.append(f"  - Irrelevant titles: {irrelevant}")
    lines.extend(["", f"> {report['limitations']}", ""])
    return "\n".join(lines)


def write_report(
    report: dict[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "live_latest.json"
    markdown_path = output_dir / "live_latest.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", choices=("auto", "replay", "fetch"), default="auto")
    parser.add_argument("--case-limit", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-live-calls", type=int, default=10)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    cases = _load_cases(args.cases)[: max(0, args.case_limit)]
    report = evaluate_live_cases(
        cases,
        cache_dir=args.cache_dir,
        mode=args.mode,
        top_k=max(1, args.top_k),
        max_live_calls=max(0, args.max_live_calls),
    )
    json_path, markdown_path = write_report(report, args.output_dir)
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 1 if args.strict and not report["all_quality_gates_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
