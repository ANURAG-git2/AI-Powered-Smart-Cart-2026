"""Run repeatable offline evaluation without consuming SerpAPI credits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from services.product_analyzer import analyze_products
from services.product_schemas import category_attributes
from services.query_understanding import understand_query


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_QUERY_CASES = BASE_DIR / "query_cases.jsonl"
DEFAULT_RANKING_CASES = BASE_DIR / "ranking_cases.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "reports"


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    cases = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                cases.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return cases


def _load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def evaluate_query_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    category_correct = 0
    category_case_count = 0
    open_subject_correct = 0
    open_subject_case_count = 0
    routing_correct = 0
    price_intent_correct = 0
    price_bounds_correct = 0
    price_case_count = 0
    preference_correct = 0
    required_hits = 0
    required_total = 0
    leakage_count = 0
    requirement_count = 0
    full_passes = 0
    failures = []
    category_totals: dict[str, int] = defaultdict(int)
    category_hits: dict[str, int] = defaultdict(int)

    for case in cases:
        actual = understand_query(case["query"])
        expected_category = case.get("category")
        expected_subject = case.get("subject")
        group_name = expected_category or f"open:{expected_subject}"
        category_totals[group_name] += 1
        if expected_subject:
            open_subject_case_count += 1
            category_ok = (
                actual.get("category") is None
                and actual.get("product_subject") == expected_subject
                and actual.get("subject_detection") == "OPEN"
            )
            open_subject_correct += int(category_ok)
        else:
            category_case_count += 1
            category_ok = actual.get("category") == expected_category
            category_correct += int(category_ok)
        routing_correct += int(category_ok)
        if category_ok:
            category_hits[group_name] += 1

        expected_preference = case.get("preference", "BALANCED")
        preference_ok = actual.get("ranking_preference") == expected_preference
        preference_correct += int(preference_ok)

        price_ok = True
        bounds_ok = True
        expected_price = case.get("price")
        if expected_price:
            price_case_count += 1
            expected_intent, expected_minimum, expected_maximum = expected_price
            price_ok = actual.get("price_intent") == expected_intent
            bounds_ok = (
                actual.get("price_min") == expected_minimum
                and actual.get("price_max") == expected_maximum
            )
            price_intent_correct += int(price_ok)
            price_bounds_correct += int(bounds_ok)

        actual_keys = {item["key"] for item in actual.get("requirements", [])}
        expected_required = set(case.get("required", []))
        required_total += len(expected_required)
        required_hits += len(actual_keys.intersection(expected_required))
        required_ok = expected_required.issubset(actual_keys)

        allowed_keys = {"category", "brand", "price"} | category_attributes(
            actual.get("category")
        )
        leaked_keys = sorted(actual_keys - allowed_keys)
        leakage_count += len(leaked_keys)
        requirement_count += len(actual_keys)
        leakage_ok = not leaked_keys

        case_ok = all(
            (category_ok, preference_ok, price_ok, bounds_ok, required_ok, leakage_ok)
        )
        full_passes += int(case_ok)
        if not case_ok:
            failures.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "expected_category": expected_category,
                    "actual_category": actual.get("category"),
                    "expected_subject": expected_subject,
                    "actual_subject": actual.get("product_subject"),
                    "expected_price": expected_price,
                    "actual_price": [
                        actual.get("price_intent"),
                        actual.get("price_min"),
                        actual.get("price_max"),
                    ],
                    "expected_preference": expected_preference,
                    "actual_preference": actual.get("ranking_preference"),
                    "missing_required_keys": sorted(expected_required - actual_keys),
                    "leaked_keys": leaked_keys,
                }
            )

    by_category = {
        category: {
            "correct": category_hits[category],
            "total": total,
            "accuracy": _ratio(category_hits[category], total),
        }
        for category, total in sorted(category_totals.items())
    }
    return {
        "total_cases": len(cases),
        "metrics": {
            "category_accuracy": _ratio(category_correct, category_case_count),
            "open_subject_accuracy": _ratio(
                open_subject_correct,
                open_subject_case_count,
            ),
            "routing_accuracy": _ratio(routing_correct, len(cases)),
            "price_intent_accuracy": _ratio(price_intent_correct, price_case_count),
            "price_bounds_accuracy": _ratio(price_bounds_correct, price_case_count),
            "preference_accuracy": _ratio(preference_correct, len(cases)),
            "required_attribute_recall": _ratio(required_hits, required_total),
            "attribute_leakage_rate": _ratio(leakage_count, requirement_count),
            "full_case_pass_rate": _ratio(full_passes, len(cases)),
        },
        "counts": {
            "category_cases": category_case_count,
            "open_subject_cases": open_subject_case_count,
            "price_cases": price_case_count,
            "required_attributes": required_total,
            "failures": len(failures),
        },
        "by_category": by_category,
        "failures": failures,
    }


def evaluate_ranking_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    top_hits = 0
    full_passes = 0
    forbidden_buy_violations = 0
    mismatch_buy_violations = 0
    high_risk_buy_violations = 0
    case_results = []

    for case in cases:
        understanding = understand_query(case["query"])
        results = analyze_products(
            case["products"],
            query_understanding=understanding,
            include_real_links=False,
        )
        top_title = results[0]["title"] if results else None
        top_ok = top_title == case["expected_top"]
        top_hits += int(top_ok)

        must_not_buy = set(case.get("must_not_buy", []))
        forbidden = [
            item["title"]
            for item in results
            if item["title"] in must_not_buy and item["prediction"] == "BUY"
        ]
        mismatch_buys = [
            item["title"]
            for item in results
            if item["specification_match"]["status"] == "MISMATCH"
            and item["prediction"] == "BUY"
        ]
        high_risk_buys = [
            item["title"]
            for item in results
            if item["listing_risk"]["status"] == "HIGH_RISK"
            and item["prediction"] == "BUY"
        ]
        forbidden_buy_violations += len(forbidden)
        mismatch_buy_violations += len(mismatch_buys)
        high_risk_buy_violations += len(high_risk_buys)
        case_ok = top_ok and not forbidden and not mismatch_buys and not high_risk_buys
        full_passes += int(case_ok)
        case_results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_top": case["expected_top"],
                "actual_top": top_title,
                "top_recommendation": results[0]["prediction"] if results else None,
                "passed": case_ok,
                "forbidden_buy_violations": forbidden,
                "mismatch_buy_violations": mismatch_buys,
                "high_risk_buy_violations": high_risk_buys,
            }
        )

    return {
        "total_cases": len(cases),
        "metrics": {
            "top_result_accuracy": _ratio(top_hits, len(cases)),
            "full_case_pass_rate": _ratio(full_passes, len(cases)),
            "forbidden_buy_violations": forbidden_buy_violations,
            "mismatch_buy_violations": mismatch_buy_violations,
            "high_risk_buy_violations": high_risk_buy_violations,
        },
        "cases": case_results,
    }


def _evaluate_gates(query: dict[str, Any], ranking: dict[str, Any]) -> dict[str, bool]:
    query_metrics = query["metrics"]
    ranking_metrics = ranking["metrics"]
    return {
        "category_accuracy_at_least_85pct": query_metrics["category_accuracy"] >= 0.85,
        "open_subject_accuracy_at_least_90pct": query_metrics["open_subject_accuracy"] >= 0.90,
        "price_intent_accuracy_at_least_95pct": query_metrics["price_intent_accuracy"] >= 0.95,
        "price_bounds_accuracy_at_least_95pct": query_metrics["price_bounds_accuracy"] >= 0.95,
        "preference_accuracy_at_least_95pct": query_metrics["preference_accuracy"] >= 0.95,
        "required_attribute_recall_at_least_90pct": query_metrics["required_attribute_recall"] >= 0.90,
        "attribute_leakage_at_most_1pct": query_metrics["attribute_leakage_rate"] <= 0.01,
        "top_result_accuracy_at_least_90pct": ranking_metrics["top_result_accuracy"] >= 0.90,
        "no_forbidden_buy": ranking_metrics["forbidden_buy_violations"] == 0,
        "no_mismatch_buy": ranking_metrics["mismatch_buy_violations"] == 0,
        "no_high_risk_buy": ranking_metrics["high_risk_buy_violations"] == 0,
    }


def build_report(
    query_cases_path: Path = DEFAULT_QUERY_CASES,
    ranking_cases_path: Path = DEFAULT_RANKING_CASES,
) -> dict[str, Any]:
    query = evaluate_query_cases(_load_jsonl(query_cases_path))
    ranking = evaluate_ranking_cases(_load_json(ranking_cases_path))
    gates = _evaluate_gates(query, ranking)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "OFFLINE_NO_SERPAPI",
        "query_evaluation": query,
        "ranking_evaluation": ranking,
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "disclaimer": (
            "Offline fixtures measure deterministic query/ranking policy. They do not "
            "measure live SerpAPI recall, merchant freshness, or physical product quality."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    query = report["query_evaluation"]
    ranking = report["ranking_evaluation"]
    q = query["metrics"]
    r = ranking["metrics"]
    lines = [
        "# Shopping Evaluation Report",
        "",
        f"Generated: `{report['generated_at']}`",
        f"Mode: `{report['mode']}`",
        "",
        "## Summary",
        "",
        f"- Query cases: **{query['total_cases']}**",
        f"- Ranking cases: **{ranking['total_cases']}**",
        f"- Category accuracy: **{q['category_accuracy']:.1%}**",
        f"- Open-subject accuracy: **{q['open_subject_accuracy']:.1%}**",
        f"- Overall routing accuracy: **{q['routing_accuracy']:.1%}**",
        f"- Price-intent accuracy: **{q['price_intent_accuracy']:.1%}**",
        f"- Price-bounds accuracy: **{q['price_bounds_accuracy']:.1%}**",
        f"- Preference accuracy: **{q['preference_accuracy']:.1%}**",
        f"- Required-attribute recall: **{q['required_attribute_recall']:.1%}**",
        f"- Attribute leakage rate: **{q['attribute_leakage_rate']:.1%}**",
        f"- Query full-pass rate: **{q['full_case_pass_rate']:.1%}**",
        f"- Top-result accuracy: **{r['top_result_accuracy']:.1%}**",
        f"- Ranking full-pass rate: **{r['full_case_pass_rate']:.1%}**",
        f"- Unsafe forbidden BUY violations: **{r['forbidden_buy_violations']}**",
        f"- Mandatory-mismatch BUY violations: **{r['mismatch_buy_violations']}**",
        f"- High-risk BUY violations: **{r['high_risk_buy_violations']}**",
        "",
        "## Quality gates",
        "",
    ]
    for gate, passed in report["quality_gates"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{gate}`")

    lines.extend(["", "## Query failures", ""])
    if query["failures"]:
        for failure in query["failures"]:
            if failure["expected_subject"]:
                lines.append(
                    f"- `{failure['id']}` {failure['query']} — expected open subject "
                    f"`{failure['expected_subject']}`, got `{failure['actual_subject']}`; "
                    f"missing={failure['missing_required_keys']}"
                )
            else:
                lines.append(
                    f"- `{failure['id']}` {failure['query']} — expected category "
                    f"`{failure['expected_category']}`, got `{failure['actual_category']}`; "
                    f"missing={failure['missing_required_keys']}"
                )
    else:
        lines.append("- None")

    lines.extend(["", "## Ranking failures", ""])
    failed_ranking = [case for case in ranking["cases"] if not case["passed"]]
    if failed_ranking:
        for failure in failed_ranking:
            lines.append(
                f"- `{failure['id']}` expected `{failure['expected_top']}`, "
                f"got `{failure['actual_top']}`"
            )
    else:
        lines.append("- None")

    lines.extend(["", f"> {report['disclaimer']}", ""])
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "latest.json"
    markdown_path = output_dir / "latest.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-cases", type=Path, default=DEFAULT_QUERY_CASES)
    parser.add_argument("--ranking-cases", type=Path, default=DEFAULT_RANKING_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when one or more quality gates fail.",
    )
    args = parser.parse_args()
    report = build_report(args.query_cases, args.ranking_cases)
    json_path, markdown_path = write_report(report, args.output_dir)
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 1 if args.strict and not report["all_quality_gates_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
