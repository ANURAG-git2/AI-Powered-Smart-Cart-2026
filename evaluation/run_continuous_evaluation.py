"""Run the permanent batch evaluation loop for the shopping assistant."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluation.query_matrix import generate_query_matrix, stratified_live_sample
from evaluation.run_live_shopping_evaluation import (
    DEFAULT_CACHE_DIR,
    _load_cases as load_live_cases,
    evaluate_live_cases,
)
from evaluation.run_shopping_evaluation import (
    DEFAULT_RANKING_CASES,
    _load_json,
    evaluate_query_cases,
    evaluate_ranking_cases,
)
from evaluation.run_shadow_evaluation import (
    DEFAULT_IMMERSIVE_CACHE,
    evaluate_shadow_products,
    load_product_candidates,
    stratified_product_sample,
)


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "reports"


def _offline_gates(query: dict[str, Any], ranking: dict[str, Any]) -> dict[str, bool]:
    q = query["metrics"]
    r = ranking["metrics"]
    return {
        "generated_category_accuracy_at_least_98pct": q["category_accuracy"] >= 0.98,
        "generated_open_subject_accuracy_at_least_98pct": q["open_subject_accuracy"] >= 0.98,
        "generated_price_intent_accuracy_at_least_99pct": q["price_intent_accuracy"] >= 0.99,
        "generated_price_bounds_accuracy_at_least_99pct": q["price_bounds_accuracy"] >= 0.99,
        "generated_preference_accuracy_at_least_99pct": q["preference_accuracy"] >= 0.99,
        "generated_required_attribute_recall_at_least_98pct": q["required_attribute_recall"] >= 0.98,
        "generated_attribute_leakage_at_most_1pct": q["attribute_leakage_rate"] <= 0.01,
        "offline_top_result_accuracy_at_least_90pct": r["top_result_accuracy"] >= 0.90,
        "offline_no_unsafe_buy": (
            r["forbidden_buy_violations"] == 0
            and r["mismatch_buy_violations"] == 0
            and r["high_risk_buy_violations"] == 0
        ),
    }


def _failure_items(
    query: dict[str, Any],
    ranking: dict[str, Any],
    live: dict[str, Any] | None,
    shadow: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    failures = []
    for item in query["failures"]:
        failures.append(
            {
                "component": "QUERY_UNDERSTANDING",
                "severity": "MEDIUM",
                "case_id": item["id"],
                "query": item["query"],
                "detail": (
                    f"expected category={item['expected_category']} actual={item['actual_category']} "
                    f"expected subject={item.get('expected_subject')} actual={item.get('actual_subject')} "
                    f"missing={item['missing_required_keys']} leaked={item['leaked_keys']}"
                ),
            }
        )
    for item in ranking["cases"]:
        if not item["passed"]:
            failures.append(
                {
                    "component": "RANKING_SAFETY",
                    "severity": "HIGH",
                    "case_id": item["id"],
                    "query": item["query"],
                    "detail": f"expected top={item['expected_top']} actual={item['actual_top']}",
                }
            )
    if live:
        for item in live["cases"]:
            if item["error"]:
                failures.append(
                    {
                        "component": "LIVE_PROVIDER",
                        "severity": "HIGH",
                        "case_id": item["id"],
                        "query": item["query"],
                        "detail": item["error"],
                    }
                )
            elif item["precision_at_k"] < 0.80:
                failures.append(
                    {
                        "component": "LIVE_RELEVANCE",
                        "severity": "MEDIUM",
                        "case_id": item["id"],
                        "query": item["query"],
                        "detail": f"precision_at_k={item['precision_at_k']:.1%}",
                    }
                )
            elif item["budget_compliance_at_k"] < 0.70:
                failures.append(
                    {
                        "component": "LIVE_BUDGET",
                        "severity": "MEDIUM",
                        "case_id": item["id"],
                        "query": item["query"],
                        "detail": f"budget_compliance_at_k={item['budget_compliance_at_k']:.1%}",
                    }
                )
        if live["metrics"]["hard_safety_violations"]:
            failures.append(
                {
                    "component": "LIVE_RECOMMENDATION_SAFETY",
                    "severity": "CRITICAL",
                    "case_id": "aggregate",
                    "query": "multiple",
                    "detail": f"hard_safety_violations={live['metrics']['hard_safety_violations']}",
                }
            )
    if shadow:
        for item in shadow["cases"]:
            if item["error"]:
                failures.append(
                    {
                        "component": "REVIEW_SHADOW_PROVIDER",
                        "severity": "MEDIUM",
                        "case_id": item["id"],
                        "query": item["query"],
                        "detail": item["error"],
                    }
                )
        if shadow["metrics"]["recommendation_change_violations"]:
            failures.append(
                {
                    "component": "REVIEW_SHADOW_ISOLATION",
                    "severity": "CRITICAL",
                    "case_id": "aggregate",
                    "query": "multiple",
                    "detail": (
                        "recommendation_change_violations="
                        f"{shadow['metrics']['recommendation_change_violations']}"
                    ),
                }
            )
    return failures


def build_continuous_report(
    *,
    live_sample_size: int = 0,
    live_mode: str = "auto",
    max_live_calls: int = 0,
    live_seed: int = 42,
    live_cases_path: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    shadow_sample_size: int = 0,
    shadow_mode: str = "auto",
    max_shadow_calls: int = 0,
    shadow_seed: int = 42,
    immersive_cache_dir: Path = DEFAULT_IMMERSIVE_CACHE,
) -> dict[str, Any]:
    matrix = generate_query_matrix()
    query = evaluate_query_cases(matrix)
    ranking = evaluate_ranking_cases(_load_json(DEFAULT_RANKING_CASES))
    offline_gates = _offline_gates(query, ranking)

    live = None
    if live_sample_size > 0:
        if live_cases_path:
            live_cases = load_live_cases(live_cases_path)[:live_sample_size]
        else:
            live_cases = stratified_live_sample(matrix, live_sample_size, seed=live_seed)
        live = evaluate_live_cases(
            live_cases,
            cache_dir=cache_dir,
            mode=live_mode,
            max_live_calls=max_live_calls,
        )

    shadow = None
    if shadow_sample_size > 0:
        candidates = load_product_candidates(cache_dir)
        sample = stratified_product_sample(
            candidates,
            shadow_sample_size,
            seed=shadow_seed,
        )
        shadow = evaluate_shadow_products(
            sample,
            cache_dir=immersive_cache_dir,
            mode=shadow_mode,
            max_live_calls=max_shadow_calls,
        )

    failures = _failure_items(query, ranking, live, shadow)
    all_passed = all(offline_gates.values()) and (
        live is None or live["all_quality_gates_passed"]
    ) and (
        shadow is None or shadow["all_quality_gates_passed"]
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "CONTINUOUS_BATCH_EVALUATION",
        "generated_query_cases": len(matrix),
        "query_evaluation": query,
        "ranking_evaluation": ranking,
        "offline_quality_gates": offline_gates,
        "live_evaluation": live,
        "shadow_evaluation": shadow,
        "failure_count": len(failures),
        "failures": failures,
        "all_quality_gates_passed": all_passed,
        "limitations": (
            "Generated cases detect deterministic parser regressions. Live stratified samples "
            "estimate provider behaviour but cannot guarantee every future query, seller, "
            "physical product quality, or review authenticity."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    q = report["query_evaluation"]["metrics"]
    r = report["ranking_evaluation"]["metrics"]
    lines = [
        "# Continuous Shopping Evaluation",
        "",
        f"Generated: `{report['generated_at']}`",
        f"Automatically generated query cases: **{report['generated_query_cases']}**",
        "",
        "## Offline matrix",
        "",
        f"- Category accuracy: **{q['category_accuracy']:.1%}**",
        f"- Open-subject accuracy: **{q['open_subject_accuracy']:.1%}**",
        f"- Overall routing accuracy: **{q['routing_accuracy']:.1%}**",
        f"- Price-intent accuracy: **{q['price_intent_accuracy']:.1%}**",
        f"- Price-bounds accuracy: **{q['price_bounds_accuracy']:.1%}**",
        f"- Preference accuracy: **{q['preference_accuracy']:.1%}**",
        f"- Required-attribute recall: **{q['required_attribute_recall']:.1%}**",
        f"- Attribute leakage: **{q['attribute_leakage_rate']:.1%}**",
        f"- Ranking accuracy: **{r['top_result_accuracy']:.1%}**",
        "",
        "## Gates",
        "",
    ]
    for gate, passed in report["offline_quality_gates"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{gate}`")
    live = report["live_evaluation"]
    if live:
        m = live["metrics"]
        lines.extend(
            [
                "",
                "## Live stratified sample",
                "",
                f"- Cases: **{live['case_count']}**",
                f"- Provider calls: **{live['provider_calls']}** | Cache hits: **{live['cache_hits']}**",
                f"- Coverage: **{m['case_coverage']:.1%}**",
                f"- Precision@{live['top_k']}: **{m['precision_at_k']:.1%}**",
                f"- Budget compliance: **{m['budget_compliance_at_k']:.1%}**",
                f"- Hard safety violations: **{m['hard_safety_violations']}**",
            ]
        )
    shadow = report["shadow_evaluation"]
    if shadow:
        m = shadow["metrics"]
        lines.extend(
            [
                "",
                "## Review shadow and merchant links",
                "",
                f"- Products: **{shadow['sample_count']}**",
                f"- Provider calls: **{shadow['provider_calls']}** | Cache hits: **{shadow['cache_hits']}**",
                f"- Review availability: **{m['review_availability_rate']:.1%}**",
                f"- Reviews retrieved: **{m['reviews_retrieved']}**",
                f"- Recommendation changes: **{m['recommendation_change_violations']}**",
                f"- Merchant matches: **{m['merchant_match_rate']:.1%}**",
                f"- Safe fallbacks: **{m['safe_fallback_rate']:.1%}**",
                f"- Cross-merchant substitutions: **{m['cross_merchant_substitution_violations']}**",
            ]
        )
    lines.extend(["", "## Failure ledger", ""])
    if report["failures"]:
        for failure in report["failures"][:30]:
            lines.append(
                f"- `{failure['component']}` `{failure['case_id']}` — {failure['detail']}"
            )
    else:
        lines.append("- No failures in this run")
    lines.extend(["", f"> {report['limitations']}", ""])
    return "\n".join(lines)


def _fingerprint(failure: dict[str, Any]) -> str:
    stable = json.dumps(failure, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(stable).hexdigest()[:20]


def write_outputs(
    report: dict[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "continuous_latest.json"
    markdown_path = output_dir / "continuous_latest.md"
    ledger_path = output_dir / "failure_ledger.jsonl"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    existing = set()
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            try:
                existing.add(json.loads(line)["fingerprint"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    new_lines = []
    for failure in report["failures"]:
        fingerprint = _fingerprint(failure)
        if fingerprint in existing:
            continue
        new_lines.append(
            json.dumps(
                {
                    "recorded_at": report["generated_at"],
                    "fingerprint": fingerprint,
                    **failure,
                },
                ensure_ascii=False,
            )
        )
    if new_lines:
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(new_lines) + "\n")
    elif not ledger_path.exists():
        ledger_path.write_text("", encoding="utf-8")
    return json_path, markdown_path, ledger_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--live-sample", type=int, default=0)
    parser.add_argument("--live-seed", type=int, default=42)
    parser.add_argument("--live-cases", type=Path)
    parser.add_argument("--live-mode", choices=("auto", "replay", "fetch"), default="auto")
    parser.add_argument("--max-live-calls", type=int, default=0)
    parser.add_argument("--shadow-sample", type=int, default=0)
    parser.add_argument("--shadow-seed", type=int, default=42)
    parser.add_argument("--shadow-mode", choices=("auto", "replay", "fetch"), default="auto")
    parser.add_argument("--max-shadow-calls", type=int, default=0)
    parser.add_argument("--immersive-cache-dir", type=Path, default=DEFAULT_IMMERSIVE_CACHE)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = build_continuous_report(
        live_sample_size=max(0, args.live_sample),
        live_mode=args.live_mode,
        max_live_calls=max(0, args.max_live_calls),
        live_seed=args.live_seed,
        live_cases_path=args.live_cases,
        cache_dir=args.cache_dir,
        shadow_sample_size=max(0, args.shadow_sample),
        shadow_mode=args.shadow_mode,
        max_shadow_calls=max(0, args.max_shadow_calls),
        shadow_seed=args.shadow_seed,
        immersive_cache_dir=args.immersive_cache_dir,
    )
    json_path, markdown_path, ledger_path = write_outputs(report, args.output_dir)
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    print(f"Failure ledger: {ledger_path}")
    return 1 if args.strict and not report["all_quality_gates_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
