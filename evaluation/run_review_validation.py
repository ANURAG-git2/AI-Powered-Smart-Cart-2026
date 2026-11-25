"""Run the complete Phase 4 review-detector validation suite offline."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ai.review_detector import ReviewTrustDetector
from ml.evaluate_review_policy import evaluate as evaluate_policy
from ml.train_review_model import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = PROJECT_ROOT / "evaluation" / "review_validation_cases.json"
DEFAULT_DATASET = PROJECT_ROOT / "ml" / "data" / "review_training_sample.csv"
DEFAULT_MODEL_METRICS = PROJECT_ROOT / "ml" / "models" / "review_model_metrics.json"
DEFAULT_POLICY_METRICS = PROJECT_ROOT / "ml" / "models" / "review_policy_metrics.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "reports"


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _dataset_integrity(dataset_path: Path) -> dict[str, Any]:
    data = pd.read_csv(dataset_path)
    required = {"asin", "review_text", "review_rating", "label"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    original_rows = len(data)
    data["review_text"] = data["review_text"].fillna("").astype(str)
    data["normalized_text"] = data["review_text"].map(normalize_text)
    short_rows = int((data["normalized_text"].str.len() < 20).sum())
    duplicate_rows = int(data.duplicated(subset="normalized_text").sum())
    data = data[data["normalized_text"].str.len() >= 20]
    data = data.drop_duplicates(subset="normalized_text").reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_indices, test_indices = next(
        splitter.split(data, data["label"], groups=data["asin"])
    )
    train = data.iloc[train_indices]
    test = data.iloc[test_indices]
    overlap = set(train["asin"]).intersection(set(test["asin"]))
    labels = data["label"].value_counts().sort_index().to_dict()

    return {
        "source_rows": int(original_rows),
        "usable_rows": int(len(data)),
        "short_rows_removed": short_rows,
        "duplicate_rows_removed": duplicate_rows,
        "label_counts": {str(key): int(value) for key, value in labels.items()},
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_products": int(train["asin"].nunique()),
        "test_products": int(test["asin"].nunique()),
        "product_overlap_count": len(overlap),
    }


def _evaluate_single_cases(
    detector: ReviewTrustDetector,
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        prediction = detector.analyze_review(case["text"], rating=case.get("rating"))
        passed = prediction["status"] == case["expected_status"]
        results.append(
            {
                "id": case["id"],
                "segment": case["segment"],
                "expected": case["expected_status"],
                "actual": prediction["status"],
                "passed": passed,
                "suspicious_probability": prediction["suspicious_probability"],
                "language": prediction["language"],
                "language_coverage": prediction["language_coverage"],
                "reasons": prediction["reasons"],
            }
        )
    return results


def _evaluate_batch_cases(
    detector: ReviewTrustDetector,
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        analysis = detector.analyze_batch(case["reviews"])
        checks = []
        for field in ("duplicate_ratio", "burst_score", "incentivized_ratio"):
            minimum_key = f"minimum_{field}"
            maximum_key = f"maximum_{field}"
            if minimum_key in case:
                checks.append(analysis[field] >= case[minimum_key])
            if maximum_key in case:
                checks.append(analysis[field] <= case[maximum_key])
        results.append(
            {
                "id": case["id"],
                "segment": case["segment"],
                "passed": bool(checks) and all(checks),
                "duplicate_ratio": analysis["duplicate_ratio"],
                "burst_score": analysis["burst_score"],
                "incentivized_ratio": analysis["incentivized_ratio"],
                "reviews_analyzed": analysis["reviews_analyzed"],
            }
        )
    return results


def build_report(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    cases_path: Path = DEFAULT_CASES,
    model_metrics_path: Path = DEFAULT_MODEL_METRICS,
    policy_metrics_path: Path = DEFAULT_POLICY_METRICS,
) -> dict[str, Any]:
    model_metrics = json.loads(model_metrics_path.read_text(encoding="utf-8"))
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    detector = ReviewTrustDetector()
    single_results = _evaluate_single_cases(detector, cases["single_review_cases"])
    batch_results = _evaluate_batch_cases(detector, cases["batch_cases"])
    challenge_results = single_results + batch_results
    challenge_passes = sum(result["passed"] for result in challenge_results)
    low_coverage_cases = [
        result for result in single_results if result["language_coverage"] == "LOW"
    ]
    low_coverage_safety = all(
        result["actual"] == "UNCERTAIN" for result in low_coverage_cases
    )

    policy_metrics = evaluate_policy(dataset_path)
    policy_metrics_path.write_text(
        json.dumps(policy_metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    integrity = _dataset_integrity(dataset_path)
    challenge_pass_rate = _ratio(challenge_passes, len(challenge_results))

    gates = {
        "non_ann_explainable_model": (
            model_metrics["model_type"] == "TF-IDF + Logistic Regression"
            and model_metrics["ann_used"] is False
        ),
        "no_product_leakage": integrity["product_overlap_count"] == 0,
        "binary_accuracy_at_least_70pct": model_metrics["accuracy"] >= 0.70,
        "suspicious_f1_at_least_72pct": model_metrics["f1_suspicious"] >= 0.72,
        "roc_auc_at_least_78pct": model_metrics["roc_auc"] >= 0.78,
        "typo_f1_at_least_72pct": (
            model_metrics["typo_robustness"]["f1_suspicious"] >= 0.72
        ),
        "suspicious_decision_precision_at_least_78pct": (
            policy_metrics["suspicious"]["precision"] >= 0.78
        ),
        "likely_genuine_decision_precision_at_least_78pct": (
            policy_metrics["likely_genuine"]["precision"] >= 0.78
        ),
        "challenge_pass_rate_at_least_90pct": challenge_pass_rate >= 0.90,
        "unsupported_language_is_never_low_risk": low_coverage_safety,
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 4 Review Detector Validation",
        "mode": "OFFLINE_NO_PROVIDER_CALLS",
        "model_metrics": model_metrics,
        "policy_metrics": policy_metrics,
        "dataset_integrity": integrity,
        "challenge_summary": {
            "cases": len(challenge_results),
            "passed": challenge_passes,
            "failed": len(challenge_results) - challenge_passes,
            "pass_rate": challenge_pass_rate,
            "single_review_cases": len(single_results),
            "batch_cases": len(batch_results),
        },
        "single_case_results": single_results,
        "batch_case_results": batch_results,
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "limitations": [
            "Dataset labels are research proxies, not perfect proof of fake or genuine reviews.",
            "Hindi and Hinglish coverage is limited and low-risk claims are deferred to UNCERTAIN.",
            "Shadow mode does not modify BUY, WAIT, AVOID, or product ranking.",
            "Live review availability depends on the external shopping provider.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    model = report["model_metrics"]
    policy = report["policy_metrics"]
    challenge = report["challenge_summary"]
    integrity = report["dataset_integrity"]
    lines = [
        "# Phase 4 Review Detector Validation",
        "",
        f"Generated: `{report['generated_at']}`  ",
        f"Mode: `{report['mode']}`",
        "",
        "## Outcome",
        "",
        f"- Overall status: **{'PASS' if report['all_quality_gates_passed'] else 'FAIL'}**",
        f"- Selected model: **{model['selected_candidate']}**",
        f"- Binary accuracy: **{model['accuracy']:.2%}**",
        f"- Suspicious F1: **{model['f1_suspicious']:.2%}**",
        f"- ROC-AUC: **{model['roc_auc']:.2%}**",
        f"- Typo-stress F1: **{model['typo_robustness']['f1_suspicious']:.2%}**",
        "",
        "## Conservative Runtime Policy",
        "",
        f"- SUSPICIOUS precision: **{policy['suspicious']['precision']:.2%}** at **{policy['suspicious']['coverage']:.2%}** coverage",
        f"- LIKELY_GENUINE precision: **{policy['likely_genuine']['precision']:.2%}** at **{policy['likely_genuine']['coverage']:.2%}** coverage",
        f"- UNCERTAIN coverage: **{policy['uncertain']['coverage']:.2%}**",
        "",
        "## Dataset Integrity",
        "",
        f"- Usable reviews: **{integrity['usable_rows']}**",
        f"- Training products: **{integrity['train_products']}**",
        f"- Holdout products: **{integrity['test_products']}**",
        f"- Product overlap: **{integrity['product_overlap_count']}**",
        "",
        "## Challenge Suite",
        "",
        f"- Passed: **{challenge['passed']}/{challenge['cases']} ({challenge['pass_rate']:.1%})**",
        f"- Single-review cases: **{challenge['single_review_cases']}**",
        f"- Batch-behaviour cases: **{challenge['batch_cases']}**",
        "",
        "## Quality Gates",
        "",
    ]
    for gate, passed in report["quality_gates"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{gate}`")
    lines.extend(["", "## Failed Challenge Cases", ""])
    failures = [
        result
        for result in report["single_case_results"] + report["batch_case_results"]
        if not result["passed"]
    ]
    if not failures:
        lines.append("- None")
    else:
        for failure in failures:
            lines.append(
                f"- `{failure['id']}` {failure['segment']} — "
                f"expected={failure.get('expected', 'threshold checks')} "
                f"actual={failure.get('actual', 'threshold failure')}"
            )
    lines.extend(["", "## Limitations", ""])
    for limitation in report["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "review_validation_latest.json"
    markdown_path = output_dir / "review_validation_latest.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = build_report(
        dataset_path=args.dataset.resolve(),
        cases_path=args.cases.resolve(),
    )
    json_path, markdown_path = write_report(report, args.output_dir.resolve())
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 1 if args.strict and not report["all_quality_gates_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
