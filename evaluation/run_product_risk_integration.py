"""Verify the product-level research model and its safe shadow integration."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ai.product_manipulation_detector import ProductManipulationDetector
from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA
from database.database import ShoppingDatabase
from scripts.import_product_risk_features import import_bundles, research_bundles
from services.product_risk import ProductRiskService


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    PROJECT_ROOT / ".codex_tmp" / "phase4_research" / "fake_review_detection_reference"
    / "data" / "product_level_data_with_img_feats.csv.gz"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "reports"


def build_report(dataset: Path, sample_size: int = 10) -> dict[str, Any]:
    if not dataset.is_file():
        raise FileNotFoundError(f"Research dataset not found: {dataset}")
    bundles = research_bundles(dataset, sample_size)
    detector = ProductManipulationDetector()
    with TemporaryDirectory(prefix="product-risk-eval-") as directory:
        database_path = Path(directory) / "evaluation.db"
        with ShoppingDatabase(database_path) as database:
            imported = import_bundles(bundles, database)
            service = ProductRiskService(detector)
            scored = []
            live_blocks = []
            for bundle in bundles:
                result = service.analyze("research", bundle["product_id"], database=database)
                database.save_product_risk_event(result)
                scored.append(result)
                live_blocks.append(
                    service.analyze(
                        "research", bundle["product_id"], database=database, live_only=True
                    )
                )
            missing = service.analyze("serpapi", "not-collected", database=database, live_only=True)
            database.save_product_risk_event(missing)
            events = database.get_product_risk_events(sample_size + 1)

    probabilities = [item["risk_probability"] for item in scored]
    gates = {
        "model_loaded": bool(detector.model_version),
        "feature_contract_is_exactly_28": len(FEATURE_NAMES) == 28,
        "all_research_rows_imported": imported == sample_size,
        "all_research_rows_scored": all(value is not None for value in probabilities),
        "all_probabilities_are_bounded": all(0 <= value <= 100 for value in probabilities),
        "research_evidence_cannot_activate_live_search": all(
            item["reason"] == "RESEARCH_EVIDENCE_NOT_LIVE" for item in live_blocks
        ),
        "missing_live_evidence_is_explicit": (
            missing["reason"] == "COMPATIBLE_FEATURES_NOT_COLLECTED"
            and missing["risk_probability"] is None
        ),
        "ranking_is_never_changed": all(item["ranking_affected"] is False for item in scored),
        "audit_events_persisted": len(events) == sample_size + 1,
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "OFFLINE_INTEGRATION_SMOKE",
        "heldout_accuracy_evaluation": False,
        "dataset": str(dataset),
        "sample_size": sample_size,
        "model_version": detector.model_version,
        "feature_schema": FEATURE_SCHEMA,
        "feature_count": len(FEATURE_NAMES),
        "status_counts": dict(Counter(item["status"] for item in scored)),
        "minimum_risk_probability": min(probabilities),
        "maximum_risk_probability": max(probabilities),
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "limitations": [
            "This smoke run uses research rows and does not re-estimate accuracy.",
            "The reported 85.97% accuracy belongs to the saved five-fold research evaluation.",
            "Live SerpAPI products remain UNAVAILABLE until the same 28 features are collected.",
            "The model is a manipulation-pattern risk signal, not proof of a fake review.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Product Risk Model Integration Report", "",
        f"Generated: `{report['generated_at']}`  ",
        f"Mode: `{report['mode']}`", "", "## Outcome", "",
        f"- Integration status: **{'PASS' if report['all_quality_gates_passed'] else 'FAIL'}**",
        f"- Model version: `{report['model_version']}`",
        f"- Research rows exercised: **{report['sample_size']}**",
        f"- Risk range in smoke sample: **{report['minimum_risk_probability']:.2f}% to {report['maximum_risk_probability']:.2f}%**",
        "", "## Quality gates", "",
    ]
    lines.extend(
        f"- {'PASS' if passed else 'FAIL'} — `{name}`"
        for name, passed in report["quality_gates"].items()
    )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.sample_size <= 500:
        parser.error("--sample-size must be between 1 and 500")
    report = build_report(args.dataset, args.sample_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "product_risk_integration_latest.json"
    markdown_path = args.output_dir / "product_risk_integration_latest.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 1 if args.strict and not report["all_quality_gates_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
