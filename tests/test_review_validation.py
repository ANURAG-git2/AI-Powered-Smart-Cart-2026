import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_phase4_review_validation_report_passes_all_quality_gates():
    report = json.loads(
        (ROOT / "evaluation" / "reports" / "review_validation_latest.json").read_text(
            encoding="utf-8"
        )
    )

    assert report["phase"] == "Phase 4 Review Detector Validation"
    assert report["mode"] == "OFFLINE_NO_PROVIDER_CALLS"
    assert report["all_quality_gates_passed"] is True
    assert all(report["quality_gates"].values())
    assert report["dataset_integrity"]["product_overlap_count"] == 0


def test_phase4_challenge_suite_covers_language_typos_and_batch_behaviour():
    report = json.loads(
        (ROOT / "evaluation" / "reports" / "review_validation_latest.json").read_text(
            encoding="utf-8"
        )
    )
    segments = {
        result["segment"]
        for result in report["single_case_results"] + report["batch_case_results"]
    }

    assert report["challenge_summary"]["pass_rate"] == 1.0
    assert {"typo_promotional", "hinglish_balanced", "unsupported_language"} <= segments
    assert {"duplicate_burst", "incentivized", "relative_dates"} <= segments
