import json
from pathlib import Path

import joblib

from ai.product_manipulation_detector import ProductManipulationDetector


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "ml" / "models" / "product_manipulation_model.joblib"
METRICS_PATH = ROOT / "ml" / "models" / "product_manipulation_metrics.json"
RESEARCH_REPORT_PATH = (
    ROOT / "evaluation" / "reports" / "accuracy_85_research.json"
)


def test_network_enriched_product_model_meets_research_accuracy_gate():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    assert metrics["unit_of_prediction"] == "product"
    assert metrics["ann_used"] is False
    assert metrics["cross_validation"]["aggregate"]["accuracy"]["mean"] >= 0.85
    assert metrics["cross_validation"]["aggregate"]["roc_auc"]["mean"] >= 0.92
    assert metrics["all_quality_gates_passed"] is True
    assert metrics["deployment_status"] == "OFFLINE_RESEARCH_ONLY"


def test_product_model_refuses_to_invent_missing_network_features():
    result = ProductManipulationDetector(MODEL_PATH).analyze(
        {"avg_review_rating": 4.7}
    )

    assert result["status"] == "UNAVAILABLE"
    assert result["risk_probability"] is None
    assert "clustering_coef" in result["missing_features"]


def test_product_model_returns_bounded_risk_with_complete_feature_vector():
    artifact = joblib.load(MODEL_PATH)
    result = ProductManipulationDetector(MODEL_PATH).analyze(
        artifact["feature_defaults"]
    )

    assert result["status"] in {
        "LOW_RISK_PRODUCT_PATTERN",
        "UNCERTAIN",
        "SUSPICIOUS_PRODUCT_PATTERN",
    }
    assert 0 <= result["risk_probability"] <= 100
    assert result["missing_features"] == []


def test_accuracy_research_does_not_confuse_review_and_product_tasks():
    report = json.loads(RESEARCH_REPORT_PATH.read_text(encoding="utf-8"))

    assert report["conclusion"]["individual_review_text_85pct_supported"] is False
    assert report["conclusion"]["product_level_enriched_85pct_supported"] is True
    assert report["conclusion"]["live_activation_supported"] is False
    assert report["validated_scikit_learn_model"]["mean_accuracy"] >= 0.85
    assert report["rejected_leakage_result"][
        "random_row_split_product_id_accuracy_range"
    ][0] > 0.95
