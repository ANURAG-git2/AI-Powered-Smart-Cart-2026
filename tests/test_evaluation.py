from evaluation.run_shopping_evaluation import (
    DEFAULT_QUERY_CASES,
    DEFAULT_RANKING_CASES,
    _load_json,
    _load_jsonl,
    build_report,
)


def test_evaluation_dataset_has_declared_coverage():
    query_cases = _load_jsonl(DEFAULT_QUERY_CASES)
    ranking_cases = _load_json(DEFAULT_RANKING_CASES)

    assert len(query_cases) == 100
    assert len(ranking_cases) >= 20
    assert {case["category"] for case in query_cases} >= {
        "laptop",
        "phone",
        "television",
        "headphones",
        "pants",
        "tshirt",
        "shoes",
    }


def test_offline_evaluation_enforces_safety_without_provider_calls():
    report = build_report()
    query_metrics = report["query_evaluation"]["metrics"]
    ranking_metrics = report["ranking_evaluation"]["metrics"]

    assert report["mode"] == "OFFLINE_NO_SERPAPI"
    assert query_metrics["category_accuracy"] >= 0.90
    assert query_metrics["open_subject_accuracy"] == 1
    assert query_metrics["routing_accuracy"] == 1
    assert query_metrics["attribute_leakage_rate"] == 0
    assert ranking_metrics["top_result_accuracy"] >= 0.90
    assert ranking_metrics["forbidden_buy_violations"] == 0
    assert ranking_metrics["mismatch_buy_violations"] == 0
    assert ranking_metrics["high_risk_buy_violations"] == 0
