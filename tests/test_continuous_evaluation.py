from evaluation.query_matrix import generate_query_matrix, stratified_live_sample
from evaluation.run_continuous_evaluation import build_continuous_report


def test_generated_query_matrix_is_large_unique_and_category_complete():
    cases = generate_query_matrix()
    queries = [case["query"].casefold() for case in cases]
    categories = {case["category"] for case in cases}

    assert len(cases) >= 330
    assert len(queries) == len(set(queries))
    assert categories >= {
        "laptop",
        "phone",
        "tablet",
        "television",
        "headphones",
        "camera",
        "pants",
        "tshirt",
        "shirt",
        "dress",
        "shoes",
        "clothing",
    }


def test_stratified_sample_is_deterministic_and_spans_categories():
    matrix = generate_query_matrix()
    first = stratified_live_sample(matrix, 12, seed=7)
    second = stratified_live_sample(matrix, 12, seed=7)

    assert first == second
    assert len(first) == 12
    routes = {
        case["expected_category"] or f"open:{case['expected_subject']}"
        for case in first
    }
    assert len(routes) == 12


def test_continuous_offline_loop_passes_generated_gates():
    report = build_continuous_report()

    assert report["generated_query_cases"] >= 330
    assert report["query_evaluation"]["metrics"]["open_subject_accuracy"] == 1
    assert report["live_evaluation"] is None
    assert report["shadow_evaluation"] is None
    assert report["all_quality_gates_passed"] is True
    assert report["failure_count"] == 0
