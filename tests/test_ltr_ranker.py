import json
import sqlite3

import pytest

from database.database import ShoppingDatabase
from ml.train_ranker import extract_feedback_rows, train_from_records


def test_extract_feedback_rows_reads_only_labeled_records_and_breakdown(tmp_path):
    db_path = tmp_path / "feedback.db"
    with ShoppingDatabase(db_path) as db:
        id1 = db.save_search(
            product_name="phone under 30000",
            store="Amazon",
            price=24999,
            rating=4.5,
            reviews=500,
            delivery="Tomorrow",
            deal_score=82.5,
            ai_prediction="BUY",
            review_trust_score=78.0,
            value_breakdown={
                "price": 24.0,
                "rating": 28.0,
                "review_volume": 12.0,
                "delivery": 5.0,
                "store_trust": 10.0,
                "data_confidence": 5.0,
                "bayesian_rating": 4.45,
                "data_completeness": 1.0,
                "risk_penalty": 0.0,
            },
        )
        id2 = db.save_search(
            product_name="laptop under 60000",
            store="Unknown",
            price=55000,
            rating=3.2,
            reviews=10,
            delivery="5 days",
            deal_score=41.0,
            ai_prediction="WAIT",
        )
        db.save_search(
            product_name="shoes under 3000",
            store="Myntra",
            price=1999,
            rating=4.3,
            reviews=200,
            delivery="2 days",
            deal_score=74.0,
            ai_prediction="BUY",
        )
        db.update_history_feedback(id1, feedback="HELPFUL")
        db.update_history_feedback(id2, feedback="INCORRECT")

    rows = extract_feedback_rows(db_path)

    assert len(rows) == 2
    assert rows[0]["label"] == 1
    assert rows[0]["comp_price"] == 24.0
    assert rows[1]["label"] == 0
    assert rows[1]["comp_price"] is None


def test_train_ranker_reports_insufficient_data_without_crashing(tmp_path):
    model_path = tmp_path / "ltr.joblib"
    metrics_path = tmp_path / "ltr_metrics.json"
    report = train_from_records(
        [{"query_group": "phone", "label": 1, "deal_score": 80}],
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert report["status"] == "INSUFFICIENT_DATA"
    assert not model_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["labeled_rows"] == 1


def test_train_ranker_trains_grouped_pipeline_when_ready(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    pytest.importorskip("joblib")

    records = []
    for q_idx in range(6):
        query = f"query {q_idx}"
        for item_idx in range(4):
            helpful = item_idx < 2
            records.append(
                {
                    "query_group": query,
                    "label": 1 if helpful else 0,
                    "deal_score": 82.0 if helpful else 40.0,
                    "price": 1500.0 if helpful else 2900.0,
                    "rating": 4.6 if helpful else 3.4,
                    "reviews": 400.0 if helpful else 12.0,
                    "review_trust_score": 80.0 if helpful else 45.0,
                    "comp_price": 25.0 if helpful else 10.0,
                    "comp_rating": 30.0 if helpful else 12.0,
                    "comp_review_volume": 12.0 if helpful else 4.0,
                    "comp_delivery": 5.0,
                    "comp_store_trust": 10.0 if helpful else 3.0,
                    "comp_data_confidence": 5.0,
                    "bayesian_rating": 4.5 if helpful else 3.8,
                    "data_completeness": 1.0,
                    "risk_penalty": 0.0 if helpful else 20.0,
                }
            )

    model_path = tmp_path / "ltr.joblib"
    metrics_path = tmp_path / "ltr_metrics.json"
    report = train_from_records(
        records,
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert report["status"] == "TRAINED"
    assert report["grouped_holdout"]["accuracy"] >= 0.8
    assert model_path.is_file()
