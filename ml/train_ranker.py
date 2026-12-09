"""Train a query-grouped Learning-to-Rank calibrator from explicit user feedback.

Reads labeled rows (HELPFUL vs NOT_HELPFUL/INCORRECT) from SQLite search_history,
extracts Deal Score V2 components and review trust signals, and evaluates with a
query-grouped split so the same search query never leaks across train and test.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATABASE_NAME  # noqa: E402


FEATURE_NAMES = [
    "deal_score",
    "price",
    "rating",
    "reviews",
    "review_trust_score",
    "comp_price",
    "comp_rating",
    "comp_review_volume",
    "comp_delivery",
    "comp_store_trust",
    "comp_data_confidence",
    "bayesian_rating",
    "data_completeness",
    "risk_penalty",
]


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed


def extract_feedback_rows(db_path: Path) -> list[dict[str, Any]]:
    """Load feedback-labeled search_history rows into clean feature dictionaries."""

    if not db_path.exists():
        return []

    conn = sqlite3.connect(str(db_path))
    try:
        columns = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(search_history)")
        }
        if not columns:
            return []
        breakdown_col = (
            "value_breakdown_json" if "value_breakdown_json" in columns else "NULL"
        )
        rows = conn.execute(
            f"""
            SELECT
                COALESCE(NULLIF(TRIM(query_text), ''), product_name, '') AS query_group,
                deal_score,
                price,
                rating,
                reviews,
                review_trust_score,
                {breakdown_col} AS value_breakdown_json,
                user_feedback
            FROM search_history
            WHERE user_feedback IN ('HELPFUL', 'NOT_HELPFUL', 'INCORRECT')
            """
        ).fetchall()
    finally:
        conn.close()

    records: list[dict[str, Any]] = []
    for (
        query_group,
        deal_score,
        price,
        rating,
        reviews,
        review_trust_score,
        breakdown_raw,
        feedback,
    ) in rows:
        breakdown: dict[str, Any] = {}
        if isinstance(breakdown_raw, str) and breakdown_raw.strip():
            try:
                parsed = json.loads(breakdown_raw)
                if isinstance(parsed, dict):
                    breakdown = parsed
            except json.JSONDecodeError:
                breakdown = {}

        records.append(
            {
                "query_group": str(query_group).strip().casefold() or "unknown",
                "label": 1 if feedback == "HELPFUL" else 0,
                "deal_score": _safe_float(deal_score),
                "price": _safe_float(price),
                "rating": _safe_float(rating),
                "reviews": _safe_float(reviews),
                "review_trust_score": _safe_float(review_trust_score),
                "comp_price": _safe_float(breakdown.get("price")),
                "comp_rating": _safe_float(breakdown.get("rating")),
                "comp_review_volume": _safe_float(breakdown.get("review_volume")),
                "comp_delivery": _safe_float(breakdown.get("delivery")),
                "comp_store_trust": _safe_float(breakdown.get("store_trust")),
                "comp_data_confidence": _safe_float(breakdown.get("data_confidence")),
                "bayesian_rating": _safe_float(breakdown.get("bayesian_rating")),
                "data_completeness": _safe_float(breakdown.get("data_completeness")),
                "risk_penalty": _safe_float(breakdown.get("risk_penalty")),
            }
        )
    return records


def train_from_records(
    records: list[dict[str, Any]],
    *,
    model_path: Path,
    metrics_path: Path,
    min_rows: int = 20,
    min_queries: int = 3,
) -> dict[str, Any]:
    """Train and persist the LTR calibrator when enough grouped feedback exists."""

    unique_queries = len({row["query_group"] for row in records})
    positives = sum(row["label"] == 1 for row in records)
    negatives = sum(row["label"] == 0 for row in records)

    if (
        len(records) < min_rows
        or unique_queries < min_queries
        or positives == 0
        or negatives == 0
    ):
        report = {
            "status": "INSUFFICIENT_DATA",
            "labeled_rows": len(records),
            "unique_queries": unique_queries,
            "class_counts": {"0": negatives, "1": positives},
            "required_min_rows": min_rows,
            "required_min_queries": min_queries,
            "note": (
                "Collect more HELPFUL / NOT_HELPFUL / INCORRECT feedback across "
                "multiple queries in the UI before calibrating the ranker."
            ),
        }
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    import joblib
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    frame = pd.DataFrame(records)
    x = frame[FEATURE_NAMES]
    y = frame["label"].astype(int)
    groups = frame["query_group"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=1_000,
                    random_state=42,
                ),
            ),
        ]
    )

    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        pipeline.fit(x, y)
        eval_metrics = {
            "note": "Grouped split lacked both classes; fit on full dataset only."
        }
    else:
        pipeline.fit(x.iloc[train_idx], y_train)
        preds = pipeline.predict(x.iloc[test_idx])
        probs = pipeline.predict_proba(x.iloc[test_idx])[:, 1]
        eval_metrics = {
            "test_rows": int(len(test_idx)),
            "test_queries": int(groups.iloc[test_idx].nunique()),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }
        pipeline.fit(x, y)

    coefficients = dict(
        zip(
            FEATURE_NAMES,
            [round(float(w), 4) for w in pipeline.named_steps["classifier"].coef_[0]],
        )
    )
    artifact = {
        "model": pipeline,
        "feature_names": FEATURE_NAMES,
        "task": "LTR_RECOMMENDATION_CALIBRATION",
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    report = {
        "status": "TRAINED",
        "model_type": "SimpleImputer + StandardScaler + LogisticRegression",
        "labeled_rows": int(len(frame)),
        "unique_queries": int(unique_queries),
        "class_counts": {"0": negatives, "1": positives},
        "grouped_holdout": eval_metrics,
        "feature_weights": coefficients,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(DATABASE_NAME))
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "ml" / "models" / "ltr_ranker.joblib",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=PROJECT_ROOT / "ml" / "models" / "ltr_ranker_metrics.json",
    )
    parser.add_argument("--min-rows", type=int, default=20)
    parser.add_argument("--min-queries", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = extract_feedback_rows(args.db.resolve())
    report = train_from_records(
        records,
        model_path=args.model.resolve(),
        metrics_path=args.metrics.resolve(),
        min_rows=max(4, args.min_rows),
        min_queries=max(2, args.min_queries),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
