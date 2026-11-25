"""Train the optional network-enriched product manipulation risk model.

This model is intentionally separate from the individual review text model. It
predicts product-level manipulation patterns and requires precomputed review,
reviewer-network, and image-similarity features from the official research
dataset. The live shopping provider does not currently expose all inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


REVIEW_FEATURES = [
    "tfidf_review_body",
    "n_of_reviews",
    "avg_review_rating",
    "avg_days_between_reviews",
    "stdev_days_between_reviews",
    "max_days_between_reviews",
    "min_days_between_reviews",
    "share_helpful_reviews",
    "share_1star",
    "share_5star",
    "share_photo",
    "std_review_len",
]
NETWORK_FEATURES = [
    "pagerank",
    "w_degree",
    "clustering_coef",
    "eigenvector_cent",
]
IMAGE_FEATURES = [
    "min_sim",
    "max_sim",
    "mean_sim",
    "std_sim",
    "min_sim_review",
    "max_sim_review",
    "mean_sim_review",
    "std_sim_review",
    "min_sim_product",
    "max_sim_product",
    "mean_sim_product",
    "std_sim_product",
]
FEATURE_NAMES = REVIEW_FEATURES + NETWORK_FEATURES + IMAGE_FEATURES


def build_model(random_state: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=350,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=random_state,
    )


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
    }


def train(dataset_path: Path, model_path: Path, metrics_path: Path) -> dict:
    data = pd.read_csv(dataset_path).replace([np.inf, -np.inf], np.nan)
    required = {"fake", "product_ID", *FEATURE_NAMES}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing product-model columns: {sorted(missing)}")
    data = data.dropna(subset=["fake", *FEATURE_NAMES]).reset_index(drop=True)
    if data["product_ID"].duplicated().any():
        raise ValueError("Product-level dataset contains duplicate product_ID rows.")

    x = data[FEATURE_NAMES]
    y = data["fake"].astype(int)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []
    for fold, (train_indices, test_indices) in enumerate(splitter.split(x, y), start=1):
        model = build_model(42 + fold)
        model.fit(x.iloc[train_indices], y.iloc[train_indices])
        predictions = model.predict(x.iloc[test_indices])
        probabilities = model.predict_proba(x.iloc[test_indices])[:, 1]
        fold_results.append(
            {
                "fold": fold,
                "test_products": int(len(test_indices)),
                "accuracy": round(
                    float(accuracy_score(y.iloc[test_indices], predictions)), 4
                ),
                "precision": round(
                    float(
                        precision_score(
                            y.iloc[test_indices], predictions, zero_division=0
                        )
                    ),
                    4,
                ),
                "recall": round(
                    float(
                        recall_score(y.iloc[test_indices], predictions, zero_division=0)
                    ),
                    4,
                ),
                "f1": round(
                    float(f1_score(y.iloc[test_indices], predictions, zero_division=0)),
                    4,
                ),
                "roc_auc": round(
                    float(roc_auc_score(y.iloc[test_indices], probabilities)), 4
                ),
            }
        )

    aggregate = {
        metric: _summary([result[metric] for result in fold_results])
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
    }
    quality_gates = {
        "cross_validated_accuracy_at_least_85pct": (
            aggregate["accuracy"]["mean"] >= 0.85
        ),
        "cross_validated_roc_auc_at_least_92pct": (
            aggregate["roc_auc"]["mean"] >= 0.92
        ),
        "all_products_unique": not data["product_ID"].duplicated().any(),
        "network_features_present": set(NETWORK_FEATURES).issubset(x.columns),
    }

    final_model = build_model(42)
    final_model.fit(x, y)
    artifact = {
        "model": final_model,
        "feature_names": FEATURE_NAMES,
        "feature_groups": {
            "review": REVIEW_FEATURES,
            "network": NETWORK_FEATURES,
            "image": IMAGE_FEATURES,
        },
        "feature_defaults": {
            key: float(value) for key, value in x.median(numeric_only=True).items()
        },
        "task": "PRODUCT_MANIPULATION_RISK",
        "model_type": "Scikit-learn HistGradientBoostingClassifier",
        "requires_network_features": True,
    }
    metrics = {
        "task": "PRODUCT_MANIPULATION_RISK",
        "unit_of_prediction": "product",
        "model_type": "Scikit-learn HistGradientBoostingClassifier",
        "ann_used": False,
        "dataset_source": (
            "https://github.com/dadepro/fake_review_detection/tree/master/data"
        ),
        "research_reference": (
            "Detecting Fake Review Buyers Using Network Structure: Direct Evidence "
            "from Amazon (PNAS, 2022)"
        ),
        "dataset_rows": int(len(data)),
        "class_counts": {
            str(key): int(value) for key, value in y.value_counts().sort_index().items()
        },
        "feature_count": len(FEATURE_NAMES),
        "feature_groups": artifact["feature_groups"],
        "cross_validation": {
            "method": "StratifiedKFold",
            "folds": 5,
            "shuffle": True,
            "random_state": 42,
            "fold_results": fold_results,
            "aggregate": aggregate,
        },
        "quality_gates": quality_gates,
        "all_quality_gates_passed": all(quality_gates.values()),
        "deployment_status": "OFFLINE_RESEARCH_ONLY",
        "deployment_blocker": (
            "Live Immersive Product reviews do not currently provide reviewer-network "
            "centrality or image-similarity features required by this model."
        ),
        "limitation": (
            "This predicts product-level manipulation patterns; it does not prove that "
            "an individual review is fake."
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {model_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "ml" / "models" / "product_manipulation_model.joblib",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=project_root
        / "ml"
        / "models"
        / "product_manipulation_metrics.json",
    )
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = train(
        arguments.dataset.resolve(),
        arguments.model.resolve(),
        arguments.metrics.resolve(),
    )
    if arguments.strict and not result["all_quality_gates_passed"]:
        raise SystemExit(1)
