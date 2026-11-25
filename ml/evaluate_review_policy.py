"""Reproduce three-way runtime policy metrics on the product-group holdout."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.review_detector import ReviewTrustDetector  # noqa: E402


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def evaluate(dataset_path: Path) -> dict:
    data = pd.read_csv(dataset_path)
    required = {"asin", "review_text", "review_rating", "label"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    data["review_text"] = data["review_text"].fillna("").astype(str)
    data["normalized_text"] = data["review_text"].map(normalize_text)
    data = data[data["normalized_text"].str.len() >= 20]
    data = data.drop_duplicates(subset="normalized_text").reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, test_indices = next(
        splitter.split(data, data["label"], groups=data["asin"])
    )
    holdout = data.iloc[test_indices]
    detector = ReviewTrustDetector()
    classifier_classes = list(detector.pipeline.named_steps["classifier"].classes_)
    suspicious_index = classifier_classes.index(1)
    prepared = []
    normalized_texts = []
    for review in holdout.itertuples(index=False):
        rating = (
            float(review.review_rating)
            if pd.notna(review.review_rating)
            else None
        )
        signals = detector._behaviour_signals(review.review_text, rating)
        prepared.append(signals)
        normalized_texts.append(signals["normalized_text"] or review.review_text)
    model_probabilities = detector.pipeline.predict_proba(normalized_texts)[
        :, suspicious_index
    ]
    statuses = []
    for signals, model_probability in zip(prepared, model_probabilities):
        decision = detector._apply_decision_policy(
            float(model_probability),
            detector._behaviour_risk(signals),
            detector._risk_signal_count(signals),
        )
        status = decision["status"]
        if signals["language_coverage"] == "LOW":
            status = "UNCERTAIN"
        elif signals["language_coverage"] == "MEDIUM" and status == "LIKELY_GENUINE":
            status = "UNCERTAIN"
        statuses.append(status)

    labels = holdout["label"].to_numpy()
    statuses = np.asarray(statuses)
    suspicious = statuses == "SUSPICIOUS"
    likely_genuine = statuses == "LIKELY_GENUINE"
    uncertain = statuses == "UNCERTAIN"

    def ratio(numerator: int, denominator: int) -> float:
        return round(float(numerator / denominator), 4) if denominator else 0.0

    return {
        "holdout_reviews": int(len(holdout)),
        "holdout_products": int(holdout["asin"].nunique()),
        "suspicious": {
            "count": int(suspicious.sum()),
            "coverage": ratio(int(suspicious.sum()), len(holdout)),
            "precision": ratio(int(labels[suspicious].sum()), int(suspicious.sum())),
            "recall": ratio(
                int(np.logical_and(suspicious, labels == 1).sum()),
                int((labels == 1).sum()),
            ),
        },
        "likely_genuine": {
            "count": int(likely_genuine.sum()),
            "coverage": ratio(int(likely_genuine.sum()), len(holdout)),
            "precision": ratio(
                int((labels[likely_genuine] == 0).sum()),
                int(likely_genuine.sum()),
            ),
            "genuine_recall": ratio(
                int(np.logical_and(likely_genuine, labels == 0).sum()),
                int((labels == 0).sum()),
            ),
        },
        "uncertain": {
            "count": int(uncertain.sum()),
            "coverage": ratio(int(uncertain.sum()), len(holdout)),
        },
        "policy_note": (
            "Precision is reported only for decisive three-way outputs; uncertain "
            "reviews are intentionally deferred for more context."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "ml" / "data" / "review_training_sample.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(evaluate(arguments.dataset.resolve()), indent=2))
