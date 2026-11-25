"""Train and evaluate the non-ANN review text risk classifier."""

import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def add_deterministic_typo_noise(value: str, row_number: int) -> str:
    """Create a repeatable typo slice without changing the training labels.

    This is an evaluation stress test, not synthetic training data.  It swaps
    two internal characters in some longer words so candidate selection also
    measures resilience to ordinary typing mistakes.
    """

    parts = re.split(r"(\W+)", str(value))
    changed = False
    for index, part in enumerate(parts):
        if not part.isalpha() or len(part) < 5:
            continue
        if (row_number + index) % 5 != 0:
            continue
        middle = max(1, min(len(part) - 2, len(part) // 2))
        letters = list(part)
        letters[middle], letters[middle + 1] = letters[middle + 1], letters[middle]
        parts[index] = "".join(letters)
        changed = True
    if not changed:
        for index, part in enumerate(parts):
            if part.isalpha() and len(part) >= 5:
                letters = list(part)
                letters[1], letters[2] = letters[2], letters[1]
                parts[index] = "".join(letters)
                break
    return "".join(parts)


def build_pipeline(candidate_name: str) -> Pipeline:
    if candidate_name in {
        "word_full_c05",
        "word_full_c1",
        "word_full_c2",
        "word_full_13_c1",
        "word_full_13_c2",
    }:
        uses_trigrams = candidate_name.startswith("word_full_13")
        features = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 3) if uses_trigrams else (1, 2),
            min_df=2,
            max_df=0.98,
            max_features=70_000 if uses_trigrams else 35_000,
            sublinear_tf=True,
        )
        feature_step = "tfidf"
        regularization = {
            "word_full_c05": 0.5,
            "word_full_c1": 1.0,
            "word_full_c2": 2.0,
            "word_full_13_c1": 1.0,
            "word_full_13_c2": 2.0,
        }[candidate_name]
    elif candidate_name == "word_stopwords_c1":
        features = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=35_000,
            sublinear_tf=True,
        )
        feature_step = "tfidf"
        regularization = 1.0
    elif candidate_name in {
        "word_char_c1",
        "word_char_c2",
        "word_full_char_c1",
    }:
        features = FeatureUnion(
            transformer_list=[
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        stop_words=(
                            None if candidate_name == "word_full_char_c1" else "english"
                        ),
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.98,
                        max_features=30_000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=3,
                        max_features=40_000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        feature_step = "features"
        regularization = 2.0 if candidate_name == "word_char_c2" else 1.0
    else:
        raise ValueError(f"Unknown model candidate: {candidate_name}")

    return Pipeline(
        steps=[
            (feature_step, features),
            (
                "classifier",
                LogisticRegression(
                    C=regularization,
                    max_iter=1_000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_candidate(pipeline: Pipeline, data: pd.DataFrame) -> dict:
    predictions = pipeline.predict(data["review_text"])
    probabilities = pipeline.predict_proba(data["review_text"])[:, 1]
    precision, recall, f1, _ = precision_recall_fscore_support(
        data["label"],
        predictions,
        average="binary",
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(data["label"], predictions)), 4),
        "precision_suspicious": round(float(precision), 4),
        "recall_suspicious": round(float(recall), 4),
        "f1_suspicious": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(data["label"], probabilities)), 4),
    }


def train(dataset_path: Path, model_path: Path, metrics_path: Path) -> dict:
    baseline_metrics = None
    if metrics_path.exists():
        try:
            previous = json.loads(metrics_path.read_text(encoding="utf-8"))
            baseline_metrics = {
                "model_type": previous.get("model_type"),
                "dataset_rows": previous.get("dataset_rows_after_deduplication"),
                "accuracy": previous.get("accuracy"),
                "f1_suspicious": previous.get("f1_suspicious"),
                "roc_auc": previous.get("roc_auc"),
            }
        except (OSError, json.JSONDecodeError):
            baseline_metrics = None

    data = pd.read_csv(dataset_path)
    required = {"asin", "review_text", "label"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    data["review_text"] = data["review_text"].fillna("").astype(str)
    data["normalized_text"] = data["review_text"].map(normalize_text)
    data = data[data["normalized_text"].str.len() >= 20]
    data = data.drop_duplicates(subset="normalized_text").reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_indices, test_indices = next(
        splitter.split(data, data["label"], groups=data["asin"])
    )
    train_data = data.iloc[train_indices]
    test_data = data.iloc[test_indices]

    inner_splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=43)
    inner_train_indices, validation_indices = next(
        inner_splitter.split(
            train_data,
            train_data["label"],
            groups=train_data["asin"],
        )
    )
    inner_train = train_data.iloc[inner_train_indices]
    validation_data = train_data.iloc[validation_indices]

    candidate_names = [
        "word_full_c05",
        "word_full_c1",
        "word_full_c2",
        "word_full_13_c1",
        "word_full_13_c2",
        "word_stopwords_c1",
        "word_char_c1",
        "word_full_char_c1",
    ]
    validation_results = {}
    noisy_validation = validation_data.copy()
    noisy_validation["review_text"] = [
        add_deterministic_typo_noise(text, row_number)
        for row_number, text in enumerate(noisy_validation["review_text"])
    ]
    for candidate_name in candidate_names:
        candidate = build_pipeline(candidate_name)
        candidate.fit(inner_train["review_text"], inner_train["label"])
        clean_metrics = evaluate_candidate(
            candidate,
            validation_data,
        )
        typo_metrics = evaluate_candidate(candidate, noisy_validation)
        clean_metrics["typo_accuracy"] = typo_metrics["accuracy"]
        clean_metrics["typo_f1_suspicious"] = typo_metrics["f1_suspicious"]
        clean_metrics["typo_roc_auc"] = typo_metrics["roc_auc"]
        clean_metrics["selection_score"] = round(
            clean_metrics["f1_suspicious"] * 0.70
            + typo_metrics["f1_suspicious"] * 0.30,
            4,
        )
        validation_results[candidate_name] = clean_metrics

    selected_candidate = max(
        candidate_names,
        key=lambda name: (
            validation_results[name]["selection_score"],
            validation_results[name]["f1_suspicious"],
            validation_results[name]["roc_auc"],
        ),
    )

    pipeline = build_pipeline(selected_candidate)

    pipeline.fit(train_data["review_text"], train_data["label"])
    predictions = pipeline.predict(test_data["review_text"])
    probabilities = pipeline.predict_proba(test_data["review_text"])[:, 1]
    noisy_test_data = test_data.copy()
    noisy_test_data["review_text"] = [
        add_deterministic_typo_noise(text, row_number)
        for row_number, text in enumerate(noisy_test_data["review_text"])
    ]
    typo_test_metrics = evaluate_candidate(pipeline, noisy_test_data)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_data["label"],
        predictions,
        average="binary",
        zero_division=0,
    )

    metrics = {
        "model_type": "TF-IDF + Logistic Regression",
        "ann_used": False,
        "selected_candidate": selected_candidate,
        "candidate_validation_metrics": validation_results,
        "baseline_before_retraining": baseline_metrics,
        "dataset_rows_after_deduplication": int(len(data)),
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "train_products": int(train_data["asin"].nunique()),
        "test_products": int(test_data["asin"].nunique()),
        "accuracy": round(float(accuracy_score(test_data["label"], predictions)), 4),
        "precision_suspicious": round(float(precision), 4),
        "recall_suspicious": round(float(recall), 4),
        "f1_suspicious": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(test_data["label"], probabilities)), 4),
        "typo_robustness": typo_test_metrics,
        "confusion_matrix": confusion_matrix(test_data["label"], predictions).tolist(),
        "classification_report": classification_report(
            test_data["label"],
            predictions,
            target_names=["likely_genuine", "suspicious"],
            output_dict=True,
            zero_division=0,
        ),
        "decision_policy": {
            "likely_genuine_max": 0.35,
            "text_led_weights": {"text": 0.8, "behaviour": 0.2},
            "behaviour_led_weights": {"text": 0.35, "behaviour": 0.65},
            "corroborated_suspicious_min": 0.65,
            "text_only_suspicious_min": 0.8,
            "strong_behaviour_min": 0.75,
            "strong_behaviour_combined_min": 0.55,
            "policy_note": (
                "Borderline text-model scores require supporting behaviour "
                "evidence; otherwise the result remains uncertain."
            ),
        },
        "evaluation_policy": (
            "Candidate selected on a product-group validation split; final metrics "
            "reported once on a separate product-group holdout split."
        ),
        "limitation": (
            "The score estimates similarity to labeled examples; it does not "
            "prove that an individual review is fake."
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {model_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=project_root / "ml" / "data" / "review_training_sample.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "ml" / "models" / "review_trust_pipeline.joblib",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=project_root / "ml" / "models" / "review_model_metrics.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train(
        arguments.dataset.resolve(),
        arguments.model.resolve(),
        arguments.metrics.resolve(),
    )
