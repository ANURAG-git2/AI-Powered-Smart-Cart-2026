"""Run the copied Smart Cart artifacts on offline demonstration inputs."""

import argparse
import sys
import warnings
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARTIFACTS = {
    "review": "review_trust_pipeline.joblib",
    "product": "product_manipulation_model.joblib",
    "buy": "buy_recommendation.pkl",
}


def load_artifact(name):
    path = ROOT / "models" / ARTIFACTS[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path.name} (keep the models folder with the demo).")

    import joblib
    from sklearn.exceptions import InconsistentVersionWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            return joblib.load(path)
        except InconsistentVersionWarning as exc:
            raise ValueError(
                f"{path.name} needs scikit-learn {exc.original_sklearn_version}; "
                f"this interpreter has {exc.current_sklearn_version}. Use run_demo.ps1."
            ) from exc


def show_review():
    model = load_artifact("review")
    samples = [
        "I used this kettle for two weeks. The handle stays cool, but the lid is a little stiff.",
        "Amazing product! Best purchase ever! Highly recommended to everyone!",
    ]
    suspicious_index = list(model.classes_).index(1)
    print("\n1. Review Trust Detector (TF-IDF + Logistic Regression)")
    for text, scores in zip(samples, model.predict_proba(samples)):
        print(f"   Review: {text}")
        print(f"   Suspicious text score: {scores[suspicious_index]:.2%}")
    print("   A text score is not proof that a review is fake.")


def show_product():
    import pandas as pd

    artifact = load_artifact("product")
    feature_names = artifact["feature_names"]
    # Use the artifact's stored demonstration values, never a live listing.
    features = pd.DataFrame([artifact["feature_defaults"]], columns=feature_names)
    model = artifact["model"]
    probability = model.predict_proba(features)[0, list(model.classes_).index(1)]

    print("\n2. Product Manipulation Detector (Histogram Gradient Boosting)")
    print(f"   Input: {len(feature_names)} precomputed review, reviewer-network and image features.")
    print("   Example uses stored reference feature values, not a live product.")
    print(f"   Research risk score: {probability:.2%}")
    print("   This research score is uncalibrated and is not proof of manipulation.")


def show_buy():
    model = load_artifact("buy")
    import pandas as pd

    samples = pd.DataFrame(
        [(999, 4.7, 6_400, 2), (4_299, 3.1, 20, 6)],
        columns=["price", "rating", "reviews", "delivery_days"],
    )
    print("\n3. Legacy Buy Recommendation (Random Forest)")
    for row, label in zip(samples.itertuples(index=False), model.predict(samples)):
        print(
            f"   Price: INR {row.price:,}; rating: {row.rating}/5; "
            f"reviews: {row.reviews:,}; delivery: {row.delivery_days} days"
        )
        print(f"   Prediction: {label}")
    print("   This model was trained on synthetic data and is not used for the live BUY / WAIT / AVOID decision.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("current", "review", "product", "buy"), default="current")
    selection = parser.parse_args().model
    try:
        if selection in ("review", "current"):
            show_review()
        if selection in ("product", "current"):
            show_product()
        if selection == "buy":
            show_buy()
    except ModuleNotFoundError as exc:
        print(f"Missing dependency: {exc.name}. Run .\\run_demo.ps1 -Setup first.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"Demo error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
