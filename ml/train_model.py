
# ============================================================
# TRAIN ML MODEL
# ============================================================

import sys
import os

# Add project root to Python path
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


from pathlib import Path

from config import MODEL_PATH


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    Path(__file__).resolve().parent / "dataset.csv"
)


# Features

X = df[
    [
        "price",
        "rating",
        "reviews",
        "delivery_days"
    ]
]


# Target

y = df["label"]


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)


# Train

model.fit(
    X_train,
    y_train
)


# ============================================================
# EVALUATION
# ============================================================

prediction = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    prediction
)


print(
    f"\nAccuracy : {accuracy*100:.2f}%"
)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_PATH
)


print("\nModel Saved Successfully.")
print(
    "Location:",
    MODEL_PATH
)


