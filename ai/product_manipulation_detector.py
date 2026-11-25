"""Safe inference wrapper for the optional product-level research model."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import pandas as pd


from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA, validate_features
from config import PRODUCT_RISK_MODEL_PATH

DEFAULT_MODEL_PATH = Path(PRODUCT_RISK_MODEL_PATH)
DISCLAIMER = (
    "Product-level review manipulation risk is experimental and uncalibrated. "
    "It does not prove product authenticity or that an individual review is fake."
)


class ProductModelUnavailable(RuntimeError):
    """The configured local artifact is missing, incompatible or cannot predict."""


class ProductManipulationDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self._artifact: dict[str, Any] | None = None
        self._version: str | None = None
        self._lock = Lock()

    @property
    def artifact(self) -> dict[str, Any]:
        with self._lock:
            if self._artifact is None:
                try:
                    # API requests never select an artifact or supply a pickle.
                    with self.model_path.open("rb") as handle:
                        digest = hashlib.sha256()
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                        version = digest.hexdigest()[:16]
                        handle.seek(0)
                        artifact = joblib.load(handle)
                    if (artifact.get("feature_names") != FEATURE_NAMES
                            or artifact.get("task") != "PRODUCT_MANIPULATION_RISK"
                            or list(artifact["model"].classes_) != [0, 1]):
                        raise ValueError("Incompatible model contract")
                    self._version = version
                    self._artifact = artifact
                except Exception as exc:
                    raise ProductModelUnavailable("Product risk model is unavailable or incompatible.") from exc
        return self._artifact

    @property
    def model_version(self) -> str:
        self.artifact
        return str(self._version)

    def analyze(self, features: dict[str, Any]) -> dict[str, Any]:
        artifact = self.artifact
        values, missing, invalid = validate_features(features)
        result = {
            "status": "UNAVAILABLE", "risk_probability": None,
            "missing_features": missing, "invalid_features": invalid,
            "feature_schema": FEATURE_SCHEMA, "model_version": self.model_version,
            "feature_count": len(FEATURE_NAMES),
            "available_feature_count": len(values) - sum(name in values for name in invalid),
            "deployment_status": "FEATURES_UNAVAILABLE", "disclaimer": DISCLAIMER,
        }
        if missing or invalid:
            if invalid:
                result["deployment_status"] = "INVALID_FEATURES"
            return result
        row = pd.DataFrame([[values[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
        try:
            probability = float(artifact["model"].predict_proba(row)[0, 1])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid model probability")
        except Exception as exc:
            raise ProductModelUnavailable("Product risk inference failed.") from exc
        if probability >= 0.65:
            status = "SUSPICIOUS_PRODUCT_PATTERN"
        elif probability <= 0.35:
            status = "LOW_RISK_PRODUCT_PATTERN"
        else:
            status = "UNCERTAIN"
        result.update(status=status, risk_probability=round(probability * 100, 2),
                      deployment_status="OFFLINE_RESEARCH_MODEL")
        return result


@lru_cache(maxsize=1)
def get_product_manipulation_detector() -> ProductManipulationDetector:
    return ProductManipulationDetector()
