"""Connect stored, compatible evidence to the research model in shadow mode.

Search payloads cannot inject model features. Local imports are matched by
provider and stable product ID, never by title or reviewer display name.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Callable

from ai.product_manipulation_detector import (
    DISCLAIMER, ProductManipulationDetector, ProductModelUnavailable,
    get_product_manipulation_detector,
)
from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA, validate_features
from config import PRODUCT_RISK_FEATURE_MAX_AGE_HOURS
from database.database import ShoppingDatabase
from services.product_risk_evidence import collect_partial_product_features

logger = logging.getLogger(__name__)
PROVIDERS = {"serpapi", "searchapi", "research"}


def evidence_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("observed_at must include a timezone")
    return parsed.astimezone(timezone.utc)


def validate_bundle(bundle: dict) -> dict:
    """Validate provenance and feature parity before a local import."""
    if not isinstance(bundle, dict):
        raise ValueError("Each evidence bundle must be a JSON object")
    if bundle.get("provider") not in PROVIDERS:
        raise ValueError("provider must be serpapi, searchapi or research")
    product_id = bundle.get("product_id")
    if not isinstance(product_id, str) or not product_id.strip() or len(product_id) > 200:
        raise ValueError("A stable product_id string is required")
    if bundle.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("Feature schema is incompatible with this model")
    if bundle.get("data_kind") not in {"RESEARCH", "LIVE"}:
        raise ValueError("data_kind must be RESEARCH or LIVE")
    if bundle["provider"] == "research" and bundle["data_kind"] != "RESEARCH":
        raise ValueError("Research product IDs cannot be used as live identities")
    source = bundle.get("source")
    if not isinstance(source, str) or not source.strip() or len(source) > 1000:
        raise ValueError("Evidence source is required")
    try:
        observed = (None if bundle.get("observed_at") is None and bundle["data_kind"] == "RESEARCH"
                    else evidence_time(bundle["observed_at"]))
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError("observed_at must be an ISO timestamp with timezone") from exc
    if observed is not None and (observed - datetime.now(timezone.utc)).total_seconds() > 300:
        raise ValueError("Future evidence timestamps are invalid")
    features = bundle.get("features")
    if not isinstance(features, dict):
        raise ValueError("features must contain the 28 computed values")
    values, missing, invalid = validate_features(features)
    if missing or invalid or set(features) != set(FEATURE_NAMES):
        raise ValueError(f"Invalid feature contract: missing={missing}; invalid={invalid}; "
                         f"unknown={sorted(set(features) - set(FEATURE_NAMES))}")
    return {
        "provider": bundle["provider"], "product_id": product_id.strip(),
        "feature_schema": FEATURE_SCHEMA, "data_kind": bundle["data_kind"],
        "source": source.strip(), "observed_at": observed.isoformat() if observed else None, "features": values,
    }


class ProductRiskService:
    def __init__(self, detector: ProductManipulationDetector | None = None,
                 database_factory: Callable = ShoppingDatabase,
                 max_age_hours: int = PRODUCT_RISK_FEATURE_MAX_AGE_HOURS):
        self.detector = detector or get_product_manipulation_detector()
        self.database_factory = database_factory
        self.max_age_hours = max(1, max_age_hours)

    @staticmethod
    def unavailable(provider: str, product_id: str | None, reason: str, **fields: Any) -> dict:
        return {
            "mode": "SHADOW", "status": "UNAVAILABLE", "risk_probability": None,
            "provider": provider, "product_id": product_id, "feature_schema": FEATURE_SCHEMA,
            "model_version": None, "feature_count": len(FEATURE_NAMES),
            "available_feature_count": 0, "missing_features": list(FEATURE_NAMES),
            "invalid_features": [], "deployment_status": "FEATURES_UNAVAILABLE",
            "reason": reason, "data_kind": None, "evidence_source": None,
            "evidence_observed_at": None, "ranking_affected": False, "disclaimer": DISCLAIMER,
            **fields,
        }

    def analyze(self, provider: str, product_id: str | None, *, database=None,
                live_only: bool = False) -> dict:
        if not product_id:
            return self.unavailable(provider, None, "PRODUCT_ID_UNAVAILABLE")
        if database is None:
            try:
                with self.database_factory() as repository:
                    return self.analyze(provider, product_id, database=repository, live_only=live_only)
            except Exception:
                logger.warning("Product risk evidence store unavailable")
                return self.unavailable(provider, product_id, "EVIDENCE_STORE_UNAVAILABLE")
        result = self.unavailable(provider, product_id, "COMPATIBLE_FEATURES_NOT_COLLECTED")
        try:
            # Load model even when evidence is missing, so an installation issue
            # is distinguishable from a provider coverage issue.
            result["model_version"] = self.detector.model_version
            bundle = database.get_product_risk_features(provider, product_id)
            if bundle is None:
                partial = database.get_product_risk_partial_features(provider, product_id)
                if partial is None:
                    return result
                available = partial.get("features") or {}
                missing = [name for name in FEATURE_NAMES if name not in available]
                return {
                    **result,
                    "available_feature_count": len(available),
                    "missing_features": missing,
                    "reason": "PARTIAL_LIVE_FEATURES_COLLECTED",
                    "data_kind": "LIVE",
                    "evidence_source": partial.get("source"),
                    "evidence_observed_at": partial.get("observed_at"),
                }
            if bundle.get("provider") != provider or bundle.get("product_id") != product_id:
                return {**result, "reason": "EVIDENCE_IDENTITY_MISMATCH"}
            try:
                bundle = validate_bundle(bundle)
            except ValueError:
                return {**result, "reason": "INVALID_EVIDENCE_BUNDLE", "deployment_status": "INVALID_FEATURES"}
            result.update(data_kind=bundle["data_kind"], evidence_source=bundle["source"],
                          evidence_observed_at=bundle["observed_at"])
            if live_only and bundle["data_kind"] != "LIVE":
                return {**result, "reason": "RESEARCH_EVIDENCE_NOT_LIVE"}
            if bundle["data_kind"] == "LIVE":
                age = (datetime.now(timezone.utc) - evidence_time(bundle["observed_at"])).total_seconds()
                if age > self.max_age_hours * 3600:
                    return {**result, "reason": "EVIDENCE_EXPIRED"}
            result.update(self.detector.analyze(bundle["features"]))
            result["reason"] = "FEATURES_VALIDATED" if result["risk_probability"] is not None else "INVALID_FEATURES"
            # Even a complete feature vector is not proof of live accuracy.
            return result
        except ProductModelUnavailable:
            return {**result, "reason": "MODEL_UNAVAILABLE", "deployment_status": "MODEL_UNAVAILABLE"}
        except Exception:
            logger.warning("Product risk evidence could not be analyzed")
            return {**result, "reason": "EVIDENCE_OR_INFERENCE_ERROR"}

    def attach(self, products: list[dict], *, product_limit: int = 3) -> list[dict]:
        enriched = [dict(product) for product in products]
        candidates = enriched[:max(0, product_limit)]
        if not candidates:
            return enriched
        try:
            with self.database_factory() as repository:
                for product in candidates:
                    provider = str(product.get("search_provider") or "serpapi")
                    product_id = str(product.get("product_id") or "").strip() or None
                    private_evidence = product.pop("_review_evidence", None) or {}
                    if product_id:
                        partial = collect_partial_product_features(
                            product,
                            private_evidence.get("reviews") or [],
                        )
                        partial.update(
                            provider=provider,
                            product_id=product_id,
                            data_kind="LIVE",
                            source="SerpAPI shopping and Immersive Product public evidence",
                            observed_at=datetime.now(timezone.utc).isoformat(),
                        )
                        repository.save_product_risk_partial_features(partial)
                    product["product_risk_shadow"] = self.analyze(
                        provider, product_id, database=repository, live_only=True)
        except Exception:
            logger.exception("Live product-risk evidence collection failed")
            for product in candidates:
                product.pop("_review_evidence", None)
                product["product_risk_shadow"] = self.unavailable(
                    str(product.get("search_provider") or "serpapi"),
                    str(product.get("product_id") or "").strip() or None, "EVIDENCE_STORE_UNAVAILABLE")
        return enriched
