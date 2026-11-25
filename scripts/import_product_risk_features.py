"""Local import of versioned precomputed product features (never pickle data).

Usage:
  python -m scripts.import_product_risk_features --json evidence.json
  python -m scripts.import_product_risk_features --research-csv data.csv.gz --limit 3 --database demo.db

The research path always uses a separate 'research' namespace and RESEARCH
data kind. It cannot activate scores for live Shopping products.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA
from database.database import ShoppingDatabase
from services.product_risk import validate_bundle

RESEARCH_SOURCE = "https://github.com/dadepro/fake_review_detection/tree/master/data"


def import_bundles(bundles: list[dict], database: ShoppingDatabase) -> int:
    validated = [validate_bundle(bundle) for bundle in bundles]
    identities = [(b["provider"], b["product_id"]) for b in validated]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate product identities in import")
    # Validate the complete file before writing. A malformed row cannot cause
    # an earlier row to be committed as a partial import.
    with database.conn:
        database.conn.executemany(
            "INSERT INTO product_risk_features(provider, product_id, bundle_json) VALUES(?,?,?) "
            "ON CONFLICT(provider,product_id) DO UPDATE SET bundle_json=excluded.bundle_json",
            [(b["provider"], b["product_id"], json.dumps(b, allow_nan=False)) for b in validated],
        )
    return len(validated)


def research_bundles(path: Path, limit: int) -> list[dict]:
    data = pd.read_csv(path, dtype={"product_ID": str})
    missing = {"product_ID", *FEATURE_NAMES} - set(data.columns)
    if missing:
        raise ValueError(f"Research CSV is missing columns: {sorted(missing)}")
    if data["product_ID"].isna().any() or data["product_ID"].duplicated().any():
        raise ValueError("Research product IDs must be present and unique")
    # Research rows are historical; import time is not their observation time.
    # Unknown observation time must be supplied honestly in normal live bundles.
    return [{
        "provider": "research", "product_id": str(row["product_ID"]),
        "feature_schema": FEATURE_SCHEMA, "data_kind": "RESEARCH", "source": RESEARCH_SOURCE,
        "observed_at": None,
        "features": {name: row[name] for name in FEATURE_NAMES},
    } for row in data.head(limit).to_dict(orient="records")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", type=Path)
    source.add_argument("--research-csv", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    try:
        if not 1 <= args.limit <= 5000:
            raise ValueError("limit must be between 1 and 5000")
        if args.research_csv:
            bundles = research_bundles(args.research_csv, args.limit)
        else:
            raw = json.loads(args.json.read_text(encoding="utf-8-sig"))
            bundles = raw if isinstance(raw, list) else [raw]
        with ShoppingDatabase(args.database) as database:
            count = import_bundles(bundles, database)
        print(json.dumps({"imported": count, "identities": [
            {"provider": b["provider"], "product_id": b["product_id"], "data_kind": b["data_kind"]}
            for b in bundles], "ranking_affected": False}))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Import rejected: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
