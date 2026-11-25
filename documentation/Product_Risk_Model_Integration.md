# Product Manipulation Risk Model Integration

## Purpose

The saved Scikit-learn product-level model is connected to the shopping backend in
**shadow mode**. It can score a product only when a versioned bundle contains all
28 compatible features. Its result is recorded for validation but does not change
product rank, Deal Score, or BUY / WAIT / AVOID.

The model reports a manipulation-pattern risk signal. It does not prove that a
product is genuine or that an individual review is fake.

## Runtime flow

```text
User search
    |
    v
SerpAPI shopping results -> normal ranking and BUY / WAIT / AVOID
    |
    v
Top products with stable provider product_id
    |
    v
Collect observable listing/review aggregates without imputation
    |
    v
SQLite complete + partial evidence lookup by (provider, product_id)
    |
    +-- partial evidence --> UNAVAILABLE + available/missing feature counts
    |
    +-- no evidence --> UNAVAILABLE + explicit reason
    |
    v
Validate identity + schema + 28 values + timestamp
    |
    +-- invalid / stale / research-only --> UNAVAILABLE + explicit reason
    |
    v
HistGradientBoosting model prediction
    |
    v
LOW_RISK_PRODUCT_PATTERN / UNCERTAIN / SUSPICIOUS_PRODUCT_PATTERN
    |
    v
API response + SQLite audit event (ranking_affected = false)
```

## Evidence contract

Schema name: `pnas2022-product28-v1`

- 12 review aggregate features: review count, rating, timing, helpfulness,
  star shares, photo share, review-length variation, and text TF-IDF aggregate.
- 4 reviewer-network features: PageRank, weighted degree, clustering coefficient,
  and eigenvector centrality.
- 12 review/product image-similarity statistics.

Bundles are imported locally as JSON. The public API deliberately accepts only a
provider and stable product ID; it cannot upload arbitrary features or model files.
NaN, infinity, booleans, impossible ranges, unknown fields, missing fields, schema
mismatches, identity mismatches, future timestamps, and expired live bundles are
rejected.

## Live partial-evidence collector

The search pipeline now records the subset that can be honestly observed from
Google Shopping and Immersive Product responses. Depending on provider coverage,
this can include listing review count, average rating, star shares, absolute-date
timing statistics, helpful-review share, photo share, and review-length variation.

Partial evidence is stored separately in `product_risk_partial_features`. It is
never padded with defaults and never sent to the 28-feature model. The API returns
`PARTIAL_LIVE_FEATURES_COLLECTED`, `available_feature_count`, and the exact
`missing_features` until a compatible 28/28 vector exists. Raw review evidence is
an internal hand-off and is removed before product serialization.

## API endpoints

- `GET /api/v1/products/risk/model` — model, schema, version, and deployment status.
- `POST /api/v1/products/risk/analyze` — analyze previously stored evidence by
  provider and stable product ID.
- `GET /api/v1/products/risk/events` — inspect scored and unavailable audit events.
- `POST /api/v1/search` — automatically runs the check for shortlisted products
  when review shadow is enabled.

## Import compatible evidence

Research CSV smoke test (isolated from live shopping identities):

```powershell
python -m scripts.import_product_risk_features --research-csv ".codex_tmp\phase4_research\fake_review_detection_reference\data\product_level_data_with_img_feats.csv.gz" --limit 10 --database "database\product-risk-demo.db"
```

Validated JSON bundle:

```powershell
python -m scripts.import_product_risk_features --json "evidence.json"
```

Each JSON object must contain `provider`, `product_id`, `feature_schema`,
`data_kind`, `source`, `observed_at`, and exactly 28 `features`. Live evidence must
have a timezone-aware timestamp and defaults to a 24-hour maximum age.

## Verification

```powershell
python -m pytest tests/test_product_manipulation_model.py tests/test_product_risk_integration.py -q
python -m evaluation.run_product_risk_integration --strict
```

The integration report is written to:

- `evaluation/reports/product_risk_integration_latest.json`
- `evaluation/reports/product_risk_integration_latest.md`

## Honest current limitation

The model's saved research evaluation reports 85.97% mean five-fold accuracy and
93.07% mean ROC-AUC. This is not live SerpAPI accuracy. Current SerpAPI shopping
and review responses do not provide all reviewer-network and image-similarity
features required by this exact model. The partial collector now measures this
coverage, but ordinary live products correctly remain `UNAVAILABLE` for the
85.97% model until reviewer-network and comparable image-similarity features make
the vector complete. The existing text review model can still produce its separate
shadow signal when review text is available.

Set `PRODUCT_RISK_SHADOW_ENABLED=false` in `.env` to disable the automatic search
check without removing the trained model or stored audit data.
