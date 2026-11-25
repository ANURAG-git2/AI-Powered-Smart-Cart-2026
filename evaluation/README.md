# Offline Shopping Evaluation

This suite measures deterministic query understanding, requirement isolation,
ranking, and recommendation safety without calling SerpAPI.

## Phase 4 review detector validation

Train the model, then run the strict offline validation:

```powershell
python -m ml.train_review_model
python -m evaluation.run_review_validation --strict
```

The Phase 4 suite checks the grouped holdout for product leakage, reports
accuracy, precision, recall, F1 and ROC-AUC, evaluates typo robustness and the
conservative three-way runtime policy, and executes curated multilingual and
batch-behaviour challenge cases. It makes no SerpAPI or Groq calls.

Generated reports:

- `evaluation/reports/review_validation_latest.json`
- `evaluation/reports/review_validation_latest.md`
- `ml/models/review_model_metrics.json`
- `ml/models/review_policy_metrics.json`

The 85% feasibility research is documented separately because individual-review
classification and product-level manipulation detection are different tasks:

- `evaluation/reports/accuracy_85_research.md`
- `evaluation/reports/accuracy_85_research.json`
- `ml/models/product_manipulation_metrics.json`

The enriched product model reached the 85% cross-validated gate, but remains
offline-only until live reviewer-network and image-similarity features exist.

## Datasets

- `query_cases.jsonl`: 100 manually labeled English, Hindi, Hinglish, typo,
  category, price-intent, and priority cases. It intentionally includes
  unsupported categories so category coverage is not hidden.
- `ranking_cases.json`: 12 offline product-result scenarios for specification
  mismatch, target-price range, quality-first ranking, low-price ranking,
  untrusted seller, missing rating, refurbished condition, and budget safety.

## Run

```powershell
python -m evaluation.run_shopping_evaluation
```

Generated reports:

- `evaluation/reports/latest.json`
- `evaluation/reports/latest.md`

CI-style strict mode exits non-zero when a quality gate fails:

```powershell
python -m evaluation.run_shopping_evaluation --strict
```

## What this does not measure

The suite does not measure live SerpAPI recall, current merchant inventory,
currency freshness, link availability, or physical product quality. Those need
a separately sampled live-provider evaluation with controlled API usage.

## Live SerpAPI pilot

The live pilot uses ten controlled queries and stores a secret-scrubbed local
cache. Default `auto` mode reuses cached responses before consuming a SerpAPI
search. It does not fetch immersive reviews or resolve merchant redirects.

```powershell
python -m evaluation.run_live_shopping_evaluation --mode auto --max-live-calls 10
```

Replay the exact captured provider data without API calls:

```powershell
python -m evaluation.run_live_shopping_evaluation --mode replay --max-live-calls 0
```

Generated reports:

- `evaluation/reports/live_latest.json`
- `evaluation/reports/live_latest.md`

Live metrics include category relevance Precision@5, budget compliance,
rating/review/link coverage, and unsafe BUY violations. Title rubrics estimate
relevance; they do not establish physical quality or review authenticity.

## Permanent continuous loop

The continuous runner generates a large deterministic query matrix from the
category schema. It combines category aliases with English, Hindi, Hinglish,
typo, budget, range, quality, lowest-price, and category-attribute dimensions.
Individual queries do not need to be added one by one.

Run the full generated offline matrix and ranking safety suite:

```powershell
python -m evaluation.run_continuous_evaluation --strict
```

Run a quota-limited stratified live sample. The sample is deterministic for a
given seed and cached responses are reused:

```powershell
python -m evaluation.run_continuous_evaluation --live-sample 12 --live-seed 42 --live-mode auto --max-live-calls 12 --strict
```

Replay the original ten-query live capture without spending credits:

```powershell
python -m evaluation.run_continuous_evaluation --live-sample 10 --live-cases evaluation/live_cases.json --live-mode replay --max-live-calls 0 --strict
```

Outputs:

- `evaluation/reports/continuous_latest.json`
- `evaluation/reports/continuous_latest.md`
- `evaluation/reports/failure_ledger.jsonl`

## Review shadow and merchant-link sample

One Immersive Product payload is cached and reused for both review extraction
and same-merchant link verification. This avoids duplicate provider calls.

```powershell
python -m evaluation.run_shadow_evaluation --sample-size 3 --mode auto --max-live-calls 3 --strict
```

Replay without API calls:

```powershell
python -m evaluation.run_shadow_evaluation --sample-size 3 --mode replay --max-live-calls 0 --strict
```

Review availability is reported but is not a pass/fail gate. The provider may
legitimately return no review text. Shadow scores never modify BUY/WAIT/AVOID.

## Product-risk model integration smoke test

The product-level 28-feature research model has a separate offline integration
check. It imports a small research sample into a temporary SQLite database,
executes real saved-model inference, verifies audit persistence, and proves that
research evidence cannot activate a live shopping product identity.

```powershell
python -m evaluation.run_product_risk_integration --strict
```

This command verifies integration only. It does not recalculate or replace the
saved cross-validation accuracy and it makes no provider API calls.

Run the complete cached loop—generated matrix, ranking, live search, review
shadow, and merchant links—in one command without API calls:

```powershell
python -m evaluation.run_continuous_evaluation --live-sample 10 --live-cases evaluation/live_cases.json --live-mode replay --max-live-calls 0 --shadow-sample 3 --shadow-mode replay --max-shadow-calls 0 --strict
```
