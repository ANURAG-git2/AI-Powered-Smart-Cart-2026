# Phase 4 Review Detector Validation

Generated: `2026-12-12T06:53:48.301863+00:00`  
Mode: `OFFLINE_NO_PROVIDER_CALLS`

## Outcome

- Overall status: **PASS**
- Selected model: **word_full_13_c2**
- Binary accuracy: **72.63%**
- Suspicious F1: **74.16%**
- ROC-AUC: **79.35%**
- Typo-stress F1: **73.97%**

## Conservative Runtime Policy

- SUSPICIOUS precision: **79.21%** at **18.26%** coverage
- LIKELY_GENUINE precision: **79.63%** at **27.52%** coverage
- UNCERTAIN coverage: **54.22%**

## Dataset Integrity

- Usable reviews: **15000**
- Training products: **2010**
- Holdout products: **503**
- Product overlap: **0**

## Challenge Suite

- Passed: **22/22 (100.0%)**
- Single-review cases: **18**
- Batch-behaviour cases: **4**

## Quality Gates

- PASS — `non_ann_explainable_model`
- PASS — `no_product_leakage`
- PASS — `binary_accuracy_at_least_70pct`
- PASS — `suspicious_f1_at_least_72pct`
- PASS — `roc_auc_at_least_78pct`
- PASS — `typo_f1_at_least_72pct`
- PASS — `suspicious_decision_precision_at_least_78pct`
- PASS — `likely_genuine_decision_precision_at_least_78pct`
- PASS — `challenge_pass_rate_at_least_90pct`
- PASS — `unsupported_language_is_never_low_risk`

## Failed Challenge Cases

- None

## Limitations

- Dataset labels are research proxies, not perfect proof of fake or genuine reviews.
- Hindi and Hinglish coverage is limited and low-risk claims are deferred to UNCERTAIN.
- Shadow mode does not modify BUY, WAIT, AVOID, or product ranking.
- Live review availability depends on the external shopping provider.
