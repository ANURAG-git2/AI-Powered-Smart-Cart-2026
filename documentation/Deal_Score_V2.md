# Deal Score V2 — Evidence-Aware Product Ranking

## Objective

Deal Score V2 ranks products by user intent, value, evidence quality, and listing
safety. It is an explainable deterministic baseline, not a claim that physical
product quality or authenticity has been proven.

## Why V1 needed improvement

V1 gave 50% of the score to `cheapest_price / product_price`, scaled review
counts linearly against the largest listing, and used raw average rating. This
could over-reward the cheapest result, let one 5-star review look too strong,
and hide a risky listing behind an attractive numerical score.

## Research basis

- Product ranking is a multi-criteria problem; relevance, value, quality,
  seller evidence, and user preference should be combined rather than sorted
  by one field.
- Confidence-aware rating methods shrink tiny samples toward a prior instead of
  treating one 5-star review like hundreds of established ratings.
- Review count is heavy-tailed, so logarithmic scaling prevents one viral
  listing from suppressing every smaller but credible listing.
- Review systems use more than a simple average. Amazon publicly describes
  recency, verified purchases, helpfulness, and authenticity as relevant inputs.
- Learning-to-rank methods such as LambdaMART are appropriate only after enough
  unbiased preference labels exist. Click data can contain position/selection
  bias, so raw clicks must not be treated as clean truth.

References:

- Microsoft Research, *From RankNet to LambdaRank to LambdaMART*:
  https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/
- Google Research, *Learning to Rank with Selection Bias in Personal Search*:
  https://research.google/pubs/learning-to-rank-with-selection-bias-in-personal-search/
- NIST, Wilson confidence-bound examples:
  https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf
- Amazon, how star ratings and reviews work:
  https://www.aboutamazon.com/news/retail/amazon-customer-reviews-star-ratings
- Amazon Science, simultaneous ranking and filtering:
  https://www.amazon.science/blog/filtering-out-forbidden-documents-during-information-retrieval

## V2 pipeline

```text
User query
   |
   v
Interpret product, mandatory requirements, budget and preference
   |
   v
Relevance + specification + listing-risk gates
   |
   v
Price utility + Bayesian rating + log review evidence
   + delivery + store trust + data completeness
   |
   v
Transparent observed-risk penalties
   |
   v
Deal Score 0–100
   |
   v
BUY / WAIT / AVOID safety policy
```

## Components

Three preference profiles are supported:

| Component | Balanced | Best quality | Lowest price |
|---|---:|---:|---:|
| Price utility | 30 | 20 | 60 |
| Confidence-adjusted rating | 35 | 45 | 20 |
| Log review evidence | 15 | 20 | 5 |
| Delivery | 5 | 3 | 5 |
| Trusted marketplace | 10 | 7 | 5 |
| Data completeness | 5 | 5 | 5 |

The score also records `base_total`, `risk_penalty`, `penalty_reasons`,
`bayesian_rating`, `review_evidence_ratio`, `data_completeness`,
`evidence_status`, and `evidence_reasons` so a result can be audited.

## Important behavior

- `around` and `between` price requests reward closeness to the requested range,
  not the absolute cheapest item.
- `cheapest` requests use a separate price-led weight profile.
- One-to-four reviews produce `INSUFFICIENT` evidence and cannot directly
  receive BUY.
- Missing ratings/reviews reduce earned component points and confidence, but
  are not labelled as observed risk. A product with missing evidence becomes
  WAIT unless an independent mismatch or safety gate forces AVOID.
- Mandatory mismatch, irrelevant accessory, and high listing risk receive
  explicit penalties and remain governed by hard AVOID/WAIT safety gates.
- Rating evidence is shrunk toward a conservative peer prior using 20 prior
  observations.
- Review volume is log-scaled against a robust 80th-percentile reference.

## Validation

The deterministic evaluation currently covers 100 query-understanding cases and
23 ranking cases. It includes rating-sample confidence, target-price behavior,
mandatory specification mismatch, accessories, unknown sellers, price outliers,
and user preference profiles.

This offline evaluation does not prove live merchant freshness or physical
quality. The next model stage should use explicit user feedback and curated
pairwise preferences, split by query, with NDCG@K and top-result accuracy.
