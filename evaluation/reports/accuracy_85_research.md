# Review Accuracy 85% Feasibility Research

## Decision

An honest 85% result is **not supported for individual review text alone** on
unseen products. It is supported for a separate **product-level manipulation
risk model** when review statistics, reviewer-network centrality, and image
similarity features are available.

These two tasks must not be presented as the same metric:

- Individual review detector: estimates whether one review resembles suspicious
  text/behaviour patterns.
- Product manipulation model: estimates whether a product exhibits coordinated
  review-manipulation patterns across its review ecosystem.

## Experiments performed

| Experiment | Evaluation design | Accuracy/result | Decision |
|---|---|---:|---|
| Current TF-IDF + Logistic Regression | Product-group holdout, zero product overlap | **72.63%** | Valid live baseline |
| 11 text models: Logistic Regression, Linear SVM, SGD, NBSVM | Same grouped split plus typo stress | Best holdout 72.63% | No model reached 85% |
| Larger official text sample, 16,960 reviews | Grouped holdout | Best selected holdout 71.89% | More text rows did not solve the task |
| Random row split with product identity | Products overlap between train and test | 96.60–97.49% | Rejected as target leakage |
| Provider-approximable aggregate features | Five repeated product holdouts | 78.56% mean | Below target |
| Review aggregate features | Five repeated product holdouts | 80.00% mean | Below target |
| Network-only features | Five repeated product holdouts | 80.60% mean | Below target |
| Review + network features | Five repeated product holdouts | 84–85% depending on model | Near target |
| Review + network + image features | Five-fold cross-validation, Scikit-learn HistGradientBoosting | **85.97% mean** | Target achieved for product-level task |

## Validated 85% model

- Task: product manipulation risk
- Model: Scikit-learn `HistGradientBoostingClassifier`
- Products: 3,327
- Features: 28
- Cross-validation: five stratified folds
- Mean accuracy: **85.97%**
- Mean precision: **84.14%**
- Mean recall: **82.14%**
- Mean F1-score: **83.11%**
- Mean ROC-AUC: **93.07%**
- Fold accuracy range: **84.06%–87.54%**
- ANN/TensorFlow: not used

## Important deployment constraint

The current SerpAPI Immersive Product payload supplies review text, rating,
date, incentivized flag, and source. It does not currently supply the complete
reviewer graph, PageRank, weighted degree, clustering coefficient, eigenvector
centrality, helpfulness history, or image-similarity inputs needed by the 85%
model.

For this reason the new model is saved as `OFFLINE_RESEARCH_ONLY`. The inference
wrapper returns `UNAVAILABLE` when required evidence is missing instead of
inventing a score. The existing review text model remains the live shadow
signal.

## Required path to live 85% accuracy

1. Add a compliant data source that exposes stable reviewer identifiers,
   review timestamps, helpful votes, and review/product images.
2. Build a product-reviewer graph across many products.
3. Compute network centrality and review/image aggregate features.
4. Validate on time-separated products from merchants not used in training.
5. Keep the model in shadow mode until the live precision, recall, F1 and
   calibration gates pass.

## Research basis

- Official dataset: `bretthollenbeck/fake-reviews-data`
- Official replication package: `dadepro/fake_review_detection`
- Paper: *Detecting Fake Review Buyers Using Network Structure: Direct Evidence
  from Amazon*, PNAS (2022)

The research reports that reviewer-network features outperform metadata, text,
and image features and reports approximately 86% product-level accuracy and
0.93 AUC for its enriched approach.
