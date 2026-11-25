# Review training data

The generated `review_training_sample.csv` is a 15,000-row balanced,
deterministic sample
from the public Amazon review dataset maintained by Brett Hollenbeck.

Source:
`https://github.com/bretthollenbeck/fake-reviews-data`

The source repository is MIT licensed and documents the underlying research and
label limitations. The raw ZIP is intentionally not committed to this project.

## Prototype label policy

- `label = 1` (suspicious): review belongs to a product identified as using fake
  reviews, the reviewer is labeled fake, and the rating is 4 or 5.
- `label = 0` (likely genuine): review belongs to a product not identified as
  using fake reviews and the reviewer is labeled honest.

The labels are useful for an educational risk classifier, but they are not
perfect ground truth. The application must say `suspicious` or `likely genuine`
instead of claiming that a review is definitively fake or real.

## Optional product-level 85% research model

The separate `train_product_manipulation_model.py` workflow uses the official
product-level replication data from:

`https://github.com/dadepro/fake_review_detection/tree/master/data`

Required file: `product_level_data_with_img_feats.csv.gz`

Example:

```powershell
python -m ml.train_product_manipulation_model --dataset "path\to\product_level_data_with_img_feats.csv.gz" --strict
```

This dataset contains precomputed review, reviewer-network, and image-similarity
features. It is not committed here. The resulting model is product-level and
offline-only until equivalent features can be collected for live products.
