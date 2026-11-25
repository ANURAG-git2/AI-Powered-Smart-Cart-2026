# Smart Cart: Offline ML Model Demo

This standalone demo loads unchanged copies of the project's three trained
model artifacts. It does not retrain models, start the app, use API keys, or
make shopping requests.

## Run on Windows

Open PowerShell in this folder. On a new machine with
[uv](https://docs.astral.sh/uv/getting-started/installation/) on PATH, run
setup once while connected to the internet:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_demo.ps1 -Setup
```

Setup uses Python 3.11 and creates two local environments under `.venv`:
scikit-learn 1.7.2 for Review Trust and Product Manipulation, and 1.9.0 for
the legacy Random Forest. It does not change the main project's environment.
After setup, the regular command runs all three models offline:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_demo.ps1
```

To run only one model, append `-Model review`, `-Model product`, or
`-Model buy`.

## What to show

| Artifact | Demonstration |
| --- | --- |
| `models/review_trust_pipeline.joblib` | TF-IDF + Logistic Regression scores two example review texts. The score is not proof of a fake review. |
| `models/product_manipulation_model.joblib` | Histogram Gradient Boosting predicts from 28 stored reference features. This is a research example, not a real product or a validity test. |
| `models/buy_recommendation.pkl` | The legacy Random Forest predicts BUY or NOT BUY for two synthetic listings. It is not the live app's three-way decision engine. |

The live app's BUY / WAIT / AVOID labels come from Deal Score and decision
rules. The outputs here demonstrate inference, not model accuracy.

To share this demo, copy this folder with its `models` subfolder, but leave
out `.venv`; each machine should run setup once. Only load the supplied,
trusted artifacts. Do not replace them with downloaded pickle or joblib files.
