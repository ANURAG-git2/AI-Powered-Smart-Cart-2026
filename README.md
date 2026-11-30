# AI Smart Shopping Assistant

The current vertical slice includes a FastAPI backend, a non-technical
Streamlit UI, and an explainable non-ANN review trust prototype.

## Current request flow

```text
Streamlit UI -> FastAPI -> bounded Shopping Agent
Voice input -> 16 kHz recording -> Groq Whisper transcription -> editable search text
             -> Unicode/typo query understanding -> category/open-subject router
             -> SerpAPI search (maximum one safe fallback) -> cleaning
             -> relevance + dynamic requirement match -> price/quality comparison
             -> listing-safety gate -> recommendation -> SQLite history + feedback

Top 3 ranked products -> Immersive Product user_reviews -> review detector
                      -> shadow summary + SQLite audit (recommendation unchanged)

Review text -> TF-IDF + Logistic Regression -> text risk
            -> Unicode-safe Hindi/Hinglish normalization
            -> behaviour + duplicate/burst signals -> trust summary
```

## Generic query understanding and automatic checks

The deterministic parser targets common English, Hindi, and Hinglish shopping
queries without requiring an LLM. It first detects the product category and
then loads only that category's attributes. Laptop fields therefore do not leak
into clothing, TV, phone, or headphone searches. Current schemas include:

- laptops: RAM, storage, storage type, processor, and screen size;
- phones/tablets: RAM, storage, battery, camera, and network;
- TVs: screen size, resolution, and panel type;
- headphones: ANC, battery life, connectivity, and form factor;
- clothing/shoes: type, color, size, waist, fit, material, and audience.

Unknown words are preserved in the provider query and reported as unparsed;
they are not silently converted into specifications. If a typo-heavy query such
as `ihava pent` returns no products, the system retries once with the safely
detected category (`pants`). Concrete unknown categories use open-category mode:
the product subject is preserved, generic title relevance blocks likely
accessories, and price, rating-volume, seller-safety, and review checks continue.
Category-specific attributes are not invented. Truly vague queries stop before a
provider call instead of producing an unsafe BUY guess.

## Shopping agent

The API search route runs through a deterministic, bounded shopping agent. Its
trace is available in the API response and records these stages:

1. `UNDERSTAND`: detect product subject, category, budget, preference, and confidence.
2. `AI_PLAN`: when deterministic parsing is genuinely vague, Groq can return a
   schema-validated English product subject without inventing requirements.
3. `GUARD`: stop when neither parser can identify a concrete product.
4. `SEARCH`: call product search with at most one safe fallback query.
5. `ANALYZE`: run relevance, requirement, price, quality, and listing-safety tools.
6. `REVIEW`: attach review-risk evidence in shadow mode only.
7. `EXPLAIN`: Groq summarizes the already-computed evidence in simple Hinglish.
8. `FINALIZE`: return ranked recommendations without performing a purchase.

Groq uses `openai/gpt-oss-120b` with low reasoning effort and strict JSON Schema
outputs. It does not receive the SerpAPI key or `.env` contents and has no authority
over ranking or safety. Deterministic gates remain the source of BUY/WAIT/AVOID
decisions; a Groq timeout/error degrades safely without breaking core search.

Every search automatically activates the applicable stages: product search,
requirement matching, peer-price comparison, rating/review-volume quality
signal, listing safety, and review-trust shadow analysis. Review trust remains
shadow-only and does not yet change BUY/WAIT/AVOID.

Each listing receives one of these evidence states:

- `EXACT_MATCH`: every requested requirement is visible and satisfied.
- `PARTIAL_MATCH`: some requirements match, but at least one is unavailable.
- `NOT_VERIFIED`: listing data does not expose the requested evidence.
- `MISMATCH`: at least one visible mandatory requirement fails.

Exact requirement matches rank before partial/unverified listings. A mismatch is forced to
`AVOID`; missing mandatory evidence cannot receive `BUY`. This is deliberately
conservative because a cheap wrong-variant product is not a valid deal.

The value score is explainable: price contributes up to 50 points, rating 25,
review volume 15, delivery 5, and known-store evidence 5. The UI also shows the
listing's price position against the current result-set median and a separate
rating-quality evidence score. These are evidence-based rankings over available
provider data, not a guarantee that one item is universally the "best" or that
its physical quality/authenticity has been proven.

After specification matching, a separate listing-safety gate checks whether the
store is on the local trusted list, whether the price is unusually low relative
to peer listings, whether used/refurbished wording is visible, and whether basic
rating/review evidence exists. High-risk listings are forced to `AVOID` and
unverified stores cannot receive `BUY`. This is a listing-risk signal, not proof
that a physical product is authentic or counterfeit.

## Local setup on Windows

```powershell
python -m venv .venv_feature
.\.venv_feature\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env`, replace `replace_with_new_key` with a newly rotated SerpAPI key,
and never commit that file.

Optional shadow settings:

```text
REVIEW_FETCH_MAX_REVIEWS=100
REVIEW_SHADOW_PRODUCT_LIMIT=1
SHOPPING_CACHE_HOURS=6
GROQ_API_KEY=replace_with_new_groq_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_ENABLED=true
GROQ_TIMEOUT_SECONDS=20
GROQ_VOICE_MODEL=whisper-large-v3
GROQ_VOICE_TIMEOUT_SECONDS=45
VOICE_SEARCH_ENABLED=true
```

Set `include_ai_assistant=true` in the search API request to enable Groq planning
and explanation. The Streamlit UI enables it by default when Groq is configured.

Voice search uses Streamlit's microphone recorder at 16 kHz and Groq
`whisper-large-v3` for accuracy-focused multilingual transcription. The language
is auto-detected so English, Hindi, and Hinglish can be mixed. Audio is processed
in memory and is not stored by this application. The transcript is placed in the
normal search box for review/editing; only after the user presses `Search` does it
enter the same query-correction, product search, ranking, and safety pipeline as
typed text. Voice search needs `GROQ_API_KEY`; typing remains available if speech
transcription is unavailable.

The Streamlit UI is quota-safe by default: one Google Shopping request retrieves
the ranked list and at most one Immersive Product request checks review text for
the top result. It reuses the Shopping provider link for the `View` action instead
of automatically spending three additional link-resolution requests. More review
coverage can be enabled explicitly with `REVIEW_SHADOW_PRODUCT_LIMIT`, but it
consumes one additional SerpAPI request per shortlisted product token.

## Run backend

For a single background start on Windows, run from this project directory:

```powershell
.\scripts\servers.ps1 start
.\scripts\servers.ps1 status
```

This starts FastAPI on `127.0.0.1:8000` and the Streamlit frontend on
`127.0.0.1:8501`, with hidden windows, health checks, dependency/syntax preflight,
and timestamped stdout/stderr logs in ignored `.runtime/`. Running `start`
again reuses healthy servers. Use `restart` after backend changes or `stop`
to stop only processes started by this script; unrelated processes are not stopped.
The actual UI entrypoint is `streamlit_app.py`; `app.py` is the legacy CLI.

To test the app from a phone connected to the same Wi-Fi network, expose only
the Streamlit frontend on the local network:

```powershell
.\scripts\servers.ps1 restart -Lan
```

The command prints a `Phone URL` such as
`http://192.168.1.20:8501/?ui=table-v2`. Keep FastAPI bound to
`127.0.0.1:8000`; Streamlit calls it locally. Use a trusted network and run
`.\scripts\servers.ps1 restart` afterward to return the UI to laptop-only mode.

The frontend uses native Streamlit containers, columns, and expanders with a
light theme from `.streamlit/config.toml` and scoped styling in `ui/styles.css`.
There is no manual review-checker page or detector-score display in the UI.
Review analysis still runs through the backend. History uses paginated cards,
not a table. Raw diagnostic JSON is not rendered in the frontend.

Alternatively, start each service in a terminal:

```powershell
uvicorn api.main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

## Run UI in another terminal

```powershell
streamlit run streamlit_app.py
```

Streamlit normally opens `http://localhost:8501` automatically.

## Run tests

```powershell
python -m pip install -r requirements-dev.txt
pytest -q
```

Live provider calls are mocked in automated tests, so tests do not consume API
credits.

## Run the offline shopping evaluation

```powershell
python -m evaluation.run_shopping_evaluation
```

The configured evaluation uses 100 labeled multilingual/typo query cases and 20 offline
ranking/safety scenarios. It reports category, price-intent, price-bounds,
preference and attribute metrics plus top-result accuracy and unsafe BUY
violations. No SerpAPI credits are consumed. Use `--strict` when a failing
quality gate should return a non-zero exit code. Details are in
`evaluation/README.md`.

The continuous runner additionally generates 333 deterministic query variations,
including open-category subjects, and can replay cached live search/review samples
without consuming provider credits.

## Review trust model

The project intentionally does not use ANN, TensorFlow, or Keras. Review text is
classified with TF-IDF and Logistic Regression. Product-level trust later adds
duplicate, burst, incentivized-review, and rating-text mismatch signals.

Current prototype metrics on a separate product-group holdout split:

- Training sample: `15,000` balanced reviews
- Binary accuracy: `0.7263`
- Suspicious-class F1: `0.7416`
- Suspicious-class recall: `0.7873`
- ROC-AUC: `0.7935`
- Typo-stress suspicious F1: `0.7397`
- Typo-stress ROC-AUC: `0.7864`
- Holdout rows: `3,318`
- Holdout products: `503`

Eight TF-IDF candidates are compared on an inner product-group validation split.
The comparison now includes a deterministic typo-stress slice. The word/trigram
candidate won the clean+typo selection score; the character
candidates were therefore not forced into production without evidence. The
selected candidate is retrained on the complete training partition and evaluated
once on the untouched product-group holdout. Runtime results are
shown separately as `Text Similarity Risk`, `Behaviour Risk`, and
`Combined Risk Signal` so the user can understand why a score changed.

The runtime uses a conservative three-way decision policy:

- Borderline text-model risk without behavioural support becomes `UNCERTAIN`.
- Strong promotional/behaviour evidence can produce `SUSPICIOUS`.
- `LIKELY_GENUINE` means low suspicious-pattern risk, not proof of authenticity.
- Reproduce the operational-policy benchmark with
  `python ml/evaluate_review_policy.py`.

On the same 3,318-review holdout, the conservative runtime policy currently
reports `79.21%` precision for its `SUSPICIOUS` decisions (18.26% coverage),
`79.63%` precision for `LIKELY_GENUINE` decisions (27.52% coverage), and sends
54.22% of ambiguous reviews to `UNCERTAIN`. These figures measure decisive
output quality, not overall binary accuracy.

Phase 4 validation is reproducible without provider credits:

```powershell
python -m evaluation.run_review_validation --strict
```

It verifies the product-group split has zero product overlap, checks model and
runtime-policy metrics, and runs 22 English, Hindi, Hinglish, typo, rating-text,
duplicate, burst, and incentivized-review challenge cases. The latest validation
report is written to `evaluation/reports/review_validation_latest.md`.

### 85% accuracy feasibility result

Text alone did not honestly reach 85% on unseen products. Eleven leakage-safe
text configurations peaked at `72.63%` holdout accuracy. A random row split with
product identity produced over `96%`, but that result was rejected because the
same products appeared in training and testing.

A separate product-level research model using 28 review-aggregate,
reviewer-network, and image-similarity features reached `85.97%` mean accuracy
and `93.07%` mean ROC-AUC across five stratified folds. It uses Scikit-learn
`HistGradientBoostingClassifier`, not ANN/TensorFlow. It remains
`OFFLINE_RESEARCH_ONLY` because the current live review provider does not expose
the required network and image features. See
`evaluation/reports/accuracy_85_research.md` and
`ml/models/product_manipulation_metrics.json`.

The score is a risk signal and does not prove that a review is fake or genuine.
Dataset source and label policy are documented in `ml/data/README.md`.

### Product-risk model shadow integration

The separate 28-feature product-level research model is now connected to the
FastAPI shopping workflow in shadow mode. Search ranking, Deal Score, and
`BUY / WAIT / AVOID` remain unchanged. Compatible features are loaded by stable
`(provider, product_id)` identity from SQLite, validated against schema
`pnas2022-product28-v1`, scored, and stored as audit events. Missing, stale,
research-only, malformed, or incompatible evidence returns an explicit
`UNAVAILABLE` result instead of fabricated feature values.

Run the offline integration check:

```powershell
python -m evaluation.run_product_risk_integration --strict
```

See `documentation/Product_Risk_Model_Integration.md` for the complete flow,
feature contract, import command, endpoints, rollback switch, and live-data
limitation.

Runtime text cleaning preserves Unicode. English receives high model-language
coverage; recognized Hindi/Hinglish phrases receive limited/medium coverage;
unsupported scripts are forced to `UNCERTAIN`. Hindi/Hinglish low-risk output
also remains `UNCERTAIN` until a real labeled multilingual dataset is evaluated.
Strong rating/text or promotional warning signals may still be surfaced with an
explicit coverage warning.

Behavioural feature and threshold design was reviewed against the MIT-licensed
`AmirhosseinHonardoust/Fake-Review-Detector` reference implementation. Its
synthetic sample data and pretrained model are not included in this project.

## SQLite CRUD and shadow observability

New history rows preserve the original user query and returned product title as
separate fields. They also store merchant links and the compact review-shadow
outcome used for that result. Existing databases are migrated in place when the
backend starts; old history rows are not deleted.

The API exposes the complete history lifecycle required by the project:

- Create: successful `/api/v1/search` results are saved automatically.
- Read: `GET /api/v1/history` and `GET /api/v1/history/{record_id}`.
- Update: `PATCH /api/v1/history/{record_id}/feedback` records `HELPFUL`,
  `NOT_HELPFUL`, `INCORRECT`, or `NONE` feedback with an optional note.
- Delete: `DELETE /api/v1/history/{record_id}` removes one selected record.

Every product carrying a shadow result also creates a `review_shadow_events`
audit row. `GET /api/v1/review-shadow/events` reports fetch failures, unavailable
reviews, review counts, risk results, reasons, and any recommendation-change
violation. The expected violation count is zero because shadow mode must not
change ranking or `BUY / WAIT / AVOID`.

Standalone endpoint:

```text
POST /api/v1/reviews/analyze
```

The Streamlit `Review Trust Check` tab uses this endpoint. Product search also
uses the shortlisted products' Immersive Product page tokens to retrieve
available `user_reviews` on the backend. The top product cards display a compact
shadow summary with retrieval/analyzed counts, coverage, review-pattern trust,
duplicate signal, promotion risk, and incentivized ratio. Missing tokens,
missing reviews, provider errors, and missing configuration degrade to an
explicit unavailable state and never break the deal recommendation.

Low-risk product-level wording requires at least 10 analyzed reviews. Smaller
samples remain `UNCERTAIN`; a strong suspicious pattern may still be surfaced
from at least three reviews as a shadow warning.
See the setup steps below to run Smart Cart locally.
