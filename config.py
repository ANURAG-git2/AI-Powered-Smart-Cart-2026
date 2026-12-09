"""Central configuration for the shopping assistant.

Secrets are loaded from environment variables (or a local, ignored .env file)
instead of being stored in source control.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # The app can still read normal environment variables.
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


SERPAPI_KEY = os.getenv("SERPAPI_KEY", "").strip()

LOCATION = os.getenv("SHOPPING_LOCATION", "India")
COUNTRY = os.getenv("SHOPPING_COUNTRY", "in")
LANGUAGE = os.getenv("SHOPPING_LANGUAGE", "en")
RESULT_COUNT = int(os.getenv("SHOPPING_RESULT_COUNT", "20"))
SERPAPI_SEARCH_TIMEOUT_SECONDS = max(
    10, min(int(os.getenv("SERPAPI_SEARCH_TIMEOUT_SECONDS", "45")), 60)
)
SERPAPI_REVIEW_TIMEOUT_SECONDS = max(
    3, min(int(os.getenv("SERPAPI_REVIEW_TIMEOUT_SECONDS", "12")), 30)
)
SERPAPI_LINK_TIMEOUT_SECONDS = max(
    3, min(int(os.getenv("SERPAPI_LINK_TIMEOUT_SECONDS", "12")), 30)
)
MERCHANT_TIMEOUT_SECONDS = max(
    3, min(int(os.getenv("MERCHANT_TIMEOUT_SECONDS", "6")), 30)
)

DATABASE_NAME = os.getenv(
    "SHOPPING_DATABASE_PATH",
    str(BASE_DIR / "database" / "shopping.db"),
)

MODEL_PATH = os.getenv(
    "BUY_MODEL_PATH",
    str(BASE_DIR / "ml" / "models" / "buy_recommendation.pkl"),
)

REVIEW_MODEL_PATH = os.getenv(
    "REVIEW_MODEL_PATH",
    str(BASE_DIR / "ml" / "models" / "review_trust_pipeline.joblib"),
)

REVIEW_METRICS_PATH = os.getenv(
    "REVIEW_METRICS_PATH",
    str(BASE_DIR / "ml" / "models" / "review_model_metrics.json"),
)

CACHE_FOLDER = os.getenv("SHOPPING_CACHE_FOLDER", str(BASE_DIR / "cache"))
CACHE_HOURS = int(os.getenv("SHOPPING_CACHE_HOURS", "6"))
REVIEW_FETCH_MAX_REVIEWS = int(os.getenv("REVIEW_FETCH_MAX_REVIEWS", "100"))
REVIEW_SHADOW_PRODUCT_LIMIT = int(os.getenv("REVIEW_SHADOW_PRODUCT_LIMIT", "1"))
PRODUCT_RISK_MODEL_PATH = os.getenv(
    "PRODUCT_RISK_MODEL_PATH",
    str(BASE_DIR / "ml" / "models" / "product_manipulation_model.joblib"),
)
PRODUCT_RISK_SHADOW_ENABLED = os.getenv("PRODUCT_RISK_SHADOW_ENABLED", "true").lower() in {
    "1", "true", "yes", "on",
}
PRODUCT_RISK_FEATURE_MAX_AGE_HOURS = max(1, int(os.getenv("PRODUCT_RISK_FEATURE_MAX_AGE_HOURS", "24")))

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
API_BASE_URL = os.getenv("SHOPPING_API_BASE_URL", "http://127.0.0.1:8000")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_API_KEYS = tuple(
    dict.fromkeys(
        key.strip()
        for key in (
            os.getenv("GROQ_API_KEYS", "").replace("\n", ",").split(",")
            + [GROQ_API_KEY]
        )
        if key.strip() and not key.strip().startswith("replace_with_")
    )
)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_QUERY_MODEL = os.getenv("GROQ_QUERY_MODEL", "openai/gpt-oss-20b").strip()
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "qwen/qwen3.8-27b").strip()
GROQ_CHAT_FALLBACK_MODEL = os.getenv("GROQ_CHAT_FALLBACK_MODEL", "openai/gpt-oss-120b").strip()
GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
).rstrip("/")
GROQ_ENABLED = os.getenv("GROQ_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
GROQ_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT_SECONDS", "20"))
GROQ_VOICE_MODEL = os.getenv("GROQ_VOICE_MODEL", "whisper-large-v3").strip()
GROQ_VOICE_TIMEOUT_SECONDS = int(os.getenv("GROQ_VOICE_TIMEOUT_SECONDS", "45"))
VOICE_SEARCH_ENABLED = os.getenv("VOICE_SEARCH_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
VOICE_TTS_ENABLED = os.getenv("VOICE_TTS_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
VOICE_MAX_AUDIO_BYTES = max(
    1_000_000,
    min(int(os.getenv("VOICE_MAX_AUDIO_BYTES", "8000000")), 25_000_000),
)
