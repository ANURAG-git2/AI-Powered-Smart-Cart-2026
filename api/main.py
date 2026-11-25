"""FastAPI entrypoint for the first production-ready vertical slice."""

import logging
from collections import Counter
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from api.schemas import (
    HealthResponse,
    HistoryDeleteResponse,
    HistoryFeedbackRequest,
    HistoryRecord,
    HistoryResponse,
    ProductResult,
    ProductRiskRequest,
    ProductRiskResult,
    ProductRiskEventsResponse,
    ReviewBatchRequest,
    ReviewBatchResponse,
    ReviewShadowHistoryResponse,
    SearchRequest,
    SearchResponse,
    VoiceTranscriptionResponse,
)
from agents.shopping_agent import ShoppingAgent
from ai.review_detector import ReviewModelUnavailable, get_review_detector
from config import (
    GROQ_API_KEY,
    GROQ_ENABLED,
    GROQ_MODEL,
    GROQ_VOICE_MODEL,
    REVIEW_SHADOW_PRODUCT_LIMIT,
    PRODUCT_RISK_SHADOW_ENABLED,
    SERPAPI_KEY,
)
from database.database import ShoppingDatabase
from services.deal_score import extract_price, extract_reviews
from services.product_search import ProductSearchService, SearchConfigurationError
from services.immersive_reviews import ImmersiveReviewService
from services.product_risk import ProductRiskService
from ai.product_manipulation_detector import ProductModelUnavailable
from ai.product_risk_contract import FEATURE_NAMES, FEATURE_SCHEMA
from llm.groq_helper import GroqShoppingAssistant
from services.voice_search import (
    GroqVoiceTranscriber,
    VoiceProviderError,
    VoiceSearchError,
    VoiceSearchUnavailable,
)


logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Smart Shopping Assistant API",
    description="Product search, deal scoring, recommendations, and history.",
    version="0.1.0",
)


def get_search_service() -> ProductSearchService:
    """Factory kept separate so tests and the future agent can inject a tool."""

    return ProductSearchService()


@lru_cache(maxsize=1)
def get_review_service() -> ImmersiveReviewService:
    """Factory keeps SerpAPI review fetching replaceable in offline tests."""

    return ImmersiveReviewService()


def get_product_risk_service() -> ProductRiskService:
    return ProductRiskService(database_factory=ShoppingDatabase)


def get_voice_transcriber() -> GroqVoiceTranscriber:
    return GroqVoiceTranscriber()


def get_shopping_agent() -> ShoppingAgent:
    """Compose replaceable tools into the bounded shopping agent."""

    return ShoppingAgent(
        search_service=get_search_service(),
        review_service=get_review_service(),
        detector=get_review_detector(),
        groq_assistant=GroqShoppingAssistant(),
        review_product_limit=REVIEW_SHADOW_PRODUCT_LIMIT,
        product_risk_service=(get_product_risk_service() if PRODUCT_RISK_SHADOW_ENABLED else None),
    )


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_product_result(product: dict[str, Any], rank: int) -> ProductResult:
    raw_price = extract_price(product.get("price"))
    price = None if raw_price == 999999 else raw_price

    recommendation = str(product.get("prediction", "AVOID")).upper()
    if recommendation not in {"BUY", "WAIT", "AVOID"}:
        recommendation = "AVOID"

    return ProductResult(
        rank=rank,
        title=str(product.get("title") or "Untitled product"),
        source=str(product.get("source") or "Unknown store"),
        price=price,
        price_display=f"₹{price:,.0f}" if price is not None else None,
        rating=_optional_float(product.get("rating")),
        reviews=extract_reviews(product.get("reviews")),
        delivery=str(product.get("delivery")) if product.get("delivery") else None,
        deal_score=float(product.get("deal_score") or 0),
        recommendation=recommendation,
        recommendation_reason=str(
            product.get("recommendation_reason") or "Limited data"
        ),
        product_link=product.get("product_link"),
        real_link=product.get("real_link"),
        price_verification=product.get("price_verification"),
        thumbnail=product.get("thumbnail"),
        specification_match=product.get("specification_match"),
        listing_risk=product.get("listing_risk"),
        seller_verification=product.get("seller_verification"),
        price_comparison=product.get("price_comparison"),
        quality_signal=product.get("quality_signal"),
        value_breakdown=product.get("value_breakdown"),
        generic_relevance=product.get("generic_relevance"),
        review_shadow=product.get("review_shadow"),
        product_risk_shadow=product.get("product_risk_shadow"),
    )


def _save_results(query: str, results: list[ProductResult]) -> None:
    with ShoppingDatabase() as database:
        for product in results:
            shadow = (
                product.review_shadow.model_dump()
                if product.review_shadow is not None
                else None
            )
            history_id = database.save_search(
                product_name=query,
                store=product.source,
                price=product.price or 0,
                rating=product.rating or 0,
                reviews=product.reviews,
                delivery=product.delivery,
                deal_score=product.deal_score,
                ai_prediction=product.recommendation,
                query_text=query,
                product_title=product.title,
                product_link=product.product_link,
                real_link=product.real_link,
                review_fetch_status=(shadow or {}).get("fetch_status"),
                review_result=(shadow or {}).get("result"),
                review_trust_score=(shadow or {}).get("trust_score"),
                review_suspicious_probability=(shadow or {}).get(
                    "suspicious_probability"
                ),
            )
            if shadow is not None:
                database.save_review_shadow_event(
                    search_history_id=history_id,
                    query_text=query,
                    product_title=product.title,
                    store=product.source,
                    recommendation=product.recommendation,
                    shadow=shadow,
                    recommendation_changed=False,
                )
            if product.product_risk_shadow is not None:
                database.save_product_risk_event(product.product_risk_shadow.model_dump(), history_id)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    return HealthResponse(
        live_search_configured=bool(SERPAPI_KEY),
        groq_configured=bool(GROQ_ENABLED and GROQ_API_KEY),
        groq_model=GROQ_MODEL if GROQ_ENABLED and GROQ_API_KEY else None,
        voice_search_configured=get_voice_transcriber().configured,
        voice_model=GROQ_VOICE_MODEL if get_voice_transcriber().configured else None,
    )


@app.post(
    "/api/v1/voice/transcribe",
    response_model=VoiceTranscriptionResponse,
    tags=["Shopping"],
)
async def transcribe_voice(file: UploadFile = File(...)) -> VoiceTranscriptionResponse:
    """Transcribe one short recording in memory; audio is not persisted."""

    transcriber = get_voice_transcriber()
    try:
        audio = await file.read(transcriber.max_audio_bytes + 1)
        result = transcriber.transcribe(
            audio,
            filename=file.filename or "voice-search.wav",
            content_type=file.content_type or "application/octet-stream",
        )
    except VoiceSearchUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except VoiceSearchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VoiceProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        await file.close()
    return VoiceTranscriptionResponse(**result.to_dict())


@app.post("/api/v1/search", response_model=SearchResponse, tags=["Shopping"])
def search_products(request: SearchRequest) -> SearchResponse:
    query = request.query.strip()
    if len(query) < 2:
        raise HTTPException(status_code=422, detail="Enter at least 2 characters.")

    try:
        agent_result = get_shopping_agent().run(
            query,
            limit=request.limit,
            include_links=request.include_links,
            include_review_shadow=request.include_review_shadow,
            use_ai_assistant=request.include_ai_assistant,
        )
        interpreted_query = agent_result["interpreted_query"]
        analyzed = agent_result["products"]
    except SearchConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Product search failed for query=%r", query)
        raise HTTPException(
            status_code=502,
            detail="Product provider is temporarily unavailable. Please retry.",
        ) from exc

    results = [
        _to_product_result(product, rank)
        for rank, product in enumerate(analyzed[: request.limit], start=1)
    ]

    if results:
        try:
            _save_results(query, results)
        except Exception:
            # Search/ranking is the primary user action. A temporary SQLite or
            # OneDrive lock may skip history, but must not discard valid live
            # products that have already been computed.
            logger.exception("Search history persistence failed for query=%r", query)

    return SearchResponse(
        query=query,
        interpreted_query=interpreted_query,
        agent_status=agent_result["status"],
        clarification_question=agent_result.get("clarification_question"),
        agent_trace=agent_result["trace"],
        ai_explanation=agent_result.get("ai_explanation"),
        total_results=len(results),
        results=results,
        best_product=results[0] if results else None,
    )


@app.get("/api/v1/history", response_model=HistoryResponse, tags=["Shopping"])
def search_history(
    limit: int = Query(default=50, ge=1, le=200),
) -> HistoryResponse:
    with ShoppingDatabase() as database:
        records = database.get_history_records(limit=limit)

    return HistoryResponse(total_records=len(records), records=records)


@app.get(
    "/api/v1/history/{record_id}",
    response_model=HistoryRecord,
    tags=["Shopping"],
)
def search_history_record(record_id: int) -> HistoryRecord:
    with ShoppingDatabase() as database:
        record = database.get_history_record(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="History record not found.")
    return HistoryRecord(**record)


@app.patch(
    "/api/v1/history/{record_id}/feedback",
    response_model=HistoryRecord,
    tags=["Shopping"],
)
def update_history_feedback(
    record_id: int,
    request: HistoryFeedbackRequest,
) -> HistoryRecord:
    note = request.note.strip() if request.note else None
    with ShoppingDatabase() as database:
        record = database.update_history_feedback(
            record_id,
            feedback=request.feedback,
            note=note or None,
        )
    if record is None:
        raise HTTPException(status_code=404, detail="History record not found.")
    return HistoryRecord(**record)


@app.delete(
    "/api/v1/history/{record_id}",
    response_model=HistoryDeleteResponse,
    tags=["Shopping"],
)
def delete_history_record(record_id: int) -> HistoryDeleteResponse:
    with ShoppingDatabase() as database:
        deleted = database.delete_history_record(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="History record not found.")
    return HistoryDeleteResponse(deleted=True, record_id=record_id)


@app.get(
    "/api/v1/review-shadow/events",
    response_model=ReviewShadowHistoryResponse,
    tags=["Review Trust"],
)
def review_shadow_events(
    limit: int = Query(default=100, ge=1, le=500),
) -> ReviewShadowHistoryResponse:
    with ShoppingDatabase() as database:
        events = database.get_review_shadow_events(limit=limit)

    result_counts = {
        status: sum(event.get("result") == status for event in events)
        for status in ("LOW_RISK", "UNCERTAIN", "SUSPICIOUS", "UNAVAILABLE")
    }
    return ReviewShadowHistoryResponse(
        total_events=len(events),
        analyzed_events=sum(
            event.get("fetch_status") == "ANALYZED" for event in events
        ),
        unavailable_events=sum(
            event.get("result") == "UNAVAILABLE" for event in events
        ),
        recommendation_change_violations=sum(
            bool(event.get("recommendation_changed")) for event in events
        ),
        result_counts=result_counts,
        events=events,
    )


@app.get("/api/v1/products/risk/model", tags=["Product Risk"])
def product_risk_model_status() -> dict:
    service = get_product_risk_service()
    try:
        version = service.detector.model_version
    except ProductModelUnavailable:
        return {"available": False, "mode": "SHADOW", "reason": "MODEL_UNAVAILABLE",
                "feature_schema": FEATURE_SCHEMA, "required_features": FEATURE_NAMES}
    return {
        "available": True, "mode": "SHADOW", "model_version": version,
        "feature_schema": FEATURE_SCHEMA, "required_features": FEATURE_NAMES,
        "feature_count": len(FEATURE_NAMES), "automatic_search_check": PRODUCT_RISK_SHADOW_ENABLED,
        "live_accuracy_validated": False, "ranking_affected": False,
        "feature_import": "Local CLI only; no feature or pickle uploads accepted by the API.",
    }


@app.post("/api/v1/products/risk/analyze", response_model=ProductRiskResult, tags=["Product Risk"])
def analyze_product_risk(request: ProductRiskRequest) -> ProductRiskResult:
    with ShoppingDatabase() as database:
        result = get_product_risk_service().analyze(request.provider, request.product_id, database=database)
        database.save_product_risk_event(result)
    return ProductRiskResult(**result)


@app.get("/api/v1/products/risk/events", response_model=ProductRiskEventsResponse, tags=["Product Risk"])
def product_risk_events(limit: int = Query(default=100, ge=1, le=500)) -> ProductRiskEventsResponse:
    with ShoppingDatabase() as database:
        events = database.get_product_risk_events(limit)
    scored = sum(event["result"]["risk_probability"] is not None for event in events)
    return ProductRiskEventsResponse(
        total_events=len(events), scored_events=scored, unavailable_events=len(events) - scored,
        result_counts=dict(Counter(event["result"]["status"] for event in events)),
        reason_counts=dict(Counter(event["result"]["reason"] for event in events)), events=events,
    )


@app.post(
    "/api/v1/reviews/analyze",
    response_model=ReviewBatchResponse,
    tags=["Review Trust"],
)
def analyze_reviews(request: ReviewBatchRequest) -> ReviewBatchResponse:
    try:
        summary = get_review_detector().analyze_batch(
            [review.model_dump() for review in request.reviews]
        )
    except ReviewModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Review trust analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Review analysis temporarily unavailable.",
        ) from exc

    return ReviewBatchResponse(**summary)
