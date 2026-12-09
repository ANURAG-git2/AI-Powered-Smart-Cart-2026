"""Stable request and response contracts shared with the Streamlit client."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "AI Smart Shopping Assistant API"
    version: str = "0.1.0"
    live_search_configured: bool
    groq_configured: bool = False
    groq_model: str | None = None
    voice_search_configured: bool = False
    voice_model: str | None = None


class VoiceTranscriptionResponse(BaseModel):
    transcript: str = Field(min_length=2, max_length=120)
    model: str
    detected_language: str | None = None
    quality: Literal["GOOD", "REVIEW"] = "GOOD"


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=120)
    limit: int = Field(default=10, ge=1, le=20)
    include_links: bool = True
    include_review_shadow: bool = True
    include_ai_assistant: bool = False


class AgentTraceStep(BaseModel):
    stage: Literal[
        "UNDERSTAND",
        "AI_PLAN",
        "GUARD",
        "SEARCH",
        "ANALYZE",
        "REVIEW",
        "EXPLAIN",
        "FINALIZE",
    ]
    tool: str
    status: Literal[
        "COMPLETED",
        "SKIPPED",
        "DEGRADED",
        "NO_RESULTS",
        "NEEDS_CLARIFICATION",
    ]
    message: str
    evidence: dict = Field(default_factory=dict)


class ProductRiskResult(BaseModel):
    mode: Literal["SHADOW"] = "SHADOW"
    status: Literal["UNAVAILABLE", "LOW_RISK_PRODUCT_PATTERN", "UNCERTAIN", "SUSPICIOUS_PRODUCT_PATTERN"]
    risk_probability: float | None = Field(default=None, ge=0, le=100)
    provider: str
    product_id: str | None = None
    feature_schema: str
    model_version: str | None = None
    feature_count: int = 28
    available_feature_count: int = 0
    missing_features: list[str] = Field(default_factory=list)
    invalid_features: list[str] = Field(default_factory=list)
    deployment_status: Literal["OFFLINE_RESEARCH_MODEL", "FEATURES_UNAVAILABLE", "INVALID_FEATURES", "MODEL_UNAVAILABLE"]
    reason: str
    data_kind: Literal["RESEARCH", "LIVE"] | None = None
    evidence_source: str | None = None
    evidence_observed_at: str | None = None
    ranking_affected: Literal[False] = False
    disclaimer: str


class ProductRiskRequest(BaseModel):
    model_config = {"extra": "forbid", "str_strip_whitespace": True}
    provider: Literal["serpapi", "searchapi", "research"] = "serpapi"
    product_id: str = Field(min_length=1, max_length=200)


class ProductRiskEvent(BaseModel):
    id: int
    search_history_id: int | None = None
    observed_at: str
    result: ProductRiskResult


class ProductRiskEventsResponse(BaseModel):
    total_events: int
    scored_events: int
    unavailable_events: int
    result_counts: dict[str, int]
    reason_counts: dict[str, int]
    events: list[ProductRiskEvent]


class ReviewShadowSummary(BaseModel):
    mode: Literal["SHADOW"] = "SHADOW"
    fetch_status: Literal[
        "ANALYZED",
        "NO_REVIEWS",
        "TOKEN_UNAVAILABLE",
        "CONFIGURATION_ERROR",
        "ERROR",
    ]
    result: Literal["LOW_RISK", "UNCERTAIN", "SUSPICIOUS", "UNAVAILABLE"]
    reported_review_count: int = 0
    reviews_retrieved: int = 0
    reviews_analyzed: int = 0
    coverage: Literal["NONE", "LOW", "MEDIUM", "HIGH"]
    language_coverage: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    languages_detected: dict[str, int] = Field(default_factory=dict)
    trust_score: float | None = None
    suspicious_probability: float | None = None
    promotion_risk: float | None = None
    defamation_risk: float | None = None
    duplicate_ratio: float | None = None
    burst_score: float | None = None
    incentivized_ratio: float | None = None
    reasons: list[str]
    note: str


class QueryRequirement(BaseModel):
    key: str
    label: str
    operator: str
    value: str | int | float
    unit: str | None = None
    mandatory: bool = True
    category_scope: str = "common"
    confidence: float = 1.0
    source_text: str | None = None


class QueryInterpretation(BaseModel):
    original_query: str
    normalized_query: str
    search_query: str
    search_candidates: list[str]
    search_query_used: str
    fallback_used: bool = False
    query_repaired: bool = False
    corrected_query: str | None = None
    repair_source: Literal[
        "AI_QUERY_PLANNER",
        "AI_NO_RESULT_RECOVERY",
        "PROVIDER_SPELLCHECK",
        "RESULT_GROUNDED",
    ] | None = None
    category: str | None = None
    category_detection: Literal["EXACT", "FUZZY", "UNKNOWN"] = "UNKNOWN"
    product_subject: str = ""
    subject_detection: Literal["SCHEMA", "OPEN", "VAGUE"] = "VAGUE"
    subject_confidence: float = 0.0
    brand: str | None = None
    budget_max: int | None = None
    price_min: int | None = None
    price_max: int | None = None
    price_target: int | None = None
    price_intent: Literal["NONE", "MAXIMUM", "RANGE", "AROUND"] = "NONE"
    ranking_preference: Literal["BALANCED", "QUALITY", "LOWEST_PRICE"] = "BALANCED"
    requirements: list[QueryRequirement]
    unparsed_terms: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    interpretation_confidence: Literal["LOW", "MEDIUM", "HIGH"]
    needs_clarification: bool = False
    activated_checks: list[str] = Field(default_factory=list)
    limitations: str


class SpecificationMatchDetail(BaseModel):
    key: str
    label: str
    status: Literal["MATCH", "MISMATCH", "NOT_VERIFIED"]
    required: str
    observed: str
    mandatory: bool = True


class SpecificationMatch(BaseModel):
    status: Literal[
        "EXACT_MATCH",
        "PARTIAL_MATCH",
        "MISMATCH",
        "NOT_VERIFIED",
        "NOT_REQUESTED",
    ]
    score: float | None = None
    mandatory_verified: bool
    matched_count: int
    total_count: int
    details: list[SpecificationMatchDetail]
    observed: dict


class SellerVerification(BaseModel):
    status: Literal[
        "VERIFIED_RETAILER",
        "OFFER_VERIFIED",
        "OFFER_MATCHED",
        "UNVERIFIED",
        "MISSING",
    ]
    score: float
    source: str | None = None
    registry_name: str | None = None
    matched_merchant: str | None = None
    merchant_domain: str | None = None
    offer_matched: bool = False
    live_price_verified: bool = False
    evidence: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    note: str


class ListingRisk(BaseModel):
    status: Literal["LOW_RISK", "VERIFY", "HIGH_RISK"]
    risk_score: float
    trusted_store: bool
    seller_verification: SellerVerification | None = None
    price_to_median_ratio: float | None = None
    condition_terms: list[str]
    signals: list[str]
    evidence_gaps: list[str] = Field(default_factory=list)
    note: str


class PriceComparison(BaseModel):
    position: Literal[
        "LOWEST", "BELOW_MEDIAN", "NEAR_MEDIAN", "ABOVE_MEDIAN", "UNAVAILABLE"
    ]
    peer_lowest: float
    peer_median: float
    difference_from_median_percent: float | None = None
    above_lowest_percent: float | None = None


class QualitySignal(BaseModel):
    status: Literal["STRONG", "MODERATE", "WEAK"]
    score: float
    rating: float | None = None
    review_count: int
    reasons: list[str]
    note: str


class ValueBreakdown(BaseModel):
    version: str = "v2.2-seller-evidence"
    preference: Literal["BALANCED", "QUALITY", "LOWEST_PRICE"]
    weights: dict[str, float]
    price: float
    rating: float
    review_volume: float
    delivery: float
    store_trust: float
    data_confidence: float = 0
    bayesian_rating: float | None = None
    review_evidence_ratio: float = 0
    data_completeness: float = 0
    evidence_status: Literal["SUFFICIENT", "LIMITED", "INSUFFICIENT"] = "INSUFFICIENT"
    evidence_reasons: list[str] = Field(default_factory=list)
    base_total: float = 0
    risk_penalty: float = 0
    penalty_reasons: list[str] = Field(default_factory=list)
    total: float


class GenericRelevance(BaseModel):
    mode: Literal["OPEN_CATEGORY", "NOT_APPLICABLE"]
    status: Literal["RELEVANT", "POSSIBLE", "IRRELEVANT", "NOT_APPLICABLE"]
    score: float | None = None
    product_subject: str | None = None
    matched_terms: list[str]
    missing_terms: list[str]
    accessory_terms: list[str]
    contradiction_terms: list[str] = Field(default_factory=list)
    reasons: list[str]


class ProductResult(BaseModel):
    rank: int
    history_id: int | None = None
    title: str
    source: str
    price: float | None = None
    price_display: str | None = None
    rating: float | None = None
    reviews: int = 0
    delivery: str | None = None
    deal_score: float
    recommendation: Literal["BUY", "WAIT", "AVOID"]
    recommendation_reason: str
    product_link: str | None = None
    real_link: str | None = None
    price_verification: dict[str, Any] | None = None
    thumbnail: str | None = None
    specification_match: SpecificationMatch | None = None
    listing_risk: ListingRisk | None = None
    seller_verification: SellerVerification | None = None
    price_comparison: PriceComparison | None = None
    quality_signal: QualitySignal | None = None
    value_breakdown: ValueBreakdown | None = None
    generic_relevance: GenericRelevance | None = None
    review_shadow: ReviewShadowSummary | None = None
    product_risk_shadow: ProductRiskResult | None = None


class FeedbackStatsResponse(BaseModel):
    total_searches: int = 0
    labeled_rows: int = 0
    helpful_count: int = 0
    not_helpful_count: int = 0
    incorrect_count: int = 0
    unique_queries: int = 0
    min_rows_required: int = 20
    min_queries_required: int = 3
    ready_to_train: bool = False
    missing_requirements: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    interpreted_query: QueryInterpretation
    agent_status: Literal["COMPLETED", "NO_RESULTS", "NEEDS_CLARIFICATION"] = "COMPLETED"
    clarification_question: str | None = None
    agent_trace: list[AgentTraceStep] = Field(default_factory=list)
    ai_explanation: dict | None = None
    total_results: int
    results: list[ProductResult]
    best_product: ProductResult | None = None
    feedback_stats: FeedbackStatsResponse | None = None


class HistoryRecord(BaseModel):
    id: int
    product_name: str
    query_text: str | None = None
    product_title: str | None = None
    store: str | None = None
    price: float | None = None
    rating: float | None = None
    reviews: int = 0
    delivery: str | None = None
    deal_score: float | None = None
    ai_prediction: str | None = None
    confidence: float | None = None
    product_link: str | None = None
    real_link: str | None = None
    review_fetch_status: str | None = None
    review_result: str | None = None
    review_trust_score: float | None = None
    review_suspicious_probability: float | None = None
    user_feedback: Literal["NONE", "HELPFUL", "NOT_HELPFUL", "INCORRECT"] = "NONE"
    feedback_note: str | None = None
    searched_at: str
    updated_at: str | None = None


class HistoryResponse(BaseModel):
    total_records: int
    records: list[HistoryRecord]
    feedback_stats: FeedbackStatsResponse | None = None


class HistoryFeedbackRequest(BaseModel):
    feedback: Literal["NONE", "HELPFUL", "NOT_HELPFUL", "INCORRECT"]
    note: str | None = Field(default=None, max_length=500)


class HistoryDeleteResponse(BaseModel):
    deleted: bool
    record_id: int


class ReviewShadowEvent(BaseModel):
    id: int
    search_history_id: int | None = None
    query_text: str
    product_title: str
    store: str | None = None
    recommendation: Literal["BUY", "WAIT", "AVOID"]
    fetch_status: Literal[
        "ANALYZED",
        "NO_REVIEWS",
        "TOKEN_UNAVAILABLE",
        "CONFIGURATION_ERROR",
        "ERROR",
    ]
    result: Literal["LOW_RISK", "UNCERTAIN", "SUSPICIOUS", "UNAVAILABLE"]
    reviews_retrieved: int
    reviews_analyzed: int
    coverage: Literal["NONE", "LOW", "MEDIUM", "HIGH"]
    language_coverage: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    trust_score: float | None = None
    suspicious_probability: float | None = None
    reasons: list[str] = Field(default_factory=list)
    recommendation_changed: bool = False
    observed_at: str


class ReviewShadowHistoryResponse(BaseModel):
    total_events: int
    analyzed_events: int
    unavailable_events: int
    recommendation_change_violations: int
    result_counts: dict[str, int]
    events: list[ReviewShadowEvent]


class ReviewInput(BaseModel):
    text: str = Field(min_length=10, max_length=10_000)
    rating: float | None = Field(default=None, ge=1, le=5)
    date: str | None = None
    incentivized: bool = False
    source: str | None = None


class ReviewBatchRequest(BaseModel):
    reviews: list[ReviewInput] = Field(min_length=1, max_length=100)


class ReviewAnalysisResult(BaseModel):
    status: Literal["SUSPICIOUS", "UNCERTAIN", "LIKELY_GENUINE"]
    suspicious_probability: float
    trust_score: float
    model_probability: float
    behaviour_risk: float
    evidence_strength: Literal["LOW", "MEDIUM", "HIGH"]
    decision_basis: Literal[
        "LIMITED_SIGNALS", "TEXT_PATTERN_ONLY", "TEXT_AND_BEHAVIOUR"
    ]
    language: Literal["ENGLISH", "HINDI", "HINGLISH", "OTHER", "UNKNOWN"]
    language_coverage: Literal["LOW", "MEDIUM", "HIGH"]
    risk_signal_count: int
    reasons: list[str]
    behaviour_signals: dict


class ReviewBatchResponse(BaseModel):
    reviews_analyzed: int
    coverage: Literal["LOW", "MEDIUM", "HIGH"]
    language_coverage: Literal["LOW", "MEDIUM", "HIGH"]
    languages_detected: dict[str, int]
    trust_score: float
    suspicious_probability: float
    promotion_risk: float
    defamation_risk: float
    duplicate_ratio: float
    burst_score: float
    incentivized_ratio: float
    rating_mismatch_ratio: float
    negative_attack_ratio: float
    reasons: list[str]
    review_results: list[ReviewAnalysisResult]
    disclaimer: str


class VoiceTtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1800)
    language: Literal["hi", "gu", "mr", "hinglish", "en"] = "hi"
    voice: str | None = Field(default=None, max_length=80)


class VoiceTtsResponse(BaseModel):
    audio_base64: str
    mime_type: str = "audio/mpeg"
    voice: str
    language: str


class VoiceChatResponse(BaseModel):
    user_transcript: str
    language: Literal["hi", "gu", "mr", "hinglish"]
    intent: Literal["SEARCH", "PRODUCT_QA", "REPEAT_LIST", "CLARIFY"]
    reply_text: str
    audio_base64: str | None = None
    audio_mime_type: str | None = None
    tts_voice: str | None = None
    selected_product_index: int | None = None
    requested_fields: list[str] = Field(default_factory=list)
    search_query: str | None = None
    search_response: SearchResponse | None = None
    model_used: str | None = None
    key_status: dict[str, Any] = Field(default_factory=dict)
