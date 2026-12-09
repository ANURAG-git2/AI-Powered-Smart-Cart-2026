"""Regional, zero-typing conversational voice shopping chatbot engine.

Supports Hindi (hi), Gujarati (gu), Marathi (mr), and Hinglish (hinglish):
- Resolves positional follow-ups ("second product", "બીજો પ્રોડક્ટ", "दुसरा प्रोडक्ट", "दूसरा प्रोडक्ट")
- Answers ONLY the specific detail(s) asked by the user strictly in the selected language
- Triggers fresh product searches via ShoppingAgent when the user asks for a new product
- Uses Groq open-source models (Qwen3 / Llama 3.3) with automatic multi-key rotation
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from config import (
    GROQ_API_KEY,
    GROQ_API_KEYS,
    GROQ_BASE_URL,
    GROQ_CHAT_FALLBACK_MODEL,
    GROQ_CHAT_MODEL,
    GROQ_TIMEOUT_SECONDS,
)
from llm.groq_keys import (
    GroqKeyPool,
    GroqQuotaExhaustedError,
    parse_groq_api_keys,
    run_with_groq_key_rotation,
)


RequestRunner = Callable[..., Any]
SearchCallback = Callable[[str], dict[str, Any]]
ReviewFetcher = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class LanguageProfile:
    code: str
    label: str
    native_label: str
    tts_voice: str
    script_instruction: str
    greeting: str
    no_products_reply: str
    out_of_range_template: str
    clarify_reply: str


CHAT_LANGUAGES: dict[str, LanguageProfile] = {
    "hi": LanguageProfile(
        code="hi",
        label="Hindi",
        native_label="हिन्दी",
        tts_voice="hi-IN-SwaraNeural",
        script_instruction=(
            "Respond strictly and ONLY in Hindi using Devanagari script (देवनागरी). "
            "Do NOT use English sentences or Hinglish; write product numbers and prices naturally for Hindi speech."
        ),
        greeting="नमस्ते! बोलकर बताइए, आप कौन-सा प्रोडक्ट ढूंढ रहे हैं?",
        no_products_reply="अभी कोई प्रोडक्ट लिस्ट नहीं है। पहले बोलकर कोई प्रोडक्ट सर्च करें।",
        out_of_range_template="लिस्ट में केवल {count} प्रोडक्ट हैं। कृपया 1 से {count} के बीच का नंबर बोलें।",
        clarify_reply="माफ़ कीजिए, मैं समझ नहीं पाई। कृपया प्रोडक्ट का नाम या नंबर फिर से बोलें।",
    ),
    "gu": LanguageProfile(
        code="gu",
        label="Gujarati",
        native_label="ગુજરાતી",
        tts_voice="gu-IN-DhwaniNeural",
        script_instruction=(
            "Respond strictly and ONLY in Gujarati using Gujarati script (ગુજરાતી લિપિ). "
            "Do NOT reply in Hindi or English; write numbers and prices naturally for Gujarati speech."
        ),
        greeting="નમસ્તે! બોલીને જણાવો, તમે કયો પ્રોડક્ટ શોધી રહ્યા છો?",
        no_products_reply="હાલમાં કોઈ પ્રોડક્ટ લિસ્ટ નથી. પહેલા બોલીને કોઈ પ્રોડક્ટ શોધો.",
        out_of_range_template="લિસ્ટમાં માત્ર {count} પ્રોડક્ટ છે. કૃપા કરીને 1 થી {count} વચ્ચેનો નંબર બોલો.",
        clarify_reply="માફ કરશો, હું સમજી શકી નહીં. કૃપા કરીને પ્રોડક્ટનું નામ કે નંબર ફરીથી બોલો.",
    ),
    "mr": LanguageProfile(
        code="mr",
        label="Marathi",
        native_label="मराठी",
        tts_voice="mr-IN-AarohiNeural",
        script_instruction=(
            "Respond strictly and ONLY in Marathi using Devanagari script (मराठी देवनागरी). "
            "Do NOT reply in Hindi or English; write numbers and prices naturally for Marathi speech."
        ),
        greeting="नमस्कार! बोलून सांगा, तुम्ही कोणता प्रोडक्ट शोधत आहात?",
        no_products_reply="सध्या कोणतीही प्रोडक्ट यादी नाही. आधी बोलून प्रोडक्ट शोधा.",
        out_of_range_template="यादीत फक्त {count} प्रोडक्ट्स आहेत. कृपया 1 ते {count} मधला नंबर सांगा.",
        clarify_reply="माफ करा, मला समजले नाही. कृपया प्रोडक्टचे नाव किंवा नंबर पुन्हा बोला.",
    ),
    "hinglish": LanguageProfile(
        code="hinglish",
        label="Hinglish",
        native_label="Hinglish",
        tts_voice="hi-IN-SwaraNeural",
        script_instruction=(
            "Respond strictly and ONLY in natural conversational Hinglish (Roman script mixing simple Hindi "
            "and common e-commerce words like price, rating, reviews, details). Do NOT switch to pure English."
        ),
        greeting="Namaste! Bolkar batayein, aapko kaunsa product search karna hai?",
        no_products_reply="Abhi koi product list nahi hai. Pehle bolkar koi product search karein.",
        out_of_range_template="List mein sirf {count} products hain. Please 1 se {count} ke beech ka number bolein.",
        clarify_reply="Sorry, main samajh nahi paayi. Please product ka naam ya number phir se bolein.",
    ),
}

DEFAULT_LANGUAGE_CODE = "hi"

_ORDINAL_TERMS: list[tuple[int, tuple[str, ...]]] = [
    (1, ("पहला", "पहले", "पहली", "पहेला", "પહેલો", "પહેલા", "પહેલી", "પ્રથમ", "पहिला", "पहिल्या", "पहिली", "first", "1st", "pehla", "pehle", "pahla", "one")),
    (2, ("दूसरा", "दूसरे", "दूसरी", "दुसरा", "दुसरे", "दुसरी", "दुसऱ्या", "બીજો", "બીજા", "બીજી", "second", "2nd", "doosra", "doosre", "dusra", "dusre", "two")),
    (3, ("तीसरा", "तीसरे", "तीसरी", "तिसरा", "तिसऱ्या", "तिसरी", "ત્રીજો", "ત્રીજા", "ત્રીજી", "third", "3rd", "teesra", "teesre", "tisra", "tisre", "three")),
    (4, ("चौथा", "चौथे", "चौथी", "ચોથો", "ચોથા", "ચોથી", "fourth", "4th", "chautha", "chauthe", "four")),
    (5, ("पांचवा", "पाँचवा", "पांचवें", "पाचवा", "पाचव्या", "पाचवी", "પાંચમો", "પાંચમા", "પાંચમી", "fifth", "5th", "paanchva", "panchva", "five")),
    (6, ("छठा", "छठे", "छठी", "सहावा", "सहाव्या", "છઠ્ઠો", "છઠ્ઠા", "sixth", "6th", "chhatha")),
    (7, ("सातवां", "सातवें", "सातवा", "सातव्या", "સાતમો", "સાતમા", "seventh", "7th", "saatva")),
    (8, ("आठवां", "आठवें", "आठवा", "आठव्या", "આઠમો", "આઠમા", "eighth", "8th", "aathva")),
    (9, ("नौवां", "नौवें", "नववा", "नवव्या", "નવમો", "નવમા", "ninth", "9th", "nauva")),
    (10, ("दसवां", "दसवें", "दहावा", "दहाव्या", "દસમો", "દસમા", "tenth", "10th", "dasva")),
]

_NUMBER_REF_RE = re.compile(
    r"(?:#|number\s*|no\.?\s*|item\s*|product\s*|प्रोडक्ट\s*|પ્રોડક્ટ\s*|નંબર\s*|नंबर\s*)(\d{1,2})\b",
    re.IGNORECASE,
)
_BARE_ORDINAL_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)

_FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "price": ("price", "cost", "rate", "rupee", "rupees", "mrp", "कितने", "कीमत", "दाम", "भाव", "प्राइस", "કિંમત", "ભાવ", "પ્રાઈસ", "किंमत", "किती"),
    "rating": ("rating", "ratings", "star", "stars", "रेटिंग", "स्टार", "રેટિંગ", "સ્ટાર"),
    "reviews": ("review", "reviews", "feedback", "comment", "comments", "रिव्यू", "रिव्यूज", "समीक्षा", "ફીડબેક", "રિવ્યૂ", "રિવ્યુ", "रिव्ह्यू", "अभिप्राय"),
    "details": ("detail", "details", "spec", "specs", "specification", "specifications", "feature", "features", "describe", "about", "विवरण", "डिटेल", "डिटेल्स", "जानकारी", "स्पेसिफिकेशन", "વિગત", "વિગતો", "માહિતી", "माहिती", "तपशील", "सब कुछ", "બધી વિગતો", "सर्व माहिती"),
    "recommendation": ("buy", "should i buy", "worth", "recommend", "recommendation", "verdict", "खरीदना", "खरीदूं", "लेना चाहिए", "ખરીદવું", "લેવું જોઈએ", "घ्यावे का", "खरेदी"),
    "seller": ("seller", "store", "delivery", "merchant", "website", "where", "सेलर", "स्टोर", "डिलीवरी", "कहां", "દુકાન", "સ્ટોર", "ડિલિવરી", "दुकान", "विक्रेता"),
}

_SEARCH_VERB_MARKERS = (
    "search", "find", "show", "buy", "chahiye", "dikhao", "batao", "suggest",
    "दिखाओ", "दिखाइए", "चाहिए", "ढूंढो", "खोजो", "बताओ", "लाओ",
    "બતાવો", "શોધો", "જોઈએ", "દેખાડો", "આપો",
    "दाखव", "दाखवा", "शोध", "शोधा", "पाहिजे", "हवे",
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def normalize_chat_language(language: str | None) -> LanguageProfile:
    code = str(language or DEFAULT_LANGUAGE_CODE).strip().casefold()
    return CHAT_LANGUAGES.get(code, CHAT_LANGUAGES[DEFAULT_LANGUAGE_CODE])


def extract_ordinal_index(text: str) -> int | None:
    """Resolve 1-based product index from regional/English ordinal phrases."""

    lowered = str(text or "").casefold()
    if not lowered.strip():
        return None

    for idx, terms in _ORDINAL_TERMS:
        for term in terms:
            if term in lowered:
                return idx

    match = _NUMBER_REF_RE.search(lowered) or _BARE_ORDINAL_RE.search(lowered)
    if match:
        value = int(match.group(1))
        if 1 <= value <= 20:
            return value
    return None


def extract_requested_fields(text: str) -> list[str]:
    """Identify which product attributes the user explicitly asked about."""

    lowered = str(text or "").casefold()
    found: list[str] = []
    for field_name, keywords in _FIELD_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            found.append(field_name)

    if "all" in found:
        return ["all"]
    return found


def _strip_think_tags(content: str) -> str:
    return _THINK_TAG_RE.sub("", str(content or "")).strip()


def _extract_json_object(content: str) -> dict[str, Any]:
    cleaned = _strip_think_tags(content)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response did not contain a valid JSON object.")


def _compact_product_summary(product: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "title": str(product.get("title") or "Untitled product")[:140],
        "price": product.get("price_display") or product.get("price"),
        "rating": product.get("rating"),
        "reviews_count": product.get("reviews"),
        "store": product.get("source"),
        "recommendation": product.get("recommendation"),
    }


def _build_scoped_product_context(
    product: dict[str, Any],
    index: int,
    requested_fields: list[str],
    review_snippets: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Include ONLY the fields the user asked for (plus title/index for clarity)."""

    fields = set(requested_fields or ["details"])
    want_all = "all" in fields or ("details" in fields and len(fields) == 1 and not fields - {"details"})
    # When user asks specifically for "details", also include core product identity/specs
    # without dumping reviews/price unless requested or part of full details.
    context: dict[str, Any] = {
        "index": index,
        "title": str(product.get("title") or "Untitled product"),
    }

    if want_all or "price" in fields:
        context["price"] = product.get("price_display") or product.get("price") or "Unavailable"
        price_cmp = product.get("price_comparison") or {}
        if isinstance(price_cmp, dict) and price_cmp.get("verdict"):
            context["price_comparison_note"] = price_cmp.get("verdict")

    if want_all or "details" in fields:
        context["store"] = product.get("source")
        context["delivery"] = product.get("delivery")
        spec = product.get("specification_match") or {}
        if isinstance(spec, dict) and spec.get("details"):
            context["specifications"] = [
                {
                    "label": d.get("label"),
                    "status": d.get("status"),
                    "observed": d.get("observed"),
                }
                for d in (spec.get("details") or [])[:6]
                if isinstance(d, dict)
            ]
        if product.get("recommendation_reason"):
            context["summary_reason"] = product.get("recommendation_reason")

    if want_all or "rating" in fields or "reviews" in fields:
        context["rating"] = product.get("rating")
        context["review_count"] = product.get("reviews")

    if want_all or "reviews" in fields:
        review_shadow = product.get("review_shadow") or {}
        if isinstance(review_shadow, dict) and review_shadow:
            context["review_trust_check"] = {
                "result": review_shadow.get("result"),
                "trust_score": review_shadow.get("trust_score"),
                "reasons": (review_shadow.get("reasons") or [])[:3],
                "note": review_shadow.get("note"),
            }
        if review_snippets:
            context["customer_reviews"] = [
                {
                    "rating": r.get("rating"),
                    "title": r.get("title"),
                    "text": str(r.get("text") or "")[:220],
                }
                for r in review_snippets[:4]
                if isinstance(r, dict)
            ]

    if want_all or "recommendation" in fields:
        context["recommendation"] = product.get("recommendation")
        context["recommendation_reason"] = product.get("recommendation_reason")
        context["deal_score"] = product.get("deal_score")

    if want_all or "seller" in fields:
        context["store"] = product.get("source")
        context["delivery"] = product.get("delivery")
        seller = product.get("seller_verification") or {}
        if isinstance(seller, dict) and seller.get("status"):
            context["seller_status"] = seller.get("status")
        listing = product.get("listing_risk") or {}
        if isinstance(listing, dict) and listing.get("status"):
            context["listing_risk"] = listing.get("status")

    return context


@dataclass
class VoiceChatResult:
    user_transcript: str
    language: str
    intent: str
    reply_text: str
    selected_product_index: int | None = None
    requested_fields: list[str] = field(default_factory=list)
    search_query: str | None = None
    search_response: dict[str, Any] | None = None
    model_used: str | None = None
    key_status: dict[str, Any] = field(default_factory=dict)


class GroqVoiceChatEngine:
    """Conversational regional voice assistant backed by Groq Qwen3 / Llama 3.3."""

    def __init__(
        self,
        *,
        api_key: str = GROQ_API_KEY,
        api_keys: tuple[str, ...] | list[str] | None = None,
        base_url: str = GROQ_BASE_URL,
        model: str = GROQ_CHAT_MODEL,
        fallback_model: str = GROQ_CHAT_FALLBACK_MODEL,
        timeout_seconds: int = GROQ_TIMEOUT_SECONDS,
        request_runner: RequestRunner = requests.post,
    ) -> None:
        self.api_key = str(api_key).strip()
        if api_keys is not None:
            initial_keys = parse_groq_api_keys(api_keys, self.api_key)
            read_live = False
        elif self.api_key != GROQ_API_KEY:
            initial_keys = parse_groq_api_keys(self.api_key)
            read_live = False
        else:
            initial_keys = parse_groq_api_keys(GROQ_API_KEYS, self.api_key)
            read_live = True
        self.key_pool = GroqKeyPool(initial_keys, read_env_live=read_live)
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model).strip() or "qwen/qwen3.8-27b"
        self.fallback_model = str(fallback_model).strip() or "openai/gpt-oss-120b"
        self.timeout_seconds = max(5, min(int(timeout_seconds), 60))
        self.request_runner = request_runner

    def _chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int = 450,
        json_mode: bool = False,
        api_key_override: str | None = None,
    ) -> tuple[str, str]:
        models_to_try = list(
            dict.fromkeys(
                m
                for m in (
                    self.model,
                    self.fallback_model,
                    "qwen/qwen3.8-27b",
                    "openai/gpt-oss-120b",
                    "openai/gpt-oss-20b",
                )
                if m
            )
        )

        last_exc: Exception | None = None
        for model_name in models_to_try:
            body: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.15 if json_mode else 0.25,
                "max_completion_tokens": max_tokens,
            }
            if model_name.startswith("openai/gpt-oss"):
                body["reasoning_effort"] = "low"
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            try:
                response, _used_key = run_with_groq_key_rotation(
                    self.key_pool,
                    lambda key: self.request_runner(
                        f"{self.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                        },
                        json=body,
                        timeout=self.timeout_seconds,
                    ),
                    override_key=api_key_override,
                )
                payload = response.json()
                raw_content = _strip_think_tags(payload["choices"][0]["message"]["content"])
                if not raw_content:
                    raise ValueError("Model returned empty content.")
                return raw_content, model_name
            except GroqQuotaExhaustedError:
                raise
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
                last_exc = exc
                continue

        raise RuntimeError("Voice chat model is temporarily unavailable.") from last_exc

    def _classify_turn(
        self,
        *,
        user_text: str,
        profile: LanguageProfile,
        products: list[dict[str, Any]],
        active_product_index: int | None,
        history: list[dict[str, str]],
        api_key_override: str | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        det_index = extract_ordinal_index(user_text)
        det_fields = extract_requested_fields(user_text)

        if not self.key_pool.ordered_candidates(override_key=api_key_override):
            raise GroqQuotaExhaustedError(
                "No Groq API key is configured. Add GROQ_API_KEY in .env or paste a new key."
            )

        compact_products = [
            _compact_product_summary(item, idx)
            for idx, item in enumerate(products[:15], start=1)
        ]
        recent_history = [
            {"role": str(m.get("role", "user")), "text": str(m.get("text", ""))[:180]}
            for m in (history or [])[-4:]
            if isinstance(m, dict)
        ]

        system_prompt = (
            "You are the intent router for an Indian voice-first e-commerce shopping chatbot. "
            "Classify the user's spoken query into a strict JSON object with keys:\n"
            '  "intent": one of "SEARCH", "PRODUCT_QA", "REPEAT_LIST", "CLARIFY"\n'
            '  "search_query": short clean English product search string for Google Shopping India (e.g. "laptop under 50000", "cotton t-shirt under 1500") if intent is SEARCH, else ""\n'
            '  "product_index": 1-based integer if user refers to a product by position (1st/2nd/3rd/पहला/दूसरा/બીજો/दुसरा) or follow-up pronoun when active_product_index is set; else null\n'
            '  "requested_fields": array containing ONLY the specific fields asked by the user from ["price", "details", "rating", "reviews", "recommendation", "seller", "all"]. '
            'If user asks only for price, return ["price"]. If they ask for full details/everything/tell me about it, return ["price", "details", "rating", "reviews"].\n'
            "Rules:\n"
            "- If products is empty OR user is asking to find/show/buy a new product type, intent MUST be SEARCH.\n"
            "- If user asks about an existing ranked product (by ordinal, name, or follow-up pronoun like 'uska price'/'its rating'), intent MUST be PRODUCT_QA.\n"
            "- Output JSON only."
        )
        user_payload = {
            "user_language": profile.code,
            "user_spoken_text": user_text,
            "active_product_index": active_product_index,
            "has_products": bool(products),
            "products_count": len(products),
            "products_preview": compact_products,
            "recent_history": recent_history,
        }

        try:
            raw, model_used = self._chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                max_tokens=512,
                json_mode=True,
                api_key_override=api_key_override,
            )
            parsed = _extract_json_object(raw)
        except GroqQuotaExhaustedError:
            raise
        except Exception:
            # Deterministic fallback if LLM output wasn't valid JSON
            if products and (det_index is not None or (det_fields and not any(v in user_text.casefold() for v in _SEARCH_VERB_MARKERS))):
                parsed = {
                    "intent": "PRODUCT_QA",
                    "search_query": "",
                    "product_index": det_index or active_product_index or 1,
                    "requested_fields": det_fields or ["price", "details", "rating", "reviews"],
                }
            else:
                parsed = {
                    "intent": "SEARCH",
                    "search_query": user_text.strip(),
                    "product_index": None,
                    "requested_fields": [],
                }
            return parsed, None

        intent = str(parsed.get("intent") or "SEARCH").upper()
        if intent not in {"SEARCH", "PRODUCT_QA", "REPEAT_LIST", "CLARIFY"}:
            intent = "PRODUCT_QA" if (products and det_index is not None) else "SEARCH"

        # Reinforce ordinal/fields deterministically so positional queries never drift.
        llm_index = parsed.get("product_index")
        resolved_index = det_index if det_index is not None else (
            int(llm_index) if isinstance(llm_index, (int, float)) and int(llm_index) >= 1 else None
        )
        if intent == "PRODUCT_QA" and resolved_index is None:
            resolved_index = active_product_index or (1 if products else None)
        if det_index is not None and products and intent == "SEARCH":
            # Explicit ordinal when products exist ("second product details") is almost always PRODUCT_QA.
            if not any(term in user_text.casefold() for term in ("new search", "नया सर्च", "નવું શોધ", "नवीन शोध")):
                intent = "PRODUCT_QA"
                resolved_index = det_index

        llm_fields = [
            str(f).strip().casefold()
            for f in (parsed.get("requested_fields") or [])
            if str(f).strip().casefold() in {"price", "details", "rating", "reviews", "recommendation", "seller", "all"}
        ]
        # Prefer explicit user-matched fields when deterministic detected specific ones.
        final_fields = det_fields if det_fields else (llm_fields or ["price", "details", "rating", "reviews"])

        return {
            "intent": intent,
            "search_query": str(parsed.get("search_query") or user_text).strip()[:120],
            "product_index": resolved_index,
            "requested_fields": final_fields,
        }, model_used

    def _compose_product_qa_reply(
        self,
        *,
        user_text: str,
        profile: LanguageProfile,
        product: dict[str, Any],
        index: int,
        requested_fields: list[str],
        review_snippets: list[dict[str, Any]] | None,
        api_key_override: str | None = None,
    ) -> tuple[str, str]:
        scoped_data = _build_scoped_product_context(
            product,
            index,
            requested_fields,
            review_snippets=review_snippets,
        )
        system_prompt = (
            f"You are Smart Cart's voice shopping assistant.\n"
            f"LANGUAGE RULE: {profile.script_instruction}\n"
            "STRICT SCOPE RULE: Answer ONLY the specific question or requested details the user asked for, "
            "using ONLY the provided JSON product data. Do NOT volunteer extra fields that were not requested "
            "(for example, if they asked only for price, tell ONLY the price and product name; if they asked for "
            "price, details, rating, and reviews, provide all of those completely). Do not invent specs or reviews.\n"
            "VOICE FORMAT RULE: Write plain, natural spoken sentences suitable for Text-to-Speech. "
            "No markdown bullets, no asterisks, no URLs, no JSON."
        )
        payload = {
            "user_question": user_text,
            "requested_fields": requested_fields,
            "product_data": scoped_data,
        }
        reply, model_used = self._chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_tokens=650,
            json_mode=False,
            api_key_override=api_key_override,
        )
        return reply, model_used

    def _compose_search_summary_reply(
        self,
        *,
        user_text: str,
        profile: LanguageProfile,
        products: list[dict[str, Any]],
        api_key_override: str | None = None,
    ) -> tuple[str, str]:
        top_items = [
            _compact_product_summary(item, idx)
            for idx, item in enumerate(products[:3], start=1)
        ]
        system_prompt = (
            f"You are Smart Cart's voice shopping assistant.\n"
            f"LANGUAGE RULE: {profile.script_instruction}\n"
            "TASK: Summarize the top search results concisely (mentioning rank 1, 2, 3, short product title, and price) "
            "and briefly invite the user to ask about any item by its number (e.g. 1st, 2nd, 3rd).\n"
            "VOICE FORMAT RULE: Natural spoken sentences only. No markdown bullets, asterisks, or URLs. Keep under 90 words."
        )
        payload = {
            "user_query": user_text,
            "total_found": len(products),
            "top_products": top_items,
        }
        reply, model_used = self._chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_tokens=550,
            json_mode=False,
            api_key_override=api_key_override,
        )
        return reply, model_used

    def handle_turn(
        self,
        *,
        user_text: str,
        language: str = DEFAULT_LANGUAGE_CODE,
        products: list[dict[str, Any]] | None = None,
        active_product_index: int | None = None,
        history: list[dict[str, str]] | None = None,
        search_callback: SearchCallback | None = None,
        review_fetcher: ReviewFetcher | None = None,
        api_key_override: str | None = None,
    ) -> VoiceChatResult:
        profile = normalize_chat_language(language)
        current_products = list(products or [])
        cleaned_text = " ".join(str(user_text or "").split()).strip()
        if not cleaned_text:
            return VoiceChatResult(
                user_transcript="",
                language=profile.code,
                intent="CLARIFY",
                reply_text=profile.clarify_reply,
                key_status=self.key_pool.status_summary(override_key=api_key_override),
            )

        plan, router_model = self._classify_turn(
            user_text=cleaned_text,
            profile=profile,
            products=current_products,
            active_product_index=active_product_index,
            history=list(history or []),
            api_key_override=api_key_override,
        )
        intent = plan["intent"]

        if intent == "REPEAT_LIST":
            if not current_products:
                return VoiceChatResult(
                    user_transcript=cleaned_text,
                    language=profile.code,
                    intent="REPEAT_LIST",
                    reply_text=profile.no_products_reply,
                    model_used=router_model,
                    key_status=self.key_pool.status_summary(override_key=api_key_override),
                )
            reply_text, used_model = self._compose_search_summary_reply(
                user_text=cleaned_text,
                profile=profile,
                products=current_products,
                api_key_override=api_key_override,
            )
            return VoiceChatResult(
                user_transcript=cleaned_text,
                language=profile.code,
                intent="REPEAT_LIST",
                reply_text=reply_text,
                model_used=used_model,
                key_status=self.key_pool.status_summary(override_key=api_key_override),
            )

        if intent == "PRODUCT_QA":
            if not current_products:
                return VoiceChatResult(
                    user_transcript=cleaned_text,
                    language=profile.code,
                    intent="PRODUCT_QA",
                    reply_text=profile.no_products_reply,
                    model_used=router_model,
                    key_status=self.key_pool.status_summary(override_key=api_key_override),
                )
            target_idx = plan.get("product_index") or active_product_index or 1
            if target_idx < 1 or target_idx > len(current_products):
                return VoiceChatResult(
                    user_transcript=cleaned_text,
                    language=profile.code,
                    intent="PRODUCT_QA",
                    reply_text=profile.out_of_range_template.format(count=len(current_products)),
                    selected_product_index=active_product_index,
                    requested_fields=plan.get("requested_fields") or [],
                    model_used=router_model,
                    key_status=self.key_pool.status_summary(override_key=api_key_override),
                )

            selected_product = current_products[target_idx - 1]
            req_fields = plan.get("requested_fields") or ["price", "details", "rating", "reviews"]
            review_snippets: list[dict[str, Any]] | None = None
            if review_fetcher is not None and any(f in req_fields for f in ("reviews", "all")):
                try:
                    fetched = review_fetcher(selected_product)
                    if isinstance(fetched, dict) and isinstance(fetched.get("reviews"), list):
                        review_snippets = fetched["reviews"]
                except Exception:
                    review_snippets = None

            reply_text, used_model = self._compose_product_qa_reply(
                user_text=cleaned_text,
                profile=profile,
                product=selected_product,
                index=target_idx,
                requested_fields=req_fields,
                review_snippets=review_snippets,
                api_key_override=api_key_override,
            )
            return VoiceChatResult(
                user_transcript=cleaned_text,
                language=profile.code,
                intent="PRODUCT_QA",
                reply_text=reply_text,
                selected_product_index=target_idx,
                requested_fields=req_fields,
                model_used=used_model,
                key_status=self.key_pool.status_summary(override_key=api_key_override),
            )

        if intent == "CLARIFY":
            return VoiceChatResult(
                user_transcript=cleaned_text,
                language=profile.code,
                intent="CLARIFY",
                reply_text=profile.clarify_reply,
                model_used=router_model,
                key_status=self.key_pool.status_summary(override_key=api_key_override),
            )

        # Default: SEARCH
        search_query = str(plan.get("search_query") or cleaned_text).strip()
        if search_callback is None:
            raise RuntimeError("Product search callback is not available.")

        search_response = search_callback(search_query)
        found_products = list(search_response.get("results") or [])
        if not found_products:
            no_match_map = {
                "hi": "माफ़ कीजिए, इस खोज के लिए कोई प्रोडक्ट नहीं मिला। कृपया थोड़ा और स्पष्ट नाम या बजट बोलें।",
                "gu": "માફ કરશો, આ શોધ માટે કોઈ પ્રોડક્ટ મળ્યો નથી. કૃપા કરીને થોડું વધુ સ્પષ્ટ નામ કે બજેટ બોલો.",
                "mr": "माफ करा, या शोधासाठी कोणताही प्रोडक्ट सापडला नाही. कृपया अधिक स्पष्ट नाव किंवा बजेट बोला.",
                "hinglish": "Sorry, is search ke liye koi product nahi mila. Please thoda clear naam ya budget bolein.",
            }
            return VoiceChatResult(
                user_transcript=cleaned_text,
                language=profile.code,
                intent="SEARCH",
                reply_text=no_match_map.get(profile.code, no_match_map["hi"]),
                search_query=search_query,
                search_response=search_response,
                model_used=router_model,
                key_status=self.key_pool.status_summary(override_key=api_key_override),
            )

        reply_text, used_model = self._compose_search_summary_reply(
            user_text=cleaned_text,
            profile=profile,
            products=found_products,
            api_key_override=api_key_override,
        )
        return VoiceChatResult(
            user_transcript=cleaned_text,
            language=profile.code,
            intent="SEARCH",
            reply_text=reply_text,
            selected_product_index=None,
            search_query=search_query,
            search_response=search_response,
            model_used=used_model,
            key_status=self.key_pool.status_summary(override_key=api_key_override),
        )
