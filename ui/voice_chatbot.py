"""Zero-typing, regional voice-first e-commerce chatbot UI for Streamlit."""

from __future__ import annotations

import base64
import hashlib
import html
from typing import Any, Callable

import requests
import streamlit as st

from config import API_BASE_URL
from services.voice_chatbot import CHAT_LANGUAGES, normalize_chat_language
from ui.voice_recorder import decode_recorded_audio, render_voice_recorder


LANGUAGE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("hi", "हिन्दी"),
    ("gu", "ગુજરાતી"),
    ("mr", "मराठी"),
    ("hinglish", "Hinglish"),
)

VOICE_BOT_LABELS: dict[str, dict[str, str]] = {
    "hi": {
        "subtitle": "बोलकर प्रोडक्ट खोजें या नंबर से विवरण पूछें",
        "tap_hint": "माइक दबाएं और हिन्दी में बोलें",
        "empty_hint": "उदाहरण: “20,000 के अंदर अच्छा फोन दिखाओ” या “दूसरे प्रोडक्ट की कीमत और रिव्यू बताओ”",
        "clear": "नई चैट",
    },
    "gu": {
        "subtitle": "બોલીને પ્રોડક્ટ શોધો અથવા નંબરથી વિગતો પૂછો",
        "tap_hint": "માઈક દબાવો અને ગુજરાતીમાં બોલો",
        "empty_hint": "ઉદાહરણ: “20,000 ની અંદર સારો ફોન બતાવો” અથવા “બીજા પ્રોડક્ટની વિગતો અને રિવ્યૂ જણાવો”",
        "clear": "નવી ચેટ",
    },
    "mr": {
        "subtitle": "बोलून प्रोडक्ट शोधा किंवा नंबरनुसार माहिती विचारा",
        "tap_hint": "माइक दाबा आणि मराठीत बोला",
        "empty_hint": "उदाहरण: “20,000 च्या आत चांगला फोन दाखवा” किंवा “दुसऱ्या प्रोडक्टची किंमत आणि रिव्ह्यू सांगा”",
        "clear": "नवीन चॅट",
    },
    "hinglish": {
        "subtitle": "Bolkar product dhundhein ya number se details poochein",
        "tap_hint": "Mic dabakar Hinglish mein bolein",
        "empty_hint": "Example: “20,000 ke andar phone dikhao” ya “doosre product ka price aur reviews batao”",
        "clear": "New Chat",
    },
}


class VoiceQuotaError(RuntimeError):
    """Raised when Groq API keys hit credit or rate limits."""


def _voice_api_call(
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    try:
        response = requests.request(
            method,
            f"{API_BASE_URL.rstrip('/')}{path}",
            headers=headers,
            timeout=(5, 120),
            **kwargs,
        )
    except requests.Timeout as exc:
        raise RuntimeError("Voice assistant timed out. Please try again.") from exc
    except requests.ConnectionError as exc:
        raise RuntimeError("Could not connect to the shopping service.") from exc
    except requests.RequestException as exc:
        raise RuntimeError("Voice request failed. Please try again.") from exc

    if response.ok:
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError("Unexpected response from voice service.")
        return data

    detail = ""
    try:
        detail = str(response.json().get("detail") or "")
    except ValueError:
        detail = ""

    if response.status_code == 429:
        raise VoiceQuotaError(
            detail
            or "Groq API key credit/rate limit reached. Paste a new Groq API key below to continue."
        )
    if response.status_code == 422:
        raise RuntimeError(detail or "Could not hear clearly. Please tap the mic and speak again.")
    if response.status_code == 503:
        raise RuntimeError(detail or "Voice assistant is not configured on this server.")
    raise RuntimeError(detail or "Voice assistant is temporarily unavailable.")


def _compact_products_for_api(latest_search: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(latest_search, dict):
        return []
    results = latest_search.get("results") or []
    if not isinstance(results, list):
        return []
    compact: list[dict[str, Any]] = []
    for item in results[:20]:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "rank": item.get("rank"),
                "title": item.get("title"),
                "source": item.get("source"),
                "price": item.get("price"),
                "price_display": item.get("price_display"),
                "rating": item.get("rating"),
                "reviews": item.get("reviews"),
                "delivery": item.get("delivery"),
                "deal_score": item.get("deal_score"),
                "recommendation": item.get("recommendation"),
                "recommendation_reason": item.get("recommendation_reason"),
                "product_link": item.get("product_link"),
                "specification_match": item.get("specification_match"),
                "listing_risk": item.get("listing_risk"),
                "seller_verification": item.get("seller_verification"),
                "price_comparison": item.get("price_comparison"),
                "quality_signal": item.get("quality_signal"),
                "review_shadow": item.get("review_shadow"),
            }
        )
    return compact


def _select_language(lang_code: str, *, api_caller: Callable[..., dict[str, Any]] = _voice_api_call) -> None:
    profile = normalize_chat_language(lang_code)
    st.session_state["voice_bot_language"] = profile.code
    st.session_state["voice_bot_language_chosen"] = True
    st.session_state.pop("voice_bot_error", None)

    greeting_audio_b64: str | None = None
    try:
        tts_resp = api_caller(
            "POST",
            "/api/v1/voice/tts",
            json={"text": profile.greeting, "language": profile.code},
        )
        greeting_audio_b64 = tts_resp.get("audio_base64")
    except Exception:
        greeting_audio_b64 = None

    turn_id = int(st.session_state.get("voice_bot_turn_seq", 0)) + 1
    st.session_state["voice_bot_turn_seq"] = turn_id
    messages = list(st.session_state.get("voice_bot_messages") or [])
    messages.append(
        {
            "role": "assistant",
            "text": profile.greeting,
            "language": profile.code,
            "audio_base64": greeting_audio_b64,
            "turn_id": turn_id,
        }
    )
    st.session_state["voice_bot_messages"] = messages[-20:]
    st.session_state["voice_bot_autoplay_turn"] = turn_id


def _reset_voice_chat() -> None:
    st.session_state["voice_bot_messages"] = []
    st.session_state["voice_bot_language_chosen"] = False
    st.session_state.pop("voice_bot_active_index", None)
    st.session_state.pop("voice_bot_error", None)
    st.session_state.pop("voice_bot_quota_hit", None)
    st.session_state.pop("voice_bot_autoplay_turn", None)


def render_floating_voice_chatbot(
    *,
    theme: str = "light",
    api_caller: Callable[..., dict[str, Any]] = _voice_api_call,
) -> None:
    """Render the floating icon trigger and zero-typing regional voice chatbot drawer."""

    if "voice_bot_open" not in st.session_state:
        st.session_state["voice_bot_open"] = False
    if "voice_bot_language" not in st.session_state:
        st.session_state["voice_bot_language"] = "hi"
    if "voice_bot_reset_token" not in st.session_state:
        st.session_state["voice_bot_reset_token"] = 0
    if "voice_bot_messages" not in st.session_state:
        st.session_state["voice_bot_messages"] = []

    is_open = bool(st.session_state["voice_bot_open"])

    # Floating bottom-right trigger icon (visible on every page)
    with st.container(key="voice_bot_fab"):
        if st.button(
            "✕" if is_open else "🎙️",
            key="voice_bot_toggle_btn",
            help="Close voice assistant" if is_open else "Open regional voice shopping assistant",
            type="primary",
        ):
            st.session_state["voice_bot_open"] = not is_open
            st.rerun()

    if not is_open:
        return

    current_lang = normalize_chat_language(st.session_state.get("voice_bot_language")).code
    lang_chosen = bool(st.session_state.get("voice_bot_language_chosen"))
    copy = VOICE_BOT_LABELS.get(current_lang, VOICE_BOT_LABELS["hi"])

    with st.container(key="voice_bot_panel"):
        head_left, head_right = st.columns([3.2, 1.3], gap="small", vertical_alignment="center")
        with head_left:
            st.html(
                '<div class="vb-header">'
                '<strong>🎙️ Smart Cart Voice</strong>'
                f'<small>{html.escape(copy["subtitle"])}</small>'
                '</div>'
            )
        with head_right:
            if st.button(copy["clear"], key="voice_bot_clear_btn", width="stretch"):
                _reset_voice_chat()
                st.rerun()

        # Step 1: Regional language selector pills
        lang_cols = st.columns(len(LANGUAGE_OPTIONS), gap="small")
        for col, (code, label) in zip(lang_cols, LANGUAGE_OPTIONS):
            with col:
                is_selected = lang_chosen and current_lang == code
                if st.button(
                    label,
                    key=f"voice_bot_lang_{code}",
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                ):
                    _select_language(code, api_caller=api_caller)
                    st.rerun()

        if not lang_chosen:
            st.html(
                '<div class="vb-lang-prompt">'
                '<strong>भाषा चुनें · ભાષા પસંદ કરો · भाषा निवडा</strong>'
                '<p>Tap Hindi, Gujarati, Marathi, or Hinglish above to start speaking — zero typing needed.</p>'
                '</div>'
            )
        else:
            # Chat transcript area (exact regional script + audio playback)
            messages = list(st.session_state.get("voice_bot_messages") or [])
            autoplay_turn = st.session_state.get("voice_bot_autoplay_turn")

            with st.container(key="voice_bot_messages_box", height=205, border=False):
                if not messages:
                    st.html(f'<div class="vb-empty">{html.escape(copy["empty_hint"])}</div>')
                for idx, msg in enumerate(messages):
                    role = msg.get("role", "assistant")
                    text = html.escape(str(msg.get("text") or ""))
                    if role == "user":
                        st.html(
                            '<div class="vb-msg vb-msg-user">'
                            f'<div class="vb-bubble vb-bubble-user">{text}</div>'
                            '</div>'
                        )
                    else:
                        badge = ""
                        if msg.get("selected_product_index"):
                            badge = f'<span class="vb-chip">#{int(msg["selected_product_index"])}</span>'
                        st.html(
                            '<div class="vb-msg vb-msg-bot">'
                            f'<div class="vb-bubble vb-bubble-bot">{badge}{text}</div>'
                            '</div>'
                        )
                        audio_b64 = msg.get("audio_base64")
                        if isinstance(audio_b64, str) and audio_b64:
                            try:
                                audio_bytes = base64.b64decode(audio_b64)
                                should_autoplay = bool(
                                    autoplay_turn is not None
                                    and msg.get("turn_id") == autoplay_turn
                                    and idx == len(messages) - 1
                                )
                                st.audio(audio_bytes, format="audio/mpeg", autoplay=should_autoplay)
                            except Exception:
                                pass

            # Clear autoplay flag after rendering once so unrelated reruns do not replay old audio.
            if autoplay_turn is not None:
                st.session_state["voice_bot_autoplay_turn"] = None

            if bot_err := st.session_state.pop("voice_bot_error", None):
                st.warning(bot_err)

            # Step 2: Zero-typing microphone recorder bar
            mic_col, hint_col = st.columns([0.24, 0.76], gap="small", vertical_alignment="center")
            with mic_col:
                bot_voice_events = render_voice_recorder(
                    key="voice_bot_recorder",
                    reset_token=st.session_state["voice_bot_reset_token"],
                    theme=theme,
                )
            with hint_col:
                active_idx = st.session_state.get("voice_bot_active_index")
                active_note = f" · Active item: #{active_idx}" if active_idx else ""
                st.html(
                    '<div class="vb-mic-hint">'
                    f'<strong>{html.escape(copy["tap_hint"])}</strong>'
                    f'<span>{html.escape(CHAT_LANGUAGES[current_lang].native_label)}{html.escape(active_note)}</span>'
                    '</div>'
                )

            voice_err = getattr(bot_voice_events, "error", None)
            if isinstance(voice_err, dict):
                err_id = str(voice_err.get("event_id") or "")
                if not err_id or st.session_state.get("voice_bot_last_err_id") != err_id:
                    if err_id:
                        st.session_state["voice_bot_last_err_id"] = err_id
                    st.session_state["voice_bot_error"] = str(
                        voice_err.get("message") or "Voice recording failed. Please try again."
                    )[:240]
                    st.rerun()

            voice_audio = getattr(bot_voice_events, "audio", None)
            if voice_audio:
                try:
                    recording = decode_recorded_audio(voice_audio)
                    digest = hashlib.sha256(recording.content).hexdigest()
                    if st.session_state.get("voice_bot_last_digest") != digest:
                        st.session_state["voice_bot_last_digest"] = digest
                        override_key = str(st.session_state.get("voice_bot_groq_override") or "").strip()
                        req_headers = {"X-Groq-Api-Key": override_key} if override_key else None
                        products_payload = _compact_products_for_api(st.session_state.get("latest_search"))
                        history_payload = [
                            {"role": m.get("role", "user"), "text": m.get("text", "")}
                            for m in messages[-6:]
                        ]
                        with st.spinner("Listening & preparing regional reply…"):
                            import json

                            chat_resp = api_caller(
                                "POST",
                                "/api/v1/voice/chat",
                                headers=req_headers,
                                files={
                                    "file": (
                                        recording.filename,
                                        recording.content,
                                        recording.content_type,
                                    )
                                },
                                data={
                                    "language": current_lang,
                                    "products_json": json.dumps(products_payload, ensure_ascii=False),
                                    "history_json": json.dumps(history_payload, ensure_ascii=False),
                                    **(
                                        {"active_product_index": str(st.session_state["voice_bot_active_index"])}
                                        if st.session_state.get("voice_bot_active_index")
                                        else {}
                                    ),
                                },
                            )

                        user_text = str(chat_resp.get("user_transcript") or "").strip()
                        reply_text = str(chat_resp.get("reply_text") or "").strip()
                        turn_id = int(st.session_state.get("voice_bot_turn_seq", 0)) + 1
                        st.session_state["voice_bot_turn_seq"] = turn_id

                        if user_text:
                            messages.append({"role": "user", "text": user_text, "language": current_lang})
                        if reply_text:
                            messages.append(
                                {
                                    "role": "assistant",
                                    "text": reply_text,
                                    "language": current_lang,
                                    "audio_base64": chat_resp.get("audio_base64"),
                                    "selected_product_index": chat_resp.get("selected_product_index"),
                                    "turn_id": turn_id,
                                }
                            )
                        st.session_state["voice_bot_messages"] = messages[-20:]
                        st.session_state["voice_bot_autoplay_turn"] = turn_id
                        if chat_resp.get("selected_product_index"):
                            st.session_state["voice_bot_active_index"] = int(
                                chat_resp["selected_product_index"]
                            )
                        elif chat_resp.get("search_response"):
                            st.session_state.pop("voice_bot_active_index", None)

                        # Sync any newly searched products to the main shopping page.
                        if isinstance(chat_resp.get("search_response"), dict):
                            st.session_state["latest_search"] = chat_resp["search_response"]
                            st.session_state["page"] = "shop"
                            st.session_state["visible_results"] = 15
                            if chat_resp.get("search_query"):
                                st.session_state["search_query_draft"] = chat_resp["search_query"]

                        st.session_state.pop("voice_bot_quota_hit", None)
                        st.session_state["voice_bot_reset_token"] += 1
                        st.rerun()
                except VoiceQuotaError as exc:
                    st.session_state["voice_bot_quota_hit"] = True
                    st.session_state["voice_bot_error"] = str(exc)
                    st.session_state["voice_bot_reset_token"] += 1
                    st.rerun()
                except (RuntimeError, ValueError) as exc:
                    st.session_state["voice_bot_error"] = str(exc)
                    st.session_state["voice_bot_reset_token"] += 1
                    st.rerun()

        # Quick live API key swap when Groq credits/limits end (no restart needed)
        quota_hit = bool(st.session_state.get("voice_bot_quota_hit"))
        with st.expander("🔑 Groq API Key (if credit limit ends)", expanded=quota_hit):
            st.caption(
                "Free limit finished? Create a new Groq key from another email at console.groq.com "
                "and paste it here (session-only) or add comma-separated keys to GROQ_API_KEYS in .env."
            )
            new_key = st.text_input(
                "Backup Groq API Key",
                value=str(st.session_state.get("voice_bot_groq_override") or ""),
                type="password",
                placeholder="gsk_...",
                key="voice_bot_key_input",
            )
            if st.button("Use this key", key="voice_bot_apply_key_btn", width="stretch"):
                cleaned = new_key.strip()
                if cleaned:
                    st.session_state["voice_bot_groq_override"] = cleaned
                    st.session_state.pop("voice_bot_quota_hit", None)
                    st.session_state.pop("voice_bot_error", None)
                    st.success("New Groq API key active for this session!")
                else:
                    st.session_state.pop("voice_bot_groq_override", None)
                st.rerun()
