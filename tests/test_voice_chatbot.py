"""Tests for regional STT, Edge TTS, conversational voice chatbot, API, and UI."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import main as api_main
from services.voice_chatbot import (
    GroqVoiceChatEngine,
    extract_ordinal_index,
    extract_requested_fields,
)
from services.voice_search import GroqVoiceTranscriber, VoiceTranscript
from services.voice_tts import EdgeVoiceSynthesizer, SynthesizedSpeech, clean_text_for_speech


class FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self):
        return self._payload


def test_regional_stt_locks_language_and_rotates_keys_on_429():
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if kwargs["headers"]["Authorization"] == "Bearer gsk_1":
            return FakeHttpResponse(429, {"error": "rate limit"})
        return FakeHttpResponse(
            200,
            {
                "text": "બીજા પ્રોડક્ટની વિગતો જણાવો",
                "language": "gu",
                "segments": [{"avg_logprob": -0.1, "no_speech_prob": 0.02}],
            },
        )

    transcriber = GroqVoiceTranscriber(
        api_keys=["gsk_1", "gsk_2"],
        enabled=True,
        request_runner=fake_post,
    )
    result = transcriber.transcribe(
        b"RIFF-audio",
        filename="chat.webm",
        content_type="audio/webm",
        language="gu",
        max_chars=400,
    )

    assert len(calls) == 2
    assert calls[1][1]["data"]["language"] == "gu"
    assert "ગુજરાતી" in calls[1][1]["data"]["prompt"]
    assert result.transcript == "બીજા પ્રોડક્ટની વિગતો જણાવો"
    assert result.detected_language == "gu"


def test_ordinal_and_field_extraction_across_regional_languages():
    assert extract_ordinal_index("दूसरे प्रोडक्ट की कीमत बताओ") == 2
    assert extract_ordinal_index("બીજા પ્રોડક્ટની વિગતો અને રિવ્યૂ") == 2
    assert extract_ordinal_index("तिसऱ्या प्रोडक्टचे रेटिंग किती आहे") == 3
    assert extract_ordinal_index("doosra product ka price aur reviews batao") == 2
    assert extract_ordinal_index("tell me details of the second product") == 2

    assert extract_requested_fields("दूसरे प्रोडक्ट की कीमत क्या है") == ["price"]
    assert extract_requested_fields("બીજા પ્રોડક્ટની કિંમત અને રિવ્યૂ") == ["price", "reviews"]


def test_edge_tts_synthesizes_regional_voices_in_memory():
    seen = {}

    async def fake_stream(text: str, voice: str) -> bytes:
        seen["text"] = text
        seen["voice"] = voice
        return b"ID3-fake-mp3"

    synth = EdgeVoiceSynthesizer(enabled=True, stream_runner=fake_stream)
    speech = synth.synthesize("**दूसरा** प्रोडक्ट ₹1,499 https://example.com", language="mr")

    assert speech.audio_bytes == b"ID3-fake-mp3"
    assert speech.voice == "mr-IN-AarohiNeural"
    assert speech.mime_type == "audio/mpeg"
    assert "https://" not in seen["text"]
    assert "**" not in seen["text"]
    assert clean_text_for_speech("₹500 **ok**") == "₹ 500 ok"


def test_voice_chat_engine_search_and_positional_product_qa():
    captured_payloads = []
    search_queries = []
    reviewed_titles = []

    def fake_chat_post(url, **kwargs):
        body = kwargs["json"]
        captured_payloads.append(body)
        messages = body["messages"]
        user_msg = json.loads(messages[1]["content"])

        if "user_spoken_text" in user_msg:
            if "दूसरा" in user_msg["user_spoken_text"]:
                content = json.dumps(
                    {
                        "intent": "PRODUCT_QA",
                        "search_query": "",
                        "product_index": 2,
                        "requested_fields": ["price"],
                    }
                )
            else:
                content = json.dumps(
                    {
                        "intent": "SEARCH",
                        "search_query": "smartphone under 20000",
                        "product_index": None,
                        "requested_fields": [],
                    }
                )
            return FakeHttpResponse(200, {"choices": [{"message": {"content": content}}]})

        if "product_data" in user_msg:
            # Verify only product #2 and only requested field ("price") were passed!
            assert user_msg["product_data"]["index"] == 2
            assert user_msg["product_data"]["price"] == "₹18,999"
            assert "customer_reviews" not in user_msg["product_data"]
            return FakeHttpResponse(
                200,
                {
                    "choices": [
                        {"message": {"content": "दूसरे प्रोडक्ट Samsung Galaxy M35 की कीमत 18,999 रुपये है।"}}
                    ]
                },
            )

        return FakeHttpResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "पहले नंबर पर Redmi Note 13 है और दूसरे पर Samsung Galaxy M35 है।"
                        }
                    }
                ]
            },
        )

    engine = GroqVoiceChatEngine(
        api_key="gsk_test",
        model="qwen/qwen3-32b",
        fallback_model="llama-3.3-70b-versatile",
        request_runner=fake_chat_post,
    )

    sample_products = [
        {"rank": 1, "title": "Redmi Note 13", "price_display": "₹16,999", "rating": 4.3, "reviews": 900},
        {"rank": 2, "title": "Samsung Galaxy M35", "price_display": "₹18,999", "rating": 4.5, "reviews": 1400},
    ]

    # Turn 1: New search
    search_res = engine.handle_turn(
        user_text="बीस हजार के अंदर अच्छा फोन दिखाओ",
        language="hi",
        products=[],
        search_callback=lambda q: (search_queries.append(q), {"query": q, "results": sample_products})[1],
    )
    assert search_res.intent == "SEARCH"
    assert search_queries == ["smartphone under 20000"]
    assert "Samsung Galaxy M35" in search_res.reply_text

    # Turn 2: Price-only follow-up on 2nd product
    qa_res = engine.handle_turn(
        user_text="दूसरे प्रोडक्ट की कीमत क्या है",
        language="hi",
        products=sample_products,
        review_fetcher=lambda p: (reviewed_titles.append(p["title"]), {"reviews": []})[1],
    )
    assert qa_res.intent == "PRODUCT_QA"
    assert qa_res.selected_product_index == 2
    assert qa_res.requested_fields == ["price"]
    assert qa_res.reply_text == "दूसरे प्रोडक्ट Samsung Galaxy M35 की कीमत 18,999 रुपये है।"
    assert reviewed_titles == []  # Reviews were NOT requested, so review_fetcher wasn't called!


def test_voice_tts_and_chat_api_endpoints(monkeypatch):
    class FakeTranscriber:
        max_audio_bytes = 2_000_000

        def transcribe(self, audio, **kwargs):
            assert kwargs.get("language") == "gu"
            assert kwargs.get("api_key_override") == "gsk_user_override"
            return VoiceTranscript(
                transcript="બીજા પ્રોડક્ટની કિંમત શું છે",
                model="whisper-large-v3",
                detected_language="gu",
                quality="GOOD",
            )

    class FakeEngine:
        def handle_turn(self, **kwargs):
            from services.voice_chatbot import VoiceChatResult

            assert kwargs["api_key_override"] == "gsk_user_override"
            return VoiceChatResult(
                user_transcript=kwargs["user_text"],
                language="gu",
                intent="PRODUCT_QA",
                reply_text="બીજા પ્રોડક્ટની કિંમત ₹1,499 છે.",
                selected_product_index=2,
                requested_fields=["price"],
                model_used="qwen/qwen3-32b",
                key_status={"total_keys": 1, "active_keys": 1, "exhausted_keys": 0, "has_override": True},
            )

    class FakeSynth:
        configured = True

        async def synthesize_async(self, text: str, *, language: str = "hi", voice_override=None):
            return SynthesizedSpeech(
                audio_bytes=b"MP3DATA",
                mime_type="audio/mpeg",
                voice="gu-IN-DhwaniNeural",
                language=language,
            )

    monkeypatch.setattr(api_main, "get_voice_transcriber", lambda: FakeTranscriber())
    monkeypatch.setattr(api_main, "get_voice_chat_engine", lambda: FakeEngine())
    monkeypatch.setattr(api_main, "get_voice_synthesizer", lambda: FakeSynth())

    client = TestClient(api_main.app)

    tts_resp = client.post("/api/v1/voice/tts", json={"text": "નમસ્તે", "language": "gu"})
    assert tts_resp.status_code == 200
    assert base64.b64decode(tts_resp.json()["audio_base64"]) == b"MP3DATA"
    assert tts_resp.json()["voice"] == "gu-IN-DhwaniNeural"

    chat_resp = client.post(
        "/api/v1/voice/chat",
        headers={"X-Groq-Api-Key": "gsk_user_override"},
        files={"file": ("voice.webm", b"WEBM", "audio/webm")},
        data={
            "language": "gu",
            "products_json": json.dumps([{"title": "A"}, {"title": "B", "price_display": "₹1,499"}]),
            "history_json": "[]",
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["user_transcript"] == "બીજા પ્રોડક્ટની કિંમત શું છે"
    assert body["reply_text"] == "બીજા પ્રોડક્ટની કિંમત ₹1,499 છે."
    assert body["selected_product_index"] == 2
    assert body["tts_voice"] == "gu-IN-DhwaniNeural"
    assert base64.b64decode(body["audio_base64"]) == b"MP3DATA"


def test_run_search_for_voice_chat_passes_use_ai_assistant(monkeypatch):
    captured = {}

    class FakeAgent:
        def run(self, query, **kwargs):
            captured["query"] = query
            captured["kwargs"] = kwargs
            return {
                "interpreted_query": {
                    "original_query": query,
                    "normalized_query": query,
                    "search_query": query,
                    "search_candidates": [query],
                    "search_query_used": query,
                    "requirements": [],
                    "interpretation_confidence": "HIGH",
                    "limitations": "none",
                },
                "status": "COMPLETED",
                "trace": [],
                "products": [],
            }

    monkeypatch.setattr(api_main, "get_shopping_agent", lambda: FakeAgent())
    resp = api_main._run_search_for_voice_chat("Samsung phone")
    assert captured["query"] == "Samsung phone"
    assert captured["kwargs"]["use_ai_assistant"] is True
    assert resp.total_results == 0


def test_streamlit_floating_voice_bot_opens_and_selects_regional_language(monkeypatch):
    import requests

    class OkResp:
        ok = True
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    monkeypatch.setattr(
        requests,
        "request",
        lambda *a, **k: OkResp(
            {"audio_base64": base64.b64encode(b"MP3").decode("ascii"), "mime_type": "audio/mpeg"}
        ),
    )

    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()
    assert not app.exception
    # Floating trigger button should exist without altering main search text_input[0]
    fab = next(b for b in app.button if b.label == "🎙️")
    fab.click().run()
    assert not app.exception
    assert app.session_state["voice_bot_open"] is True

    # Select Gujarati
    gu_btn = next(b for b in app.button if b.label == "ગુજરાતી")
    gu_btn.click().run()
    assert not app.exception
    assert app.session_state["voice_bot_language"] == "gu"
    assert app.session_state["voice_bot_language_chosen"] is True
    assert any("નમસ્તે!" in m["text"] for m in app.session_state["voice_bot_messages"])
