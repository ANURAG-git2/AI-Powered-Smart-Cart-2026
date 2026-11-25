import requests
from fastapi.testclient import TestClient

from api import main as api_main
from services.voice_search import (
    GroqVoiceTranscriber,
    VoiceSearchError,
    VoiceSearchUnavailable,
    VoiceTranscript,
)


class ProviderResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_voice_transcriber_sends_private_multilingual_audio_without_language_lock():
    calls = []

    def request_runner(url, **kwargs):
        calls.append((url, kwargs))
        return ProviderResponse({
            "text": "US Polo t-shirt under 5000",
            "language": "en",
            "segments": [{"avg_logprob": -0.12, "no_speech_prob": 0.01}],
        })

    transcriber = GroqVoiceTranscriber(
        api_key="test-key",
        model="whisper-large-v3",
        enabled=True,
        request_runner=request_runner,
    )
    result = transcriber.transcribe(b"RIFF-test-audio", filename="query.wav")

    assert result.transcript == "US Polo t-shirt under 5000"
    assert result.quality == "GOOD"
    assert calls[0][0].endswith("/audio/transcriptions")
    assert calls[0][1]["headers"]["Authorization"] == "Bearer test-key"
    assert calls[0][1]["data"]["model"] == "whisper-large-v3"
    assert "language" not in calls[0][1]["data"]
    assert "shopping" in calls[0][1]["data"]["prompt"].casefold()


def test_voice_transcriber_marks_uncertain_audio_for_review():
    transcriber = GroqVoiceTranscriber(
        api_key="test-key",
        enabled=True,
        request_runner=lambda *args, **kwargs: ProviderResponse({
            "text": "HP laptop under 60000",
            "segments": [{"avg_logprob": -0.8, "no_speech_prob": 0.1}],
        }),
    )
    assert transcriber.transcribe(b"RIFF-test").quality == "REVIEW"


def test_voice_transcriber_rejects_missing_configuration_and_bad_audio():
    unavailable = GroqVoiceTranscriber(api_key="", enabled=True)
    try:
        unavailable.transcribe(b"RIFF-test")
    except VoiceSearchUnavailable:
        pass
    else:
        raise AssertionError("Missing API key must disable voice search")

    configured = GroqVoiceTranscriber(api_key="test-key", enabled=True)
    try:
        configured.transcribe(b"not-audio", filename="query.exe", content_type="text/plain")
    except VoiceSearchError:
        pass
    else:
        raise AssertionError("Unsupported audio must be rejected")


def test_voice_api_accepts_audio_and_never_requires_disk_storage(monkeypatch):
    class FakeTranscriber:
        max_audio_bytes = 1024
        configured = True

        def transcribe(self, audio, *, filename, content_type):
            assert audio == b"RIFF-test-audio"
            assert filename == "query.wav"
            assert content_type == "audio/wav"
            return VoiceTranscript(
                transcript="running shoes under 3000",
                model="whisper-large-v3",
                detected_language="en",
                quality="GOOD",
            )

    monkeypatch.setattr(api_main, "get_voice_transcriber", lambda: FakeTranscriber())
    response = TestClient(api_main.app).post(
        "/api/v1/voice/transcribe",
        files={"file": ("query.wav", b"RIFF-test-audio", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json()["transcript"] == "running shoes under 3000"
    assert response.json()["quality"] == "GOOD"


def test_voice_provider_network_failure_is_not_leaked():
    def fail(*args, **kwargs):
        raise requests.ConnectionError("private provider detail")

    transcriber = GroqVoiceTranscriber(
        api_key="test-key",
        enabled=True,
        request_runner=fail,
    )
    try:
        transcriber.transcribe(b"RIFF-test")
    except RuntimeError as exc:
        assert "private provider detail" not in str(exc)
        assert "temporarily unavailable" in str(exc)
    else:
        raise AssertionError("Provider failure must become a safe application error")
