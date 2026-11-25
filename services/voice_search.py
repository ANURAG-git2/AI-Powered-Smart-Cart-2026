"""Private, in-memory speech-to-text for shopping queries.

Audio is forwarded to Groq for transcription and is never written to disk by
this application.  Query interpretation and product search remain separate;
the returned transcript is deliberately editable in the UI before searching.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import requests

from config import (
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_VOICE_MODEL,
    GROQ_VOICE_TIMEOUT_SECONDS,
    VOICE_MAX_AUDIO_BYTES,
    VOICE_SEARCH_ENABLED,
)


RequestRunner = Callable[..., Any]

SUPPORTED_AUDIO_TYPES = {
    "audio/flac",
    "audio/m4a",
    "audio/mp4",
    "audio/mpeg",
    "audio/mp3",
    "audio/ogg",
    "audio/wav",
    "audio/webm",
    "audio/x-m4a",
    "audio/x-wav",
    "application/octet-stream",
}
SUPPORTED_EXTENSIONS = {".flac", ".m4a", ".mp3", ".mp4", ".mpeg", ".mpga", ".ogg", ".wav", ".webm"}

SHOPPING_TRANSCRIPTION_PROMPT = (
    "Indian shopping search in English, Hindi, or Hinglish. Preserve product and brand "
    "spellings, model numbers, sizes, colors, RAM, storage, and rupee budgets. Examples: "
    "U.S. Polo, HP Pavilion, iPhone 15, 16GB RAM, 512GB SSD, under 50000."
)


class VoiceSearchError(RuntimeError):
    """Raised when supplied audio cannot produce a usable transcript."""


class VoiceSearchUnavailable(RuntimeError):
    """Raised when speech-to-text is not configured."""


class VoiceProviderError(RuntimeError):
    """Raised when the external transcription provider fails."""


@dataclass(frozen=True)
class VoiceTranscript:
    transcript: str
    model: str
    detected_language: str | None
    quality: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GroqVoiceTranscriber:
    """Transcribe short multilingual shopping queries with Groq Whisper."""

    def __init__(
        self,
        *,
        api_key: str = GROQ_API_KEY,
        base_url: str = GROQ_BASE_URL,
        model: str = GROQ_VOICE_MODEL,
        enabled: bool = VOICE_SEARCH_ENABLED,
        timeout_seconds: int = GROQ_VOICE_TIMEOUT_SECONDS,
        max_audio_bytes: int = VOICE_MAX_AUDIO_BYTES,
        request_runner: RequestRunner = requests.post,
    ) -> None:
        self.api_key = str(api_key).strip()
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model).strip()
        self.enabled = bool(enabled)
        self.timeout_seconds = max(5, min(int(timeout_seconds), 120))
        self.max_audio_bytes = max(1, int(max_audio_bytes))
        self.request_runner = request_runner

    @property
    def configured(self) -> bool:
        return bool(self.enabled and self.api_key and self.base_url and self.model)

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = "voice-search.wav",
        content_type: str = "audio/wav",
    ) -> VoiceTranscript:
        if not self.configured:
            raise VoiceSearchUnavailable("Voice search is not configured on this server.")
        if not audio:
            raise VoiceSearchError("No voice recording was received. Please record again.")
        if len(audio) > self.max_audio_bytes:
            raise VoiceSearchError("Voice recording is too large. Please keep it under one minute.")

        safe_name = Path(str(filename or "voice-search.wav")).name
        extension = Path(safe_name).suffix.casefold()
        normalized_type = str(content_type or "application/octet-stream").split(";", 1)[0].casefold()
        if normalized_type not in SUPPORTED_AUDIO_TYPES and extension not in SUPPORTED_EXTENSIONS:
            raise VoiceSearchError("Unsupported audio format. Please record with the microphone button.")

        try:
            response = self.request_runner(
                f"{self.base_url}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": (safe_name, audio, normalized_type)},
                data={
                    "model": self.model,
                    "prompt": SHOPPING_TRANSCRIPTION_PROMPT,
                    "response_format": "verbose_json",
                    "temperature": "0",
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError, TypeError) as exc:
            raise VoiceProviderError("Voice transcription service is temporarily unavailable.") from exc

        if not isinstance(payload, dict):
            raise VoiceProviderError("Voice transcription returned an invalid response.")
        transcript = " ".join(str(payload.get("text") or "").split()).strip()
        if len(transcript) < 2:
            raise VoiceSearchError("We could not hear a product name clearly. Please record again.")

        segments = payload.get("segments") if isinstance(payload.get("segments"), list) else []
        log_probabilities = [
            float(segment["avg_logprob"])
            for segment in segments
            if isinstance(segment, dict) and isinstance(segment.get("avg_logprob"), (int, float))
        ]
        no_speech_values = [
            float(segment["no_speech_prob"])
            for segment in segments
            if isinstance(segment, dict) and isinstance(segment.get("no_speech_prob"), (int, float))
        ]
        quality = "GOOD"
        if (log_probabilities and sum(log_probabilities) / len(log_probabilities) < -0.5) or (
            no_speech_values and max(no_speech_values) > 0.6
        ):
            quality = "REVIEW"

        return VoiceTranscript(
            transcript=transcript[:120],
            model=self.model,
            detected_language=(str(payload.get("language")).strip() or None)
            if payload.get("language") is not None
            else None,
            quality=quality,
        )
