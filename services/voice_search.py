"""Private, in-memory speech-to-text for shopping queries and regional voice chat.

Audio is forwarded to Groq Whisper for transcription and is never written to disk by
this application. Supports both language-agnostic search transcription and regional
script-locked transcription (Hindi, Gujarati, Marathi, Hinglish) with Groq key rotation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import requests

from config import (
    GROQ_API_KEY,
    GROQ_API_KEYS,
    GROQ_BASE_URL,
    GROQ_VOICE_MODEL,
    GROQ_VOICE_TIMEOUT_SECONDS,
    VOICE_MAX_AUDIO_BYTES,
    VOICE_SEARCH_ENABLED,
)
from llm.groq_keys import (
    GroqKeyPool,
    GroqQuotaExhaustedError,
    parse_groq_api_keys,
    run_with_groq_key_rotation,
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

REGIONAL_STT_CONFIG: dict[str, dict[str, str | None]] = {
    "hi": {
        "whisper_language": "hi",
        "prompt": (
            "हिन्दी शॉपिंग बातचीत। देवनागरी लिपि में लिखें: पहला, दूसरा, तीसरा प्रोडक्ट, "
            "कीमत, रेटिंग, रिव्यू, विवरण, लैपटॉप, फोन, जूते, रुपये।"
        ),
    },
    "gu": {
        "whisper_language": "gu",
        "prompt": (
            "ગુજરાતી શોપિંગ વાતચીત. ગુજરાતી લિપિમાં લખો: પહેલો, બીજો, ત્રીજો પ્રોડક્ટ, "
            "કિંમત, રેટિંગ, રિવ્યૂ, વિગતો, લેપટોપ, ફોન, બૂટ, રૂપિયા."
        ),
    },
    "mr": {
        "whisper_language": "mr",
        "prompt": (
            "मराठी शॉपिंग संवाद. देवनागरी लिपीत लिहा: पहिला, दुसरा, तिसरा प्रोडक्ट, "
            "किंमत, रेटिंग, रिव्ह्यू, माहिती, लॅपटॉप, फोन, बूट, रुपये."
        ),
    },
    "hinglish": {
        "whisper_language": None,
        "prompt": (
            "Indian Hinglish e-commerce voice chat in Roman or mixed script. Preserve numbers, "
            "ordinals, brands, and rupee budgets: dusra product ka price, rating, reviews, "
            "details batao, laptop under 50000, iPhone 15, Nike shoes."
        ),
    },
}


class VoiceSearchError(RuntimeError):
    """Raised when supplied audio cannot produce a usable transcript."""


class VoiceSearchUnavailable(RuntimeError):
    """Raised when speech-to-text is not configured."""


class VoiceProviderError(RuntimeError):
    """Raised when the external transcription provider fails."""


class VoiceQuotaExhaustedError(VoiceProviderError):
    """Raised when all configured Groq API keys hit credit or rate limits."""


@dataclass(frozen=True)
class VoiceTranscript:
    transcript: str
    model: str
    detected_language: str | None
    quality: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_stt_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = str(language).strip().casefold()
    if cleaned in {"", "auto", "default"}:
        return None
    if cleaned in REGIONAL_STT_CONFIG:
        return cleaned
    return None


class GroqVoiceTranscriber:
    """Transcribe short multilingual shopping queries with Groq Whisper."""

    def __init__(
        self,
        *,
        api_key: str = GROQ_API_KEY,
        api_keys: tuple[str, ...] | list[str] | None = None,
        base_url: str = GROQ_BASE_URL,
        model: str = GROQ_VOICE_MODEL,
        enabled: bool = VOICE_SEARCH_ENABLED,
        timeout_seconds: int = GROQ_VOICE_TIMEOUT_SECONDS,
        max_audio_bytes: int = VOICE_MAX_AUDIO_BYTES,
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
        self.model = str(model).strip()
        self.enabled = bool(enabled)
        self.timeout_seconds = max(5, min(int(timeout_seconds), 120))
        self.max_audio_bytes = max(1, int(max_audio_bytes))
        self.request_runner = request_runner

    @property
    def configured(self) -> bool:
        return bool(
            self.enabled
            and self.base_url
            and self.model
            and self.key_pool.ordered_candidates()
        )

    def is_configured(self, *, api_key_override: str | None = None) -> bool:
        return bool(
            self.enabled
            and self.base_url
            and self.model
            and self.key_pool.ordered_candidates(override_key=api_key_override)
        )

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = "voice-search.wav",
        content_type: str = "audio/wav",
        language: str | None = None,
        max_chars: int = 120,
        api_key_override: str | None = None,
    ) -> VoiceTranscript:
        if not self.is_configured(api_key_override=api_key_override):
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

        normalized_lang = normalize_stt_language(language)
        form_data: dict[str, str] = {
            "model": self.model,
            "prompt": SHOPPING_TRANSCRIPTION_PROMPT,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if normalized_lang is not None:
            lang_cfg = REGIONAL_STT_CONFIG[normalized_lang]
            if lang_cfg.get("prompt"):
                form_data["prompt"] = str(lang_cfg["prompt"])
            if lang_cfg.get("whisper_language"):
                form_data["language"] = str(lang_cfg["whisper_language"])

        try:
            response, _used_key = run_with_groq_key_rotation(
                self.key_pool,
                lambda key: self.request_runner(
                    f"{self.base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {key}"},
                    files={"file": (safe_name, audio, normalized_type)},
                    data=form_data,
                    timeout=self.timeout_seconds,
                ),
                override_key=api_key_override,
            )
            payload = response.json()
        except GroqQuotaExhaustedError as exc:
            raise VoiceQuotaExhaustedError(str(exc)) from exc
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
            transcript=transcript[: max(20, int(max_chars))],
            model=self.model,
            detected_language=(str(payload.get("language")).strip() or None)
            if payload.get("language") is not None
            else (normalized_lang or None),
            quality=quality,
        )
