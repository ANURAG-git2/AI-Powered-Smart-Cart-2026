"""In-memory regional Text-to-Speech (TTS) synthesis via edge-tts."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Callable, Awaitable

try:
    import edge_tts
except ImportError:  # pragma: no cover - guarded by VOICE_TTS_ENABLED / runtime checks
    edge_tts = None

from config import VOICE_TTS_ENABLED


REGIONAL_TTS_VOICES: dict[str, str] = {
    "hi": "hi-IN-SwaraNeural",
    "gu": "gu-IN-DhwaniNeural",
    "mr": "mr-IN-AarohiNeural",
    # Swara handles mixed Hindi-English Hinglish naturally without robotic English phonetics.
    "hinglish": "hi-IN-SwaraNeural",
    "en": "en-IN-NeerjaExpressiveNeural",
}

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MARKDOWN_RE = re.compile(r"[*_`#>]+")


class VoiceTtsUnavailable(RuntimeError):
    """Raised when regional TTS is disabled or edge-tts is missing."""


class VoiceTtsError(RuntimeError):
    """Raised when TTS synthesis fails or receives invalid text."""


@dataclass(frozen=True)
class SynthesizedSpeech:
    audio_bytes: bytes
    mime_type: str
    voice: str
    language: str


def clean_text_for_speech(text: str) -> str:
    """Normalize text for clean spoken output (strip URLs/markdown, expand ₹)."""

    cleaned = _URL_RE.sub("", str(text or ""))
    cleaned = _MARKDOWN_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("₹", "₹ ")
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned[:1800]


def voice_for_language(language: str | None) -> str:
    code = str(language or "hi").strip().casefold()
    return REGIONAL_TTS_VOICES.get(code, REGIONAL_TTS_VOICES["hi"])


async def _default_edge_tts_stream(text: str, voice: str) -> bytes:
    if edge_tts is None:
        raise VoiceTtsUnavailable("edge-tts is not installed on this server.")
    communicator = edge_tts.Communicate(text=text, voice=voice)
    chunks: list[bytes] = []
    async for message in communicator.stream():
        if message.get("type") == "audio" and message.get("data"):
            chunks.append(bytes(message["data"]))
    return b"".join(chunks)


class EdgeVoiceSynthesizer:
    """Synthesize regional Hindi/Gujarati/Marathi/Hinglish speech in memory."""

    def __init__(
        self,
        *,
        enabled: bool = VOICE_TTS_ENABLED,
        stream_runner: Callable[[str, str], Awaitable[bytes]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._stream_runner = stream_runner or _default_edge_tts_stream

    @property
    def configured(self) -> bool:
        return bool(self.enabled and (edge_tts is not None or self._stream_runner is not _default_edge_tts_stream))

    async def synthesize_async(
        self,
        text: str,
        *,
        language: str = "hi",
        voice_override: str | None = None,
    ) -> SynthesizedSpeech:
        if not self.configured:
            raise VoiceTtsUnavailable("Regional TTS is not enabled on this server.")

        spoken_text = clean_text_for_speech(text)
        if not spoken_text:
            raise VoiceTtsError("Nothing to speak.")

        lang_code = str(language or "hi").strip().casefold()
        if lang_code not in REGIONAL_TTS_VOICES:
            lang_code = "hi"
        voice = (voice_override or "").strip() or voice_for_language(lang_code)

        try:
            audio_bytes = await self._stream_runner(spoken_text, voice)
        except VoiceTtsUnavailable:
            raise
        except Exception as exc:
            raise VoiceTtsError("Regional voice synthesis is temporarily unavailable.") from exc

        if not audio_bytes:
            raise VoiceTtsError("Regional voice synthesis returned empty audio.")

        return SynthesizedSpeech(
            audio_bytes=audio_bytes,
            mime_type="audio/mpeg",
            voice=voice,
            language=lang_code,
        )

    def synthesize(
        self,
        text: str,
        *,
        language: str = "hi",
        voice_override: str | None = None,
    ) -> SynthesizedSpeech:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.synthesize_async(text, language=language, voice_override=voice_override)
            )
        # If called inside a running loop (unlikely on sync routes), use a worker thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                lambda: asyncio.run(
                    self.synthesize_async(text, language=language, voice_override=voice_override)
                )
            ).result(timeout=30)
