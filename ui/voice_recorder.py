"""Compact voice recorder with browser-side voice activity detection.

The component deliberately renders only a microphone button. Recording starts
with one click and ends automatically after the user stops speaking, so the
native ``st.audio_input`` recorder panel and manual stop control are not needed.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from typing import Any, Mapping

import streamlit as st


VOICE_RECORDER_HTML = """
<button id="voice-button" class="voice-button" type="button"
        aria-label="Start voice search" title="Start voice search">
  <svg class="mic-icon" viewBox="0 0 24 24" aria-hidden="true">
    <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 1 0-6 0v6a3 3 0 0 0 3 3Z"></path>
    <path d="M19 11a7 7 0 0 1-14 0M12 18v4M8 22h8"></path>
  </svg>
  <span class="spinner" aria-hidden="true"></span>
</button>
<span id="voice-status" class="sr-only" aria-live="polite">Voice search ready</span>
"""


VOICE_RECORDER_CSS = """
:host {
  display: block;
  width: 46px;
  height: 46px;
  color-scheme: light;
}

* { box-sizing: border-box; }

.voice-button {
  position: relative;
  display: grid;
  place-items: center;
  width: 44px;
  min-width: 44px;
  height: 44px;
  min-height: 44px;
  margin: 1px;
  padding: 0;
  overflow: visible;
  border: 1px solid #cfd9e7;
  border-radius: 50%;
  background: #eef2f6;
  color: #243753;
  box-shadow: none;
  cursor: pointer;
  transition: background .15s ease, border-color .15s ease, color .15s ease,
              box-shadow .15s ease, transform .15s ease;
}

.voice-button:hover {
  border-color: #b9c6d5;
  background: #e1e7ee;
  color: #1769e8;
  transform: translateY(-1px);
}

.voice-button:focus-visible {
  outline: 3px solid rgb(23 105 232 / 29%);
  outline-offset: 2px;
}

.voice-button.listening {
  border-color: #dc3545;
  background: #dc3545;
  color: #ffffff;
  box-shadow: 0 0 0 6px rgb(220 53 69 / 12%);
  animation: voice-pulse 1.25s ease-in-out infinite;
}

.voice-button.processing {
  border-color: #1769e8;
  background: #1769e8;
  color: #ffffff;
  cursor: wait;
}

.mic-icon {
  width: 18px;
  height: 18px;
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.spinner {
  display: none;
  width: 17px;
  height: 17px;
  border: 2px solid rgb(255 255 255 / 42%);
  border-top-color: #ffffff;
  border-radius: 50%;
  animation: voice-spin .75s linear infinite;
}

.voice-button.processing .mic-icon { display: none; }
.voice-button.processing .spinner { display: block; }

.voice-button[data-theme="dark"] {
  border-color: #383838;
  background: #292929;
  color: #ffffff;
  box-shadow: 0 3px 12px rgb(0 0 0 / 28%);
}

.voice-button[data-theme="dark"]:hover {
  border-color: #4a4a4a;
  background: #343434;
  color: #ffffff;
}

.voice-button[data-theme="dark"].listening {
  border-color: #ef6572;
  background: #dc3545;
  color: #ffffff;
}

.voice-button[data-theme="dark"].processing {
  border-color: #376fbe;
  background: #2f6fc9;
  color: #ffffff;
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

@keyframes voice-pulse {
  0%, 100% { box-shadow: 0 0 0 4px rgb(220 53 69 / 11%); }
  50% { box-shadow: 0 0 0 9px rgb(220 53 69 / 5%); }
}

@keyframes voice-spin { to { transform: rotate(360deg); } }

@media (prefers-reduced-motion: reduce) {
  .voice-button, .spinner { animation: none !important; transition: none !important; }
}
"""


VOICE_RECORDER_JS = r"""
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const button = parentElement.querySelector("#voice-button");
  const status = parentElement.querySelector("#voice-status");

  button.dataset.theme = data?.theme === "dark" ? "dark" : "light";

  const silenceMs = Number(data?.silence_ms ?? 1300);
  const noSpeechMs = Number(data?.no_speech_ms ?? 8000);
  const maxDurationMs = Number(data?.max_duration_ms ?? 20000);
  const maxAudioBytes = Number(data?.max_audio_bytes ?? 8000000);

  // Python changes this token after transcription completes. Components v2
  // reruns this renderer when its data changes, which returns a reused mic
  // button from the processing state to idle without showing another panel.
  button.dataset.resetToken = String(data?.reset_token ?? 0);

  let session = null;

  function setVisualState(state, message) {
    button.classList.remove("listening", "processing");
    if (state === "listening" || state === "processing") {
      button.classList.add(state);
    }
    button.disabled = state === "processing";
    button.setAttribute("aria-pressed", state === "listening" ? "true" : "false");
    button.setAttribute("aria-label", message);
    button.title = message;
    status.textContent = message;
  }

  function emitError(code) {
    const messages = {
      unsupported: "Voice recording is not supported in this browser.",
      permission_denied: "Microphone permission was denied. Allow microphone access and try again.",
      microphone_missing: "No microphone was found on this device.",
      microphone_busy: "The microphone is being used by another application.",
      no_speech: "No speech was detected. Tap the microphone and speak again.",
      recording_failed: "Voice recording failed. Please try again."
    };
    setVisualState("idle", "Start voice search");
    setTriggerValue("error", {
      code,
      message: messages[code] ?? messages.recording_failed,
      event_id: `${Date.now()}-${Math.random()}`
    });
  }

  function preferredMimeType() {
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4"
    ];
    return candidates.find((value) => MediaRecorder.isTypeSupported(value)) ?? "";
  }

  function extensionFor(mimeType) {
    if (mimeType.includes("ogg")) return "ogg";
    if (mimeType.includes("mp4")) return "m4a";
    return "webm";
  }

  function release(current) {
    if (!current) return;
    if (current.frameId) cancelAnimationFrame(current.frameId);
    current.stream?.getTracks().forEach((track) => track.stop());
    if (current.audioContext && current.audioContext.state !== "closed") {
      current.audioContext.close().catch(() => {});
    }
  }

  function finishRecording(reason) {
    const current = session;
    if (!current || current.finished) return;
    current.finished = true;
    if (current.frameId) cancelAnimationFrame(current.frameId);

    if (!current.hasSpeech || reason === "no_speech") {
      if (current.recorder.state !== "inactive") current.recorder.stop();
      release(current);
      session = null;
      emitError("no_speech");
      return;
    }

    setVisualState("processing", "Converting voice to text");
    if (current.recorder.state !== "inactive") {
      current.recorder.stop();
    }
  }

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      emitError("unsupported");
      return;
    }

    setVisualState("processing", "Opening microphone");
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        },
        video: false
      });
    } catch (error) {
      if (error?.name === "NotAllowedError" || error?.name === "SecurityError") {
        emitError("permission_denied");
      } else if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
        emitError("microphone_missing");
      } else if (error?.name === "NotReadableError" || error?.name === "TrackStartError") {
        emitError("microphone_busy");
      } else {
        emitError("recording_failed");
      }
      return;
    }

    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) throw new Error("AudioContext unavailable");

      const audioContext = new AudioContextClass();
      if (audioContext.state === "suspended") await audioContext.resume();
      const source = audioContext.createMediaStreamSource(stream);
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.15;
      source.connect(analyser);

      const mimeType = preferredMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const chunks = [];
      const current = {
        stream,
        audioContext,
        analyser,
        recorder,
        chunks,
        mimeType: recorder.mimeType || mimeType || "audio/webm",
        startedAt: performance.now(),
        lastSpeechAt: 0,
        speechFrames: 0,
        noiseFloor: 0.0025,
        peakLevel: 0,
        hasSpeech: false,
        finished: false,
        frameId: 0
      };
      session = current;

      recorder.ondataavailable = (event) => {
        if (event.data?.size) chunks.push(event.data);
      };

      recorder.onerror = () => {
        release(current);
        if (session === current) session = null;
        emitError("recording_failed");
      };

      recorder.onstop = () => {
        if (!current.hasSpeech) return;
        const durationMs = Math.round(performance.now() - current.startedAt);
        const blob = new Blob(chunks, { type: current.mimeType });
        release(current);
        if (session === current) session = null;

        if (!blob.size || blob.size > maxAudioBytes) {
          emitError("recording_failed");
          return;
        }

        const reader = new FileReader();
        reader.onerror = () => emitError("recording_failed");
        reader.onloadend = () => {
          const encoded = String(reader.result ?? "").split(",", 2)[1] ?? "";
          if (!encoded) {
            emitError("recording_failed");
            return;
          }
          setTriggerValue("audio", {
            base64: encoded,
            mime_type: current.mimeType,
            filename: `voice-search.${extensionFor(current.mimeType)}`,
            duration_ms: durationMs,
            event_id: `${Date.now()}-${Math.random()}`
          });
        };
        reader.readAsDataURL(blob);
      };

      const samples = new Uint8Array(analyser.fftSize);
      function monitorVoice() {
        if (current.finished) return;
        const now = performance.now();
        const elapsed = now - current.startedAt;
        analyser.getByteTimeDomainData(samples);

        let sumSquares = 0;
        let peakAbs = 0;
        for (let index = 0; index < samples.length; index += 1) {
          const normalized = (samples[index] - 128) / 128;
          const absVal = Math.abs(normalized);
          if (absVal > peakAbs) peakAbs = absVal;
          sumSquares += normalized * normalized;
        }
        const rms = Math.sqrt(sumSquares / samples.length);
        const level = Math.max(rms, peakAbs * 0.35);
        if (level > current.peakLevel) current.peakLevel = level;

        if (!current.hasSpeech && level < 0.02) {
          current.noiseFloor = (current.noiseFloor * 0.94) + (level * 0.06);
        }
        const startThreshold = Math.min(0.04, Math.max(0.0055, current.noiseFloor * 2.1));
        const continueThreshold = Math.max(0.0035, startThreshold * 0.6);

        if (!current.hasSpeech) {
          current.speechFrames = level >= startThreshold ? current.speechFrames + 1 : 0;
          if (current.speechFrames >= 2 || level >= startThreshold * 1.6) {
            current.hasSpeech = true;
            current.lastSpeechAt = now;
            setVisualState("listening", "Listening — speak now (auto-sends on pause)");
          } else if (elapsed >= noSpeechMs) {
            if (current.peakLevel >= 0.004 && current.chunks.length > 0) {
              current.hasSpeech = true;
              finishRecording("silence");
            } else {
              finishRecording("no_speech");
            }
            return;
          }
        } else {
          if (level >= continueThreshold) current.lastSpeechAt = now;
          if (now - current.lastSpeechAt >= silenceMs) {
            finishRecording("silence");
            return;
          }
        }

        if (elapsed >= maxDurationMs) {
          finishRecording("max_duration");
          return;
        }
        current.frameId = requestAnimationFrame(monitorVoice);
      }

      recorder.start(250);
      setVisualState("listening", "Listening — stops automatically after silence");
      current.frameId = requestAnimationFrame(monitorVoice);
    } catch (_error) {
      stream.getTracks().forEach((track) => track.stop());
      session = null;
      emitError("recording_failed");
    }
  }

  button.onclick = () => {
    if (session && !session.finished) {
      const elapsed = performance.now() - session.startedAt;
      if (!session.hasSpeech && elapsed >= 400 && session.chunks.length > 0) {
        session.hasSpeech = true;
      }
      finishRecording(session.hasSpeech ? "manual" : "no_speech");
      return;
    }
    startRecording();
  };

  setVisualState("idle", "Start voice search");

  return () => {
    if (!session) return;
    session.finished = true;
    if (session.recorder?.state !== "inactive") session.recorder.stop();
    release(session);
    session = null;
  };
}
"""


@dataclass(frozen=True)
class RecordedAudio:
    """Validated audio returned by the browser component."""

    content: bytes
    filename: str
    content_type: str


def decode_recorded_audio(payload: Any, *, max_audio_bytes: int = 8_000_000) -> RecordedAudio:
    """Decode a component event while rejecting malformed or oversized values."""

    if not isinstance(payload, Mapping):
        raise ValueError("Invalid voice recording.")
    encoded = payload.get("base64")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Invalid voice recording.")
    if len(encoded) > ((max_audio_bytes * 4) // 3) + 8:
        raise ValueError("Voice recording is too large.")
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid voice recording.") from exc
    if not content or len(content) > max_audio_bytes:
        raise ValueError("Voice recording is empty or too large.")

    content_type = str(payload.get("mime_type") or "audio/webm").split(";", 1)[0].casefold()
    allowed_types = {"audio/webm", "audio/ogg", "audio/mp4"}
    if content_type not in allowed_types:
        raise ValueError("Unsupported voice recording format.")
    suffix = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a"}[content_type]
    filename = str(payload.get("filename") or f"voice-search{suffix}")
    filename = f"voice-search{suffix}" if not filename.casefold().endswith(suffix) else filename
    return RecordedAudio(content=content, filename=filename, content_type=content_type)


def render_voice_recorder(
    *,
    key: str = "voice_search_recorder",
    reset_token: int = 0,
    theme: str = "light",
) -> Any:
    """Mount the one-click recorder and return its transient events."""

    # Declare on each Streamlit script run. The registry safely overwrites an
    # identical definition, and this also keeps repeated AppTest runtimes from
    # reusing a stale renderer after their isolated registry is reset.
    recorder_component = st.components.v2.component(
        "smart_cart_voice_recorder",
        html=VOICE_RECORDER_HTML,
        css=VOICE_RECORDER_CSS,
        js=VOICE_RECORDER_JS,
    )
    return recorder_component(
        key=key,
        data={
            "silence_ms": 1500,
            "no_speech_ms": 8000,
            "max_duration_ms": 20000,
            "max_audio_bytes": 8_000_000,
            "reset_token": int(reset_token),
            "theme": "dark" if theme == "dark" else "light",
        },
        width=44,
        height=44,
        on_audio_change=lambda: None,
        on_error_change=lambda: None,
    )
