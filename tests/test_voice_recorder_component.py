"""Browser recorder contract and payload validation tests."""

import base64

import pytest

from ui.voice_recorder import VOICE_RECORDER_CSS, VOICE_RECORDER_JS, decode_recorded_audio


def test_voice_component_uses_silence_detection_and_no_native_recorder_panel():
    assert "navigator.mediaDevices.getUserMedia" in VOICE_RECORDER_JS
    assert "requestAnimationFrame(monitorVoice)" in VOICE_RECORDER_JS
    assert 'finishRecording("silence")' in VOICE_RECORDER_JS
    assert 'setTriggerValue("audio"' in VOICE_RECORDER_JS
    assert "data?.reset_token" in VOICE_RECORDER_JS


def test_voice_button_is_visually_compact_with_a_safe_outer_target():
    assert "width: 46px" in VOICE_RECORDER_CSS
    assert "width: 44px" in VOICE_RECORDER_CSS
    assert "height: 44px" in VOICE_RECORDER_CSS
    assert "st.audio_input" not in VOICE_RECORDER_JS


def test_voice_component_payload_decodes_supported_browser_audio():
    raw_audio = b"\x1aE\xdf\xa3webm-test-audio"
    recording = decode_recorded_audio({
        "base64": base64.b64encode(raw_audio).decode("ascii"),
        "mime_type": "audio/webm;codecs=opus",
        "filename": "voice-search.webm",
    })

    assert recording.content == raw_audio
    assert recording.content_type == "audio/webm"
    assert recording.filename == "voice-search.webm"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"base64": "not valid base64", "mime_type": "audio/webm"},
        {"base64": base64.b64encode(b"audio").decode("ascii"), "mime_type": "text/plain"},
    ],
)
def test_voice_component_rejects_malformed_or_unsupported_payloads(payload):
    with pytest.raises(ValueError):
        decode_recorded_audio(payload)
