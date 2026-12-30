import pytest
from pydantic import ValidationError
from chatterbox_vllm.common.definitions.openai import SpeechRequest


def test_speechrequest_minimal_and_to_tts_request():
    req = SpeechRequest(model="chatterbox", input="hi", voice="uae_man")
    tts = req.to_tts_request()
    assert tts.text == "hi"
    assert tts.voice == "uae_man"
    assert tts.response_format == "mp3"
    assert tts.stream is False


def test_speechrequest_rejects_bad_format():
    with pytest.raises(ValidationError):
        SpeechRequest(model="chatterbox", input="hi", response_format="ogg")


def test_speechrequest_passes_through_extensions():
    req = SpeechRequest(
        model="chatterbox", input="hi", language="ar", exaggeration=0.7,
        temperature=0.9, top_p=0.7, min_p=0.05, repetition_penalty=1.5,
        reference_audio="aGVsbG8=", response_format="wav", speed=1.2,
    )
    tts = req.to_tts_request()
    assert tts.language == "ar" and tts.exaggeration == 0.7
    assert tts.temperature == 0.9 and tts.top_p == 0.7 and tts.min_p == 0.05
    assert tts.repetition_penalty == 1.5
    assert tts.reference_audio == "aGVsbG8=" and tts.response_format == "wav"
    assert tts.speed == 1.2
