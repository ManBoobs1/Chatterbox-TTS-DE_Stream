import numpy as np
from fastapi.testclient import TestClient
import chatterbox_vllm.entrypoints.oai_server as srv
from chatterbox_vllm.common.definitions.output import TTSOutput
from chatterbox_vllm.common.voices import VoiceRegistry


class StubEngine:
    sr = 24000

    async def generate_speech_async(self, request):
        wav = (0.1 * np.sin(2 * np.pi * 220 * np.arange(2400) / 24000)).astype(np.float32)
        return TTSOutput(array=wav, sample_rate=self.sr)


def make_client():
    srv.tts_engine = StubEngine()
    srv.voice_registry = VoiceRegistry(manifest={"default": None, "uae_man": "docs/uae_reference_man1.mp3"})
    return TestClient(srv.app)


def test_health():
    c = make_client()
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_models_lists_chatterbox():
    c = make_client()
    r = c.get("/v1/models")
    assert r.status_code == 200
    assert any(m["id"] == "chatterbox" for m in r.json()["data"])


def test_speech_returns_audio_bytes():
    c = make_client()
    r = c.post("/v1/audio/speech", json={"model": "chatterbox", "input": "hi", "voice": "uae_man", "response_format": "wav"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/")
    assert r.content[:4] == b"RIFF"


def test_unknown_voice_is_400():
    c = make_client()
    r = c.post("/v1/audio/speech", json={"model": "chatterbox", "input": "hi", "voice": "nope"})
    assert r.status_code == 400


def test_unsupported_language_is_400():
    class BadLangEngine:
        sr = 24000
        async def generate_speech_async(self, request):
            raise ValueError("Unsupported language 'xx'. Supported languages: en")

    srv.tts_engine = BadLangEngine()
    srv.voice_registry = VoiceRegistry(manifest={"default": None})
    c = TestClient(srv.app)
    r = c.post("/v1/audio/speech", json={"model": "chatterbox", "input": "hi", "voice": "default", "language": "xx"})
    assert r.status_code == 400
    assert "Unsupported language" in r.json()["error"]
