import numpy as np
from fastapi.testclient import TestClient

import chatterbox_vllm.entrypoints.oai_server as srv
from chatterbox_vllm.common.definitions.output import TTSOutput
from chatterbox_vllm.common.voices import VoiceRegistry


class StreamStub:
    sr = 24000

    async def generate_speech_async(self, request):
        if request.stream:
            async def gen():
                for _ in range(3):
                    yield TTSOutput(array=np.zeros(2400, np.float32), sample_rate=self.sr)
            return gen()
        return TTSOutput(array=np.zeros(2400, np.float32), sample_rate=self.sr)


def _client():
    srv.tts_engine = StreamStub()
    srv.voice_registry = VoiceRegistry(manifest={"default": None})
    return TestClient(srv.app)


def test_streaming_returns_pcm_chunks():
    c = _client()
    r = c.post("/v1/audio/speech", json={
        "model": "chatterbox", "input": "hi", "voice": "default",
        "stream": True, "response_format": "pcm"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/")
    # 3 chunks * 2400 samples * 2 bytes (int16 pcm)
    assert len(r.content) == 3 * 2400 * 2


def test_non_streaming_still_single_response():
    c = _client()
    r = c.post("/v1/audio/speech", json={
        "model": "chatterbox", "input": "hi", "voice": "default",
        "stream": False, "response_format": "pcm"})
    assert r.status_code == 200
    assert len(r.content) == 2400 * 2
