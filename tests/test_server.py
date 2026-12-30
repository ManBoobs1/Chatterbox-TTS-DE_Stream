import struct

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from chatterbox_vllm.bench import analyse  # noqa: E402
from chatterbox_vllm.core.voices import VoiceStore  # noqa: E402
from chatterbox_vllm.server import create_app  # noqa: E402
from chatterbox_vllm.text import normalize_german, split_segments  # noqa: E402


class FakeEngine:
    def __init__(self, directory):
        self.store = VoiceStore(directory)
        self.requests = []
        self.closed = False

    def split(self, text, language, normalize=True):
        return split_segments(normalize_german(text))

    async def stream(self, request):
        self.requests.append(request)
        self.store.resolve(request.voice)
        if request.text == "bad":
            raise ValueError("schlecht")
        if request.text == "crash":
            raise RuntimeError("geheim")
        try:
            for _ in range(3):
                yield np.full(2400, 0.5, dtype=np.float32)
        finally:
            self.closed = True


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "anna.wav").write_bytes(b"")
    (tmp_path / "notiz.txt").write_text("")
    return FakeEngine(tmp_path)


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


def test_pcm(client, engine):
    r = client.post("/v1/audio/speech", json={"input": "Hallo", "response_format": "pcm"})
    assert r.status_code == 200 and "content-length" not in r.headers
    assert np.frombuffer(r.content, "<i2").tolist() == [16383] * 7200
    assert engine.requests[0].repetition_penalty == 1.2 and engine.closed


def test_wav_streaming_and_complete(client):
    r = client.post("/v1/audio/speech", json={"input": "Hallo", "response_format": "wav"})
    assert r.content[:4] == b"RIFF" and r.content[40:44] == b"\xff" * 4 and len(r.content) == 44 + 14400
    r = client.post("/v1/audio/speech", json={"input": "Hallo", "response_format": "wav", "stream": False})
    assert struct.unpack("<I", r.content[40:44])[0] == 14400


@pytest.mark.parametrize("fmt", ["mp3", "opus", "aac", "flac"])
def test_compressed(client, fmt):
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")
    r = client.post("/v1/audio/speech", json={"input": "Hallo", "response_format": fmt})
    assert r.status_code == 200 and len(r.content) > 100


def test_errors(client):
    def post(**body):
        r = client.post("/v1/audio/speech", json=body)
        return r.status_code, r.text
    assert post(input="x", voice="../../etc/passwd")[0] == 404
    assert "anna" in post(input="x", voice="bert")[1]
    assert post(input="bad")[0] == 400
    code, text = post(input="crash")
    assert code == 500 and "geheim" not in text
    assert post(input="")[0] == 422
    assert post(input="x", speed=2)[0] == 400


def test_voices_and_page(client):
    assert client.get("/v1/audio/voices").json() == {"voices": ["anna", "builtin"], "default": "anna"}
    assert "Vorlesen" in client.get("/").text
    assert client.post("/v1/audio/normalize", json={"input": "3 °C"}).json() == {"segments": ["Drei Grad Celsius."]}


def test_bench_analysis():
    second = 2 * 24000
    # Second chunk arrives 1 s after the first one, which only lasts 0.5 s.
    r = analyse([(0.4, second // 2), (1.4, second), (1.5, second)])
    assert r["first_audio"] == 0.4 and r["smooth_start"] == pytest.approx(0.9) and r["audio"] == 2.5
