"""Talks to the server like Home Assistant (homeassistant/components/wyoming/tts.py)."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("wyoming")
from wyoming.audio import AudioChunk, AudioStart, AudioStop  # noqa: E402
from wyoming.client import AsyncTcpClient  # noqa: E402
from wyoming.error import Error  # noqa: E402
from wyoming.info import Describe, Info  # noqa: E402
from wyoming.tts import (  # noqa: E402
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from chatterbox_vllm.core.voices import VoiceNotFound  # noqa: E402
from chatterbox_vllm.wyoming_server import start_wyoming  # noqa: E402


class FakeEngine:
    settings = SimpleNamespace(language="de")
    store = SimpleNamespace(names=lambda: ["anna", "builtin"])

    def __init__(self):
        self.texts, self.voices, self.cancelled = [], [], False
        self.chunks, self.delay = 2, 0.0

    async def stream(self, request):
        self.texts.append(request.text)
        self.voices.append(request.voice)
        if request.voice == "weg":
            raise VoiceNotFound("Unbekannte Stimme")
        if request.text == "crash":
            raise RuntimeError("geheim")
        try:
            for _ in range(self.chunks):
                await asyncio.sleep(self.delay)
                yield np.full(2400, 0.5, dtype=np.float32)
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled = True
            raise


@pytest.fixture
async def engine():
    return FakeEngine()


@pytest.fixture
async def client(engine):
    server = await start_wyoming(engine, "127.0.0.1", 0)
    port = server._server.sockets[0].getsockname()[1]
    async with AsyncTcpClient("127.0.0.1", port) as c:
        yield c
    await server.stop()


async def read_until(client, *ends):
    events = []
    while True:
        event = await asyncio.wait_for(client.read_event(), 5)
        events.append(event)
        if event is None or any(e.is_type(event.type) for e in ends):
            return events


def types(events):
    return [e.type for e in events]


async def test_info(client):
    await client.write_event(Describe().event())
    program = Info.from_event((await read_until(client, Info))[-1]).tts[0]
    assert program.installed and program.supports_synthesize_streaming
    assert [(v.name, v.languages) for v in program.voices] == [("anna", ["de"]), ("builtin", ["de"])]


async def test_whole_text(client, engine):
    for _ in range(2):  # the connection stays usable
        await client.write_event(Synthesize("Hallo", SynthesizeVoice(name="anna")).event())
        events = await read_until(client, AudioStop)
        assert types(events) == ["audio-start", "audio-chunk", "audio-chunk", "audio-stop"]
    chunk = AudioChunk.from_event(events[1])
    assert (chunk.rate, chunk.width, chunk.channels, len(chunk.audio)) == (24000, 2, 1, 4800)
    assert engine.texts == ["Hallo", "Hallo"] and engine.voices == ["anna", "anna"]


async def send_streamed(client, parts, pause=0.0):
    await client.write_event(SynthesizeStart().event())
    for part in parts:
        await client.write_event(SynthesizeChunk(part).event())
        await asyncio.sleep(pause)
    await client.write_event(Synthesize("".join(parts)).event())
    await client.write_event(SynthesizeStop().event())


async def test_finished_text_is_spoken_once_and_in_one_piece(client, engine):
    text = "Guten Morgen, heute scheint überall die Sonne. Schönen Tag!"
    await send_streamed(client, [text])
    events = await read_until(client, SynthesizeStopped)
    assert types(events) == ["audio-start", "audio-chunk", "audio-chunk", "audio-stop", "synthesize-stopped"]
    assert engine.texts == [text] and engine.voices == [None]


async def test_speaks_before_the_text_is_complete(client, engine):
    words = "Ja. Heute ist der 29. Dezember und es **schneit** überall. Morgen wird es wärmer. Bis dann"
    parts = [w + " " for w in words.split()]
    task = asyncio.create_task(send_streamed(client, parts, pause=0.01))
    await read_until(client, AudioChunk)
    assert not task.done()
    events = await read_until(client, SynthesizeStopped)
    await task
    assert AudioStart.is_type(types(events)[0]) is False and types(events).count("audio-stop") == 1
    assert engine.texts[0] == "Ja. Heute ist der 29. Dezember und es schneit überall. "
    assert "".join(engine.texts) == "".join(parts).replace("*", "")


async def test_nothing_to_say(client, engine):
    await send_streamed(client, ["... "])
    assert types(await read_until(client, SynthesizeStopped))[-1] == "synthesize-stopped"
    assert engine.texts == []


async def test_errors(client):
    await client.write_event(Synthesize("Hallo", SynthesizeVoice(name="weg")).event())
    assert "Unbekannte Stimme" in Error.from_event((await read_until(client, Error))[-1]).text
    await client.write_event(Synthesize("crash").event())
    assert "geheim" not in Error.from_event((await read_until(client, Error))[-1]).text


async def test_hanging_up_stops_the_engine(client, engine):
    engine.chunks, engine.delay = 1000, 0.01
    await client.write_event(Synthesize("Hallo").event())
    await read_until(client, AudioChunk)
    await client.disconnect()
    await asyncio.sleep(0.1)
    assert engine.cancelled


def test_server_starts_wyoming_next_to_http():
    import socket

    from fastapi.testclient import TestClient

    from chatterbox_vllm.core import engine as engine_module
    from chatterbox_vllm.server import create_app

    class Engine(FakeEngine):
        async def warmup(self):
            pass

        def shutdown(self):
            pass

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CHATTERBOX_WYOMING_PORT", str(port))
        patch.setattr(engine_module.TTSEngine, "load", classmethod(lambda cls, settings: Engine()))
        with TestClient(create_app()) as http:
            assert http.get("/health").status_code == 200
            socket.create_connection(("127.0.0.1", port), 2).close()
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), 2)
