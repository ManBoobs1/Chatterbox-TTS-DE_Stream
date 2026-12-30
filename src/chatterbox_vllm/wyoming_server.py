"""Wyoming protocol, so that Home Assistant can use the engine directly.

Home Assistant streams text like this: SynthesizeStart, SynthesizeChunk..., then the
whole text once more as Synthesize for older services, SynthesizeStop. The end of the
audio is SynthesizeStopped. Without streaming it sends just Synthesize.
"""
import asyncio
import logging
import re
from contextlib import aclosing
from typing import Optional

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.ping import Ping, Pong
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from . import __version__
from .audio import to_pcm16
from .text import split_complete

logger = logging.getLogger(__name__)
FORMAT = dict(rate=24000, width=2, channels=1)
# The model needs some context. Shorter beginnings wait for the next sentence.
MIN_CHARS = 25
# Finished answers arrive at once. Waiting this long for their end avoids splitting them.
SETTLE_SECONDS = 0.03


def service_info(engine) -> Info:
    source = dict(attribution=Attribution(name="Resemble AI", url="https://github.com/resemble-ai/chatterbox"),
                  installed=True, version=__version__)
    voices = [TtsVoice(name=name, description=name, languages=[engine.settings.language], **source)
              for name in engine.store.names()]
    return Info(tts=[TtsProgram(name="Chatterbox", description="Chatterbox Multilingual V3", voices=voices,
                                supports_synthesize_streaming=True, **source)])


class _Text:
    """Text of one request, growing while Home Assistant streams it."""

    def __init__(self, voice: Optional[SynthesizeVoice], streaming: bool, text: str = ""):
        self.voice = voice.name if voice else None
        self.streaming = streaming
        self._rest = text
        self._changed, self._finished = asyncio.Event(), asyncio.Event()
        if not streaming:
            self.finish()

    def add(self, text: str) -> None:
        self._rest += text
        self._changed.set()

    def finish(self) -> None:
        self._finished.set()
        self._changed.set()

    async def pieces(self):
        """Everything that can be spoken so far, whenever the previous piece is done."""
        while True:
            self._changed.clear()
            try:
                await asyncio.wait_for(self._finished.wait(), SETTLE_SECONDS)
            except asyncio.TimeoutError:
                pass
            if self._finished.is_set():
                piece, self._rest = self._rest, ""
            else:
                piece, rest = split_complete(self._rest)
                if len(piece.strip()) < MIN_CHARS:
                    await self._changed.wait()
                    continue
                self._rest = rest
            piece = re.sub(r"[*`]+|^#+\s", "", piece, flags=re.MULTILINE)  # Markdown of language models
            if re.search(r"\w", piece):
                yield piece
            if self._finished.is_set() and not self._rest:
                return


class Handler(AsyncEventHandler):
    def __init__(self, engine, reader, writer):
        super().__init__(reader, writer)
        self.engine = engine
        self._text: Optional[_Text] = None  # the request that is being streamed in
        self._speaking: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    async def write_event(self, event: Event) -> None:
        async with self._lock:
            await super().write_event(event)

    async def handle_event(self, event: Event) -> bool:
        """Must return quickly: only while reading do we notice that the client is gone."""
        if Describe.is_type(event.type):
            await self.write_event(service_info(self.engine).event())
        elif Ping.is_type(event.type):
            await self.write_event(Pong(text=Ping.from_event(event).text).event())
        elif SynthesizeStart.is_type(event.type):
            self._text = _Text(SynthesizeStart.from_event(event).voice, streaming=True)
            self._start(self._text)
        elif SynthesizeChunk.is_type(event.type):
            if self._text:
                self._text.add(SynthesizeChunk.from_event(event).text)
        elif SynthesizeStop.is_type(event.type):
            if self._text:
                self._text.finish()
                self._text = None
        elif Synthesize.is_type(event.type) and self._text is None:  # otherwise a repetition of the chunks
            request = Synthesize.from_event(event)
            self._start(_Text(request.voice, streaming=False, text=request.text))
        return True

    def _start(self, text: _Text) -> None:
        self._speaking = asyncio.create_task(self._speak(text, self._speaking))

    async def _speak(self, text: _Text, previous: Optional[asyncio.Task]) -> None:
        from .core.engine import Request
        if previous:
            await previous
        started = False
        try:
            async for piece in text.pieces():
                async with aclosing(self.engine.stream(Request(piece, voice=text.voice))) as audio:
                    async for chunk in audio:
                        if not started:
                            await self.write_event(AudioStart(**FORMAT).event())
                            started = True
                        await self.write_event(AudioChunk(audio=to_pcm16(chunk), **FORMAT).event())
            if not started:
                await self.write_event(AudioStart(**FORMAT).event())
            await self.write_event(AudioStop().event())
            if text.streaming:
                await self.write_event(SynthesizeStopped().event())
        except ConnectionError:
            pass
        except Exception as e:
            if isinstance(e, ValueError):
                message = str(e)
            else:
                logger.exception("Speech generation failed")
                message = "Sprachausgabe fehlgeschlagen, Details im Server-Log"
            await self._report(message)

    async def _report(self, message: str) -> None:
        try:
            await self.write_event(Error(text=message, code="tts-failed").event())
        except ConnectionError:
            pass

    async def disconnect(self) -> None:
        if self._speaking:
            self._speaking.cancel()
            await asyncio.gather(self._speaking, return_exceptions=True)


async def start_wyoming(engine, host: str, port: int) -> AsyncTcpServer:
    server = AsyncTcpServer(host, port)
    await server.start(lambda reader, writer: Handler(engine, reader, writer))
    logger.info("Wyoming für Home Assistant auf Port %d", port)
    return server
