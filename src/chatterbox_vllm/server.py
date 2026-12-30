"""HTTP server: OpenAI-compatible /v1/audio/speech and a small web page. Also starts Wyoming."""
import argparse
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .audio import COMPRESSED, compress, to_pcm16, wav_header
from .config import Settings
from .core.voices import VoiceNotFound

logger = logging.getLogger(__name__)
SAMPLE_RATE = 24000
MODEL_ID = "chatterbox-multilingual-v3"


class SpeechRequest(BaseModel):
    input: str = Field(min_length=1, max_length=20000)
    model: str = MODEL_ID
    voice: Optional[str] = Field(None, description="Dateiname im Stimmen-Ordner ohne Endung. Leer: Standardstimme")
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = 1.0
    stream: bool = Field(True, description="Gilt für pcm und wav. Andere Formate kommen immer am Stück")

    language: Optional[str] = None
    exaggeration: float = Field(0.5, ge=0.0, le=2.0)
    temperature: float = Field(0.8, gt=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    min_p: float = Field(0.05, ge=0.0, le=1.0)
    repetition_penalty: float = Field(1.2, ge=1.0, le=3.0)
    seed: Optional[int] = None
    normalize: bool = Field(True, description="Zahlen, Datum und Einheiten auf Deutsch ausschreiben")


class NormalizeRequest(BaseModel):
    input: str = Field(min_length=1, max_length=20000)


def create_app(engine=None) -> FastAPI:
    """`engine`: injected by tests. Otherwise loaded at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine
        wyoming = None
        if engine is None:
            from .core.engine import TTSEngine
            settings = Settings()
            app.state.engine = TTSEngine.load(settings)
            await app.state.engine.warmup()
            logger.info("Bereit. Stimmen: %s", ", ".join(app.state.engine.store.names()))
            if settings.wyoming_port:
                from .wyoming_server import start_wyoming
                wyoming = await start_wyoming(app.state.engine, "0.0.0.0", settings.wyoming_port)
        yield
        if engine is None:
            if wyoming:
                await wyoming.stop()
            app.state.engine.shutdown()

    app = FastAPI(title="Chatterbox TTS DE Stream", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "resemble-ai"}]}

    @app.get("/v1/audio/voices")
    async def voices():
        store = app.state.engine.store
        return {"voices": store.names(), "default": store.default()}

    @app.post("/v1/audio/normalize")
    async def normalize(req: NormalizeRequest):
        """Shows what the model really gets to read."""
        return {"segments": app.state.engine.split(req.input, "de")}

    @app.post("/v1/audio/speech")
    async def speech(req: SpeechRequest):
        if req.speed != 1.0:
            raise HTTPException(400, "speed wird nicht unterstützt")
        from .core.engine import Request
        audio = app.state.engine.stream(Request(
            text=req.input, **req.model_dump(exclude={"input", "model", "response_format", "speed", "stream"})))

        # Wait for the first chunk: errors up to here still get a proper status code.
        try:
            first = await anext(audio)
        except VoiceNotFound as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception:
            logger.exception("Speech generation failed")
            raise HTTPException(500, "Sprachausgabe fehlgeschlagen, Details im Server-Log")

        async def pcm():
            try:
                yield to_pcm16(first)
                async for chunk in audio:
                    yield to_pcm16(chunk)
            finally:
                await audio.aclose()

        fmt = req.response_format
        if req.stream and fmt == "pcm":
            return StreamingResponse(pcm(), media_type=f"audio/pcm;rate={SAMPLE_RATE};channels=1")
        if req.stream and fmt == "wav":
            async def wav():
                yield wav_header(SAMPLE_RATE)
                async for chunk in pcm():
                    yield chunk
            return StreamingResponse(wav(), media_type="audio/wav")

        data = b"".join([chunk async for chunk in pcm()])
        if fmt == "pcm":
            return Response(data, media_type=f"audio/pcm;rate={SAMPLE_RATE};channels=1")
        if fmt == "wav":
            return Response(wav_header(SAMPLE_RATE, len(data)) + data, media_type="audio/wav")
        return Response(await compress(data, SAMPLE_RATE, fmt), media_type=COMPRESSED[fmt][1])

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Chatterbox Multilingual V3 mit deutschem Streaming")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
