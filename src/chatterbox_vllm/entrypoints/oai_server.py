"""OpenAI-compatible TTS server for Chatterbox (Phase A, non-streaming)."""
import argparse
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse

from chatterbox_vllm.common.definitions.openai import SpeechRequest
from chatterbox_vllm.common.voices import VoiceRegistry, VoiceNotFound

# Populated at startup (or by tests).
tts_engine = None
voice_registry: Optional[VoiceRegistry] = None

logger_str_to_logging = {"info": logging.INFO, "warn": logging.WARNING, "err": logging.ERROR}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts_engine, voice_registry
    if voice_registry is None:
        manifest_path = os.getenv("CHATTERBOX_VOICES", "voices/voices.json")
        voice_registry = (VoiceRegistry.from_json(manifest_path)
                          if os.path.exists(manifest_path)
                          else VoiceRegistry(manifest={"default": None}))
    if tts_engine is None:
        from chatterbox_vllm.core.async_tts import ChatterboxTTSEngine
        variant = os.getenv("CHATTERBOX_VARIANT", "multilingual")
        max_batch = int(os.getenv("CHATTERBOX_MAX_BATCH", "16"))
        max_len = int(os.getenv("CHATTERBOX_MAX_MODEL_LEN", "1000"))
        if variant == "multilingual":
            tts_engine = ChatterboxTTSEngine.from_pretrained_multilingual(
                max_batch_size=max_batch, max_model_len=max_len)
        else:
            tts_engine = ChatterboxTTSEngine.from_pretrained(
                max_batch_size=max_batch, max_model_len=max_len)
        await tts_engine.warmup()
    yield
    if tts_engine is not None and hasattr(tts_engine, "shutdown"):
        await tts_engine.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok" if tts_engine is not None else "initializing"}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "chatterbox", "object": "model", "owned_by": "chatterbox-vllm"}]}


@app.post("/v1/audio/speech")
async def audio_speech(request: SpeechRequest):
    if tts_engine is None:
        return JSONResponse(status_code=503, content={"error": "TTS engine not initialized"})
    try:
        ref_path = voice_registry.resolve(request.voice, request.reference_audio)
    except VoiceNotFound as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    tts_req = request.to_tts_request()
    tts_req._resolved_reference_path = ref_path
    try:
        output = await tts_engine.generate_speech_async(tts_req)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        import traceback
        return JSONResponse(status_code=500, content={"error": str(e), "traceback": traceback.format_exc()})

    # Streaming: generate_speech_async returns an async generator of audio chunks.
    if hasattr(output, "__aiter__"):
        async def chunk_stream():
            async for chunk in output:
                if request.speed != 1.0:
                    chunk = chunk.change_speed(request.speed)
                yield chunk.to_bytes(request.response_format)
        return StreamingResponse(chunk_stream(), media_type=f"audio/{request.response_format}")

    # Non-streaming: one full response body.
    if request.speed != 1.0:
        output = output.change_speed(request.speed)
    return Response(content=output.to_bytes(request.response_format),
                    media_type=f"audio/{request.response_format}")


def main():
    parser = argparse.ArgumentParser(description="Chatterbox OpenAI-compatible TTS server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--variant", default="multilingual", choices=["english", "multilingual"])
    parser.add_argument("--voices", default="voices/voices.json")
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=1000)
    args = parser.parse_args()
    os.environ["CHATTERBOX_VARIANT"] = args.variant
    os.environ["CHATTERBOX_VOICES"] = args.voices
    os.environ["CHATTERBOX_MAX_BATCH"] = str(args.max_batch_size)
    os.environ["CHATTERBOX_MAX_MODEL_LEN"] = str(args.max_model_len)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
