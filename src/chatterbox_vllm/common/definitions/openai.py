"""OpenAI-compatible request schema for POST /v1/audio/speech.

Standard OpenAI fields (model, input, voice, response_format, speed) plus
Chatterbox extensions (language, exaggeration, sampling params, reference_audio).
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

from chatterbox_vllm.common.definitions.requests import TTSRequest

ResponseFormat = Literal["mp3", "wav", "opus", "flac", "pcm", "aac"]


class SpeechRequest(BaseModel):
    model: str = "chatterbox"
    input: str = Field(..., description="Text to synthesize")
    voice: str = Field("default", description="Preset voice name")
    reference_audio: Optional[str] = Field(
        None, description="Optional base64 or http(s) URL reference clip; overrides `voice`"
    )
    response_format: ResponseFormat = "mp3"
    speed: float = Field(1.0, gt=0.0, le=4.0)
    stream: bool = Field(False, description="Stream audio chunks as generated (low TTFB)")
    vad: bool = Field(True, description="Drop non-speech regions via Silero VAD (non-streaming)")

    # Chatterbox extensions
    language: str = "en"
    exaggeration: float = Field(0.5, ge=0.0, le=1.0)
    temperature: float = 0.8  # model default; lowering it globally hurts non-ar languages
    top_p: float = 0.8
    min_p: float = 0.1
    repetition_penalty: float = 2.0
    max_tokens: int = 1000

    def to_tts_request(self) -> TTSRequest:
        return TTSRequest(
            text=self.input,
            voice=self.voice,
            reference_audio=self.reference_audio,
            language=self.language,
            exaggeration=self.exaggeration,
            temperature=self.temperature,
            top_p=self.top_p,
            min_p=self.min_p,
            repetition_penalty=self.repetition_penalty,
            max_tokens=self.max_tokens,
            stream=self.stream,
            response_format=self.response_format,
            speed=self.speed,
            vad=self.vad,
        )
