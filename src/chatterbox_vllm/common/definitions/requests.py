"""Internal TTS request object passed through the TwoPhaseScheduler.

Deliberately dependency-light (no vllm, no langid, no audio enhancer) so it is
importable on CPU.
"""
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class TTSRequest:
    # Text to synthesize. A list is treated as pre-split segments.
    text: Union[str, List[str]]

    # Voice selection: preset name OR an inline reference clip override.
    voice: str = "default"
    reference_audio: Optional[str] = None  # base64 or http(s) URL; overrides `voice`

    # Synthesis controls
    language: str = "en"
    exaggeration: float = 0.5

    # vLLM sampling params (forwarded to SamplingParams). 0.8 is the model default
    # and the best global compromise: lowering it reduces Arabic rambling but causes
    # degenerate/nonsense loops in other languages, so it is NOT a good global lever.
    temperature: float = 0.8
    top_p: float = 0.8
    min_p: float = 0.1
    repetition_penalty: float = 2.0
    max_tokens: int = 1000

    # Output / streaming
    stream: bool = False
    response_format: str = "mp3"
    speed: float = 1.0

    # Drop non-speech (hallucinated buzz/silence) via Silero VAD (non-streaming).
    vad: bool = True

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    _resolved_reference_path: Optional[str] = None

    def segments(self) -> List[str]:
        return [self.text] if isinstance(self.text, str) else list(self.text)
