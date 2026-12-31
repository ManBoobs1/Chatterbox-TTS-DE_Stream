"""Settings, all from environment variables with the prefix CHATTERBOX_."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default, cast=str):
    raw = os.environ.get(f"CHATTERBOX_{name}", "")
    if raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return cast(raw)


def _field(name: str, default, cast=str):
    return field(default_factory=lambda: _env(name, default, cast))


@dataclass
class Settings:
    voices_dir: Path = _field("VOICES_DIR", Path("voices"), Path)
    voice: str = _field("VOICE", "")  # empty: first file in voices_dir
    language: str = _field("LANGUAGE", "de")
    model_revision: str = _field("MODEL_REVISION", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18")
    model_dir: str = _field("MODEL_DIR", "")  # local checkpoint instead of Hugging Face

    wyoming_port: int = _field("WYOMING_PORT", 10200, int)  # Home Assistant, 0: off

    # Only without the Turbo decoder. "s3gen_v3.pt" has a retrained vocoder.
    # Resemble published it with V3, but uses s3gen.pt itself.
    s3gen_weights: str = _field("S3GEN_WEIGHTS", "s3gen.pt")

    # Decoder distilled for Chatterbox Turbo. Needs only two steps and replaces s3gen_weights and cfm_steps.
    turbo_decoder: bool = _field("TURBO_DECODER", True, bool)
    turbo_revision: str = _field("TURBO_REVISION", "749d1c1a46eb10492095d68fbcf55691ccf137cd")

    # T3 (vLLM)
    max_batch_size: int = _field("MAX_BATCH_SIZE", 4, int)
    max_model_len: int = _field("MAX_MODEL_LEN", 1500, int)
    cuda_graphs: bool = _field("CUDA_GRAPHS", True, bool)
    t3_gpu_memory_gb: float = _field("T3_GPU_MEMORY_GB", 0.0, float)  # 0: computed

    # S3Gen and streaming. 25 speech tokens are one second of audio.
    cfm_steps: int = _field("CFM_STEPS", 6, int)
    first_chunk_tokens: int = _field("FIRST_CHUNK_TOKENS", 12, int)
    chunk_tokens: int = _field("CHUNK_TOKENS", 25, int)
    reference_seconds: float = _field("REFERENCE_SECONDS", 6.0, float)
    segment_chars: int = _field("SEGMENT_CHARS", 220, int)

    @property
    def flow_steps(self) -> int:
        return 2 if self.turbo_decoder else self.cfm_steps

    def __post_init__(self):
        if self.first_chunk_tokens < 5:
            # The first chunk must be longer than the 160 ms held back for cross-fading.
            raise ValueError("CHATTERBOX_FIRST_CHUNK_TOKENS must be at least 5")
        if self.chunk_tokens < 1 or self.cfm_steps < 1 or self.max_batch_size < 1:
            raise ValueError("CHATTERBOX_CHUNK_TOKENS, CFM_STEPS and MAX_BATCH_SIZE must be positive")
        if not 3 <= self.reference_seconds <= 10:
            raise ValueError("CHATTERBOX_REFERENCE_SECONDS must be between 3 and 10")
