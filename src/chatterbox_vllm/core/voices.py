"""Voice samples: every audio file in the voices directory is a voice."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import torch

from ..models.s3gen import S3GEN_SR
from ..models.s3tokenizer import S3_SR

BUILTIN = "builtin"
EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}
MIN_SECONDS = 3.0


class VoiceNotFound(ValueError):
    pass


@dataclass
class Voice:
    speaker_emb: torch.Tensor
    prompt_speech_tokens: torch.Tensor
    s3gen_ref: dict[str, Any]


class VoiceStore:
    def __init__(self, directory: Path, default: str = ""):
        self.directory = Path(directory)
        self._default = default

    def files(self) -> dict[str, Path]:
        if not self.directory.is_dir():
            return {}
        return {p.stem: p for p in sorted(self.directory.iterdir())
                if p.suffix.lower() in EXTENSIONS and not p.name.startswith(".")}

    def names(self) -> list[str]:
        return [*self.files(), BUILTIN]

    def default(self) -> str:
        return self._default or self.names()[0]

    def resolve(self, name: Optional[str]) -> tuple[str, Optional[Path]]:
        """Name and file of a voice. No file means the voice built into the model."""
        name = name or self.default()
        if name == BUILTIN:
            return name, None
        files = self.files()
        if name not in files:
            raise VoiceNotFound(f"Unbekannte Stimme '{name}'. Vorhanden: {', '.join(self.names())}")
        return name, files[name]


def trim_to_speech(wav: np.ndarray, sr: int, max_seconds: float, find_speech) -> np.ndarray:
    """The first `max_seconds` of speech without the pauses, like Resemble's V3 demo.

    `find_speech(wav_16k)` returns [(start, end)] in samples at 16 kHz.
    """
    pad = sr // 10
    keep = np.zeros(len(wav), dtype=bool)
    for start, end in find_speech(librosa.resample(wav, orig_sr=sr, target_sr=S3_SR)):
        keep[max(0, start * sr // S3_SR - pad): end * sr // S3_SR + pad] = True
    speech = wav[keep] if keep.any() else wav
    # Whole tokens (40 ms), so that mel frames and tokens of the sample line up.
    token = sr // 25
    speech = speech[: min(len(speech), int(max_seconds * sr)) // token * token].copy()
    n = min(sr // 100, len(speech) // 2)
    if n:
        fade = np.linspace(0, 1, n, dtype=np.float32)
        speech[:n] *= fade
        speech[-n:] *= fade[::-1]
    return speech


class VoiceEncoderPipeline:
    """Computes the conditioning of a voice sample once and keeps it until the file changes."""

    def __init__(self, s3gen, voice_encoder, builtin: Voice, reference_seconds: float, prompt_tokens: int):
        self.s3gen = s3gen
        self.voice_encoder = voice_encoder
        self.builtin = builtin
        self.reference_seconds = reference_seconds
        self.prompt_tokens = prompt_tokens
        self._vad = None
        self._cache: dict[Path, tuple[tuple, Voice]] = {}

    def get(self, path: Optional[Path]) -> Voice:
        if path is None:
            return self.builtin
        stat = path.stat()
        version = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get(path)
        if cached is None or cached[0] != version:
            cached = self._cache[path] = (version, self._encode(path))
        return cached[1]

    def _speech_spans(self, wav_16k: np.ndarray) -> list[tuple[int, int]]:
        from silero_vad import get_speech_timestamps, load_silero_vad
        if self._vad is None:
            self._vad = load_silero_vad()
        return [(t["start"], t["end"]) for t in
                get_speech_timestamps(torch.from_numpy(wav_16k), self._vad, sampling_rate=S3_SR, speech_pad_ms=0)]

    @torch.inference_mode()
    def _encode(self, path: Path) -> Voice:
        wav_24k, _ = librosa.load(path, sr=S3GEN_SR)
        wav_24k = trim_to_speech(wav_24k, S3GEN_SR, self.reference_seconds, self._speech_spans)
        seconds = len(wav_24k) / S3GEN_SR
        if seconds < MIN_SECONDS:
            raise ValueError(f"Sprachsample '{path.name}' enthält nur {seconds:.1f} s Sprache, "
                             f"nötig sind {MIN_SECONDS:.0f} s")
        wav_16k = librosa.resample(wav_24k, orig_sr=S3GEN_SR, target_sr=S3_SR)
        s3gen_ref = self.s3gen.embed_ref(wav_24k, S3GEN_SR)
        tokens, _ = self.s3gen.tokenizer.forward([wav_16k[: 6 * S3_SR]], max_len=self.prompt_tokens)
        speaker = torch.from_numpy(self.voice_encoder.embeds_from_wavs([wav_16k], sample_rate=S3_SR))
        return Voice(speaker_emb=speaker.mean(axis=0, keepdim=True),
                     prompt_speech_tokens=torch.atleast_2d(tokens), s3gen_ref=s3gen_ref)
