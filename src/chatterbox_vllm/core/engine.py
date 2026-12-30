"""Text in, audio chunks out."""
import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from ..config import Settings
from ..models.s3gen import S3GEN_SR
from ..models.s3gen.graphs import enable_graphs
from ..models.s3tokenizer import SPEECH_VOCAB_SIZE
from ..models.t3.tokenizer import SUPPORTED_LANGUAGES
from ..text import max_speech_tokens, normalize_german, split_segments
from .loader import Components, load_components
from .streaming import S3GenStreamer
from .voices import VoiceStore

logger = logging.getLogger(__name__)
SAMPLE_RATE = S3GEN_SR


@dataclass
class Request:
    text: str
    voice: Optional[str] = None
    language: Optional[str] = None
    # Defaults of the reference implementation for V3.
    exaggeration: float = 0.5
    temperature: float = 0.8
    top_p: float = 1.0
    min_p: float = 0.05
    repetition_penalty: float = 1.2
    seed: Optional[int] = None
    normalize: bool = True


@dataclass
class _Segment:
    """Speech tokens of one piece of text, filled while T3 is running."""
    text: str
    tokens: list[int] = field(default_factory=list)
    done: bool = False
    stopped: bool = False  # ended by itself, not by the length limit
    error: Optional[BaseException] = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    # time.perf_counter() of the first token and of the first S3Gen decode
    first_token: Optional[float] = None
    first_decode: Optional[float] = None


class _NoTokenizer:
    """vLLM 0.10.0 asks for a tokenizer per request even with skip_tokenizer_init."""

    def get_lora_tokenizer(self, lora_request=None):
        return None


class T3Engine:
    """vLLM behind a small interface, so that everything else is testable without it."""

    def __init__(self, model_dir, settings: Settings, **overrides):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        from ..models.t3 import register
        register()

        self.max_model_len = settings.max_model_len
        args = dict(
            model=str(model_dir),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=settings.max_model_len,
            max_num_seqs=settings.max_batch_size,
            enable_prefix_caching=False,
            disable_mm_preprocessor_cache=True,
            disable_log_requests=True,
            disable_log_stats=True,
        )
        if torch.cuda.is_available():
            args["gpu_memory_utilization"] = self._memory_fraction(settings)
        args |= overrides
        for eager in ([False, True] if settings.cuda_graphs else [True]):
            try:
                self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**args, enforce_eager=eager))
                break
            except Exception:
                if eager:
                    raise
                logger.exception("T3 with CUDA graphs failed to start, retrying without")
        self.llm.processor.tokenizer = _NoTokenizer()

    @staticmethod
    def _memory_fraction(settings: Settings) -> float:
        total = torch.cuda.get_device_properties(0).total_memory
        needed = settings.t3_gpu_memory_gb * 1024**3
        if not needed:
            # 30 layers * (K + V) * 2 CFG halves * 1024 values * 2 bytes
            kv_per_token = 30 * 2 * 2 * 1024 * 2
            needed = 2.0 * 1024**3 + settings.max_batch_size * settings.max_model_len * kv_per_token
        return min(needed / total, 0.9)

    async def generate(self, prompt_ids: list[int], embeds: torch.Tensor, request: Request,
                       max_tokens: int, stop_token: int) -> AsyncIterator[tuple[list[int], Optional[str]]]:
        """Yields (new tokens, finish reason)."""
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        from ..models.t3.t3 import MODALITY
        params = SamplingParams(
            temperature=request.temperature, top_p=request.top_p, min_p=request.min_p,
            repetition_penalty=request.repetition_penalty, seed=request.seed,
            max_tokens=max_tokens, stop_token_ids=[stop_token], detokenize=False,
            output_kind=RequestOutputKind.DELTA)
        prompt = {"prompt_token_ids": prompt_ids, "multi_modal_data": {MODALITY: embeds}}
        async for out in self.llm.generate(prompt, params, request_id=uuid.uuid4().hex):
            yield list(out.outputs[0].token_ids), out.outputs[0].finish_reason

    def shutdown(self):
        self.llm.shutdown()


class TTSEngine:
    def __init__(self, settings: Settings, components: Components, t3, device: str):
        self.settings = settings
        self.c = components
        self.t3 = t3
        self.device = device
        self.store = VoiceStore(settings.voices_dir, settings.voice)
        # One worker: S3Gen decodes would only slow each other down on one GPU.
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s3gen")

    @classmethod
    def load(cls, settings: Settings) -> "TTSEngine":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_float32_matmul_precision("high")
        components = load_components(settings, device)
        return cls(settings, components, T3Engine(components.t3_model_dir, settings), device)

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._gpu, fn, *args)

    def split(self, text: str, language: str, normalize: bool = True) -> list[str]:
        if normalize and language == "de":
            text = normalize_german(text)
        return split_segments(text, self.settings.segment_chars)

    def _prompts(self, voice, segments: list[_Segment], request: Request, language: str):
        voice_emb = self.c.prompt_encoder.encode_voice(
            voice.speaker_emb, voice.prompt_speech_tokens, request.exaggeration)
        return [self.c.prompt_encoder.build(voice_emb, self.c.tokenizer.encode(s.text, language))
                for s in segments]

    async def _generate_tokens(self, segments: list[_Segment], prompts, request: Request) -> None:
        """Runs T3 for all segments, one after the other. It is faster than playback,
        so later segments are ready in time without slowing down the first one."""
        stop = self.c.prompt_encoder.hp.stop_speech_token
        segment = segments[0]
        try:
            for segment, (ids, embeds) in zip(segments, prompts):
                room = self.t3.max_model_len - len(ids)
                if room < 1:
                    raise ValueError("Text too long for CHATTERBOX_MAX_MODEL_LEN")
                limit = min(max_speech_tokens(segment.text), room)
                async for tokens, reason in self.t3.generate(ids, embeds, request, limit, stop):
                    segment.first_token = segment.first_token or time.perf_counter()
                    segment.tokens += [t for t in tokens if t < SPEECH_VOCAB_SIZE]
                    segment.stopped = reason == "stop"
                    segment.changed.set()
                if not segment.stopped:
                    logger.warning("Segment reached the limit of %d tokens: %r", limit, segment.text)
                segment.done = True
                segment.changed.set()
        except BaseException as e:
            segment.error = e
            segment.changed.set()
            if isinstance(e, asyncio.CancelledError):
                raise

    async def _decode_segment(self, segment: _Segment, ref: dict) -> AsyncIterator[np.ndarray]:
        streamer = S3GenStreamer(self.c.s3gen, ref, self.settings.flow_steps,
                                 self.settings.first_chunk_tokens, self.settings.chunk_tokens)
        while True:
            while not (segment.done or segment.error or len(segment.tokens) >= streamer.tokens_needed()):
                segment.changed.clear()
                await segment.changed.wait()
            if segment.error:
                raise RuntimeError("Speech token generation failed") from segment.error
            final = segment.done
            segment.first_decode = segment.first_decode or time.perf_counter()
            tokens = torch.tensor(segment.tokens, dtype=torch.long, device=self.device)
            audio = await self._run(streamer.decode, tokens, final, segment.stopped)
            if audio is not None and len(audio):
                yield audio.numpy()
            if final:
                return

    async def stream(self, request: Request) -> AsyncIterator[np.ndarray]:
        """Yields float32 mono audio at 24 kHz. Raises ValueError for bad input
        before the first chunk."""
        started = time.perf_counter()
        language = (request.language or self.settings.language).lower()
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Sprache '{language}' wird nicht unterstützt. Möglich: {', '.join(SUPPORTED_LANGUAGES)}")
        segments = [_Segment(s) for s in self.split(request.text, language, request.normalize)]
        if not segments:
            raise ValueError("Der Text enthält nichts zum Vorlesen")
        name, path = self.store.resolve(request.voice)
        voice = await self._run(self.c.voices.get, path)
        prompts = await self._run(self._prompts, voice, segments, request, language)

        prepared = time.perf_counter()
        producer = asyncio.create_task(self._generate_tokens(segments, prompts, request))
        first, samples = None, 0
        try:
            for segment in segments:
                async for audio in self._decode_segment(segment, voice.s3gen_ref):
                    first = first or time.perf_counter() - started
                    samples += len(audio)
                    yield audio
            if first is None:
                raise RuntimeError("Das Modell hat keine Sprache erzeugt")
            head = segments[0]
            logger.info(
                "voice=%s segments=%d first_audio=%.0fms (prepare %.0f, first token %.0f, more tokens %.0f, "
                "decode %.0f) audio=%.1fs total=%.1fs", name, len(segments), first * 1000,
                *(1000 * s for s in (prepared - started, head.first_token - prepared,
                                     head.first_decode - head.first_token, started + first - head.first_decode)),
                samples / SAMPLE_RATE, time.perf_counter() - started)
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    async def warmup(self) -> None:
        """Encodes all voices and runs two generations, so the first request is fast."""
        if self.settings.cuda_graphs and self.device == "cuda":
            await self._run(enable_graphs, self.c.s3gen, self.settings.flow_steps)
        for name in self.store.names():
            try:
                await self._run(self.c.voices.get, self.store.resolve(name)[1])
            except Exception as e:
                logger.error("Stimme '%s' ist nicht verwendbar: %s", name, e)
        for _ in range(2):
            async for _ in self.stream(Request("Guten Morgen, das ist ein kurzer Test der Sprachausgabe.")):
                pass

    def shutdown(self) -> None:
        self.t3.shutdown()
        self._gpu.shutdown(wait=False, cancel_futures=True)
