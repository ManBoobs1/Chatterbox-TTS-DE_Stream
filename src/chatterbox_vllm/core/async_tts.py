"""Async Chatterbox TTS engine: T3 on vLLM AsyncLLMEngine + S3Gen torch decode,
orchestrated by the TwoPhaseScheduler. Models the Auralis core/tts.py `TTS` class.

This module imports vllm and therefore is NOT importable on a CPU-only host.
"""
import asyncio
import logging
import os
from functools import partial
from pathlib import Path
from typing import AsyncGenerator, Dict, List

import torch
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams

# Import the model package so ChatterboxT3 + tokenizers register with vLLM.
import chatterbox_vllm.models.t3  # noqa: F401  (registration side effects)
from chatterbox_vllm.models.t3 import SPEECH_TOKEN_OFFSET
from chatterbox_vllm.core.tts import ChatterboxTTS
from chatterbox_vllm.core.postprocess import strip_offset_and_filter, format_prompt, estimate_max_tokens
from chatterbox_vllm.core.optim import OptimConfig
from chatterbox_vllm.common.definitions.output import TTSOutput
from chatterbox_vllm.common.definitions.requests import TTSRequest
from chatterbox_vllm.common.scheduling.two_phase_scheduler import TwoPhaseScheduler
from chatterbox_vllm.common.logging.logger import setup_logger, set_vllm_logging_level


class ChatterboxTTSEngine:
    def __init__(self, base: ChatterboxTTS, llm_engine: AsyncLLMEngine,
                 scheduler_concurrency: int = 16, s3gen_concurrency: int = 2,
                 stream_n_timesteps: int = 10, stream_token_hop: int = 25,
                 stream_first_hop: int = 12):
        self.base = base
        self.llm_engine = llm_engine
        # Admission concurrency: how many requests the scheduler processes at once.
        # Sized to vLLM's max_num_seqs so continuous batching actually engages. This
        # was hard-capped at 2, which serialized request admission (vLLM never saw
        # >2 concurrent requests) and made TTFB grow linearly with load.
        sched = int(os.getenv("CHATTERBOX_SCHED_CONC", scheduler_concurrency))
        # S3Gen decode concurrency: bounded SEPARATELY and smaller. CFM decodes
        # serialize on the GPU stream, so too many concurrent decode threads thrash
        # VRAM without helping — decoupled from admission to protect memory.
        s3c = int(os.getenv("CHATTERBOX_S3GEN_CONC", s3gen_concurrency))
        self.scheduler = TwoPhaseScheduler(second_phase_concurrency=sched)
        self._s3gen_sem = asyncio.Semaphore(s3c)
        self.logger = setup_logger(__file__)
        # Streaming tuning. first_hop < token_hop lowers TTFB at no steady-state
        # quality cost; n_timesteps trades CFM quality for decode latency.
        self.stream_n_timesteps = int(os.getenv("CHATTERBOX_STREAM_NTIMESTEPS", stream_n_timesteps))
        self.stream_token_hop = int(os.getenv("CHATTERBOX_STREAM_HOP", stream_token_hop))
        self.stream_first_hop = int(os.getenv("CHATTERBOX_STREAM_FIRST_HOP", stream_first_hop))
        self._vad = None  # lazy Silero VAD filter
        self._token_cap_scale = float(os.getenv("CHATTERBOX_TOKEN_CAP_SCALE", "1.0"))
        self.optim = OptimConfig.from_env()
        self._warmed = False
        self._t3_status = ""       # filled by _build (e.g. "(captured)" / "(fallback:eager)")
        self._compile_status = ""  # filled by warmup()

    @classmethod
    def from_pretrained_multilingual(cls, scheduler_concurrency: int = None,
                                     s3gen_concurrency: int = 2,
                                     vllm_logging_level=logging.WARNING,
                                     max_model_len: int = 1000,
                                     max_batch_size: int = 16,
                                     **kwargs) -> "ChatterboxTTSEngine":
        set_vllm_logging_level(vllm_logging_level)
        return cls._build(variant="multilingual",
                          revision="c819eeccdf99310da26bca3bc5ace120db93471a",
                          scheduler_concurrency=scheduler_concurrency,
                          s3gen_concurrency=s3gen_concurrency,
                          max_model_len=max_model_len, max_batch_size=max_batch_size,
                          **kwargs)

    @classmethod
    def from_pretrained(cls, scheduler_concurrency: int = None,
                        s3gen_concurrency: int = 2,
                        vllm_logging_level=logging.WARNING,
                        max_model_len: int = 1000, max_batch_size: int = 16,
                        **kwargs) -> "ChatterboxTTSEngine":
        set_vllm_logging_level(vllm_logging_level)
        return cls._build(variant="english",
                          revision="1b475dffa71fb191cb6d5901215eb6f55635a9b6",
                          scheduler_concurrency=scheduler_concurrency,
                          s3gen_concurrency=s3gen_concurrency,
                          max_model_len=max_model_len, max_batch_size=max_batch_size,
                          **kwargs)

    @classmethod
    def _build(cls, variant, revision, scheduler_concurrency, max_model_len,
               max_batch_size, s3gen_concurrency=2, **kwargs):
        # Default admission concurrency to vLLM's max_num_seqs so the scheduler
        # admits as many requests as vLLM can batch (None => max_batch_size).
        if scheduler_concurrency is None:
            scheduler_concurrency = max_batch_size
        from huggingface_hub import hf_hub_download
        files = (["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"]
                 if variant == "english" else
                 ["ve.safetensors", "t3_23lang.safetensors", "s3gen.safetensors", "mtl_tokenizer.json", "conds.pt", "Cangjie5_TC.json"])
        for fpath in files:
            local_path = hf_hub_download(repo_id="ResembleAI/chatterbox", filename=fpath, revision=revision)
        ckpt_dir = Path(local_path).parent

        weights_name = "t3_cfg.safetensors" if variant == "english" else "t3_23lang.safetensors"
        model_dir = "t3-model" if variant == "english" else "t3-model-multilingual"
        link = Path.cwd() / model_dir / "model.safetensors"
        link.unlink(missing_ok=True)
        link.symlink_to(ckpt_dir / weights_name)

        modules, engine_kwargs = ChatterboxTTS.load_modules_and_engine_kwargs(
            ckpt_dir, max_model_len=max_model_len, max_batch_size=max_batch_size, variant=variant)

        base = ChatterboxTTS(t3=None, **modules)

        from chatterbox_vllm.core.optim import OptimConfig
        optim = OptimConfig.from_env()
        base_kwargs = {**engine_kwargs, "max_num_seqs": max_batch_size, **kwargs}
        t3_status = ""
        if optim.t3_cuda_graphs:
            # Try CUDA-graph capture (enforce_eager=False); fall back to eager on any
            # build error (e.g. the CFG batch-doubling forward fails to capture).
            try:
                eager_off = {**base_kwargs, "enforce_eager": False}
                llm_engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**eager_off))
                t3_status = "(captured)"
            except Exception as e:  # noqa: BLE001
                llm_engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**base_kwargs))
                t3_status = "(fallback:eager)"
                print(f"[optim] T3 CUDA-graph capture failed, using eager: {e}")
        else:
            llm_engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**base_kwargs))

        eng = cls(base=base, llm_engine=llm_engine,
                  scheduler_concurrency=scheduler_concurrency,
                  s3gen_concurrency=s3gen_concurrency)
        eng._t3_status = t3_status
        return eng

    @property
    def sr(self) -> int:
        return self.base.sr

    async def _prepare_generation_context(self, request: TTSRequest) -> Dict:
        loop = asyncio.get_running_loop()
        ref_path = request._resolved_reference_path
        s3gen_ref, cond_emb = await loop.run_in_executor(
            None, self.base.get_audio_conditionals, ref_path)
        cond_emb = self.base.update_exaggeration(cond_emb, request.exaggeration)

        if request.language and request.language.lower() not in self.base.get_supported_languages():
            supported = ", ".join(self.base.get_supported_languages())
            raise ValueError(
                f"Unsupported language '{request.language}'. Supported languages: {supported}"
            )

        stop_ids = [self.base.t3_config.stop_speech_token + SPEECH_TOKEN_OFFSET]
        cap_on = os.getenv("CHATTERBOX_DISABLE_TOKEN_CAP") != "1"

        parallel_inputs = []
        for idx, seg in enumerate(request.segments()):
            prompt_text = format_prompt(seg, request.language, self.base.variant)
            # Generous, text-proportional cap bounds pathological rambling (the model
            # hallucinating speech-like audio past the content) without truncating
            # normal speech. Temperature is left at the model default (lowering it
            # hurt non-Arabic languages).
            max_tok = min(request.max_tokens, self.base.max_model_len)
            if cap_on:
                max_tok = min(max_tok, estimate_max_tokens(seg, scale=self._token_cap_scale))
            sampling = SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                min_p=request.min_p,
                repetition_penalty=request.repetition_penalty,
                max_tokens=max_tok,
                stop_token_ids=stop_ids,
            )
            token_gen = self.llm_engine.generate(
                prompt={"prompt": prompt_text, "multi_modal_data": {"conditionals": [cond_emb]}},
                sampling_params=sampling,
                request_id=f"{request.request_id}-{idx}",
            )
            parallel_inputs.append({"token_gen": token_gen, "s3gen_ref": s3gen_ref,
                                     "stream": request.stream})
        return {"parallel_inputs": parallel_inputs, "request": request}

    async def _tokens_to_speech(self, gen_input: Dict) -> AsyncGenerator[TTSOutput, None]:
        token_gen = gen_input["token_gen"]
        s3gen_ref = gen_input["s3gen_ref"]
        device = self.base.target_device
        loop = asyncio.get_running_loop()

        if not gen_input.get("stream"):
            # Non-streaming (Phase A): await the full sequence, decode once.
            final = None
            async for out in token_gen:
                final = out  # vLLM yields cumulative RequestOutput; keep the latest
            token_ids = final.outputs[0].token_ids if final and final.outputs else []
            speech_tokens = strip_offset_and_filter(token_ids).to(device)
            async with self._s3gen_sem:
                wav = await loop.run_in_executor(
                    None, partial(self._decode, speech_tokens, s3gen_ref))
            yield TTSOutput.from_tensor(wav, sample_rate=self.sr)
            return

        # Streaming (Phase B): re-decode the growing prefix into chunks as tokens
        # arrive. Tokens are filtered incrementally and accumulated on-GPU (no
        # per-delta whole-list rebuild / host->device copy), and we only invoke a
        # decode once a full hop of new tokens is ready.
        from chatterbox_vllm.core.streaming import S3GenStreamer
        streamer = S3GenStreamer(
            self.base.s3gen, s3gen_ref,
            n_timesteps=self.stream_n_timesteps,
            token_hop_len=self.stream_token_hop,
            first_hop_len=self.stream_first_hop)
        acc = None        # GPU tensor of valid speech tokens so far
        prev_raw = 0      # number of raw token ids already consumed
        async for out in token_gen:
            ids = out.outputs[0].token_ids if out.outputs else []
            if len(ids) > prev_raw:
                new = strip_offset_and_filter(ids[prev_raw:]).to(device)
                prev_raw = len(ids)
                acc = new if acc is None else torch.cat([acc, new])
            while acc is not None and (acc.shape[0] - streamer.token_offset) >= streamer.next_need():
                async with self._s3gen_sem:
                    chunk = await loop.run_in_executor(None, partial(streamer.push, acc, False))
                if chunk is None:
                    break
                yield TTSOutput.from_tensor(chunk, sample_rate=self.sr)
        if acc is None:
            acc = torch.empty(0, dtype=torch.long, device=device)
        async with self._s3gen_sem:
            chunk = await loop.run_in_executor(None, partial(streamer.push, acc, True))
        if chunk is not None:
            yield TTSOutput.from_tensor(chunk, sample_rate=self.sr)

    def _decode(self, speech_tokens, s3gen_ref):
        with torch.inference_mode():
            wav, _ = self.base.s3gen.inference(speech_tokens=speech_tokens, ref_dict=s3gen_ref)
        return wav.cpu()

    async def generate_speech_async(self, request: TTSRequest):
        """Return a TTSOutput (non-streaming) or an async generator of TTSOutput
        chunks (when request.stream is True)."""
        if request.stream:
            return self._run_stream(request)
        chunks: List[TTSOutput] = []
        async for chunk in self.scheduler.run(
            inputs=request,
            request_id=request.request_id,
            first_phase_fn=self._prepare_generation_context,
            second_phase_fn=self._tokens_to_speech,
        ):
            chunks.append(chunk)
        out = TTSOutput.combine_outputs(chunks)
        if getattr(request, "vad", False):
            out = await asyncio.get_running_loop().run_in_executor(
                None, partial(self._apply_vad, out))
        return out

    def _get_vad(self):
        if self._vad is None:
            from chatterbox_vllm.core.vad import SileroVADFilter
            self._vad = SileroVADFilter()
        return self._vad

    def _apply_vad(self, out: TTSOutput) -> TTSOutput:
        wav = torch.as_tensor(out.to_tensor()).float()
        filtered = self._get_vad().filter(wav, out.sample_rate)
        return TTSOutput.from_tensor(filtered, sample_rate=out.sample_rate)

    async def _run_stream(self, request: TTSRequest) -> AsyncGenerator[TTSOutput, None]:
        async for chunk in self.scheduler.run(
            inputs=request,
            request_id=request.request_id,
            first_phase_fn=self._prepare_generation_context,
            second_phase_fn=self._tokens_to_speech,
        ):
            yield chunk

    def _maybe_compile_s3gen(self):
        """Compile the CFM estimator (launch-bound) to remove kernel-launch overhead.
        Same math => quality-preserving. Falls back to eager on failure."""
        if not self.optim.compile_s3gen:
            return
        try:
            cfm = self.base.s3gen.flow.decoder          # CausalConditionalCFM
            cfm.estimator = torch.compile(cfm.estimator, mode="reduce-overhead")
            self._compile_status = "(compiled)"
        except Exception as e:  # noqa: BLE001
            self._compile_status = "(fallback:eager)"
            self.logger.warning(f"S3Gen compile failed, using eager: {e}")

    async def warmup(self):
        """Absorb one-time costs (CUDA autotune, allocator, torch.compile) off the
        first real request. Default-on; disable with CHATTERBOX_SKIP_WARMUP=1.
        Safe to call once; subsequent calls are no-ops."""
        if self._warmed:
            return
        self._warmed = True
        if not self.optim.warmup:
            self.logger.info(self.optim.summary(self._t3_status, " (skipped)"))
            return
        self._maybe_compile_s3gen()
        try:
            req = TTSRequest(text="Hello, this is a warmup.", language="en",
                             voice="default", stream=True, vad=False)
            req._resolved_reference_path = None
            gen = await self.generate_speech_async(req)
            async for _ in gen:
                pass
        except Exception as e:  # noqa: BLE001 - warmup must never break startup
            self.logger.warning(f"warmup generation failed (non-fatal): {e}")
        self.logger.info(self.optim.summary(self._t3_status, self._compile_status))

    async def shutdown(self):
        await self.scheduler.shutdown()
