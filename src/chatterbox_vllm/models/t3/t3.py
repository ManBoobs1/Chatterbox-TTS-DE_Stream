"""T3 backbone on vLLM 0.10.0 with exact classifier-free guidance.

Chatterbox computes every step twice, with and without the text, and mixes the
logits. vLLM has no notion of that, so one vLLM token carries both halves:

* Embeddings and hidden states have shape [N, 2 * 1024].
* Norms, MLPs and projections see [N, 2, 1024], so the weights are shared.
* The attention layer sees one sequence with 2 * 16 heads. Heads never interact
  inside attention, so both halves stay separate and both get their own KV cache.

The prompt arrives as ready-made embeddings (see prompt.py). Generated tokens
need a learned position embedding that counts from the start of the speech.
vLLM does not pass that position to the model, `_gather_mm_embeddings` below
records it before each step.
"""
from collections.abc import Iterable, Mapping, Sequence
import os
from typing import Optional, Union

import torch
from torch import nn
from vllm.attention import Attention
from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import MultiModalEmbeddings, SupportsMultiModal
from vllm.model_executor.models.interfaces_base import VllmModelForTextGeneration
from vllm.model_executor.models.llama import LlamaAttention, LlamaDecoderLayer, LlamaModel
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalDataDict,
    MultiModalFieldConfig,
    MultiModalInputs,
    MultiModalKwargs,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.processing import BaseMultiModalProcessor, BaseProcessingInfo
from vllm.multimodal.profiling import BaseDummyInputsBuilder, ProcessorInputs
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .modules.learned_pos_emb import LearnedPositionEmbeddings
from .modules.t3_config import PROMPT_PLACEHOLDER_TOKEN, T3Config

MODALITY = "prompt_embeds"


class T3ProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, Optional[int]]:
        return {MODALITY: 1}


class T3DummyInputsBuilder(BaseDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(self, seq_len: int, mm_counts: Mapping[str, int]) -> MultiModalDataDict:
        return {MODALITY: torch.zeros(seq_len, 2 * T3Config.n_channels)}

    def get_dummy_processor_inputs(self, seq_len, mm_counts) -> ProcessorInputs:
        return ProcessorInputs(prompt=[PROMPT_PLACEHOLDER_TOKEN] * seq_len,
                               mm_data=self.get_dummy_mm_data(seq_len, mm_counts))


class T3MultiModalProcessor(BaseMultiModalProcessor[T3ProcessingInfo]):
    """Hands the precomputed prompt embeddings through unchanged."""

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs) -> Mapping[str, MultiModalFieldConfig]:
        return {MODALITY: MultiModalFieldConfig.batched(MODALITY)}

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs) -> Sequence:
        return []

    def apply(self, prompt: Union[str, list[int]], mm_data: MultiModalDataDict,
              hf_processor_mm_kwargs: Mapping[str, object],
              tokenization_kwargs: Optional[Mapping[str, object]] = None,
              return_mm_hashes: bool = False) -> MultiModalInputs:
        embeds = mm_data[MODALITY]
        if isinstance(prompt, str) or len(prompt) != len(embeds):
            raise ValueError("T3 expects one prompt token id per prompt embedding")
        item = MultiModalKwargsItem.from_elems(
            MultiModalBatchedField().build_elems(modality=MODALITY, key=MODALITY, data=[embeds]))
        return MultiModalInputs(
            type="multimodal",
            prompt="",
            prompt_token_ids=prompt,
            mm_kwargs=MultiModalKwargs.from_items([item]),
            mm_hashes=None,
            mm_placeholders={MODALITY: [PlaceholderRange(offset=0, length=len(prompt))]},
        )


class CFGLlamaAttention(LlamaAttention):
    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: [N, 2, dim]
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # [N, 2, heads * head_dim] -> [N, 2 * heads * head_dim]
        q, k = self.rotary_emb(positions, q.flatten(1), k.flatten(1))
        out = self.attn(q, k, v.flatten(1))
        out, _ = self.o_proj(out.reshape(-1, 2, self.q_size))
        return out


class CFGLlamaDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, cache_config=None, quant_config=None, prefix: str = "") -> None:
        super().__init__(config, cache_config, quant_config, prefix)
        attn = self.self_attn
        attn.__class__ = CFGLlamaAttention
        name = f"{prefix}.self_attn.attn"
        # vLLM keeps a registry of attention layers by name and refuses duplicates.
        from vllm.config import get_current_vllm_config
        get_current_vllm_config().compilation_config.static_forward_context.pop(name, None)
        attn.attn = Attention(
            2 * attn.num_heads, attn.head_dim, attn.scaling,
            num_kv_heads=2 * attn.num_kv_heads,
            cache_config=cache_config, quant_config=quant_config, prefix=name)


@MULTIMODAL_REGISTRY.register_processor(
    T3MultiModalProcessor, info=T3ProcessingInfo, dummy_inputs=T3DummyInputsBuilder)
class T3VllmModel(nn.Module, VllmModelForTextGeneration, SupportsMultiModal):
    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> Optional[str]:
        return None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.dim = T3Config.n_channels
        # The config advertises 2 * dim so that vLLM sizes its buffers for both
        # halves (already done at this point). The layers need the real width.
        vllm_config.model_config.hf_config.hidden_size = self.dim

        self.tfmr = LlamaModel(vllm_config=vllm_config, prefix=f"{prefix}.tfmr".lstrip("."),
                               layer_type=CFGLlamaDecoderLayer)
        del self.tfmr.embed_tokens  # unused, embeddings are always computed below

        vocab = T3Config.speech_tokens_dict_size
        self.speech_emb = nn.Embedding(vocab, self.dim)
        self.speech_pos_emb = LearnedPositionEmbeddings(T3Config.max_speech_tokens + 4, self.dim)
        self.speech_head = ParallelLMHead(vocab, self.dim, padding_size=1, prefix="speech_head")
        self.logits_processor = LogitsProcessor(vocab)
        self.cfg_scale = float(os.environ.get("CHATTERBOX_CFG_SCALE", "0.5"))
        self._speech_positions: Optional[torch.Tensor] = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        backbone = []
        own = {"speech_emb.weight": self.speech_emb.weight,
               "speech_pos_emb.emb.weight": self.speech_pos_emb.emb.weight}
        for name, weight in weights:
            if name.startswith("tfmr."):
                if not name.startswith("tfmr.embed_tokens"):
                    backbone.append((name.removeprefix("tfmr."), weight))
            elif name in own:
                own[name].data.copy_(weight)
                loaded.add(name)
            elif name == "speech_head.weight":
                self.speech_head.weight_loader(self.speech_head.weight, weight)
                loaded.add(name)
        loaded.update(f"tfmr.{n}" for n in self.tfmr.load_weights(backbone))
        return loaded

    def get_language_model(self) -> nn.Module:
        return self.tfmr

    def get_multimodal_embeddings(self, **kwargs: object) -> Optional[MultiModalEmbeddings]:
        return [batch[0] for batch in kwargs.get(MODALITY, [])]

    def get_input_embeddings(self, input_ids: torch.Tensor,
                             multimodal_embeddings: Optional[MultiModalEmbeddings] = None) -> torch.Tensor:
        pos = self._speech_positions
        if pos is None or len(pos) != len(input_ids):
            raise RuntimeError("Speech positions were not recorded for this step")
        embeds = self.speech_emb(input_ids) + self.speech_pos_emb.emb(pos.clamp(min=0))
        embeds = torch.cat([embeds, embeds], dim=1)
        if multimodal_embeddings:
            # Positions <= 0 belong to the prompt; rows arrive in the same order.
            embeds[pos <= 0] = torch.cat(list(multimodal_embeddings)).to(embeds)
        return embeds

    def forward(self, input_ids: Optional[torch.Tensor], positions: torch.Tensor,
                intermediate_tensors=None, inputs_embeds: Optional[torch.Tensor] = None,
                **kwargs: object) -> torch.Tensor:
        hidden = self.tfmr(input_ids=None, positions=positions, intermediate_tensors=None,
                           inputs_embeds=inputs_embeds.reshape(-1, 2, self.dim))
        return hidden.reshape(-1, 2 * self.dim)

    def compute_logits(self, hidden_states: torch.Tensor, sampling_metadata) -> torch.Tensor:
        cond, uncond = hidden_states.split(self.dim, dim=1)
        cond = self.logits_processor(self.speech_head, cond, sampling_metadata)
        uncond = self.logits_processor(self.speech_head, uncond, sampling_metadata)
        return cond + self.cfg_scale * (cond - uncond)


_original_gather = GPUModelRunner._gather_mm_embeddings


def _gather_mm_embeddings(self, scheduler_output):
    """Called by vLLM right before `get_input_embeddings`, in final batch order."""
    model = self.get_model()
    if isinstance(model, T3VllmModel):
        spans = []
        for req_id in self.input_batch.req_ids:
            req = self.requests[req_id]
            # The last prompt token is BOS at speech position 0.
            start = req.num_computed_tokens - (req.num_prompt_tokens - 1)
            spans.append(torch.arange(start, start + scheduler_output.num_scheduled_tokens[req_id]))
        model._speech_positions = torch.cat(spans).to(self.device, non_blocking=True)
    return _original_gather(self, scheduler_output)


GPUModelRunner._gather_mm_embeddings = _gather_mm_embeddings
