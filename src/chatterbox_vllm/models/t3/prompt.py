"""Builds the complete T3 prompt embedding outside of vLLM.

Layout, identical to the reference implementation (resemble-ai/chatterbox,
models/t3/t3.py, `T3.inference`):

    | 34 voice/emotion | [START] [de] text [STOP] | BOS | BOS |

Both halves needed for classifier-free guidance are returned side by side. In the
unconditional half only the text *token* embedding is zero, its position
embedding stays, exactly as in the reference.
"""
from typing import Sequence

import torch
from torch import nn

from .modules.cond_enc import T3Cond, T3CondEnc
from .modules.learned_pos_emb import LearnedPositionEmbeddings
from .modules.t3_config import PROMPT_PLACEHOLDER_TOKEN, T3Config


class T3PromptEncoder(nn.Module):
    def __init__(self, hp: type[T3Config] = T3Config):
        super().__init__()
        self.hp = hp
        dim = hp.n_channels
        self.cond_enc = T3CondEnc(hp)
        self.text_emb = nn.Embedding(hp.text_tokens_dict_size, dim)
        self.speech_emb = nn.Embedding(hp.speech_tokens_dict_size, dim)
        self.text_pos_emb = LearnedPositionEmbeddings(hp.max_text_tokens + 2, dim)
        self.speech_pos_emb = LearnedPositionEmbeddings(hp.max_speech_tokens + 4, dim)

    def load_t3_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Pick this module's tensors out of a full T3 checkpoint."""
        vocab = weights["text_emb.weight"].shape[0]
        if vocab != self.hp.text_tokens_dict_size:
            raise ValueError(
                f"T3 checkpoint has {vocab} text tokens, expected {self.hp.text_tokens_dict_size}. "
                "Only Chatterbox Multilingual V3 is supported.")
        own = self.state_dict().keys()
        self.load_state_dict({k: v for k, v in weights.items() if k in own})

    @property
    def device(self):
        return self.speech_emb.weight.device

    @torch.inference_mode()
    def encode_voice(self, speaker_emb, prompt_speech_tokens, exaggeration: float = 0.5):
        """Voice conditioning, shape [34, dim]."""
        tokens = torch.atleast_2d(prompt_speech_tokens).to(self.device)
        emb = self.speech_emb(tokens)[0] + self.speech_pos_emb(tokens)
        return self.cond_enc(T3Cond(
            speaker_emb=speaker_emb.to(self.device),
            cond_prompt_speech_tokens=tokens,
            cond_prompt_speech_emb=emb,
            emotion_adv=exaggeration * torch.ones(1, 1, device=self.device),
        ))

    @torch.inference_mode()
    def build(self, voice_emb: torch.Tensor, text_ids: Sequence[int]):
        """Returns (prompt_token_ids, prompt_embeds[len, 2*dim] on the CPU)."""
        ids = torch.as_tensor([self.hp.start_text_token, *text_ids, self.hp.stop_text_token],
                              dtype=torch.long, device=self.device)
        if len(ids) > self.hp.max_text_tokens:
            raise ValueError(f"Text too long: {len(ids)} tokens")
        text_pos = self.text_pos_emb.emb.weight[: len(ids)]
        text = self.text_emb(ids)
        bos = self.speech_emb.weight[self.hp.start_speech_token] + self.speech_pos_emb.emb.weight[0]
        bos = bos.expand(2, -1)  # the reference feeds BOS twice
        voice_emb = voice_emb.to(self.device)

        cond = torch.cat([voice_emb, text + text_pos, bos])
        uncond = torch.cat([voice_emb, text_pos, bos])
        embeds = torch.cat([cond, uncond], dim=1).float().cpu()

        # BOS as real ids: the reference applies the repetition penalty to it, too.
        token_ids = [PROMPT_PLACEHOLDER_TOKEN] * (len(embeds) - 2) + [self.hp.start_speech_token] * 2
        return token_ids, embeds
