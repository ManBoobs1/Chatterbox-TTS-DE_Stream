"""Turns a growing list of speech tokens into audio chunks.

Follows CosyVoice2's token2wav loop: each chunk decodes the whole prefix, takes
the new mel frames and cross-fades 160 ms with the previous chunk.
"""
from typing import Optional

import torch

SAMPLES_PER_TOKEN = 960  # 24 kHz / 25 tokens per second
MEL_OVERLAP = 8  # frames of 480 samples


class S3GenStreamer:
    def __init__(self, s3gen, ref: dict, n_timesteps: int = 10,
                 first_chunk_tokens: int = 12, chunk_tokens: int = 25):
        self.s3gen = s3gen
        self.ref = ref
        self.n_timesteps = n_timesteps
        self.first_chunk_tokens = first_chunk_tokens
        self.chunk_tokens = chunk_tokens
        self.lookahead = s3gen.flow.pre_lookahead_len
        self.mel_ratio = s3gen.flow.token_mel_ratio
        self.overlap = MEL_OVERLAP * 480
        self.window = torch.hamming_window(2 * self.overlap, periodic=False)
        self.offset = 0  # tokens already turned into mel frames
        self._mel = self._source = self._speech = None

    def tokens_needed(self) -> int:
        """Total number of tokens required before the next chunk can be decoded."""
        hop = self.first_chunk_tokens if self.offset == 0 else self.chunk_tokens
        return self.offset + hop + self.lookahead

    @torch.inference_mode()
    def decode(self, tokens: torch.Tensor, final: bool, drop_last_token: bool = False) -> Optional[torch.Tensor]:
        """Decode everything new in `tokens` (the full prefix, 1-D). Returns 1-D audio.

        Uses all tokens present, not just one hop: on a slow GPU chunks grow and
        the number of decodes shrinks, so generation does not fall behind.
        """
        if len(tokens) <= self.lookahead:
            return None
        mel = self.s3gen.flow_inference(
            tokens.unsqueeze(0), ref_dict=self.ref, finalize=final, n_timesteps=self.n_timesteps)
        mel = mel[:, :, self.offset * self.mel_ratio:]
        first = self._mel is None
        if first:
            source = torch.zeros(1, 1, 0, device=mel.device)
        else:
            mel, source = torch.cat([self._mel, mel], dim=2), self._source

        speech, source = self.s3gen.hift_inference(mel, cache_source=source)
        if first:
            fade = self.s3gen.trim_fade  # reduces spill-over from the voice sample
            n = min(len(fade), speech.shape[1])
            speech[:, :n] *= fade[:n]
        else:
            window = self.window.to(speech.device)
            speech[:, : self.overlap] = (speech[:, : self.overlap] * window[: self.overlap]
                                         + self._speech * window[self.overlap:])
        if final:
            if drop_last_token and len(tokens) > self.lookahead + 1:
                # Same as the reference: the token right before the end decodes to noise.
                speech = speech[:, :-SAMPLES_PER_TOKEN]
            n = min(240, speech.shape[1])
            speech[:, speech.shape[1] - n:] *= torch.linspace(1, 0, n, device=speech.device)
        else:
            self._mel = mel[:, :, -MEL_OVERLAP:]
            self._source = source[:, :, -self.overlap:]
            self._speech = speech[:, -self.overlap:]
            speech = speech[:, : -self.overlap]
            self.offset = len(tokens) - self.lookahead
        return speech[0].float().cpu()
