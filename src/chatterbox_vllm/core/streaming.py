"""Streaming S3Gen decode: turn a growing speech-token prefix into audio chunks.

Port of CosyVoice2's token2wav streaming loop adapted to Chatterbox's S3Gen API
(finalize-based lookahead + HiFi-GAN cache_source + overlap fade). vllm-free so
the chunk/cache bookkeeping is unit-testable on CPU.
"""
import numpy as np
import torch


def fade_in_out(fade_in: torch.Tensor, fade_out: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Cross-fade the start of `fade_in` with the tail of `fade_out` over `window` (len 2*overlap)."""
    overlap = window.shape[0] // 2
    fade_in = fade_in.clone()
    fade_in[..., :overlap] = (
        fade_in[..., :overlap] * window[:overlap]
        + fade_out[..., -overlap:] * window[overlap:]
    )
    return fade_in


class S3GenStreamer:
    """Per-request streaming decoder. Call push(all_tokens, finalize) repeatedly.

    `all_tokens` is the full generated speech-token prefix so far (1D LongTensor).
    Returns a waveform chunk [1, T] (cpu) when a hop's worth of new audio is ready,
    else None. The final call (finalize=True) flushes the tail.
    """

    def __init__(self, s3gen, s3gen_ref, n_timesteps: int = 10,
                 token_hop_len: int = 25, first_hop_len: int = None,
                 mel_cache_len: int = 8, source_cache_len: int = 8 * 480):
        self.s3gen = s3gen
        self.ref = s3gen_ref
        self.n_timesteps = n_timesteps
        self.token_hop_len = token_hop_len
        # Smaller first hop => first audio chunk emitted sooner (lower TTFB) with
        # no steady-state quality change. Defaults to token_hop_len.
        self.first_hop_len = first_hop_len if first_hop_len is not None else token_hop_len
        self.token_mel_ratio = s3gen.flow.token_mel_ratio
        self.pre_lookahead_len = s3gen.flow.pre_lookahead_len
        self.mel_cache_len = mel_cache_len
        self.source_cache_len = source_cache_len
        self.speech_window = torch.from_numpy(np.hamming(2 * source_cache_len)).float()
        self.token_offset = 0
        self.hift_cache = None  # {'mel','source','speech'}

    def _hop(self) -> int:
        return self.first_hop_len if self.token_offset == 0 else self.token_hop_len

    def next_need(self) -> int:
        """Tokens beyond token_offset required before the next chunk can be emitted."""
        return self._hop() + self.pre_lookahead_len

    def push(self, all_tokens: torch.Tensor, finalize: bool):
        n = int(all_tokens.shape[0])
        hop = self._hop()
        need = hop + self.pre_lookahead_len
        if not finalize and (n - self.token_offset) < need:
            return None

        if finalize:
            tok = all_tokens.unsqueeze(0)
        else:
            tok = all_tokens[: self.token_offset + need].unsqueeze(0)

        mel = self.s3gen.flow_inference(
            speech_tokens=tok, ref_dict=self.ref, finalize=finalize, n_timesteps=self.n_timesteps)
        if isinstance(mel, tuple):
            mel = mel[0]
        mel = mel[:, :, self.token_offset * self.token_mel_ratio:]

        if self.hift_cache is not None:
            mel = torch.cat([self.hift_cache["mel"], mel], dim=2)
            cache_source = self.hift_cache["source"]
        else:
            cache_source = torch.zeros(1, 1, 0, device=mel.device)

        speech, source = self.s3gen.hift_inference(speech_feat=mel, cache_source=cache_source)

        if self.hift_cache is not None:
            speech = fade_in_out(speech, self.hift_cache["speech"], self.speech_window.to(speech.device))

        if not finalize:
            self.hift_cache = {
                "mel": mel[:, :, -self.mel_cache_len:],
                "source": source[:, :, -self.source_cache_len:],
                "speech": speech[:, -self.source_cache_len:],
            }
            speech = speech[:, : -self.source_cache_len]
            self.token_offset += hop

        return speech.cpu()
