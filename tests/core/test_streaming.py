import numpy as np
import torch

from chatterbox_vllm.core.streaming import S3GenStreamer, fade_in_out


class FakeFlow:
    token_mel_ratio = 2
    pre_lookahead_len = 3


class FakeS3Gen:
    """Deterministic stand-in: mel = 2 frames per token; hift = 240 samples per mel frame."""
    def __init__(self):
        self.flow = FakeFlow()

    def flow_inference(self, speech_tokens, ref_dict, finalize, n_timesteps):
        t = speech_tokens.shape[1] if speech_tokens.dim() == 2 else speech_tokens.shape[0]
        n_mel = t * self.flow.token_mel_ratio
        mel = torch.arange(n_mel, dtype=torch.float32).repeat(80, 1).unsqueeze(0)  # [1,80,n_mel]
        return mel

    def hift_inference(self, speech_feat, cache_source):
        n_mel = speech_feat.shape[2]
        n_samp = n_mel * 240
        speech = torch.zeros(1, n_samp)
        source = torch.zeros(1, 1, n_samp)
        return speech, source


def test_fade_in_out_blends_overlap():
    win = torch.from_numpy(np.hamming(8)).float()
    a = torch.ones(1, 10)
    b = torch.ones(1, 10) * 2.0
    out = fade_in_out(a.clone(), b, win)
    assert out.shape == a.shape
    assert not torch.allclose(out[..., :4], a[..., :4])
    assert torch.allclose(out[..., 4:], a[..., 4:])


def test_streamer_emits_after_hop_and_advances_offset():
    s = S3GenStreamer(FakeS3Gen(), s3gen_ref={}, token_hop_len=25,
                      mel_cache_len=8, source_cache_len=8 * 240)
    assert s.push(torch.arange(20), finalize=False) is None
    assert s.token_offset == 0
    chunk = s.push(torch.arange(40), finalize=False)
    assert chunk is not None and chunk.shape[0] == 1 and chunk.shape[1] > 0
    assert s.token_offset == 25
    final = s.push(torch.arange(50), finalize=True)
    assert final is not None
    assert s.token_offset == 25


def test_streamer_first_hop_emits_earlier():
    s = S3GenStreamer(FakeS3Gen(), s3gen_ref={}, token_hop_len=25, first_hop_len=12,
                      mel_cache_len=8, source_cache_len=8 * 240)
    # first hop = 12 (+3 lookahead) => emits at 15 tokens, before the 28 a full hop needs
    assert s.next_need() == 15
    assert s.push(torch.arange(14), finalize=False) is None
    assert s.push(torch.arange(15), finalize=False) is not None
    assert s.token_offset == 12
    # subsequent hops use token_hop_len (25): need beyond offset = 25 + 3 lookahead
    assert s.next_need() == 28


def test_streamer_full_reconstruction_length_is_reasonable():
    s = S3GenStreamer(FakeS3Gen(), s3gen_ref={}, token_hop_len=25,
                      mel_cache_len=8, source_cache_len=8 * 240)
    chunks = []
    for n in range(28, 120, 5):
        c = s.push(torch.arange(n), finalize=False)
        if c is not None:
            chunks.append(c)
    chunks.append(s.push(torch.arange(120), finalize=True))
    total = sum(c.shape[1] for c in chunks if c is not None)
    assert 40000 < total < 70000
