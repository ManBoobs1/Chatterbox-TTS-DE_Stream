"""Chunk bookkeeping, with a fake S3Gen whose audio encodes the token index."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from chatterbox_vllm.core.streaming import SAMPLES_PER_TOKEN, S3GenStreamer  # noqa: E402


class FakeS3Gen:
    flow = SimpleNamespace(pre_lookahead_len=3, token_mel_ratio=2)
    trim_fade = torch.ones(960)

    def __init__(self):
        self.decoded = []

    def flow_inference(self, tokens, ref_dict, finalize, n_timesteps):
        self.decoded.append(tokens.shape[1])
        if not finalize:
            tokens = tokens[:, :-3]
        return tokens.repeat_interleave(2, dim=1)[None].float()

    def hift_inference(self, mel, cache_source):
        wav = mel[0].repeat_interleave(480, dim=1)
        return wav, wav[None]


def feed(total, step, first=12, hop=25, drop=False):
    s3gen = FakeS3Gen()
    streamer = S3GenStreamer(s3gen, {}, first_chunk_tokens=first, chunk_tokens=hop)
    # The Hamming window does not add up to exactly 1; that is not under test here.
    streamer.window = torch.cat([torch.linspace(0, 1, streamer.overlap), torch.linspace(1, 0, streamer.overlap)])
    chunks = []
    for n in range(step, total, step):
        if n >= streamer.tokens_needed():
            chunks.append(streamer.decode(torch.arange(1, n + 1), False))
    chunks.append(streamer.decode(torch.arange(1, total + 1), True, drop))
    return s3gen, chunks


@pytest.mark.parametrize("total, step", [(100, 1), (101, 7), (300, 60), (20, 1), (4, 1), (16, 15), (15, 15)])
def test_every_token_is_heard_once_and_in_order(total, step):
    _, chunks = feed(total, step)
    audio = torch.cat([c for c in chunks if c is not None])
    assert len(audio) == total * SAMPLES_PER_TOKEN
    middle = audio[SAMPLES_PER_TOKEN // 2:: SAMPLES_PER_TOKEN]
    assert torch.allclose(middle, torch.arange(1, total + 1).float(), rtol=1e-3)


def test_first_chunk_comes_early():
    s3gen, chunks = feed(100, 1)
    assert s3gen.decoded[0] == 15
    assert len(chunks[0]) == 12 * SAMPLES_PER_TOKEN - 3840


def test_slow_gpu_gets_fewer_larger_chunks():
    s3gen, _ = feed(300, 100)
    assert s3gen.decoded == [100, 200, 300]


def test_drops_noise_of_last_token():
    _, chunks = feed(50, 1, drop=True)
    assert sum(map(len, chunks)) == 49 * SAMPLES_PER_TOKEN


def test_too_few_tokens():
    assert S3GenStreamer(FakeS3Gen(), {}).decode(torch.arange(3), True) is None
