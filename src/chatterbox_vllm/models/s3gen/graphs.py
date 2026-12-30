"""CUDA graphs for the flow matching decoder.

One solver step launches well over a thousand tiny GPU operations. Launching them
from Python takes far longer than computing them, above all under WSL2. A CUDA graph
records them once and replays them with a single call. Graphs have a fixed length,
so inputs are padded to the next bucket. The decoder is causal and masks its
attention, hence padding on the right does not change the result.
"""
import logging
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)
# Mel frames (50 per second), voice sample included. Longer inputs run without graphs.
BUCKETS = (*range(192, 1024, 64), *range(1024, 1537, 128))


class _Bucket:
    """The whole solver for one length, on fixed input tensors."""

    def __init__(self, decoder, length: int, n_timesteps: int, like: torch.Tensor):
        self.decoder = decoder
        self.length = length
        self.mu, self.cond = like.new_zeros(1, 80, length), like.new_zeros(1, 80, length)
        self.mask, self.spks = like.new_zeros(1, 1, length), like.new_zeros(1, 80)
        self.noise = decoder.rand_noise[:, :, :length].to(like)
        self.t_span = decoder.time_steps(n_timesteps, like)
        self.graph = self.out = None

    def solve(self) -> torch.Tensor:
        return self.decoder.solve_euler(self.noise, t_span=self.t_span, mu=self.mu, mask=self.mask,
                                        spks=self.spks, cond=self.cond)

    def record(self, pool) -> None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            out = self.solve()
        self.graph, self.out = graph, out

    def __call__(self, mu, spks, cond) -> torch.Tensor:
        n = mu.shape[2]
        for target, value in ((self.mu, mu), (self.cond, cond)):
            target.zero_()
            target[:, :, :n] = value
        self.mask.zero_()
        self.mask[:, :, :n] = 1
        self.spks.copy_(spks)
        if self.graph is None:
            return self.solve()[:, :, :n]
        self.graph.replay()
        return self.out[:, :, :n].clone()  # the next replay overwrites it


class SolverGraphs:
    def __init__(self, decoder, n_timesteps: int, like: torch.Tensor, buckets=BUCKETS):
        self.n_timesteps = n_timesteps
        self.buckets = [_Bucket(decoder, n, n_timesteps, like) for n in sorted(buckets)]

    @torch.inference_mode()
    def record(self) -> None:
        started = time.perf_counter()
        pool = torch.cuda.graph_pool_handle()
        self.buckets[-1].solve()  # libraries initialise themselves on first use
        for bucket in reversed(self.buckets):  # largest first, the others reuse its memory
            bucket.record(pool)
        torch.cuda.synchronize()
        logger.info("Recorded %d S3Gen graphs in %.1f s", len(self.buckets), time.perf_counter() - started)

    def __call__(self, mu, spks, cond, n_timesteps: int) -> Optional[torch.Tensor]:
        if n_timesteps != self.n_timesteps:
            return None
        for bucket in self.buckets:
            if bucket.length >= mu.shape[2]:
                return bucket(mu, spks, cond)
        return None


@torch.inference_mode()
def enable_graphs(s3gen, n_timesteps: int) -> None:
    """Falls back to normal execution if recording fails."""
    decoder = s3gen.flow.decoder
    try:
        graphs = SolverGraphs(decoder, n_timesteps, next(decoder.estimator.parameters()))
        graphs.record()
        decoder.graphs = graphs
    except Exception:
        logger.exception("S3Gen graphs failed, continuing without them")
        torch.cuda.empty_cache()
