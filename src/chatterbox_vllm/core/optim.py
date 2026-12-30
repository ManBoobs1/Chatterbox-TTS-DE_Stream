"""Flag-gated optimization config + profiler helpers (vLLM-free, CPU-testable).

Risky levers default OFF; warmup defaults ON (it cannot affect quality).
"""
import os
from dataclasses import dataclass
from typing import Mapping, Optional


def _truthy(env: Mapping, name: str) -> bool:
    return env.get(name, "0") not in ("0", "", "false", "False", "no", "NO")


@dataclass
class OptimConfig:
    warmup: bool = True
    t3_cuda_graphs: bool = False
    compile_s3gen: bool = False

    @classmethod
    def from_env(cls, env: Optional[Mapping] = None) -> "OptimConfig":
        e = os.environ if env is None else env
        return cls(
            warmup=not _truthy(e, "CHATTERBOX_SKIP_WARMUP"),
            t3_cuda_graphs=_truthy(e, "CHATTERBOX_T3_CUDA_GRAPHS"),
            compile_s3gen=_truthy(e, "CHATTERBOX_COMPILE_S3GEN"),
        )

    def summary(self, t3_status: str = "", compile_status: str = "") -> str:
        on = lambda b: "on" if b else "off"
        return (
            "optimizations: "
            f"warmup={on(self.warmup)} "
            f"t3_cuda_graphs={on(self.t3_cuda_graphs)}{t3_status} "
            f"compile_s3gen={on(self.compile_s3gen)}{compile_status}"
        )


def budget_breakdown(t_start: float, t_first_token: float,
                     t_first_hop_ready: float, t_first_decode_done: float) -> dict:
    """Split first-chunk latency into the two cost centers (seconds, relative)."""
    return {
        "t_first_token": t_first_token - t_start,
        "t_to_first_hop": t_first_hop_ready - t_start,   # T3 cost center
        "t_first_decode": t_first_decode_done - t_first_hop_ready,  # S3Gen cost center
        "ttfb": t_first_decode_done - t_start,
    }


def waveform_correlation(a, b) -> float:
    """Pearson correlation of two waveforms (truncated to the shorter). Quality gate."""
    import numpy as np
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    if a.std() == 0.0 or b.std() == 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])
