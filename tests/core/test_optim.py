import numpy as np
from chatterbox_vllm.core.optim import OptimConfig
from chatterbox_vllm.core.optim import budget_breakdown, waveform_correlation


def test_defaults_warmup_on_captures_off():
    c = OptimConfig.from_env(env={})
    assert c.warmup is True
    assert c.t3_cuda_graphs is False
    assert c.compile_s3gen is False


def test_skip_warmup_flag():
    assert OptimConfig.from_env(env={"CHATTERBOX_SKIP_WARMUP": "1"}).warmup is False
    assert OptimConfig.from_env(env={"CHATTERBOX_SKIP_WARMUP": "0"}).warmup is True


def test_capture_flags_enable():
    c = OptimConfig.from_env(env={"CHATTERBOX_T3_CUDA_GRAPHS": "1",
                                  "CHATTERBOX_COMPILE_S3GEN": "1"})
    assert c.t3_cuda_graphs is True
    assert c.compile_s3gen is True


def test_summary_reports_status():
    c = OptimConfig.from_env(env={"CHATTERBOX_T3_CUDA_GRAPHS": "1"})
    s = c.summary(t3_status="(captured)", compile_status="(fallback:eager)")
    assert "warmup=on" in s
    assert "t3_cuda_graphs=on(captured)" in s
    assert "compile_s3gen=off(fallback:eager)" in s


def test_budget_breakdown_splits_cost_centers():
    b = budget_breakdown(t_start=0.0, t_first_token=0.2,
                         t_first_hop_ready=0.58, t_first_decode_done=1.06)
    assert abs(b["t_first_token"] - 0.20) < 1e-9
    assert abs(b["t_to_first_hop"] - 0.58) < 1e-9
    assert abs(b["t_first_decode"] - 0.48) < 1e-9   # decode = done - hop_ready
    assert abs(b["ttfb"] - 1.06) < 1e-9


def test_waveform_correlation_identical_is_one():
    a = np.sin(np.linspace(0, 10, 2000)).astype(np.float32)
    assert waveform_correlation(a, a.copy()) > 0.999


def test_waveform_correlation_truncates_to_min_length():
    a = np.sin(np.linspace(0, 10, 2000)).astype(np.float32)
    b = a[:1500].copy()
    assert waveform_correlation(a, b) > 0.999  # compared over first 1500


def test_waveform_correlation_uncorrelated_is_low():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(2000).astype(np.float32)
    b = rng.standard_normal(2000).astype(np.float32)
    assert waveform_correlation(a, b) < 0.2
