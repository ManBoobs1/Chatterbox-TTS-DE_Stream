import math
from chatterbox_vllm.bench.loadtest import RequestResult, summarize


def _ok(ttfb_s, e2e_s):
    return RequestResult(ttfb=ttfb_s, e2e=e2e_s, ok=True, status=200, n_bytes=1000)


def _fail():
    return RequestResult(ttfb=float("nan"), e2e=float("nan"), ok=False, status=-1, n_bytes=0)


def test_summarize_mixed_success():
    results = [_ok(0.10, 1.0), _ok(0.20, 2.0), _ok(0.30, 3.0), _fail()]
    s = summarize(results, window_s=2.0)
    assert s["requests"] == 4
    assert abs(s["error_rate"] - 0.25) < 1e-9
    assert abs(s["throughput_rps"] - (3 / 2.0)) < 1e-9   # 3 successful / 2s
    assert abs(s["ttfb_p50"] - 200.0) < 1.0              # ms, median of 100/200/300
    assert s["ttfb_p99"] >= s["ttfb_p95"] >= s["ttfb_p50"]
    assert abs(s["e2e_p50"] - 2000.0) < 1.0              # ms


def test_summarize_all_errors():
    s = summarize([_fail(), _fail()], window_s=2.0)
    assert s["requests"] == 2
    assert s["error_rate"] == 1.0
    assert s["throughput_rps"] == 0.0
    assert math.isnan(s["ttfb_p50"])
    assert math.isnan(s["e2e_p99"])


def test_summarize_empty():
    s = summarize([], window_s=1.0)
    assert s["requests"] == 0
    assert math.isnan(s["error_rate"])

import csv as _csv
from chatterbox_vllm.bench.loadtest import write_table


def _row(n):
    return {"concurrency": n, "requests": 10, "ttfb_p50": 700.0, "ttfb_p95": 900.0,
            "ttfb_p99": 950.0, "ttfb_mean": 720.0, "e2e_p50": 3000.0, "e2e_p95": 3500.0,
            "e2e_p99": 3600.0, "throughput_rps": 1.5, "error_rate": 0.0}


def test_write_table_csv_and_md(tmp_path):
    rows = [_row(1), _row(4)]
    prefix = str(tmp_path / "out")
    csv_path, md_path, md = write_table(rows, prefix)
    with open(csv_path) as f:
        reader = list(_csv.DictReader(f))
    assert len(reader) == 2
    assert reader[0]["concurrency"] == "1"
    assert "ttfb_p95" in reader[0]
    assert "ttfb_p50" in md
    assert "| 1 |" in md
    with open(md_path) as f:
        assert f.read() == md


def test_write_table_formats_nan(tmp_path):
    row = _row(1)
    row["ttfb_p50"] = float("nan")
    _, _, md = write_table([row], str(tmp_path / "o"))
    assert "nan" in md

import os
from chatterbox_vllm.bench.loadtest import write_plot


def test_write_plot_produces_png(tmp_path):
    rows = [
        {"concurrency": 1, "ttfb_p50": 700, "ttfb_p95": 800, "ttfb_p99": 850,
         "e2e_p50": 3000, "e2e_p95": 3200, "e2e_p99": 3300, "throughput_rps": 1.4,
         "error_rate": 0.0},
        {"concurrency": 4, "ttfb_p50": 900, "ttfb_p95": 1200, "ttfb_p99": 1400,
         "e2e_p50": 3500, "e2e_p95": 4000, "e2e_p99": 4200, "throughput_rps": 3.1,
         "error_rate": 0.0},
        {"concurrency": 16, "ttfb_p50": 1800, "ttfb_p95": 3000, "ttfb_p99": 3500,
         "e2e_p50": 6000, "e2e_p95": 9000, "e2e_p99": 11000, "throughput_rps": 5.2,
         "error_rate": 0.1},
    ]
    prefix = str(tmp_path / "plot")
    png = write_plot(rows, prefix, meta="test run")
    assert png == prefix + ".png"
    assert os.path.exists(png)
    assert os.path.getsize(png) > 2000
