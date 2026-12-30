"""Pure (vLLM-free) helpers for the concurrency/TTFB load test.

Holds the result dataclass, percentile summary, and the table/plot writers so they
are unit-testable on CPU. The async HTTP client lives in
``test_scripts/concurrency_test.py`` and imports from here.
"""
from dataclasses import dataclass

import numpy as np

# Table column order, shared by write_table and the plot.
COLUMNS = [
    "concurrency", "requests",
    "ttfb_p50", "ttfb_p95", "ttfb_p99", "ttfb_mean",
    "e2e_p50", "e2e_p95", "e2e_p99",
    "throughput_rps", "error_rate",
]


@dataclass
class RequestResult:
    ttfb: float       # seconds; NaN on failure
    e2e: float        # seconds; NaN on failure
    ok: bool
    status: int = 0
    n_bytes: int = 0


def _pct(vals, p):
    return float(np.percentile(vals, p)) if vals else float("nan")


def summarize(results, window_s: float) -> dict:
    """Per-level stats. Latency percentiles use SUCCESSFUL requests only (ms);
    errors are counted in error_rate. Throughput = successful / measured window."""
    total = len(results)
    ok = [r for r in results if r.ok]
    n_ok = len(ok)
    ttfb_ms = [r.ttfb * 1000.0 for r in ok]
    e2e_ms = [r.e2e * 1000.0 for r in ok]
    return {
        "requests": total,
        "ttfb_p50": _pct(ttfb_ms, 50),
        "ttfb_p95": _pct(ttfb_ms, 95),
        "ttfb_p99": _pct(ttfb_ms, 99),
        "ttfb_mean": float(np.mean(ttfb_ms)) if ttfb_ms else float("nan"),
        "e2e_p50": _pct(e2e_ms, 50),
        "e2e_p95": _pct(e2e_ms, 95),
        "e2e_p99": _pct(e2e_ms, 99),
        "throughput_rps": (n_ok / window_s) if window_s > 0 else float("nan"),
        "error_rate": ((total - n_ok) / total) if total else float("nan"),
    }


def _fmt(v):
    if isinstance(v, float):
        return "nan" if v != v else f"{v:.1f}"
    return str(v)


def write_table(rows, prefix: str):
    """Write <prefix>.csv and <prefix>.md; return (csv_path, md_path, md_text)."""
    import csv
    csv_path = f"{prefix}.csv"
    md_path = f"{prefix}.md"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in COLUMNS})
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join(["---"] * len(COLUMNS)) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k)) for k in COLUMNS) + " |")
    md = "\n".join(lines) + "\n"
    with open(md_path, "w") as f:
        f.write(md)
    return csv_path, md_path, md


def write_plot(rows, prefix: str, meta: str = None):
    """Write a 2x2 PNG (<prefix>.png) of the headline curves. Returns the path, or
    None if matplotlib is unavailable (the table is still the source of truth)."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[warn] matplotlib unavailable, skipping PNG: {e}")
        return None

    x = [r["concurrency"] for r in rows]

    def _axis(ax, title, ylabel):
        ax.set_title(title)
        ax.set_xlabel("concurrency (in-flight requests)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x])
        ax.grid(True, alpha=0.3)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0][0]
    for key, lbl in [("ttfb_p50", "p50"), ("ttfb_p95", "p95"), ("ttfb_p99", "p99")]:
        ax.plot(x, [r[key] for r in rows], marker="o", label=lbl)
    _axis(ax, "TTFB vs concurrency", "TTFB (ms)")
    ax.legend()

    ax = axes[0][1]
    ax.plot(x, [r["throughput_rps"] for r in rows], marker="o", color="green")
    _axis(ax, "Throughput vs concurrency", "req/s")

    ax = axes[1][0]
    for key, lbl in [("e2e_p50", "p50"), ("e2e_p95", "p95"), ("e2e_p99", "p99")]:
        ax.plot(x, [r[key] for r in rows], marker="o", label=lbl)
    _axis(ax, "End-to-end latency vs concurrency", "E2E (ms)")
    ax.legend()

    ax = axes[1][1]
    ax.plot(x, [r["error_rate"] * 100 for r in rows], marker="o", color="red")
    _axis(ax, "Error rate vs concurrency", "error %")
    ax.set_ylim(-5, 105)

    if meta:
        fig.suptitle(meta, fontsize=10)
    fig.tight_layout()
    png = f"{prefix}.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    return png
