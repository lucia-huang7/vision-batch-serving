"""Aggregate batching experiment runs into the results table, plots and summary.

Reads the raw per-run CSV written by scripts/run_experiments.sh (one row per repeat), averages
the repeats of each configuration and writes:

    reports/batching_results.csv          one row per configuration (24 for the full matrix)
    reports/batching_summary.md           tables and findings
    reports/figures/batching_*.png        throughput, P95, P99 and GPU memory plots

Usage:
    python scripts/summarize_results.py [--runs reports/batching_runs.csv] [--out-dir reports]
"""

import argparse
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SLO_MS = 500.0
KEYS = ["max_batch_size", "max_wait_ms", "concurrency"]
METRICS = [
    "throughput_rps",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "mean_ms",
    "peak_gpu_mem_mb",
    "peak_gpu_device_mem_mb",
    "rejected",
    "errors",
    "requests_ok",
]
# Categorical slots 1-3 of the reference palette; one colour per max batch size.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SLO_COLOR = "#ec4647"


def aggregate(runs):
    runs = runs.copy()
    for column in METRICS:
        if column not in runs:
            runs[column] = float("nan")
        runs[column] = pd.to_numeric(runs[column], errors="coerce")
    grouped = runs.groupby(KEYS, sort=True)
    table = grouped[METRICS].mean()
    table["throughput_std"] = grouped["throughput_rps"].std()
    table["p95_std"] = grouped["p95_ms"].std()
    table["peak_gpu_mem_mb"] = grouped["peak_gpu_mem_mb"].max()
    table["peak_gpu_device_mem_mb"] = grouped["peak_gpu_device_mem_mb"].max()
    table["rejected"] = grouped["rejected"].sum()
    table["errors"] = grouped["errors"].sum()
    table["requests_ok"] = grouped["requests_ok"].sum()
    table["repeats"] = grouped.size()
    table["p95_under_slo"] = table["p95_ms"] < SLO_MS
    table = table.reset_index()
    table["config"] = table.apply(label, axis=1)
    columns = [
        "config",
        *KEYS,
        "repeats",
        "throughput_rps",
        "throughput_std",
        "p50_ms",
        "p95_ms",
        "p95_std",
        "p99_ms",
        "mean_ms",
        "peak_gpu_mem_mb",
        "peak_gpu_device_mem_mb",
        "requests_ok",
        "rejected",
        "errors",
        "p95_under_slo",
    ]
    return table[columns]


def label(row):
    return f"b{int(row['max_batch_size'])}/w{int(row['max_wait_ms'])}ms/c{int(row['concurrency'])}"


def style_axis(axis, title, ylabel):
    axis.set_title(title, color=TEXT, fontsize=11, loc="left")
    axis.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    axis.set_xlabel("Concurrency (closed-loop clients)", color=TEXT_SECONDARY, fontsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def line_plot(table, metric, std, ylabel, title, path, slo=False):
    """Small multiples by wait limit; one line per max batch size over concurrency."""
    waits = sorted(table["max_wait_ms"].unique())
    batches = sorted(table["max_batch_size"].unique())
    concurrencies = sorted(table["concurrency"].unique())
    positions = {c: i for i, c in enumerate(concurrencies)}
    figure, axes = plt.subplots(
        1, len(waits), figsize=(5 * len(waits), 3.8), sharey=True, squeeze=False
    )
    for axis, wait in zip(axes[0], waits):
        subset = table[table["max_wait_ms"] == wait]
        for color, batch in zip(SERIES_COLORS, batches):
            rows = subset[subset["max_batch_size"] == batch].sort_values("concurrency")
            if rows.empty:
                continue
            x = [positions[c] for c in rows["concurrency"]]
            axis.errorbar(
                x,
                rows[metric],
                yerr=rows[std] if std else None,
                color=color,
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.5,
                capsize=3,
                label=f"max batch {batch}",
            )
        if slo:
            axis.axhline(SLO_MS, color=SLO_COLOR, linewidth=1, linestyle="--")
            axis.annotate(
                f"{SLO_MS:.0f} ms target",
                xy=(0, SLO_MS),
                xytext=(2, 4),
                textcoords="offset points",
                color=TEXT_SECONDARY,
                fontsize=8,
            )
        axis.set_xticks(range(len(concurrencies)), [str(c) for c in concurrencies])
        style_axis(axis, f"Wait limit {wait} ms", ylabel)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    figure.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def markdown_table(frame, columns, headers, formats):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                cells.append("n/a")
            else:
                cells.append(formats.get(column, "{}").format(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(table, runs, figures, path):
    formats = {
        "max_batch_size": "{:.0f}",
        "max_wait_ms": "{:.0f}",
        "concurrency": "{:.0f}",
        "throughput_rps": "{:.1f}",
        "throughput_std": "{:.1f}",
        "p50_ms": "{:.1f}",
        "p95_ms": "{:.1f}",
        "p99_ms": "{:.1f}",
        "peak_gpu_mem_mb": "{:.0f}",
        "peak_gpu_device_mem_mb": "{:.0f}",
        "rejected": "{:.0f}",
        "repeats": "{:.0f}",
    }
    under = table[table["p95_under_slo"]]
    over = table[~table["p95_under_slo"]]
    best = table.loc[table["throughput_rps"].idxmax()]
    best_slo = under.loc[under["throughput_rps"].idxmax()] if not under.empty else None

    baseline = table[(table["max_batch_size"] == 1)]
    lines = [
        "# Dynamic Batching Results",
        "",
        (
            f"Generated by `scripts/summarize_results.py` on {date.today().isoformat()} from "
            f"{len(runs)} runs ({table['repeats'].min()}-{table['repeats'].max()} repeats per "
            f"configuration, {len(table)} configurations). Each run is a closed-loop load test "
            "(`scripts/load_test.py`) against a freshly started API; numbers are the mean over "
            "repeats, rejections are summed over repeats, and peak GPU memory is the maximum."
        ),
        "",
        "Latency is client-side end-to-end time for successful `/predict` requests.",
        "",
    ]
    if "mode" in runs:
        lines += [f"Server mode: {', '.join(sorted(runs['mode'].astype(str).unique()))}.", ""]
    if "git_sha" in runs:
        shas = ", ".join(f"`{s}`" for s in sorted(runs["git_sha"].astype(str).unique()))
        lines += [f"Commit(s): {shas}.", ""]

    lines += ["## Findings", ""]
    lines.append(
        f"- **Highest throughput:** `{best['config']}` at {best['throughput_rps']:.1f} req/s "
        f"(P95 {best['p95_ms']:.1f} ms, {int(best['rejected'])} rejected)."
    )
    if best_slo is not None:
        lines.append(
            f"- **Highest throughput with P95 below {SLO_MS:.0f} ms:** `{best_slo['config']}` "
            f"at {best_slo['throughput_rps']:.1f} req/s (P95 {best_slo['p95_ms']:.1f} ms)."
        )
    else:
        lines.append(f"- **No configuration keeps P95 below {SLO_MS:.0f} ms.**")
    lines.append(
        f"- **{len(under)} of {len(table)} configurations keep P95 below {SLO_MS:.0f} ms**; "
        f"{len(over)} exceed it"
        + (": " + ", ".join(f"`{c}`" for c in over["config"]) + "." if len(over) else ".")
    )
    for concurrency in sorted(table["concurrency"].unique()):
        rows = table[table["concurrency"] == concurrency]
        base = baseline[baseline["concurrency"] == concurrency]["throughput_rps"].mean()
        top = rows.loc[rows["throughput_rps"].idxmax()]
        if pd.notna(base) and base > 0:
            lines.append(
                f"- At concurrency {concurrency}, the best configuration `{top['config']}` "
                f"reaches {top['throughput_rps']:.1f} req/s, "
                f"{top['throughput_rps'] / base:.2f}x the unbatched (max batch 1) mean of "
                f"{base:.1f} req/s."
            )
    total_rejected = int(table["rejected"].sum())
    total_errors = int(table["errors"].sum())
    lines.append(
        f"- Rejected requests (503) across all runs: {total_rejected}; "
        f"other errors: {total_errors}."
    )

    lines += ["", "## Configurations meeting the P95 target", ""]
    columns = ["config", "throughput_rps", "p95_ms", "p99_ms", "rejected"]
    headers = ["Configuration", "Throughput (req/s)", "P95 (ms)", "P99 (ms)", "Rejected"]
    if under.empty:
        lines.append("None.")
    else:
        lines.append(
            markdown_table(
                under.sort_values("throughput_rps", ascending=False), columns, headers, formats
            )
        )

    lines += ["", "## Plots", ""]
    for caption, figure in figures:
        lines += [f"![{caption}]({figure.relative_to(path.parent).as_posix()})", ""]

    lines += ["## All configurations", ""]
    columns = [
        "max_batch_size",
        "max_wait_ms",
        "concurrency",
        "throughput_rps",
        "throughput_std",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "peak_gpu_mem_mb",
        "peak_gpu_device_mem_mb",
        "rejected",
        "repeats",
    ]
    headers = [
        "Max batch",
        "Wait (ms)",
        "Concurrency",
        "Throughput (req/s)",
        "Std",
        "P50 (ms)",
        "P95 (ms)",
        "P99 (ms)",
        "Peak GPU alloc (MB)",
        "Peak GPU device (MB)",
        "Rejected",
        "Repeats",
    ]
    lines.append(markdown_table(table, columns, headers, formats))
    lines += [
        "",
        (
            "Peak GPU alloc is the `gpu_memory_allocated_bytes` gauge from the API (PyTorch "
            "allocator); peak GPU device is the maximum `nvidia-smi` memory used during the run, "
            "which also includes the CUDA context."
        ),
        "",
    ]
    path.write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, default=Path("reports/batching_runs.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    runs = pd.read_csv(args.runs)
    table = aggregate(runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = args.out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)

    results_path = args.out_dir / "batching_results.csv"
    table.round(3).to_csv(results_path, index=False)

    figures = []
    specs = [
        ("throughput_rps", "throughput_std", "Requests / s", "Throughput", "throughput", False),
        ("p95_ms", "p95_std", "Milliseconds", "P95 latency", "p95_latency", True),
        ("p99_ms", None, "Milliseconds", "P99 latency", "p99_latency", True),
        ("peak_gpu_mem_mb", None, "MB", "Peak GPU memory allocated", "gpu_memory", False),
    ]
    for metric, std, ylabel, title, name, slo in specs:
        if table[metric].notna().any():
            figure = figure_dir / f"batching_{name}.png"
            line_plot(table, metric, std, ylabel, title, figure, slo=slo)
            figures.append((title, figure))

    summary_path = args.out_dir / "batching_summary.md"
    write_summary(table, runs, figures, summary_path)
    print(f"wrote {results_path} ({len(table)} configurations), {summary_path}, ")
    print("      " + ", ".join(str(f) for _, f in figures))
    if len(table) != 24:
        print(f"note: the full matrix has 24 configurations, found {len(table)}")


if __name__ == "__main__":
    main()
