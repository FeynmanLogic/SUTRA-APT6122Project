#!/usr/bin/env python3
"""Draw the report charts from one pace_experiment.sh results folder.

Usage: python3 scripts/plot_results.py results/<run-id>
Needs matplotlib (pip install --user matplotlib). Writes PNGs to
results/<run-id>/charts/. Every chart is regenerated from the run summaries,
and results/<run-id>/summary.csv is the table behind them.

Repeated runs (REPEATS > 1) are drawn as their mean, with a bar from the
lowest to the highest repetition.
"""

import json
import os
import statistics
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is not installed: pip install --user matplotlib "
             "(or copy the results folder to your laptop and run this there)")

# Categorical slots in fixed order; a batch mode keeps its color on every chart.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#8c8c8c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MODE_STYLE = {
    "sequential": (BLUE, "o", "Sequential (baseline)"),
    "static": (ORANGE, "s", "Static batching"),
    "continuous": (AQUA, "^", "Continuous batching"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": TEXT, "figure.dpi": 150,
})


def load(root):
    runs = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "summary.json")
        if os.path.exists(path):
            with open(path) as handle:
                summary = json.load(handle)
            summary["run"] = name
            runs.append(summary)
    return runs


def meta(run, key, cast=str):
    value = run.get("meta", {}).get(key)
    return cast(value) if value not in (None, "") else None


def metric(run, name):
    return {
        "tokens_per_s": run["throughput_tokens_per_s"],
        "req_per_s": run["throughput_rps"],
        "p50": run["latency_ms"]["p50"] / 1000.0,
        "p95": run["latency_ms"]["p95"] / 1000.0,
        "ttft_p50": run["ttft_ms"]["p50"],
    }[name]


def grouped(runs, key_fn, value):
    """{key: (mean, low, high)} over repetitions."""
    buckets = {}
    for run in runs:
        buckets.setdefault(key_fn(run), []).append(metric(run, value))
    return {k: (statistics.fmean(v), min(v), max(v)) for k, v in buckets.items()}


def finish(ax, fig, root, name, title, subtitle, xlabel, ylabel):
    ax.set_title(title, loc="left", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_2, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.12)  # headroom for value labels
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) >= 2:  # legend below the plot, never on the data
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=min(len(handles), 3))
    fig.tight_layout()
    path = os.path.join(root, "charts", name)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("  wrote " + path)


def mode_lines(ax, series, label_last=True):
    """series: {mode: {x: (mean, low, high)}}; one 2px line per mode."""
    ends = []
    for mode, points in series.items():
        if not points:
            continue
        color, marker, label = MODE_STYLE[mode]
        xs = sorted(points)
        means = [points[x][0] for x in xs]
        lows = [points[x][0] - points[x][1] for x in xs]
        highs = [points[x][2] - points[x][0] for x in xs]
        ax.errorbar(xs, means, yerr=[lows, highs], color=color, marker=marker,
                    markersize=7, linewidth=2, capsize=3, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.margins(x=0.18)  # room for the end labels
        ends.append((means[-1], xs[-1], label.split(" (")[0], max(points[x][2] for x in xs)))
    if not label_last or not ends:
        return
    # Direct labels at the line ends, in text ink, nudged apart vertically
    # when two lines finish close together (the y-axis spans 0..top*1.12 over
    # roughly 210 points of a 4.5-inch chart).
    top = max(end[3] for end in ends) * 1.12 or 1.0
    min_gap = 12.0 * top / 210.0
    ends.sort()
    placed = []
    for y, x, text, _ in ends:
        target = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(target)
        offset = (target - y) * 210.0 / top
        ax.annotate(text, (x, y), xytext=(6, offset), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)


def chart_batching(root, runs):
    batch = [r for r in runs if meta(r, "part") == "batching"]
    if not batch:
        return
    for value, name, title, ylabel in [
            ("tokens_per_s", "batching_throughput.png",
             "Throughput by batch size and batching mode", "Generated tokens per second"),
            ("p95", "batching_latency_p95.png",
             "Tail latency by batch size and batching mode", "p95 client latency (s)")]:
        series = {}
        for mode in MODE_STYLE:
            subset = [r for r in batch if meta(r, "mode") == mode]
            series[mode] = grouped(subset, lambda r: meta(r, "capacity", int), value)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        mode_lines(ax, series)
        ax.set_xscale("log", base=2)
        ticks = sorted({x for s in series.values() for x in s})
        ax.set_xticks(ticks, [str(t) for t in ticks])
        finish(ax, fig, root, name, title,
               "1 worker, %s clients, %s new tokens; sequential runs a batch one request at a time"
               % (batch[0]["concurrency"], batch[0]["max_new_tokens"]),
               "Batch size (requests per worker)", ylabel)


def chart_batch_wait(root, runs):
    wait = [r for r in runs if meta(r, "part") == "batch_wait"]
    if not wait:
        return
    points = grouped(wait, lambda r: meta(r, "batch_wait_ms", int), "p95")
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = sorted(points)
    ax.bar([str(x) for x in xs], [points[x][0] for x in xs], width=0.5, color=ORANGE)
    for i, x in enumerate(xs):
        ax.annotate("%.2f s" % points[x][0], (i, points[x][0]), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=TEXT, fontsize=9)
    finish(ax, fig, root, "batch_wait.png", "Effect of the batch collection window",
           "Static batching, batch size 4, 1 worker", "Batch wait (ms)", "p95 client latency (s)")


def chart_distribution(root, runs):
    dist = [r for r in runs if meta(r, "part") == "distribution"
            and meta(r, "worker_policy") == "round-robin" and meta(r, "workers_per_gpu", int) == 1]
    if not dist:
        return
    configs = []
    for r in dist:
        key = (meta(r, "mode"), meta(r, "capacity", int))
        if key not in configs:
            configs.append(key)
    order = {"sequential": 0, "static": 1, "continuous": 2}
    configs.sort(key=lambda k: (order[k[0]], k[1]))
    one = grouped([r for r in dist if meta(r, "workers", int) == 1],
                  lambda r: (meta(r, "mode"), meta(r, "capacity", int)), "tokens_per_s")
    two = grouped([r for r in dist if meta(r, "workers", int) == 2],
                  lambda r: (meta(r, "mode"), meta(r, "capacity", int)), "tokens_per_s")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.36
    for i, key in enumerate(configs):
        for offset, data, color, label in [(-width / 2 - 0.01, one, GRAY, "1 GPU worker"),
                                           (width / 2 + 0.01, two, BLUE, "2 GPU workers")]:
            if key in data:
                mean, low, high = data[key]
                ax.bar(i + offset, mean, width, color=color, label=label if i == 0 else None,
                       yerr=[[mean - low], [high - mean]], capsize=3, error_kw={"elinewidth": 1})
        if key in one and key in two and one[key][0] > 0:
            ax.annotate("%.2fx" % (two[key][0] / one[key][0]), (i + width / 2, two[key][2]),
                        xytext=(0, 4), textcoords="offset points", ha="center",
                        color=TEXT, fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(configs)), ["%s\nbatch %d" % k for k in configs])
    finish(ax, fig, root, "distribution_scaling.png", "Throughput with one vs two GPU workers",
           "Labels: 2-worker throughput as a multiple of 1-worker; round-robin worker selection",
           "", "Generated tokens per second")


def chart_concurrency(root, runs):
    conc = [r for r in runs if meta(r, "part") == "concurrency"]
    if not conc:
        return
    for value, name, title, ylabel in [
            ("tokens_per_s", "concurrency_throughput.png",
             "Throughput as client concurrency grows", "Generated tokens per second"),
            ("p95", "concurrency_latency_p95.png",
             "Tail latency as client concurrency grows", "p95 client latency (s)")]:
        series = {mode: grouped([r for r in conc if meta(r, "mode") == mode],
                                lambda r: meta(r, "concurrency", int), value)
                  for mode in ("sequential", "continuous")}
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        mode_lines(ax, series)
        ax.set_xscale("log", base=2)
        ticks = sorted({x for s in series.values() for x in s})
        ax.set_xticks(ticks, [str(t) for t in ticks])
        finish(ax, fig, root, name, title,
               "1 worker; sequential batch size 1 vs continuous batching with 8 slots",
               "Concurrent clients", ylabel)


def chart_rate(root, runs):
    rate = [r for r in runs if meta(r, "part") == "rate"]
    if not rate:
        return
    rate.sort(key=lambda r: meta(r, "rate_rps", float))
    offered = [meta(r, "rate_rps", float) for r in rate]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    achieved = [r["throughput_rps"] for r in rate]
    ax.plot(offered, offered, color=GRAY, linewidth=1, linestyle="--", label="Offered load")
    ax.plot(offered, achieved, color=AQUA, marker="^", markersize=7, linewidth=2,
            markeredgecolor="white", label="Served")
    finish(ax, fig, root, "rate_throughput.png", "Served vs offered load",
           "Open-loop Poisson arrivals, 2 workers, continuous batching (8 slots each)",
           "Offered load (requests/s)", "Served (requests/s)")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for value, color, marker, label in [("p50", GRAY, "o", "p50"), ("p95", AQUA, "^", "p95")]:
        ys = [metric(r, value) for r in rate]
        ax.plot(offered, ys, color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", label=label)
        ax.annotate(label, (offered[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    finish(ax, fig, root, "rate_latency.png", "Client latency vs offered load",
           "Open-loop Poisson arrivals, 2 workers, continuous batching (8 slots each)",
           "Offered load (requests/s)", "Client latency (s)")


def chart_policy(root, runs):
    policy = {meta(r, "queue_policy"): r for r in runs if meta(r, "part") == "policy"}
    if not {"fifo", "priority"} <= set(policy):
        return
    priorities = sorted(policy["fifo"]["latency_by_priority"], key=int)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    width = 0.36
    for j, (name, color, label) in enumerate([("fifo", GRAY, "FIFO"),
                                              ("priority", BLUE, "Priority + aging")]):
        values = [policy[name]["latency_by_priority"][p]["p95_ms"] / 1000.0 for p in priorities]
        xs = [i + (j - 0.5) * (width + 0.02) for i in range(len(priorities))]
        ax.bar(xs, values, width, color=color, label=label)
        for x, v in zip(xs, values):
            ax.annotate("%.1f s" % v, (x, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(priorities)), ["Priority %s" % p for p in priorities])
    finish(ax, fig, root, "policy_priority_latency.png", "p95 latency per priority: FIFO vs priority scheduling",
           "Saturated sequential worker, 1 in 4 requests at priority 2, mixed 32/128/512-token outputs",
           "", "p95 client latency (s)")


def chart_cuda(root, runs):
    cuda = {meta(r, "device"): r for r in runs if meta(r, "part") == "cuda"}
    if not {"cpu", "gpu"} <= set(cuda):
        return
    fig, ax = plt.subplots(figsize=(5.5, 4))
    values = [cuda["cpu"]["throughput_tokens_per_s"], cuda["gpu"]["throughput_tokens_per_s"]]
    ax.bar(["CPU", "GPU (CUDA)"], values, width=0.5, color=[GRAY, BLUE])
    for i, v in enumerate(values):
        ax.annotate("%.0f tok/s" % v, (i, v), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=9)
    finish(ax, fig, root, "cuda_vs_cpu.png",
           "CPU vs CUDA throughput (CUDA = %.1fx CPU)" % (values[1] / values[0] if values[0] else float("nan")),
           "1 worker, 1 client, one request at a time; CPU = 8 allocated cores, AVX2 build",
           "", "Generated tokens per second")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    runs = load(root)
    if not runs:
        print("No run summaries under " + root)
        return 1
    os.makedirs(os.path.join(root, "charts"), exist_ok=True)
    for chart in (chart_cuda, chart_batching, chart_batch_wait, chart_distribution,
                  chart_concurrency, chart_rate, chart_policy):
        chart(root, runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
