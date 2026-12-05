#!/usr/bin/env python3
"""Combine the runs of one pace_experiment.sh results folder into one table.

Usage: python3 scripts/summarize_results.py results/<run-id>

Reads <run>/summary.json (from load_test.py), <run>/gpu.csv (nvidia-smi
samples) and <run>/disconnects.txt for every run directory, prints a table,
and writes summary.csv (one row per run, every metric and run setting).
"""

import csv
import json
import os
import sys

META_COLUMNS = ["part", "workers", "mode", "capacity", "concurrency", "rate_rps",
                "batch_wait_ms", "queue_policy", "worker_policy", "workers_per_gpu",
                "device", "gpu_layers", "max_attempts", "repeat", "startup_s"]


def gpu_stats(path):
    """Mean utilization and peak memory per GPU over the load test."""
    utilization, memory = {}, {}
    if not os.path.exists(path):
        return utilization, memory
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                index = row[1].strip()
                util = float(row[2])
                used = float(row[4])
            except ValueError:
                continue
            utilization.setdefault(index, []).append(util)
            memory[index] = max(memory.get(index, 0.0), used)
    return {k: sum(v) / len(v) for k, v in utilization.items() if v}, memory


def worker_busy(run_dir, summary):
    """Share of wall time the workers spent generating (sum of per-request
    inference time / workers / elapsed). Low values mean workers wait on the
    network or the scheduler between requests."""
    path = os.path.join(run_dir, "requests.csv")
    workers = summary.get("meta", {}).get("workers")
    if not os.path.exists(path) or not workers or not summary.get("elapsed_s"):
        return ""
    busy = 0.0
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("ok") == "True" and row.get("inference_time_ms"):
                busy += float(row["inference_time_ms"])
    if summary.get("meta", {}).get("mode") in ("static", "continuous"):
        return ""  # overlapping sequences: per-request times do not add up
    return round(100.0 * busy / 1000.0 / int(workers) / summary["elapsed_s"], 1)


def number(value, digits=1):
    if value is None or value != value:  # None or NaN
        return ""
    return round(value, digits)


def collect(root):
    rows = []
    for name in sorted(os.listdir(root)):
        summary_path = os.path.join(root, name, "summary.json")
        if not os.path.exists(summary_path):
            continue
        with open(summary_path) as handle:
            summary = json.load(handle)
        meta = summary.get("meta", {})
        utilization, memory = gpu_stats(os.path.join(root, name, "gpu.csv"))
        disconnects = ""
        path = os.path.join(root, name, "disconnects.txt")
        if os.path.exists(path):
            disconnects = open(path).read().strip()
        row = {"run": name}
        for key in META_COLUMNS:
            row[key] = meta.get(key, "")
        row.update({
            "requests": summary["requests"],
            "succeeded": summary["succeeded"],
            "failed": summary["failed"],
            "failures": "; ".join("%s=%d" % kv for kv in sorted(summary["failures"].items())),
            "req_per_s": number(summary["throughput_rps"], 2),
            "tokens_per_s": number(summary["throughput_tokens_per_s"]),
            "generated_tokens": summary["generated_tokens"],
            "latency_mean_ms": number(summary["latency_ms"]["mean"], 0),
            "latency_p50_ms": number(summary["latency_ms"]["p50"], 0),
            "latency_p95_ms": number(summary["latency_ms"]["p95"], 0),
            "latency_p99_ms": number(summary["latency_ms"]["p99"], 0),
            "ttft_p50_ms": number(summary["ttft_ms"]["p50"], 0),
            "ttft_p95_ms": number(summary["ttft_ms"]["p95"], 0),
            "queue_mean_ms": number(summary["queue_ms"]["mean"], 0),
            "queue_p95_ms": number(summary["queue_ms"]["p95"], 0),
            "per_worker": " ".join("%s:%d" % kv for kv in sorted(summary["requests_per_worker"].items())),
            "gpu_util_mean_pct": " ".join("gpu%s:%.0f" % kv for kv in sorted(utilization.items())),
            "gpu_mem_peak_mib": " ".join("gpu%s:%.0f" % kv for kv in sorted(memory.items())),
            "worker_disconnects": disconnects,
            "worker_busy_pct": worker_busy(os.path.join(root, name), summary),
        })
        for priority, values in sorted(summary.get("latency_by_priority", {}).items()):
            row["p95_ms_priority_%s" % priority] = number(values["p95_ms"], 0)
        for length, values in sorted(summary.get("latency_by_max_new_tokens", {}).items(),
                                     key=lambda kv: int(kv[0])):
            if len(summary.get("latency_by_max_new_tokens", {})) > 1:
                row["p95_ms_len%s" % length] = number(values["p95_ms"], 0)
        rows.append(row)
    return rows


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    rows = collect(root)
    if not rows:
        print("No run summaries found under " + root)
        return 1

    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(os.path.join(root, "summary.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Compact console view; summary.csv has every column.
    shown = ["run", "succeeded", "failed", "req_per_s", "tokens_per_s", "latency_p50_ms",
             "latency_p95_ms", "ttft_p50_ms", "per_worker", "worker_busy_pct", "gpu_util_mean_pct"]
    widths = {f: max(len(f), *(len(str(r.get(f, ""))) for r in rows)) for f in shown}
    print("  ".join(f.ljust(widths[f]) for f in shown))
    for row in rows:
        print("  ".join(str(row.get(f, "")).ljust(widths[f]) for f in shown))
    print("\nAll columns: " + os.path.join(root, "summary.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
