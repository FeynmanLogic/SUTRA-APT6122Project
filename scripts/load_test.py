#!/usr/bin/env python3
"""Service-level load test for a running sutra_router.

Sends requests through the full TCP -> scheduler -> worker path and measures
what a client sees, so the numbers include network, queueing and scheduling
delays (unlike sutra_benchmark, which calls one worker directly).

Two arrival modes:
  closed loop (default): --concurrency clients, each sends its next request
                         as soon as the previous one returns.
  open loop:             --rate R requests/second (Poisson arrivals), with at
                         most --concurrency requests outstanding.

Outputs a one-line summary, and optionally a per-request CSV and a JSON
summary that later runs can be compared against.

Example:
  python3 scripts/load_test.py --port 8080 --requests 200 --concurrency 16 \
      --max-new-tokens 64 --label static-c4 \
      --csv results/static-c4.csv --json results/static-c4.json
"""

import argparse
import csv
import hashlib
import json
import os
import random
import socket
import statistics
import struct
import sys
import threading
import time

PROMPTS = [
    "Explain distributed computing briefly.",
    "What is the capital of France?",
    "Summarize the benefits of unit testing in two sentences.",
    "Write a short poem about the ocean.",
    "List three uses of graphics processing units.",
    "Describe how a hash table works.",
    "What causes the seasons on Earth?",
    "Give two tips for writing readable code.",
]


def recv_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("connection closed")
        data.extend(chunk)
    return bytes(data)


def send_request(host, port, prompt, tokens, priority, timeout):
    message = {"version": 1, "type": "infer",
               "payload": {"prompt": prompt, "max_new_tokens": tokens, "priority": priority}}
    payload = json.dumps(message).encode()
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(struct.pack("!I", len(payload)) + payload)
        length = struct.unpack("!I", recv_exact(sock, 4))[0]
        return json.loads(recv_exact(sock, length))


def percentile(values, fraction):
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--requests", type=int, default=100, help="measured requests")
    parser.add_argument("--warmup", type=int, default=0, help="unmeasured requests sent first")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="clients (closed loop) or max outstanding (open loop)")
    parser.add_argument("--rate", type=float, default=0.0,
                        help="open-loop arrival rate in requests/second; 0 = closed loop")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--priority-mix", default="0",
                        help="comma-separated priorities to cycle through, e.g. 0,0,2")
    parser.add_argument("--prompt", action="append",
                        help="prompt to use (repeatable); default is a built-in set")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=6122)
    parser.add_argument("--label", default="run", help="name stored in the outputs")
    parser.add_argument("--max-new-tokens-mix",
                        help="comma-separated output limits cycled per request, e.g. 32,128,512 "
                             "(overrides --max-new-tokens)")
    parser.add_argument("--meta", action="append", default=[],
                        help="key=value stored in the summary JSON (repeatable), "
                             "e.g. --meta workers=2 --meta mode=static")
    parser.add_argument("--csv", help="per-request CSV output path")
    parser.add_argument("--json", help="summary JSON output path")
    args = parser.parse_args()

    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be positive")
    prompts = args.prompt or PROMPTS
    priorities = [int(p) for p in args.priority_mix.split(",")]
    token_mix = ([int(t) for t in args.max_new_tokens_mix.split(",")]
                 if args.max_new_tokens_mix else [args.max_new_tokens])
    meta = {}
    for item in args.meta:
        key, _, value = item.partition("=")
        meta[key] = value
    rng = random.Random(args.seed)

    # Warm-up: load caches/graphs without polluting the measurements.
    for index in range(args.warmup):
        send_request(args.host, args.port, prompts[index % len(prompts)],
                     token_mix[index % len(token_mix)], 0, args.timeout)

    records = []
    lock = threading.Lock()
    slots = threading.BoundedSemaphore(args.concurrency)
    next_index = [0]

    def run_one(index, scheduled):
        prompt = prompts[index % len(prompts)]
        priority = priorities[index % len(priorities)]
        tokens = token_mix[index % len(token_mix)]
        sent = time.monotonic()
        record = {"index": index, "priority": priority, "prompt": prompt,
                  "max_new_tokens": tokens,
                  "scheduled_s": scheduled, "sent_s": sent}
        try:
            reply = send_request(args.host, args.port, prompt, tokens,
                                 priority, args.timeout)
            record["ok"] = bool(reply.get("success"))
            record["status"] = reply.get("status", reply.get("error", "error"))
            for key in ("request_id", "worker_id", "queue_time_ms", "inference_time_ms",
                        "latency_ms", "input_tokens", "generated_tokens",
                        "time_to_first_token_ms", "tokens_per_second"):
                record[key] = reply.get(key)
        except Exception as error:  # timeouts, refused connections
            record["ok"] = False
            record["status"] = "client_error: %s" % error
        record["done_s"] = time.monotonic()
        record["client_latency_ms"] = (record["done_s"] - sent) * 1000.0
        with lock:
            records.append(record)

    start = time.monotonic()
    threads = []
    if args.rate > 0:
        # Open loop: Poisson arrivals, independent of completions.
        scheduled = start
        for index in range(args.requests):
            scheduled += rng.expovariate(args.rate)
            delay = scheduled - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            slots.acquire()

            def task(i=index, s=scheduled):
                try:
                    run_one(i, s)
                finally:
                    slots.release()

            thread = threading.Thread(target=task)
            thread.start()
            threads.append(thread)
    else:
        def client():
            while True:
                with lock:
                    index = next_index[0]
                    if index >= args.requests:
                        return
                    next_index[0] += 1
                run_one(index, time.monotonic())

        threads = [threading.Thread(target=client) for _ in range(args.concurrency)]
        for thread in threads:
            thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.monotonic() - start

    ok = [r for r in records if r["ok"]]
    latencies = [r["client_latency_ms"] for r in ok]
    ttft = [r["time_to_first_token_ms"] for r in ok if r.get("time_to_first_token_ms")]
    queue = [r["queue_time_ms"] for r in ok if r.get("queue_time_ms") is not None]
    tokens = sum(r.get("generated_tokens") or 0 for r in ok)
    per_worker = {}
    for r in ok:
        per_worker[str(r.get("worker_id"))] = per_worker.get(str(r.get("worker_id")), 0) + 1
    failures = {}
    for r in records:
        if not r["ok"]:
            failures[r["status"]] = failures.get(r["status"], 0) + 1
    by_priority = {}
    for priority in sorted(set(priorities)):
        values = [r["client_latency_ms"] for r in ok if r["priority"] == priority]
        if values:
            by_priority[str(priority)] = {"count": len(values),
                                          "p50_ms": percentile(values, 0.50),
                                          "p95_ms": percentile(values, 0.95)}

    by_length = {}
    for length in sorted(set(token_mix)):
        values = [r["client_latency_ms"] for r in ok if r["max_new_tokens"] == length]
        if values:
            by_length[str(length)] = {"count": len(values),
                                      "p50_ms": percentile(values, 0.50),
                                      "p95_ms": percentile(values, 0.95)}

    summary = {
        "label": args.label,
        "meta": meta,
        "command": " ".join(sys.argv),
        "seed": args.seed,
        "prompt_set_sha256": hashlib.sha256("\n".join(prompts).encode()).hexdigest(),
        "max_new_tokens_mix": token_mix,
        "requests": args.requests, "succeeded": len(ok), "failed": len(records) - len(ok),
        "failures": failures,
        "mode": "open" if args.rate > 0 else "closed",
        "rate_rps": args.rate, "concurrency": args.concurrency,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_s": elapsed,
        "throughput_rps": len(ok) / elapsed if elapsed > 0 else 0.0,
        "throughput_tokens_per_s": tokens / elapsed if elapsed > 0 else 0.0,
        "generated_tokens": tokens,
        "latency_ms": {"mean": statistics.fmean(latencies) if latencies else float("nan"),
                       "p50": percentile(latencies, 0.50), "p95": percentile(latencies, 0.95),
                       "p99": percentile(latencies, 0.99),
                       "max": max(latencies) if latencies else float("nan")},
        "ttft_ms": {"mean": statistics.fmean(ttft) if ttft else float("nan"),
                    "p50": percentile(ttft, 0.50), "p95": percentile(ttft, 0.95)},
        "queue_ms": {"mean": statistics.fmean(queue) if queue else float("nan"),
                     "p95": percentile(queue, 0.95)},
        "requests_per_worker": per_worker,
        "latency_by_priority": by_priority,
        "latency_by_max_new_tokens": by_length,
    }

    print("[%s] %d/%d ok in %.1f s | %.2f req/s | %.1f tok/s | latency p50 %.0f ms "
          "p95 %.0f ms | TTFT p50 %.0f ms | workers %s%s" % (
              args.label, len(ok), args.requests, elapsed, summary["throughput_rps"],
              summary["throughput_tokens_per_s"], summary["latency_ms"]["p50"],
              summary["latency_ms"]["p95"], summary["ttft_ms"]["p50"],
              json.dumps(per_worker, sort_keys=True),
              (" | failures %s" % json.dumps(failures)) if failures else ""))

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        fields = ["label", "index", "priority", "max_new_tokens", "ok", "status", "request_id", "worker_id",
                  "client_latency_ms", "latency_ms", "queue_time_ms", "inference_time_ms",
                  "time_to_first_token_ms", "input_tokens", "generated_tokens",
                  "tokens_per_second", "sent_s", "done_s"]
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in sorted(records, key=lambda item: item["index"]):
                row = dict(r)
                row["label"] = args.label
                row["sent_s"] = r["sent_s"] - start
                row["done_s"] = r["done_s"] - start
                writer.writerow(row)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as handle:
            json.dump(summary, handle, indent=2)

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
