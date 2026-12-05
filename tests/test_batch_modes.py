"""End-to-end tests for worker batch modes through the router.

Mock part (always runs): sequential, static and continuous workers behind a
distributed router. Continuous mode must let a request that arrives while
others are decoding start immediately; static mode makes it wait for the
running batch.

Real-model part (runs only when a model path is given): the same pipeline with
llama.cpp workers in static and continuous mode, checking real answers.

Usage: python test_batch_modes.py <sutra_router> <sutra_remote_worker> [model.gguf]
"""

import concurrent.futures
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROUTER, WORKER = sys.argv[1], sys.argv[2]
sys.stdout.reconfigure(errors="replace")  # model logs may contain any byte
MODEL = sys.argv[3] if len(sys.argv) > 3 else None


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def recv_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data.extend(chunk)
    return bytes(data)


def request(port, prompt, tokens=8, timeout=120):
    message = {"version": 1, "type": "infer",
               "payload": {"prompt": prompt, "max_new_tokens": tokens}}
    payload = json.dumps(message).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(struct.pack("!I", len(payload)) + payload)
        length = struct.unpack("!I", recv_exact(sock, 4))[0]
        return json.loads(recv_exact(sock, length))


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def wait_until(predicate, what, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise RuntimeError("Timed out waiting for " + what)


class Cluster:
    def __init__(self, directory, router_args, worker_args):
        self.port, self.worker_port = free_port(), free_port()
        while self.worker_port == self.port:
            self.worker_port = free_port()
        self.log_path = os.path.join(directory, "router-%d.log" % self.port)
        self.log = open(self.log_path, "w")
        self.worker_log_path = os.path.join(directory, "worker-%d.log" % self.port)
        self.worker_log = open(self.worker_log_path, "w")
        self.router = subprocess.Popen(
            [ROUTER, "--port", str(self.port), "--backend", "distributed",
             "--worker-port", str(self.worker_port)] + router_args,
            stdout=self.log, stderr=subprocess.STDOUT)
        self.worker = None
        wait_until(lambda: "Worker server listening" in self.text(), "router startup", 10)
        self.worker = subprocess.Popen(
            [WORKER, "--port", str(self.worker_port), "--worker-id", "1"] + worker_args,
            stdout=self.worker_log, stderr=subprocess.STDOUT)
        wait_until(self.registered, "worker registration", 120)

    def registered(self):
        if self.worker.poll() is not None:
            raise RuntimeError("Worker exited:\n" + self.worker_text())
        return "Worker registered: 1 " in self.text()

    def text(self):
        self.log.flush()
        with open(self.log_path, encoding="utf-8", errors="replace") as log:
            return log.read()

    def worker_text(self):
        self.worker_log.flush()
        with open(self.worker_log_path, encoding="utf-8", errors="replace") as log:
            return log.read()

    def close(self):
        for process in (self.worker, self.router):
            if process is not None:
                stop(process)
        self.log.close()
        self.worker_log.close()


def run(directory, router_args, worker_args, body):
    cluster = Cluster(directory, router_args, worker_args)
    try:
        return body(cluster)
    except Exception:
        print(cluster.text())
        print(cluster.worker_text())
        raise
    finally:
        cluster.close()


def staggered(cluster, count, gap):
    """Send 'count' requests 'gap' seconds apart; return per-request latency."""
    latencies = [None] * count

    def send(index):
        start = time.monotonic()
        result = request(cluster.port, "staggered %d" % index)
        assert result["success"], result
        latencies[index] = time.monotonic() - start

    threads = []
    for index in range(count):
        thread = threading.Thread(target=send, args=(index,))
        thread.start()
        threads.append(thread)
        time.sleep(gap)
    for thread in threads:
        thread.join(60)
    return latencies


ROUTER_ARGS = ["--max-batch-size", "4", "--batch-wait-ms", "0"]


def mock_worker(mode):
    return ["--backend", "mock", "--capacity", "4", "--mock-delay-ms", "1000",
            "--batch-mode", mode]


def test_registration_reports_mode(directory):
    def body(cluster):
        line = re.search(r"Worker registered: 1 .*", cluster.text()).group(0)
        assert "capacity=4" in line and "batch_capacity=4" in line, line
        assert "batch_mode=continuous" in line, line
    run(directory, ROUTER_ARGS, mock_worker("continuous"), body)

    def body_static(cluster):
        line = re.search(r"Worker registered: 1 .*", cluster.text()).group(0)
        assert "batch_capacity=1" in line and "batch_mode=static" in line, line
    run(directory, ROUTER_ARGS, mock_worker("static"), body_static)
    print("PASS: workers advertise batch mode and batch capacity")


def test_continuous_admits_late_arrivals(directory):
    # Requests arrive 300 ms apart and each takes 1 s.
    static = run(directory, ROUTER_ARGS, mock_worker("static"),
                 lambda c: staggered(c, 4, 0.3))
    continuous = run(directory, ROUTER_ARGS, mock_worker("continuous"),
                     lambda c: staggered(c, 4, 0.3))
    print("  static latencies:     " + ", ".join("%.2f" % x for x in static))
    print("  continuous latencies: " + ", ".join("%.2f" % x for x in continuous))
    # Static: request 1 waits for request 0's batch to finish (~1.7 s).
    assert static[1] > 1.4, static
    # Continuous: every request starts on arrival (~1.0 s each).
    assert max(continuous) < 1.5, continuous
    print("PASS: continuous mode starts a late request at once; static makes it wait")


def test_static_runs_batch_together(directory):
    def body(cluster):
        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda i: request(cluster.port, "together %d" % i), range(4)))
        elapsed = time.monotonic() - start
        assert all(r["success"] for r in results), results
        sizes = [int(n) for n in re.findall(r"requests=(\d+)", cluster.text())]
        return elapsed, sizes
    elapsed, sizes = run(directory, ["--max-batch-size", "4", "--batch-wait-ms", "200"],
                         mock_worker("static"), body)
    assert sizes == [4], sizes
    assert elapsed < 1.8, elapsed  # 4 overlapping 1 s requests, not 4 s
    print("PASS: static mode runs a 4-request batch together (%.2f s)" % elapsed)


def test_sequential_baseline_unchanged(directory):
    def body(cluster):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda i: request(cluster.port, "seq %d" % i), range(4)))
        assert all(r["success"] for r in results), results
        assert all(r["generated_text"] == "Synthetic response to: seq %d" % i
                   for i, r in enumerate(results)), results
    run(directory, ROUTER_ARGS, mock_worker("sequential"), body)
    print("PASS: sequential mode still serves every request correctly")


def test_real_model(directory):
    questions = [("What is the capital of France? Answer in one word.", "Paris"),
                 ("What is 12 multiplied by 7? Reply with the number only.", "84"),
                 ("How many days are in a week? Reply with the number only.", "7"),
                 ("What color is the sky on a clear day? One word.", "lue")]

    for mode in ("static", "continuous"):
        def body(cluster):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(
                    lambda q: request(cluster.port, q[0], tokens=16),
                    questions * 2))
            for (question, fact), result in zip(questions * 2, results):
                assert result["success"], result
                assert fact in result["generated_text"], (question, result["generated_text"])
            return results
        results = run(directory, ["--max-batch-size", "4", "--batch-wait-ms", "50"],
                      ["--backend", "llama", "--model", MODEL, "--gpu-layers", "0",
                       "--capacity", "4", "--context-size", "1024", "--batch-mode", mode],
                      body)
        print("PASS: real model, %s mode: 8 requests answered correctly (e.g. %r)"
              % (mode, results[0]["generated_text"].strip()))


def main():
    with tempfile.TemporaryDirectory() as directory:
        test_registration_reports_mode(directory)
        test_sequential_baseline_unchanged(directory)
        test_static_runs_batch_together(directory)
        test_continuous_admits_late_arrivals(directory)
        if MODEL:
            test_real_model(directory)
        else:
            print("SKIP: real-model batch modes (no model path given)")
    print("All batch mode tests passed")


if __name__ == "__main__":
    main()
