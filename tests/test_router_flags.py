"""End-to-end tests for the router's scheduler flags.

Runs real sutra_router and sutra_remote_worker processes (mock backend) and
checks that each flag changes observable behavior, not only that it parses:
queue policy, batch size, batch spreading across workers, and retry of a
request whose worker dies mid-execution.

Usage: python test_router_flags.py <sutra_router> <sutra_remote_worker>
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

ROUTER = sys.argv[1]
WORKER = sys.argv[2]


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


def request(port, prompt, priority=0, timeout=30):
    message = {"version": 1, "type": "infer",
               "payload": {"prompt": prompt, "max_new_tokens": 8, "priority": priority}}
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


def wait_until(predicate, what, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise RuntimeError("Timed out waiting for " + what)


class Cluster:
    """A router in distributed mode plus mock remote workers."""

    def __init__(self, directory, router_args, workers):
        self.port = free_port()
        self.worker_port = free_port()
        while self.worker_port == self.port:
            self.worker_port = free_port()
        self.log_path = os.path.join(directory, "router-%d.log" % self.port)
        self.log = open(self.log_path, "w")
        self.processes = []
        self.workers = {}
        self.router = subprocess.Popen(
            [ROUTER, "--port", str(self.port), "--backend", "distributed",
             "--worker-port", str(self.worker_port)] + router_args,
            stdout=self.log, stderr=subprocess.STDOUT)
        self.processes.append(self.router)
        wait_until(self._listening, "router startup")
        for worker_id, capacity, delay_ms in workers:
            worker = subprocess.Popen(
                [WORKER, "--port", str(self.worker_port), "--worker-id", str(worker_id),
                 "--backend", "mock", "--capacity", str(capacity),
                 "--mock-delay-ms", str(delay_ms)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.processes.append(worker)
            self.workers[worker_id] = worker
        for worker_id in self.workers:
            wait_until(lambda: "Worker registered: %d " % worker_id in self.text(),
                       "worker %d registration" % worker_id)

    def _listening(self):
        if self.router.poll() is not None:
            raise RuntimeError("Router exited during startup:\n" + self.text())
        for port in (self.port, self.worker_port):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    pass
            except OSError:
                return False
        return True

    def text(self):
        self.log.flush()
        with open(self.log_path, encoding="utf-8", errors="replace") as log:
            return log.read()

    def dispatches(self):
        """(batch_id, worker_id, size) for every dispatched batch."""
        return [(int(b), int(w), int(n)) for b, w, n in re.findall(
            r"Dispatched batch (\d+) to worker (\d+) requests=(\d+)", self.text())]

    def close(self):
        for process in reversed(self.processes):
            stop(process)
        self.log.close()


def run(directory, router_args, workers, body):
    cluster = Cluster(directory, router_args, workers)
    try:
        body(cluster)
    except Exception:
        print(cluster.text())
        raise
    finally:
        cluster.close()


def concurrent_requests(port, prompts):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(lambda p: request(port, p), prompts))


# ---------------------------------------------------------------- parsing --

def test_help_lists_flags():
    out = subprocess.run([ROUTER, "--help"], capture_output=True, text=True, timeout=10)
    assert out.returncode == 0, out
    for flag in ("--queue-policy", "--worker-policy", "--max-batch-size", "--batch-wait-ms",
                 "--aging-ms", "--request-timeout-ms", "--worker-timeout-ms",
                 "--queue-capacity", "--max-attempts", "--no-spread-batches",
                 "--max-clients", "--worker-port", "--worker-bind", "--parallel",
                 "--context-size"):
        assert flag in out.stdout, flag
    print("PASS: --help lists every flag")


def test_invalid_values_rejected():
    cases = [
        (["--queue-policy", "lifo"], "queue-policy"),
        (["--worker-policy", "random"], "worker-policy"),
        (["--max-batch-size", "0"], "max-batch-size"),
        (["--max-batch-size", "four"], "Invalid number"),
        (["--batch-wait-ms", "-1"], "batch-wait-ms"),
        (["--request-timeout-ms", "0"], "request-timeout-ms"),
        (["--max-attempts", "0"], "max-attempts"),
        (["--port", "70000"], "port"),
        (["--max-clients", "0"], "max-clients"),
        (["--max-batch-size"], "Missing value"),
        (["--bogus", "1"], "Unknown argument"),
        (["--parallel", "4"], "require --backend llama"),
        (["--context-size", "2048"], "require --backend llama"),
        (["--parallel", "0"], "parallel"),
    ]
    for args, expected in cases:
        out = subprocess.run([ROUTER, "--port", str(free_port())] + args,
                             capture_output=True, text=True, timeout=10)
        assert out.returncode != 0, (args, out)
        assert expected in out.stderr, (args, out.stderr)
    print("PASS: %d invalid flag values rejected with clear errors" % len(cases))


def test_config_is_logged(directory):
    def body(cluster):
        line = next(l for l in cluster.text().splitlines() if l.startswith("Scheduler config:"))
        for part in ("queue_policy=priority", "worker_policy=least-loaded", "max_batch_size=3",
                     "batch_wait_ms=7", "aging_ms=250", "max_attempts=3", "spread_batches=off"):
            assert part in line, (part, line)
    run(directory, ["--queue-policy", "priority", "--worker-policy", "least-loaded",
                    "--max-batch-size", "3", "--batch-wait-ms", "7", "--aging-ms", "250",
                    "--max-attempts", "3", "--no-spread-batches"],
        [(1, 1, 0)], body)
    print("PASS: effective scheduler configuration is logged")


# --------------------------------------------------------------- behavior --

def priority_order(directory, policy):
    """One busy worker; queue a low then a high priority request. Return finish order."""
    finished = []
    lock = threading.Lock()

    def body(cluster):
        def send(name, priority):
            result = request(cluster.port, name, priority)
            assert result["success"], result
            with lock:
                finished.append(name)

        blocker = threading.Thread(target=send, args=("blocker", 0))
        blocker.start()
        wait_until(lambda: len(cluster.dispatches()) == 1, "blocker dispatch")
        low = threading.Thread(target=send, args=("low", 0))
        low.start()
        time.sleep(0.3)  # low is definitely queued first
        high = threading.Thread(target=send, args=("high", 2))
        high.start()
        for thread in (blocker, low, high):
            thread.join(30)

    run(directory, ["--queue-policy", policy, "--max-batch-size", "1", "--aging-ms", "60000"],
        [(1, 1, 1200)], body)
    return finished


def test_queue_policy(directory):
    assert priority_order(directory, "fifo") == ["blocker", "low", "high"]
    print("PASS: --queue-policy fifo serves the earlier low-priority request first")
    assert priority_order(directory, "priority") == ["blocker", "high", "low"]
    print("PASS: --queue-policy priority lets the later high-priority request overtake")


def test_max_batch_size(directory):
    def body(cluster):
        results = concurrent_requests(cluster.port, ["batch %d" % i for i in range(4)])
        assert all(r["success"] for r in results), results
        sizes = [size for _, _, size in cluster.dispatches()]
        assert sizes == [2, 2], sizes
    # The worker could take 4, the flag caps each batch at 2.
    run(directory, ["--max-batch-size", "2", "--batch-wait-ms", "300"], [(1, 4, 600)], body)
    print("PASS: --max-batch-size 2 caps batches below the worker's capacity of 4")


def test_batch_spreading(directory):
    def spread(cluster):
        results = concurrent_requests(cluster.port, ["spread %d" % i for i in range(4)])
        assert all(r["success"] for r in results), results
        batches = cluster.dispatches()
        assert sorted(size for _, _, size in batches) == [2, 2], batches
        assert {worker for _, worker, _ in batches} == {1, 2}, batches
        assert {r["worker_id"] for r in results} == {1, 2}, results

    def packed(cluster):
        results = concurrent_requests(cluster.port, ["packed %d" % i for i in range(4)])
        assert all(r["success"] for r in results), results
        batches = cluster.dispatches()
        assert [size for _, _, size in batches] == [4], batches

    workers = [(1, 4, 500), (2, 4, 500)]
    run(directory, ["--max-batch-size", "4", "--batch-wait-ms", "300"], workers, spread)
    print("PASS: 4 requests over 2 idle workers are split 2 + 2")
    run(directory, ["--max-batch-size", "4", "--batch-wait-ms", "300", "--no-spread-batches"],
        workers, packed)
    print("PASS: --no-spread-batches gives all 4 to one worker")


def kill_mid_request(directory, attempts):
    outcome = {}

    def body(cluster):
        def send():
            outcome["result"] = request(cluster.port, "survive a crash")

        client = threading.Thread(target=send)
        client.start()
        wait_until(lambda: len(cluster.dispatches()) == 1, "first dispatch")
        victim = cluster.dispatches()[0][1]
        time.sleep(0.3)  # the worker is now inside its 3 s "inference"
        cluster.workers[victim].kill()
        client.join(30)
        outcome["victim"] = victim
        outcome["dispatches"] = cluster.dispatches()

    run(directory, ["--max-attempts", str(attempts), "--max-batch-size", "1"],
        [(1, 1, 3000), (2, 1, 3000)], body)
    return outcome


def test_retry_on_worker_death(directory):
    outcome = kill_mid_request(directory, 2)
    result = outcome["result"]
    assert result["success"], result
    assert result["status"] == "completed", result
    assert result["worker_id"] != outcome["victim"], (result, outcome)
    assert len(outcome["dispatches"]) == 2, outcome
    print("PASS: --max-attempts 2 re-runs a request on the surviving worker after a crash")

    outcome = kill_mid_request(directory, 1)
    result = outcome["result"]
    assert not result["success"], result
    assert result["status"] == "worker_disconnected", result
    assert len(outcome["dispatches"]) == 1, outcome
    print("PASS: --max-attempts 1 reports worker_disconnected without retrying")


def main():
    test_help_lists_flags()
    test_invalid_values_rejected()
    with tempfile.TemporaryDirectory() as directory:
        test_config_is_logged(directory)
        test_queue_policy(directory)
        test_max_batch_size(directory)
        test_batch_spreading(directory)
        test_retry_on_worker_death(directory)
    print("All router flag tests passed")


if __name__ == "__main__":
    main()
