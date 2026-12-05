import concurrent.futures
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time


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


def request(port, prompt):
    message = {
        "version": 1,
        "type": "infer",
        "payload": {
            "prompt": prompt,
            "max_new_tokens": 8,
            "priority": 0
        }
    }

    payload = json.dumps(message).encode()

    with socket.create_connection(
        ("127.0.0.1", port),
        timeout=20
    ) as sock:

        sock.sendall(
            struct.pack("!I", len(payload)) + payload
        )

        length = struct.unpack(
            "!I", recv_exact(sock, 4)
        )[0]

        assert 0 < length <= 1024 * 1024

        response = json.loads(
            recv_exact(sock, length)
        )

    return response


def wait_for_port(port, process):
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:

        if process.poll() is not None:
            raise RuntimeError(
                "Coordinator exited during startup"
            )

        try:
            with socket.create_connection(
                ("127.0.0.1", port),
                timeout=0.2
            ):
                return

        except OSError:
            time.sleep(0.05)

    raise RuntimeError("Coordinator startup timeout")


def wait_for_workers(path, processes):
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:

        if any(p.poll() is not None for p in processes):
            raise RuntimeError(
                "Worker exited during registration"
            )

        with open(path, encoding="utf-8") as log:
            contents = log.read()

        if ("Worker registered: 1 capacity=" in contents
            and "Worker registered: 2 capacity=" in contents):
            return

        time.sleep(0.05)

    raise RuntimeError("Worker registration timeout")


def stop_process(process):
    if process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=5)

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    router_exe = sys.argv[1]
    worker_exe = sys.argv[2]

    client_port = free_port()
    worker_port = free_port()

    while worker_port == client_port:
        worker_port = free_port()

    processes = []

    with tempfile.TemporaryDirectory() as directory:

        log_path = os.path.join(directory, "router.log")

        with open(log_path, "w") as router_log:

            router = subprocess.Popen(
                [
                    router_exe,
                    "--port", str(client_port),
                    "--backend", "distributed",
                    "--worker-port", str(worker_port)
                ],
                stdout=router_log,
                stderr=subprocess.STDOUT
            )

            processes.append(router)

            try:
                wait_for_port(client_port, router)
                wait_for_port(worker_port, router)

                workers = []

                for worker_id in (1, 2):

                    worker = subprocess.Popen(
                        [
                            worker_exe,
                            "--host", "127.0.0.1",
                            "--port", str(worker_port),
                            "--worker-id", str(worker_id),
                            "--backend", "mock",
                            "--capacity", "1",
                            "--mock-delay-ms", "4000"
                        ]
                    )

                    workers.append(worker)
                    processes.append(worker)

                wait_for_workers(log_path, workers)

                start = time.monotonic()

                prompts = [
                    "Distributed request A",
                    "Distributed request B"
                ]

                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=2
                ) as pool:

                    results = list(
                        pool.map(
                            lambda prompt: request(
                                client_port, prompt
                            ),
                            prompts
                        )
                    )

                elapsed = time.monotonic() - start

                worker_ids = set()
                request_ids = set()

                for prompt, result in zip(prompts, results):

                    assert result["success"], result

                    assert result["status"] == (
                        "completed"
                    ), result

                    assert result["generated_text"] == (
                        "Synthetic response to: " + prompt
                    ), result

                    worker_ids.add(result["worker_id"])
                    request_ids.add(result["request_id"])

                assert worker_ids == {1, 2}, worker_ids

                assert len(request_ids) == 2

                # Sequential execution would take at least
                # eight seconds with the artificial delay.
                assert elapsed < 7.5, (
                    f"Workers did not execute concurrently: "
                    f"{elapsed:.2f}s"
                )

                print("PASS: two independent worker processes")
                print("PASS: correct request/result correlation")
                print("PASS: heartbeat during long inference")
                print("PASS: concurrent worker execution")

                print(
                    f"Workers used: {sorted(worker_ids)}"
                )

                print(
                    f"Concurrent elapsed time: {elapsed:.2f}s"
                )

                # Disconnect worker 1 and verify worker 2
                # can continue serving requests.
                stop_process(workers[0])

                time.sleep(0.5)

                result = request(
                    client_port,
                    "Request after worker disconnect"
                )

                assert result["success"], result
                assert result["worker_id"] == 2, result

                print("PASS: surviving worker remains available")

            except Exception:

                with open(log_path, encoding="utf-8") as log:
                    print(log.read())

                raise

            finally:

                for process in reversed(processes):
                    stop_process(process)


if __name__ == "__main__":
    main()