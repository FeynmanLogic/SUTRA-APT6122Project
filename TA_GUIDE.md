# Sutra: guide for TAs

Sutra is a distributed C++ service for LLM inference: a TCP router accepts
client requests, a scheduler queues and batches them, and inference workers
(one process per GPU) run the model through llama.cpp with CUDA. This guide
shows how to build it, check that it is correct, reproduce the measurements,
and where each result in the report comes from.

| Item | Where |
|---|---|
| Step-by-step PACE procedure (allocation, build, demo, sweep, troubleshooting) | [PACE_RUNBOOK.md](PACE_RUNBOOK.md) |
| Architecture, components, wire protocol | [README.md](README.md), [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) |
| Measured results (2× NVIDIA H200) | [docs/evaluation/h200-final/](docs/evaluation/h200-final/) |
| Same sweep before the TCP fix (for the before/after comparison) | [docs/evaluation/h200-before-tcp-fix/](docs/evaluation/h200-before-tcp-fix/) |

## 1. What the system does

```
clients ──TCP──> sutra_router ──> Scheduler ──TCP──> sutra_remote_worker (GPU 0)
                 (port 8080)      FIFO / priority+aging   └─ LlamaEngine, N sequence slots
                                  batching, worker choice
                                  heartbeats, deadlines  ──> sutra_remote_worker (GPU 1)
                                  retry on worker loss
```

| Component | Files | What it does |
|---|---|---|
| Router / coordinator | `router/router_demo.cpp`, `router/worker_server.cpp` | Accepts clients (framed JSON over TCP), assigns request IDs, registers remote workers, dispatches batches, returns results. Every scheduler setting is a flag (`sutra_router --help`). |
| Scheduler | `scheduler/scheduler.{hpp,cpp}` | Bounded queue, FIFO or priority with aging, count/timer batch formation, round-robin or least-loaded worker choice, batch spreading across idle workers, heartbeats, per-request deadlines, retry of requests lost to a failed worker. |
| Worker | `worker/remote_worker.cpp`, `worker/worker.cpp` | One process per GPU (`--gpu-device`), heartbeats, runs batches in `sequential`, `static` or `continuous` mode, streams each result as soon as it finishes. |
| Inference engine | `inference/llama_engine.cpp` | llama.cpp with CUDA. With N > 1 slots, N requests decode together: each owns a KV-cache sequence, sampler and output; every decode step is one shared `llama_process` call; a finished request frees its slot for the next (continuous batching). |
| Tests | `tests/` | Scheduler unit tests, worker contract, real-model batching, TCP end-to-end, distributed workers, flags, batch modes. |
| Experiment tooling | `scripts/` | `load_test.py` (service-level load), `pace_experiment.sh` (full sweep), `summarize_results.py`, `plot_results.py`, `launch_multi_gpu_workers.sh`. |

## 2. Build and test

### On PACE ICE with GPUs (full check)

Follow [PACE_RUNBOOK.md](PACE_RUNBOOK.md) sections 0–4. In short, inside an
allocation with 2 GPUs:

```bash
module load gcc/12.3.0 cuda/12.6.1
cmake -S . -B build-sutra -DCMAKE_BUILD_TYPE=Release \
  -DSUTRA_ENABLE_LLAMA=ON -DSUTRA_BUILD_ROUTER=ON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DSUTRA_TEST_GPU_LAYERS=99
cmake --build build-sutra --parallel 8
ctest --test-dir build-sutra --output-on-failure      # expected: 7/7 passed
```

The model is downloaded once into `models/` (command in the runbook). The
`GGML_NATIVE=OFF` flags are required on the H200 nodes: their CPUs support
AVX-512 FP16, and native tuning makes GCC 12 emit instructions the system
assembler rejects.

### Without a GPU (quick check of the service logic, ~2 minutes)

```bash
cmake -S . -B build-check -DCMAKE_BUILD_TYPE=Release -DSUTRA_BUILD_ROUTER=ON
cmake --build build-check --parallel 4
ctest --test-dir build-check --output-on-failure      # expected: 6/6 passed (mock workers)
```

### What the tests cover

| Test | Checks |
|---|---|
| `scheduler` | 29 cases: admission limits, FIFO and priority with aging, batch count and timer, worker capacity, round-robin and least-loaded, batch spreading, result correlation and duplicate suppression, deadlines, heartbeat expiry, disconnects, retry within an attempt budget, shutdown, 8 concurrent producers |
| `worker` | worker contract and engine failure handling |
| `llama_batching` | real model: batched requests stay isolated (identical prompts in different slots agree, no answer contains another prompt's facts), slot refill, continuous admission, a too-long request fails alone, at least half of batched outputs match the one-at-a-time outputs exactly |
| `router_integration` | TCP client → router → worker → client, malformed input |
| `distributed_workers` | two worker processes run concurrently; a disconnected worker is removed and the other keeps serving |
| `router_flags` | each scheduler flag changes behavior end to end; a request survives its worker being killed mid-request |
| `batch_modes` | sequential, static and continuous workers through the router, with mock and real models |

## 3. Demo (about 5 minutes)

Section 5 of the runbook: start the coordinator, start one worker per GPU in
continuous mode, send 200 concurrent requests, watch `nvidia-smi` show one
`sutra_remote_worker` per GPU, then kill worker 2 during a load test and see
every request still succeed (requests on the dead worker are retried on the
other).

## 4. Results (2× NVIDIA H200, Qwen2.5-0.5B-Instruct Q4_K_M)

All numbers come from [docs/evaluation/h200-final/summary.csv](docs/evaluation/h200-final/summary.csv);
the run manifest (node, GPU UUIDs, driver, CUDA, compiler, model SHA-256,
Slurm job) is in [environment.txt](docs/evaluation/h200-final/environment.txt)
and the test output in [tests.txt](docs/evaluation/h200-final/tests.txt).
Unless stated otherwise: 200 measured requests after 8 warm-up requests,
32 concurrent clients, 64 new tokens per request, greedy decoding.

| Question | Result |
|---|---|
| Does CUDA help? | 680 vs 54 tokens/s, **12.7×**; 92 ms vs 1.16 s per request (1 client) |
| Does GPU batching help? (1 GPU) | sequential 672 tok/s → static (16 slots) 1,075 → **continuous (8 slots) 1,425 tok/s, 2.1×**; p95 latency 2.47 s → 1.26 s |
| Does distribution help? | 2 GPUs vs 1: **2.01× sequential, 2.02× continuous, 1.95× static**; requests split evenly; one worker process per GPU (`gpu_processes.csv`) |
| Best configuration | 2 GPUs, continuous batching, 8 slots each: **2,761 tok/s, 53.5 req/s, 4.1× one sequential GPU** |
| Alternative: 2 processes per GPU, no batching | 1,560 tok/s (+16% over 1 process per GPU); batching is far more effective |
| Does concurrency help? | sequential: flat at ~672 tok/s, latency grows linearly with clients; continuous: 595 tok/s at 1 client, peak 1,497 at 16 |
| Does scheduling help? | priority + aging: priority-2 p50 **4.9 s → 0.27 s**, p95 5.4 s → 1.3 s; priority-0 p95 5.4 s → 6.9 s (saturated worker, 1 in 4 requests priority 2, mixed 32/128/512-token outputs) |
| Where does it saturate? (2 GPUs, open-loop arrivals) | keeps up to 32 req/s (p95 449 ms); at 64 req/s offered it serves 52 req/s and p95 reaches 3.9 s |
| Are failures contained? | worker 2 killed mid-run: **200/200 succeed with retry**; with retry disabled, 192 succeed and exactly the 8 requests on the dead worker fail with `worker_disconnected` |
| Round-robin vs least-loaded | 2,761 vs 2,762 tok/s: no difference with two identical GPUs and even load (expected) |

Charts ([all charts](docs/evaluation/h200-final/charts/)):

![Throughput by batch size and mode](docs/evaluation/h200-final/charts/batching_throughput.png)
![One vs two GPU workers](docs/evaluation/h200-final/charts/distribution_scaling.png)
![Priority scheduling](docs/evaluation/h200-final/charts/policy_priority_latency.png)
![Latency vs offered load](docs/evaluation/h200-final/charts/rate_latency.png)

### Engineering finding: a 40 ms stall per message

The first H200 sweep ([h200-before-tcp-fix](docs/evaluation/h200-before-tcp-fix/))
showed sequential GPU workers busy only **61%** of the time. Each frame was
written as a 4-byte header plus a body with Nagle's algorithm on, so Linux's
delayed ACK added ~40 ms to every dispatch and result. Sending each frame in
one write and setting `TCP_NODELAY` (`common/worker_transport.hpp`,
`router/socket_compat.hpp`) raised worker busy time to **99.8%** and
sequential throughput by **62%** (415 → 672 tok/s) on the same hardware.
`worker_busy_pct` in `summary.csv` shows this per run.

## 5. Reproducing the measurements

```bash
RUN_ID=final bash scripts/pace_experiment.sh      # ~45-60 min on 2 GPUs
python3 scripts/plot_results.py results/final     # charts
```

The sweep restarts the coordinator and workers for every run and stores, per
run: exact commands, router and worker logs, per-request CSV, `nvidia-smi`
samples and process placement. Parts can be run separately (`PARTS=...`),
repeated (`REPEATS=3`) and resumed (same `RUN_ID`); see runbook section 6.

## 6. Limitations and notes

- **Single repetition.** The reported sweep ran each configuration once; the
  scripts support `REPEATS=3` for variance.
- **Unexplained batch-wait result.** For static batching with 4 slots, a 0 ms
  batch window gave ~25% higher throughput than 5 or 10 ms, in both sweeps.
  The dispatched batches were identical (full batches of 4, no idle gap
  between them) and the router's CPU use was negligible; the GPU decode steps
  themselves were ~19% slower in those runs. The cause was not identified.
- **CPU baseline.** The CPU run uses the same CUDA binary with
  `--gpu-layers 0`: weights and decoding on the CPU (GPU utilization 0%),
  although llama.cpp still allocates ~1 GB of GPU buffers. The CPU code is an
  AVX2 build (see build notes), on 8 allocated cores.
- **Batched vs one-at-a-time outputs.** Greedy decoding is deterministic for a
  given batch shape, but llama.cpp's kernels change with batch size, so a
  near-tie can flip a word between batched and one-at-a-time outputs (see
  `llama_batching` in `tests.txt`). Isolation between requests is tested
  separately.
- **Small model on a large GPU.** A 0.5B model leaves the H200 at 40–70%
  utilization even when batching; continuous batching peaked at 8 slots.
- **Not implemented:** a scheduler-side token budget (each sequence instead has
  a fixed context size that bounds its KV memory), cross-node deployment, and
  a thread-sanitizer run.
- **Run manifest commit.** `environment.txt` records the source bundle that was
  first uploaded; the TCP fix and test changes were applied on PACE before the
  reported sweep. The code in this commit is the code that produced it.
