# PACE ICE runbook: multi-GPU workers, batching and experiments

This is the step-by-step procedure for running Sutra on PACE ICE with two GPUs,
validating it, and collecting the measurements for the report. Every command
runs from the repository root unless stated otherwise.

What you will end up with:

- a CUDA build that passes the automated tests, including real-model batching;
- a manual demo: coordinator + one worker per GPU, verified with `nvidia-smi`;
- an unattended sweep (`scripts/pace_experiment.sh`) that measures throughput,
  latency and GPU utilization for sequential, static and continuous batching
  on 1 and 2 GPUs, plus FIFO vs priority scheduling, with one summary table.

## 0. Before you start: upload the code to scratch

The code goes to PACE as a zip and lives in your **scratch** space, not home.
Home has a small quota; scratch is large but **old files are purged
automatically** (check the current policy on the PACE ICE docs). Copy results
you need back to your laptop soon after each run.

**On your laptop** (repository root), build the upload bundle:

```bash
python scripts/make_pace_bundle.py
```

It writes `../SUTRA-APT6122Project-pace.zip` (about 40 MB). It holds only
source: the project, the new untracked files and the llama.cpp submodule
sources. `.git`, Windows build folders, models and results are left out;
PACE builds from source and downloads the model itself.

Upload it (from the folder that contains the zip):

```bash
scp SUTRA-APT6122Project-pace.zip <gt-username>@login-ice.pace.gatech.edu:~/scratch/
```

**On PACE** (login node is fine for unzipping):

```bash
ssh <gt-username>@login-ice.pace.gatech.edu
cd ~/scratch
ls -ld ~/scratch                       # should be a link into the scratch file system
unzip -q SUTRA-APT6122Project-pace.zip # creates ~/scratch/SUTRA-APT6122Project
cd SUTRA-APT6122Project
pace-quota                             # check home and scratch usage
```

### Free the space used last time in home

Your previous copy in home still holds a build (~1 GB+) and probably a model.
Find it and remove what you no longer need:

```bash
du -sh ~/* ~/.cache 2>/dev/null | sort -h | tail
# if the old copy is e.g. ~/SUTRA-APT6122Project:
mv ~/SUTRA-APT6122Project/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
   ~/scratch/SUTRA-APT6122Project/models/ 2>/dev/null   # reuse the model, optional
rm -rf ~/SUTRA-APT6122Project/build-*                    # old builds
# once you are sure nothing else is needed from it:
# rm -rf ~/SUTRA-APT6122Project
```

(Run `mkdir -p ~/scratch/SUTRA-APT6122Project/models` first if you move the model.)

### Uploading a newer version later

Rebuild the zip on the laptop, upload it, and unzip it **over** the existing
folder. Your `build-sutra`, `models` and `results` folders are kept, so the
next build is incremental:

```bash
cd ~/scratch && unzip -qo SUTRA-APT6122Project-pace.zip
```

Files you deleted on the laptop are not deleted on PACE by this; if that
matters, unzip into a fresh folder instead and move `models/` across.

## 1. Get a GPU allocation

Builds and runs must happen **on a compute node**, not the login node.

Interactive (best for building and the manual demo):

```bash
salloc -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G \
       --gres=gpu:V100:2 -t 02:00:00
```

Wait until the prompt shows a compute node (e.g. `atl1-1-...`). Then:

```bash
nvidia-smi                      # must list 2 GPUs
echo $CUDA_VISIBLE_DEVICES      # e.g. 0,1 — never overwrite this
```

If V100s are busy, other ICE GPU types work too (`--gres=gpu:A100:2`,
`--gres=gpu:RTX_6000:2`, ...). Check what exists with `sinfo -o "%G" | sort -u`.
The OnDemand Jupyter/VS Code compute sessions also work; request 2 GPUs and
open a terminal there.

Do not activate the course `ece4122-6122` conda environment in these
terminals; use the system compiler from the modules below.

## 2. Modules and model

```bash
cd ~/scratch/SUTRA-APT6122Project
module load gcc/12.3.0 cuda/12.6.1
nvcc --version

mkdir -p models results
[ -f models/qwen2.5-0.5b-instruct-q4_k_m.gguf ] || curl -L --fail --progress-bar \
  -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
```

No `git clone` or `git submodule` step: the zip already contains the
llama.cpp sources. Load the same two modules in **every** terminal you use
(build, router, workers, client). Without the CUDA module, the binaries cannot
find `libcudart.so` / `libcublas.so`.

## 3. Build with CUDA

```bash
cmake -S . -B build-sutra \
  -DCMAKE_BUILD_TYPE=Release \
  -DSUTRA_ENABLE_LLAMA=ON -DSUTRA_BUILD_ROUTER=ON \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DSUTRA_TEST_GPU_LAYERS=99
cmake --build build-sutra --parallel 8
```

- `native` compiles for the GPU on this node. If CMake rejects it, use the
  number for your GPU: V100 `70`, RTX 6000 `75`, A100 `80`, A40 `86`, L40S `89`, H100 `90`.
- `GGML_NATIVE=OFF` plus the AVX2 flags: newer ICE nodes (e.g. the H200 nodes)
  have CPUs with AVX-512 FP16; native tuning makes GCC 12 emit instructions the
  system assembler rejects (`Error: no such instruction: vmulph ...` in
  `ggml-cpu/ops.cpp`). This only affects llama.cpp's CPU path; GPU inference is
  unchanged. The CPU baseline in the `cuda` experiment is therefore an AVX2 build.
- `ccache: Permission denied` → add `-DGGML_CCACHE=OFF` and reconfigure.
- The first build compiles llama.cpp's CUDA kernels and takes a while (10–20 min).
- `fatal: not a git repository` during configure is expected with the zip
  (llama.cpp tries to read its version from git and falls back to "unknown").
- CMake downloads `nlohmann_json` during configure. If the node has no internet
  access, configure once on the login node (`cmake -S . -B build-sutra ...` with
  the same options; it only downloads), then build on the compute node.

## 4. Run the tests on the GPU

```bash
ctest --test-dir build-sutra --output-on-failure
```

Expected: **7/7 passed**.

| Test | What it proves |
|---|---|
| `scheduler` | 29 scheduler cases: policies, batching, spreading, retry, deadlines |
| `worker` | worker contract |
| `llama_batching` | real model on the GPU: batched decoding is isolated per sequence, slot refill and continuous admission work, per-request failures stay contained |
| `router_integration` | TCP service end to end |
| `distributed_workers` | two worker processes run concurrently; a dead worker is removed |
| `router_flags` | every scheduler flag changes behavior; a request survives its worker being killed |
| `batch_modes` | sequential/static/continuous through the router, mock and real model |

`llama_batching` prints a line like
`Batched outputs identical to the sequential baseline: 19/20`. Not every output
has to match: CUDA picks different kernels for different batch sizes, so a
greedy near-tie can flip one word. The test fails on anything that indicates
sequences leaking into each other. Record the number for the report.

`router_flags` and `batch_modes` use timing (sleeps of a few hundred ms). On a
heavily loaded node, rerun a failure once with
`ctest --test-dir build-sutra -R <name> --output-on-failure` before investigating.

## 5. Manual two-GPU demo

Use three terminals on **the same compute node** (in the OnDemand session, or
`srun --jobid=$SLURM_JOB_ID --overlap --pty bash` from a second login shell).
Load the modules in each.

**Terminal 1: coordinator**

```bash
./build-sutra/sutra_router --backend distributed \
  --port 8080 --worker-port 9090 \
  --max-batch-size 8 --batch-wait-ms 10 --max-clients 64
```

The first line printed is the effective scheduler configuration.

**Terminal 2: one worker per GPU, continuous batching with 8 slots each**

```bash
bash scripts/launch_multi_gpu_workers.sh \
  --worker-bin ./build-sutra/sutra_remote_worker \
  --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --workers 2 --capacity 8 --batch-mode continuous \
  --port 9090 --log-dir results/demo --keep-going
```

Terminal 1 must show:

```
Worker registered: 1 capacity=8 batch_capacity=8 batch_mode=continuous
Worker registered: 2 capacity=8 batch_capacity=8 batch_mode=continuous
```

`results/demo/worker-1.log` must show llama.cpp offloading layers to CUDA
(a line like `offloaded N/N layers to GPU`).

**Terminal 3: load, then placement**

```bash
python3 scripts/load_test.py --port 8080 --requests 200 --concurrency 32 \
  --max-new-tokens 64 --label demo
nvidia-smi    # run while the load test is running
```

Check:

- the client line shows both workers used, e.g. `workers {"1": 101, "2": 99}`;
- `nvidia-smi` shows one `sutra_remote_worker` process on **each** GPU;
- terminal 1 shows `Dispatched batch ... to worker 1` and `... to worker 2`.

**Fault tolerance (killed worker)**: start the same load test, and while it
runs, kill one worker:

```bash
pkill -f "sutra_remote_worker.*--worker-id 2"
```

The coordinator logs `Worker disconnected: 2`. Worker 1 keeps running because
the launcher was started with `--keep-going`. The load test still ends with
all requests succeeded: requests that were on worker 2 are retried on worker 1
(`--max-attempts`, default 2). To restart worker 2, use a **new** worker ID;
the coordinator never reuses an ID:

```bash
./build-sutra/sutra_remote_worker --port 9090 --worker-id 3 --capacity 8 \
  --batch-mode continuous --backend llama --gpu-layers 99 --gpu-device 1 \
  --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Stop everything with Ctrl+C in terminals 1 and 2.

## 6. The experiment sweep (for the report)

Run it **inside your interactive 2-GPU session** (any GPU type; it was
written with V100 in mind and works the same on H200/A100):

```bash
cd ~/scratch/SUTRA-APT6122Project
module load gcc/12.3.0 cuda/12.6.1
RUN_ID=final bash scripts/pace_experiment.sh 2>&1 | tee results/final-console.log
```

As a batch job instead: `mkdir -p results && sbatch scripts/pace_experiment.sh`
(edit the `#SBATCH` lines first if your GPU type or time limit differs).

### What it measures

The sweep is split into parts, one per question in the delivery plan (section 8).
Every run starts a fresh coordinator and fresh workers, sends 8 warm-up
requests, then the measured workload through the TCP service, and samples the
GPUs every 0.5 s.

| Part | Question | Runs |
|---|---|---|
| `tests` | Is it correct? | full `ctest` output saved as evidence |
| `cuda` | Does CUDA help? | 1 worker, 1 client, sequential: CPU (`--gpu-layers 0`) vs GPU |
| `concurrency` | Does concurrency help? | 1, 4, 8, 16, 32 clients; sequential vs continuous batching (8 slots) |
| `batching` | Does GPU batching help? | sequential batch 1 and 4; static and continuous batch 2/4/8/16; batch wait 0/5/10 ms |
| `distribution` | Does distribution help? | 1 vs 2 GPU workers for 4 configs; round-robin vs least-loaded; 2 processes per GPU |
| `policy` | Does scheduling help? | FIFO vs priority+aging (aging 60 s, longer than the queue wait so priority can act), saturated worker, 1 in 4 requests priority 2, mixed 32/128/512-token outputs |
| `rate` | Where does it saturate? | open-loop Poisson arrivals at 2–64 requests/s on 2 workers |
| `fault` | Are failures contained? | worker 2 killed mid-run, with retry (`--max-attempts 2`) and without (`1`) |

Defaults: 200 measured requests per run, 32 clients, 64 new tokens per request.
The whole sweep takes roughly 45–60 minutes on two modern GPUs.

### Splitting it across sessions, repeats

Runs that already have results are skipped, so a sweep interrupted by the end
of a session continues where it stopped. Use the same `RUN_ID` every time and
the results accumulate in one folder:

```bash
RUN_ID=final PARTS="tests cuda batching" bash scripts/pace_experiment.sh
RUN_ID=final PARTS="distribution policy rate fault concurrency" bash scripts/pace_experiment.sh
```

The plan asks for 3 repetitions of reported comparisons. Repetitions apply to
`batching` and `distribution` and add about 30 minutes each:

```bash
RUN_ID=final REPEATS=3 PARTS="batching distribution" bash scripts/pace_experiment.sh
```

(Runs from the first repetition are reused; only repetitions 2 and 3 are new.)

Other settings can be overridden the same way, e.g. `REQUESTS=400`,
`MAX_NEW_TOKENS=128`, `RATES="4 8 16 32 64 128"`, `BATCH_CONFIGS="continuous:32"`.
They are listed at the top of `scripts/pace_experiment.sh`.

### Outputs

`results/<RUN_ID>/`:

| File | Content |
|---|---|
| `environment.txt` | run manifest: node, GPU names and UUIDs, driver, CUDA, compiler, CMake, Python, CPU, Slurm job, source bundle commit, model SHA-256, settings |
| `tests.txt` | ctest output |
| `summary.csv` | one row per run: every setting and metric (completed/failed counts and reasons, req/s, tokens/s, mean/p50/p95/p99 latency, TTFT, queue time, requests per worker, GPU utilization and peak memory per GPU, startup time, worker disconnects, p95 per priority, p95 per output length) |
| `summary.txt` | compact console version of the table |
| `<run>/requests.csv` | every request: priority, output limit, status, worker, latency, queue time, TTFT, tokens |
| `<run>/summary.json` | the run's summary, including the exact client command, seed and prompt-set hash |
| `<run>/router_command.txt`, `worker_command.txt` | exact commands used |
| `<run>/router.log`, `worker-N.log`, `launcher.log`, `client.txt` | raw logs |
| `<run>/gpu.csv`, `gpu_processes.csv` | GPU samples; which worker process ran on which GPU |
| `<run>/fault.txt` | time worker 2 was killed (fault runs) |

### Charts

```bash
python3 scripts/plot_results.py results/final     # needs matplotlib
```

If matplotlib is missing on PACE, either `pip install --user matplotlib` or
copy the results folder to your laptop and run the same command there. It
writes `results/final/charts/`:

| Chart | Shows |
|---|---|
| `cuda_vs_cpu.png` | CPU vs CUDA tokens/s |
| `batching_throughput.png`, `batching_latency_p95.png` | tokens/s and p95 latency vs batch size, per mode |
| `batch_wait.png` | p95 latency vs batch collection window |
| `distribution_scaling.png` | 1 vs 2 GPU workers, with the speedup labeled |
| `concurrency_throughput.png`, `concurrency_latency_p95.png` | scaling with client concurrency |
| `rate_throughput.png`, `rate_latency.png` | served vs offered load; latency vs offered load |
| `policy_priority_latency.png` | p95 latency per priority, FIFO vs priority |

With `REPEATS > 1` the charts show the mean and a bar from the lowest to the
highest repetition. Fault-tolerance results are in `summary.csv` (rows
`fault-*`: succeeded/failed counts and failure reasons).

### Copy the results off scratch

```bash
scp -r <gt-username>@login-ice.pace.gatech.edu:~/scratch/SUTRA-APT6122Project/results/final .
```

Do this soon after each sweep: scratch is purged periodically.

### Reading the results

- **CUDA**: `cuda-gpu` vs `cuda-cpu` tokens/s.
- **Batching**: compare `batch-sequential-c1` with `batch-static-c*` and
  `batch-continuous-c*`. `batch-sequential-c4` is request grouping without GPU
  batching; it should not beat `sequential-c1`.
- **Scaling**: `dist-w1-*` vs `dist-w2-*`; `per_worker` shows the split and
  `gpu_processes.csv` shows one worker process per GPU.
- **Latency**: continuous should have lower p50/p95 than static at the same
  batch size, because new requests join between decode steps.
- **Policies**: `p95_ms_priority_2` should drop under `policy-priority`
  compared to `policy-fifo`, at some cost to priority 0.
- **Saturation**: in `rate-*`, served req/s tracks offered load until the
  service saturates; past that point latency climbs.
- **Faults**: `fault-kill-worker2-attempts2` should show 0 failed;
  `attempts1` shows the requests that were on worker 2 failing with
  `worker_disconnected` while worker 1 keeps serving.
- **GPU utilization**: a 0.5B model leaves a large GPU mostly idle when
  generating one sequence; batching should raise `gpu_util_mean_pct`.

Report what the numbers show, including results that do not match these
expectations; the chart titles are deliberately descriptive, not claims.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `Error: no such instruction: vmulph` / `vcvtss2sh` / `vmovw` while building `ggml-cpu` | Reconfigure with the `GGML_NATIVE=OFF ... -DGGML_F16C=ON` flags from section 3, then build again |
| `libcudart.so.12: cannot open shared object file` | `module load cuda/12.6.1` in that terminal |
| Workers never register | Same node? Same `--port` as the router's `--worker-port`? Check `results/.../worker-N.log` |
| `Worker ID already used; choose a new ID` | Restarted worker: pass a new `--worker-id` / `--worker-id-base` |
| `--gpu-device is outside the GPUs assigned` | Allocation has fewer GPUs than workers; check `echo $CUDA_VISIBLE_DEVICES` |
| Client errors `connection refused` with high concurrency | Raise `--max-clients` on the router (default 32) |
| `bind failed (port may already be in use)` | Another run is still alive: `pkill -f sutra_router` or choose other ports |
| CUDA out of memory with large `--capacity` | Lower `--capacity` or `--context-size` (KV cache = context × capacity per worker) |
| All requests `request_timeout` | Model too slow for the deadline: `--request-timeout-ms 300000` on the router |
