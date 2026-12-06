#!/usr/bin/env bash
#SBATCH -J sutra-experiment
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o results/slurm-%j.out
#
# Sutra service-level experiments for PACE ICE (see PACE_RUNBOOK.md).
#
# Inside an interactive allocation with 2 GPUs (recommended):
#     bash scripts/pace_experiment.sh
# As a batch job (edit the #SBATCH lines above for your GPU type if needed):
#     mkdir -p results && sbatch scripts/pace_experiment.sh
#
# The work is split into PARTS, each answering one question of the delivery
# plan (section 8). Every run starts a fresh coordinator and fresh workers,
# sends a fixed workload through the TCP service with scripts/load_test.py,
# samples the GPUs, and stores everything under results/<RUN_ID>/<run>/.
#
#   tests         ctest output (correctness evidence)
#   cuda          CPU vs CUDA: 1 worker, concurrency 1, sequential
#   concurrency   client concurrency 1..32, sequential vs continuous batching
#   batching      sequential vs static vs continuous, batch size 1..16, batch wait 0/5/10 ms
#   distribution  1 vs 2 GPU workers, round-robin vs least-loaded, 2 workers per GPU
#   policy        FIFO vs priority+aging, mixed 32/128/512-token requests
#   rate          open-loop arrival rates (queue growth / saturation)
#   fault         a worker killed mid-run, with and without retry
#
# Run everything:            bash scripts/pace_experiment.sh
# Only some parts:           PARTS="batching distribution" bash scripts/pace_experiment.sh
# Repeat measured runs 3x:   REPEATS=3 bash scripts/pace_experiment.sh
# Several sessions, one results folder (parts accumulate; summary covers all):
#                            RUN_ID=h200-final PARTS=batching bash scripts/pace_experiment.sh
#                            RUN_ID=h200-final PARTS="policy rate fault" bash scripts/pace_experiment.sh

set -uo pipefail

REPO="${REPO:-$(pwd)}"
BUILD="${BUILD:-$REPO/build-sutra}"
MODEL="${MODEL:-$REPO/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
GCC_MODULE="${GCC_MODULE:-gcc/12.3.0}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.6.1}"

PARTS="${PARTS:-tests cuda concurrency batching distribution policy rate fault}"
REPEATS="${REPEATS:-1}"            # repetitions of the batching/distribution runs
REQUESTS="${REQUESTS:-200}"        # measured requests per run
WARMUP="${WARMUP:-8}"
CONCURRENCY="${CONCURRENCY:-32}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
BATCH_WAIT_MS="${BATCH_WAIT_MS:-10}"
CONTEXT_SIZE="${CONTEXT_SIZE:-2048}"
GPU_LAYERS="${GPU_LAYERS:-99}"

CUDA_REQUESTS="${CUDA_REQUESTS:-30}"            # CPU is slow: keep this small
CONCURRENCY_LEVELS="${CONCURRENCY_LEVELS:-1 4 8 16 32}"
BATCH_CONFIGS="${BATCH_CONFIGS:-sequential:1 sequential:4 static:2 static:4 static:8 static:16 continuous:2 continuous:4 continuous:8 continuous:16}"
BATCH_WAITS="${BATCH_WAITS:-0 5 10}"            # applied to static:4
DIST_CONFIGS="${DIST_CONFIGS:-sequential:1 static:8 continuous:8 continuous:16}"
POLICY_REQUESTS="${POLICY_REQUESTS:-120}"
PRIORITY_MIX="${PRIORITY_MIX:-0,0,0,2}"
# Must exceed the queue wait at saturation (~6 s on an H200), or every request
# "ages" into FIFO order and the priority policy cannot act.
POLICY_AGING_MS="${POLICY_AGING_MS:-60000}"
TOKEN_MIX="${TOKEN_MIX:-32,128,512}"
RATES="${RATES:-2 4 8 16 32 64}"                # requests/second, open loop
RATE_DURATION_S="${RATE_DURATION_S:-20}"        # requests per rate = rate * duration
FAULT_AFTER_S="${FAULT_AFTER_S:-3}"

CLIENT_PORT="${CLIENT_PORT:-$((18000 + RANDOM % 1000))}"
WORKER_PORT="${WORKER_PORT:-$((CLIENT_PORT + 1000))}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}}"
OUT="$REPO/results/$RUN_ID"

# ----------------------------------------------------------------- setup --

if type module >/dev/null 2>&1; then
    module load "$GCC_MODULE" "$CUDA_MODULE"
fi

for path in "$BUILD/sutra_router" "$BUILD/sutra_remote_worker"; do
    [[ -x "$path" ]] || { echo "Missing $path: build first (see PACE_RUNBOOK.md)" >&2; exit 2; }
done
[[ -f "$MODEL" ]] || { echo "Missing model $MODEL" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: run on a GPU node" >&2; exit 2; }

mkdir -p "$OUT"
cd "$REPO"
started=$(date +%s)

# Run manifest: everything needed to reproduce or audit the numbers.
{
    echo "run_id=$RUN_ID"
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "slurm_job=${SLURM_JOB_ID:-none}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    if git rev-parse --git-dir >/dev/null 2>&1; then
        echo "git=$(git rev-parse --short HEAD) $(git status --porcelain | wc -l) modified files"
    elif [[ -f BUNDLE_INFO.txt ]]; then
        echo "source bundle:"; sed 's/^/  /' BUNDLE_INFO.txt
    fi
    echo "parts=$PARTS repeats=$REPEATS"
    echo "requests=$REQUESTS warmup=$WARMUP concurrency=$CONCURRENCY tokens=$MAX_NEW_TOKENS"
    echo "batch_wait_ms=$BATCH_WAIT_MS context_size=$CONTEXT_SIZE gpu_layers=$GPU_LAYERS"
    echo "model=$MODEL"
    echo "model_sha256=$(sha256sum "$MODEL" | cut -d' ' -f1)"
    echo "cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p') cores_allocated=$(nproc)"
    echo "compiler=$(${CXX:-g++} --version | head -1)"
    echo "nvcc=$(nvcc --version 2>/dev/null | tail -1)"
    echo "cmake=$(cmake --version | head -1)"
    echo "python=$(python3 --version 2>&1)"
    echo "gpus:"
    nvidia-smi -L | sed 's/^/  /'
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | sed 's/^/  /'
} | tee -a "$OUT/environment.txt"

router_pid=""
launcher_pid=""
smi_pid=""

stop_all() {
    [[ -n "$smi_pid" ]] && kill "$smi_pid" 2>/dev/null
    [[ -n "$launcher_pid" ]] && kill "$launcher_pid" 2>/dev/null
    [[ -n "$router_pid" ]] && kill "$router_pid" 2>/dev/null
    wait 2>/dev/null
    router_pid="" launcher_pid="" smi_pid=""
}
trap stop_all EXIT INT TERM

# run LABEL WORKERS MODE CAPACITY
# Optional globals, reset after every run:
#   R_ROUTER   extra router flags        R_CLIENT  extra load_test flags
#   R_META     extra --meta key=value    R_LAYERS  GPU layers (default GPU_LAYERS)
#   R_PER_GPU  workers per GPU (1)       R_KILL_AFTER  kill worker 2 after N seconds
R_ROUTER=() R_CLIENT=() R_META=() R_LAYERS="" R_PER_GPU=1 R_KILL_AFTER=""

# Stop the sweep when processes repeatedly fail to start: the cause is then
# environmental (ports, GPUs, build) and every later run would fail the same way.
MAX_STARTUP_FAILURES="${MAX_STARTUP_FAILURES:-2}"
startup_failures=0
startup_failed() {
    stop_all
    R_ROUTER=() R_CLIENT=() R_META=() R_LAYERS="" R_PER_GPU=1 R_KILL_AFTER=""
    startup_failures=$((startup_failures + 1))
    if (( startup_failures >= MAX_STARTUP_FAILURES )); then
        echo >&2
        echo "Stopping: $startup_failures runs in a row could not start. Fix the cause shown" >&2
        echo "above, then rerun the same command; finished runs are skipped." >&2
        exit 3
    fi
}

run() {
    local label="$1" workers="$2" mode="$3" capacity="$4"
    local dir="$OUT/$label"
    local layers="${R_LAYERS:-$GPU_LAYERS}"

    if [[ -f "$dir/summary.json" ]]; then
        echo "=== $label: already done, skipping"
        R_ROUTER=() R_CLIENT=() R_META=() R_LAYERS="" R_PER_GPU=1 R_KILL_AFTER=""
        return 0
    fi
    rm -rf "$dir"
    mkdir -p "$dir"
    echo
    echo "=== $label: $workers worker(s), mode=$mode, capacity=$capacity"

    local router_cmd=("$BUILD/sutra_router" --backend distributed
        --port "$CLIENT_PORT" --worker-port "$WORKER_PORT"
        --max-clients 256 --request-timeout-ms 600000
        --max-batch-size "$capacity" --batch-wait-ms "$BATCH_WAIT_MS"
        "${R_ROUTER[@]}")
    echo "${router_cmd[*]}" > "$dir/router_command.txt"
    "${router_cmd[@]}" > "$dir/router.log" 2>&1 &
    router_pid=$!

    for _ in $(seq 100); do
        grep -q "Worker server listening" "$dir/router.log" && break
        kill -0 "$router_pid" 2>/dev/null || break
        sleep 0.1
    done
    if ! grep -q "Worker server listening" "$dir/router.log"; then
        echo "  router did not start; router.log:" >&2
        tail -5 "$dir/router.log" | sed 's/^/    /' >&2
        startup_failed
        return 1
    fi

    local keep=()
    [[ -n "$R_KILL_AFTER" ]] && keep=(--keep-going)
    local launch_cmd=(bash scripts/launch_multi_gpu_workers.sh
        --worker-bin "$BUILD/sutra_remote_worker" --model "$MODEL"
        --host 127.0.0.1 --port "$WORKER_PORT"
        --workers "$workers" --workers-per-gpu "$R_PER_GPU"
        --worker-id-base 1 --capacity "$capacity" --batch-mode "$mode"
        --context-size "$CONTEXT_SIZE" --gpu-layers "$layers"
        --log-dir "$dir" "${keep[@]}")
    echo "${launch_cmd[*]}" > "$dir/worker_command.txt"
    local launch_start
    launch_start=$(date +%s.%N)
    "${launch_cmd[@]}" > "$dir/launcher.log" 2>&1 &
    launcher_pid=$!

    local registered=0
    for _ in $(seq 1200); do
        registered=$(grep -c "Worker registered:" "$dir/router.log")
        (( registered >= workers )) && break
        if ! kill -0 "$launcher_pid" 2>/dev/null; then break; fi
        sleep 0.1
    done
    if (( registered < workers )); then
        echo "  only $registered/$workers workers registered; see $dir" >&2
        for log in "$dir/launcher.log" "$dir"/worker-*.log; do
            [[ -f "$log" ]] || continue
            echo "  --- $(basename "$log") (last lines):" >&2
            tail -8 "$log" | sed 's/^/    /' >&2
        done
        startup_failed
        stop_all
        R_ROUTER=() R_CLIENT=() R_META=() R_LAYERS="" R_PER_GPU=1 R_KILL_AFTER=""
        return 1
    fi
    startup_failures=0
    # Startup cost: model load + registration, reported separately from serving.
    local startup
    startup=$(awk -v a="$launch_start" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')

    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw \
        --format=csv,nounits -lms 500 > "$dir/gpu.csv" 2>/dev/null &
    smi_pid=$!

    if [[ -n "$R_KILL_AFTER" ]]; then
        ( sleep "$R_KILL_AFTER"
          pkill -f "sutra_remote_worker.*--worker-id 2 " && \
              echo "$(date -Iseconds) killed worker 2" >> "$dir/fault.txt" ) &
    fi

    python3 scripts/load_test.py --port "$CLIENT_PORT" \
        --requests "$REQUESTS" --warmup "$WARMUP" --concurrency "$CONCURRENCY" \
        --max-new-tokens "$MAX_NEW_TOKENS" --label "$label" \
        --csv "$dir/requests.csv" --json "$dir/summary.json" \
        --meta "workers=$workers" --meta "mode=$mode" --meta "capacity=$capacity" \
        --meta "gpu_layers=$layers" --meta "workers_per_gpu=$R_PER_GPU" \
        --meta "startup_s=$startup" \
        "${R_META[@]}" "${R_CLIENT[@]}" | tee "$dir/client.txt"

    # Proof of placement: which processes are on which GPU.
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv \
        > "$dir/gpu_processes.csv" 2>/dev/null
    grep -c "Worker disconnected" "$dir/router.log" > "$dir/disconnects.txt"
    stop_all
    R_ROUTER=() R_CLIENT=() R_META=() R_LAYERS="" R_PER_GPU=1 R_KILL_AFTER=""
    sleep 2
}

has_part() { [[ " $PARTS " == *" $1 "* ]]; }

# ------------------------------------------------------------ tests --------

if has_part tests; then
    echo; echo "=== tests"
    ctest --test-dir "$BUILD" --output-on-failure > "$OUT/tests.txt" 2>&1
    tail -3 "$OUT/tests.txt"
fi

# ------------------------------------------------------------- cuda --------
# One worker, one request at a time, no batching: pure inference speed.

if has_part cuda; then
    for device in cpu gpu; do
        layers=99; [[ $device == cpu ]] && layers=0
        R_LAYERS=$layers
        R_META=(--meta part=cuda --meta device=$device)
        REQUESTS=$CUDA_REQUESTS CONCURRENCY=1 run "cuda-$device" 1 sequential 1
    done
fi

# ------------------------------------------------------ concurrency --------

if has_part concurrency; then
    for config in sequential:1 continuous:8; do
        for clients in $CONCURRENCY_LEVELS; do
            R_META=(--meta part=concurrency --meta concurrency=$clients)
            CONCURRENCY=$clients run "conc-${config%%:*}-c${config##*:}-n$clients" \
                1 "${config%%:*}" "${config##*:}"
        done
    done
fi

# --------------------------------------------------------- batching --------

if has_part batching; then
    for repeat in $(seq "$REPEATS"); do
        for config in $BATCH_CONFIGS; do
            R_META=(--meta part=batching --meta repeat=$repeat --meta batch_wait_ms=$BATCH_WAIT_MS)
            run "batch-${config%%:*}-c${config##*:}-r$repeat" 1 "${config%%:*}" "${config##*:}"
        done
        for wait_ms in $BATCH_WAITS; do
            R_META=(--meta part=batch_wait --meta repeat=$repeat --meta batch_wait_ms=$wait_ms)
            BATCH_WAIT_MS=$wait_ms run "wait-static-c4-w${wait_ms}-r$repeat" 1 static 4
        done
    done
fi

# ----------------------------------------------------- distribution --------

if has_part distribution; then
    for repeat in $(seq "$REPEATS"); do
        for workers in 1 2; do
            for config in $DIST_CONFIGS; do
                R_META=(--meta part=distribution --meta repeat=$repeat --meta worker_policy=round-robin)
                run "dist-w$workers-${config%%:*}-c${config##*:}-r$repeat" \
                    "$workers" "${config%%:*}" "${config##*:}"
            done
        done
        R_ROUTER=(--worker-policy least-loaded)
        R_META=(--meta part=distribution --meta repeat=$repeat --meta worker_policy=least-loaded)
        run "dist-w2-continuous-c8-leastloaded-r$repeat" 2 continuous 8
        # Alternative to batching: several independent processes per GPU.
        R_PER_GPU=2
        R_META=(--meta part=distribution --meta repeat=$repeat --meta worker_policy=round-robin)
        run "dist-w4-pergpu2-sequential-c1-r$repeat" 4 sequential 1
    done
fi

# ----------------------------------------------------------- policy --------
# Saturated sequential worker; 1 in 4 requests is priority 2; mixed lengths.

if has_part policy; then
    for policy in fifo priority; do
        R_ROUTER=(--queue-policy "$policy" --aging-ms "$POLICY_AGING_MS")
        R_CLIENT=(--priority-mix "$PRIORITY_MIX" --max-new-tokens-mix "$TOKEN_MIX")
        R_META=(--meta part=policy --meta queue_policy=$policy --meta aging_ms=$POLICY_AGING_MS)
        REQUESTS=$POLICY_REQUESTS run "policy-$policy" 1 sequential 1
    done
fi

# ------------------------------------------------------------- rate --------
# Open loop: arrivals do not wait for completions, so queueing becomes visible.

if has_part rate; then
    for rate in $RATES; do
        R_CLIENT=(--rate "$rate")
        R_META=(--meta part=rate --meta rate_rps=$rate)
        REQUESTS=$(( rate * RATE_DURATION_S )) CONCURRENCY=200 \
            run "rate-w2-continuous-c8-r$rate" 2 continuous 8
    done
fi

# ------------------------------------------------------------ fault --------
# Worker 2 is killed while requests are in flight on it.

if has_part fault; then
    for attempts in 2 1; do
        R_KILL_AFTER=$FAULT_AFTER_S
        R_ROUTER=(--max-attempts "$attempts")
        R_META=(--meta part=fault --meta max_attempts=$attempts)
        run "fault-kill-worker2-attempts$attempts" 2 continuous 8
    done
fi

# ---------------------------------------------------------- summary --------

python3 scripts/summarize_results.py "$OUT" > "$OUT/summary.txt"
cat "$OUT/summary.txt"
echo
echo "Finished in $(( ($(date +%s) - started) / 60 )) min. Results in $OUT"
echo "Charts: python3 scripts/plot_results.py \"$OUT\"   (needs matplotlib; or run it on your laptop)"
