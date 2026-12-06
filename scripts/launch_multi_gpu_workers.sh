#!/usr/bin/env bash
# Written by Dhruv Kulkarni, 6122APT, on December 4, 2026
# Batch modes, several workers per GPU and per-worker logs added December 5.

set -euo pipefail

host="127.0.0.1"
port=9090
workers=2
workers_per_gpu=1
worker_id_base=1
gpu_layers=99
capacity=1
batch_mode="sequential"
context_size=4096
model=""
worker_bin="./build-sutra/sutra_remote_worker"
log_dir=""
keep_going=0

usage() {
    cat <<'EOF'
Usage: scripts/launch_multi_gpu_workers.sh --model MODEL [options]

Options:
  --host HOST             Coordinator host (default: 127.0.0.1)
  --port PORT             Coordinator worker port (default: 9090)
  --workers N             Total worker processes (default: 2)
  --workers-per-gpu K     Worker processes sharing each GPU (default: 1).
                          Workers 1..K use GPU index 0, K+1..2K index 1, ...
  --worker-id-base N      First worker ID (default: 1). Use a new base when
                          restarting workers: the coordinator never reuses IDs.
  --gpu-layers N          Layers offloaded to CUDA (default: 99)
  --capacity N            Requests each worker holds at once (default: 1).
                          In static/continuous mode also the number of
                          sequences decoded together on the GPU.
  --batch-mode MODE       sequential | static | continuous (default: sequential)
  --context-size N        Tokens per sequence (default: 4096)
  --worker-bin PATH       Remote worker executable
  --log-dir DIR           Write each worker's output to DIR/worker-<id>.log
  --keep-going            Keep the other workers running when one exits
                          (fault-tolerance demos). Default: stop them all.
  -h, --help              Show this message

--gpu-device is an index within CUDA_VISIBLE_DEVICES. Each process is
restricted to one assigned GPU before llama.cpp initializes.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) host="$2"; shift 2 ;;
        --port) port="$2"; shift 2 ;;
        --workers) workers="$2"; shift 2 ;;
        --workers-per-gpu) workers_per_gpu="$2"; shift 2 ;;
        --worker-id-base) worker_id_base="$2"; shift 2 ;;
        --gpu-layers) gpu_layers="$2"; shift 2 ;;
        --capacity) capacity="$2"; shift 2 ;;
        --batch-mode) batch_mode="$2"; shift 2 ;;
        --context-size) context_size="$2"; shift 2 ;;
        --model) model="$2"; shift 2 ;;
        --worker-bin) worker_bin="$2"; shift 2 ;;
        --log-dir) log_dir="$2"; shift 2 ;;
        --keep-going) keep_going=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$model" ]]; then
    echo "--model is required" >&2
    exit 2
fi

if [[ ! -f "$model" ]]; then
    echo "Model not found: $model" >&2
    exit 2
fi

if [[ ! -x "$worker_bin" ]]; then
    echo "Worker executable not found: $worker_bin" >&2
    exit 2
fi

for name in workers workers_per_gpu capacity; do
    if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "--${name//_/-} must be a positive integer" >&2
        exit 2
    fi
done

case "$batch_mode" in
    sequential|static|continuous) ;;
    *) echo "--batch-mode must be sequential, static or continuous" >&2; exit 2 ;;
esac

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a assigned_gpus <<< "$CUDA_VISIBLE_DEVICES"
    available=${#assigned_gpus[@]}
else
    available=$(nvidia-smi -L | wc -l)
fi

needed=$(( (workers + workers_per_gpu - 1) / workers_per_gpu ))

if (( needed > available )); then
    echo "Requested $workers workers at $workers_per_gpu per GPU ($needed GPUs)," \
         "but only $available GPUs are visible" >&2
    exit 2
fi

if [[ -n "$log_dir" ]]; then
    mkdir -p "$log_dir"
fi

pids=()

cleanup() {
    for pid in "${pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done

    for pid in "${pids[@]:-}"; do
        wait "$pid" 2>/dev/null || true
    done
}

trap cleanup EXIT INT TERM

for ((index = 0; index < workers; ++index)); do
    worker_id=$((worker_id_base + index))
    gpu_index=$((index / workers_per_gpu))

    echo "Starting worker $worker_id on assigned GPU index $gpu_index" \
         "(batch_mode=$batch_mode capacity=$capacity)"

    command=("$worker_bin"
        --host "$host"
        --port "$port"
        --worker-id "$worker_id"
        --capacity "$capacity"
        --batch-mode "$batch_mode"
        --context-size "$context_size"
        --backend llama
        --model "$model"
        --gpu-layers "$gpu_layers"
        --gpu-device "$gpu_index")

    if [[ -n "$log_dir" ]]; then
        "${command[@]}" > "$log_dir/worker-$worker_id.log" 2>&1 &
    else
        "${command[@]}" &
    fi

    pids+=("$!")
done

status=0

# Workers normally run until the coordinator stops. By default, if any
# worker exits, stop the remaining workers so the allocation does not keep
# stale models. With --keep-going, survivors keep serving (killed-worker demo).
if (( keep_going )); then
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
elif ! wait -n "${pids[@]}"; then
    status=1
fi

exit "$status"
