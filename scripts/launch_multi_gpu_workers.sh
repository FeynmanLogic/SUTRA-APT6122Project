#!/usr/bin/env bash
# Written by Dhruv Kulkarni, 6122APT, on December 4, 2026

set -euo pipefail

host="127.0.0.1"
port=9090
workers=2
worker_id_base=1
gpu_layers=99
capacity=1
model=""
worker_bin="./build-sutra/sutra_remote_worker"

usage() {
    cat <<'EOF'
Usage: scripts/launch_multi_gpu_workers.sh --model MODEL [options]

Options:
  --host HOST             Coordinator host (default: 127.0.0.1)
  --port PORT             Coordinator worker port (default: 9090)
  --workers N             Number of GPU workers (default: 2)
  --worker-id-base N      First worker ID (default: 1)
  --gpu-layers N          Layers offloaded to CUDA (default: 99)
  --capacity N            Requests assigned per worker (default: 1)
  --worker-bin PATH       Remote worker executable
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
        --worker-id-base) worker_id_base="$2"; shift 2 ;;
        --gpu-layers) gpu_layers="$2"; shift 2 ;;
        --capacity) capacity="$2"; shift 2 ;;
        --model) model="$2"; shift 2 ;;
        --worker-bin) worker_bin="$2"; shift 2 ;;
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

if ! [[ "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "--workers must be positive" >&2
    exit 2
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a assigned_gpus <<< "$CUDA_VISIBLE_DEVICES"
    available=${#assigned_gpus[@]}
else
    available=$(nvidia-smi -L | wc -l)
fi

if (( workers > available )); then
    echo "Requested $workers workers, but only $available GPUs are visible" >&2
    exit 2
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

    echo "Starting worker $worker_id on assigned GPU index $index"

    "$worker_bin" \
        --host "$host" \
        --port "$port" \
        --worker-id "$worker_id" \
        --capacity "$capacity" \
        --backend llama \
        --model "$model" \
        --gpu-layers "$gpu_layers" \
        --gpu-device "$index" &

    pids+=("$!")
done

status=0

# Workers normally run until the coordinator stops. If any worker exits,
# stop the remaining workers so the allocation does not keep stale models.
if ! wait -n "${pids[@]}"; then
    status=1
fi

exit "$status"
