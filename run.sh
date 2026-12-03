#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
binary="$root/build/deepep_1c2v_demo"
device0=${1:-0}
device1=${2:-1}
if [[ ( $# -ne 0 && $# -ne 2 ) || ! $device0 =~ ^(0|[1-9][0-9]*)$ ||
      ! $device1 =~ ^(0|[1-9][0-9]*)$ || $device0 == "$device1" ]]; then
    echo "Usage: bash run.sh [device_for_rank_0 device_for_rank_1]" >&2
    exit 2
fi
if [[ ! -x $binary ]]; then
    echo 'Build the demo with bash build.sh first.' >&2
    exit 1
fi

# mktemp creates a private directory for this pair of processes.
exchange_dir=$(mktemp -d)
pids=()
cleanup() {
    if ((${#pids[@]})); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
    rm -f -- "$exchange_dir"/*
    rmdir -- "$exchange_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

timeout --kill-after=5s 120s "$binary" 0 "$device0" "$device1" "$exchange_dir" &
pids+=("$!")
timeout --kill-after=5s 120s "$binary" 1 "$device1" "$device0" "$exchange_dir" &
pids+=("$!")

# Reap the first child to finish, then collect the other child's status as well.
if wait -n -p finished "${pids[@]}"; then
    if [[ $finished == "${pids[0]}" ]]; then
        remaining=${pids[1]}
    else
        remaining=${pids[0]}
    fi
    pids=("$remaining")
    wait "$remaining"
else
    status=$?
    echo "A rank failed (exit $status)." >&2
    exit "$status"
fi
pids=()
echo 'PASS: both ranks checked all output elements in both rounds.'
