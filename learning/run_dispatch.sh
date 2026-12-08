#!/usr/bin/env bash
set -euo pipefail

device0=${1-0}
device1=${2-1}
if [[ ( $# -ne 0 && $# -ne 2 ) || ! $device0 =~ ^(0|[1-9][0-9]*)$ ||
      ! $device1 =~ ^(0|[1-9][0-9]*)$ || $device0 == "$device1" ]]; then
    echo "Usage: bash $0 [device_for_rank_0 device_for_rank_1]" >&2
    exit 2
fi

learning_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
binary="$learning_dir/../build/learning/dispatch_demo"
if [[ ! -x $binary ]]; then
    echo 'Build the demo with bash learning/build.sh dispatch first.' >&2
    exit 1
fi

exchange_dir=$(mktemp -d)
rank0_pid=
rank1_pid=
cleanup() {
    for pid in "$rank0_pid" "$rank1_pid"; do
        if [[ -n $pid ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    rm -f -- "$exchange_dir"/{device.0,device.1,sender.pid,window.key,sender.done}{,.tmp}
    rmdir -- "$exchange_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$binary" 0 "$device0" "$exchange_dir" &
rank0_pid=$!
"$binary" 1 "$device1" "$exchange_dir" &
rank1_pid=$!

rank0_status=0
rank1_status=0
wait "$rank0_pid" || rank0_status=$?
rank0_pid=
wait "$rank1_pid" || rank1_status=$?
rank1_pid=

printf 'rank 0 exit=%s, rank 1 exit=%s\n' "$rank0_status" "$rank1_status"
if (( rank0_status != 0 || rank1_status != 0 )); then
    exit 1
fi
