#!/usr/bin/env bash
set -euo pipefail

build_args=(--parallel --verbose)
if (( $# == 1 )) && [[ $1 == matmul ]]; then
    build_args+=(--target first_matmul_demo)
elif (( $# == 1 )) && [[ $1 == dispatch ]]; then
    build_args+=(--target dispatch_demo)
elif (( $# != 0 )); then
    echo "Usage: bash $0 [matmul|dispatch]" >&2
    exit 2
fi

learning_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_dir="$learning_dir/../build/learning"

if ! command -v cmake >/dev/null || ! command -v bisheng >/dev/null; then
    echo 'CMake and CANN BiSheng are required. Source the CANN set_env.sh first.' >&2
    exit 1
fi

cmake -S "$learning_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" "${build_args[@]}"
