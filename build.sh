#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if ! command -v bisheng >/dev/null || ! command -v cmake >/dev/null; then
    echo 'CANN BiSheng and CMake are required. Source the CANN set_env.sh first.' >&2
    exit 1
fi

cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$root/build" --parallel
