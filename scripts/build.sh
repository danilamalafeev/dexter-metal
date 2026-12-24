#!/usr/bin/env bash
# Build dexter-metal (Release, -O2). Outputs go to build/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8 "$@"
