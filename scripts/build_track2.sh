#!/usr/bin/env bash
# Build Track 2: native Metal 4.1 VisionEngine + fixture test/bench.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p build_track2
clang++ -std=c++20 -O2 -fobjc-arc -Iinclude \
  src/vision_engine.mm src/weights.cpp src/test_vision.cpp \
  -framework Metal -framework Foundation -framework CoreFoundation \
  -o build_track2/test_vision

echo "BUILD_OK"
