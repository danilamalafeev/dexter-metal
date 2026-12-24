#!/bin/zsh
# Build Track 1 standalone binaries: build/test_preproc and build/dexter-server.
# Zero external dependencies: C++20 stdlib + macOS system frameworks.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
CXX=${CXX:-clang++}
COMMON=(
  -std=c++20 -O2 -ffp-contract=off
  -Iinclude -Ithird_party
  -Wall -Wextra -Wno-unused-parameter
)

echo "building build/test_preproc ..."
$CXX "${COMMON[@]}" \
  src/tokenizer.cpp src/json.cpp src/jpeg_decode.cpp src/layout.cpp \
  src/preprocess.cpp src/test_preproc.cpp \
  -pthread -o build/test_preproc

echo "building build/dexter-server ..."
$CXX "${COMMON[@]}" \
  src/tokenizer.cpp src/json.cpp src/jpeg_decode.cpp src/layout.cpp \
  src/preprocess.cpp src/msgpack.cpp src/ws_server.cpp src/main.cpp \
  src/fake_engine_stub.cpp \
  -pthread -o build/dexter-server

echo "BUILD_OK"
