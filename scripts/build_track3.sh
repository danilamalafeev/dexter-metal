#!/bin/bash
# Track 3 build: runtime-compiled Metal 4.1 shader (embedded as a byte array) +
# ObjC++ text engine + standalone golden test helper.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build

python3 - <<'PY' > build/text_backbone_metal.inc
import os
src = os.path.join("shaders", "text_backbone.metal")
data = open(src, "rb").read()
out = ["static const unsigned char kTextBackboneMetal[] = {\n"]
for i in range(0, len(data), 20):
    out.append(",".join(str(b) for b in data[i:i + 20]) + ",\n")
out.append("0};\n")
out.append("static const size_t kTextBackboneMetalLen = %d;\n" % len(data))
import sys
sys.stdout.write("".join(out))
PY

clang++ -std=c++20 -O2 -fobjc-arc -Iinclude -Ibuild \
  src/text_engine.mm src/weights.cpp src/test_text.cpp \
  -framework Metal -framework Foundation -framework Accelerate \
  -o build/test_text

echo "BUILD_OK"
