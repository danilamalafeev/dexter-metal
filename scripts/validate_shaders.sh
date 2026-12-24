#!/usr/bin/env bash
# Run Metal shader validation + short smoke checks under the exclusive GPU lock.
# Missing binaries are skipped gracefully (unless --require-all).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ "${DEXTER_GPU_LOCKED:-0}" != "1" ]; then
  export DEXTER_GPU_LOCKED=1
  exec python3 "$ROOT/scripts/gpu_lock.py" -- bash "$0" "$@"
fi

DEBUG_LAYER=0
REQUIRE_ALL=0
GOLDEN_DIR="${GOLDEN_DIR:-/Users/danilamalafeev/Documents/dexter-metal/tests/golden}"
if [ -d "$ROOT/tests/golden" ]; then GOLDEN_DIR="$ROOT/tests/golden"; fi
if [ -d "$ROOT/models/dexter-1-0.8b" ]; then
  MODEL_DIR="${MODEL_DIR:-$ROOT/models/dexter-1-0.8b}"
else
  MODEL_DIR="${MODEL_DIR:-/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b}"
fi
LOG_DIR="${LOG_DIR:-$ROOT/build/validation_logs}"
PY="${PYTHON:-python3}"

while [ $# -gt 0 ]; do
  case "$1" in
    --debug-layer) DEBUG_LAYER=1 ;;
    --require-all) REQUIRE_ALL=1 ;;
    --golden-dir) shift; GOLDEN_DIR="${1:-}" ;;
    --model-dir) shift; MODEL_DIR="${1:-}" ;;
    --log-dir) shift; LOG_DIR="${1:-}" ;;
    -h|--help)
      echo "usage: scripts/validate_shaders.sh [--debug-layer] [--require-all] [--golden-dir DIR] [--model-dir DIR] [--log-dir DIR]"
      exit 0
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

export MTL_SHADER_VALIDATION=1
if [ "$DEBUG_LAYER" = "1" ]; then
  export MTL_DEBUG_LAYER=1
  export MTL_DEBUG_LAYER_WAIT_FOR_VALIDATION=1
else
  unset MTL_DEBUG_LAYER MTL_DEBUG_LAYER_WAIT_FOR_VALIDATION 2>/dev/null || true
fi

mkdir -p "$LOG_DIR"
PASSED=0
FAILED=0
SKIPPED=0

echo "[validate] MTL_SHADER_VALIDATION=$MTL_SHADER_VALIDATION MTL_DEBUG_LAYER=${MTL_DEBUG_LAYER:-0} log_dir=$LOG_DIR"

skip() {
  echo "[validate] SKIP $1 ($2)"
  SKIPPED=$((SKIPPED + 1))
  if [ "$REQUIRE_ALL" = "1" ]; then FAILED=$((FAILED + 1)); fi
}

run_step() {
  local name="$1"; shift
  local log="$LOG_DIR/${name}.log"
  echo "[validate] RUN  $name -> $log"
  "$@" >"$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "[validate] PASS $name"
    PASSED=$((PASSED + 1))
  else
    echo "[validate] FAIL $name (rc=$rc)"
    tail -25 "$log" | sed 's/^/    /'
    FAILED=$((FAILED + 1))
  fi
}

# 1) C++/Metal unit tests (optional presence)
for t in test_preproc test_vision test_text; do
  if [ -x "$ROOT/build/$t" ]; then
    run_step "$t" "$ROOT/build/$t"
  else
    skip "$t" "build/$t missing"
  fi
done

# 2) First fixture through dexter_parity
if [ -x "$ROOT/build/dexter_parity" ] && [ -d "$GOLDEN_DIR" ]; then
  FIRST="$(find "$GOLDEN_DIR" -maxdepth 2 -mindepth 2 -name meta.json -print 2>/dev/null | sort | head -1)"
  if [ -n "$FIRST" ]; then
    FIXTURE="$(dirname "$FIRST")"
    if [ -d "$MODEL_DIR" ]; then
      run_step "dexter_parity_first_fixture" \
        "$ROOT/build/dexter_parity" --golden "$FIXTURE" --model-dir "$MODEL_DIR"
    else
      skip "dexter_parity_first_fixture" "model dir missing: $MODEL_DIR"
    fi
  else
    skip "dexter_parity_first_fixture" "no golden fixture under $GOLDEN_DIR"
  fi
else
  skip "dexter_parity_first_fixture" "build/dexter_parity missing"
fi

# 3) 3-step server smoke (spawns server, sends obs, checks SIGTERM 4410 close)
if [ -x "$ROOT/build/dexter-server" ] && [ -d "$MODEL_DIR" ]; then
  SERVER_LOG="$LOG_DIR/server_smoke_server.log"
  SMOKE_CMD="'$ROOT/build/dexter-server' --host 127.0.0.1 --port {port} --weights-dir '$MODEL_DIR' --keep-running"
  run_step "server_smoke_3steps" \
    "$PY" "$ROOT/scripts/run_500_steps.py" \
      --server-cmd "$SMOKE_CMD" --server-cwd "$ROOT" --log "$SERVER_LOG" \
      --steps 3 --requests-every 4 --pacing-ms 0 --sample-every 1 --quiet-samples
elif [ ! -x "$ROOT/build/dexter-server" ]; then
  skip "server_smoke_3steps" "build/dexter-server missing"
else
  skip "server_smoke_3steps" "model dir missing: $MODEL_DIR"
fi

echo "[validate] RESULT passed=$PASSED failed=$FAILED skipped=$SKIPPED"
if [ "$FAILED" -ne 0 ]; then
  exit 1
fi
exit 0
