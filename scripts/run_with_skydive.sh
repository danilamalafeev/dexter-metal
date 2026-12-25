#!/usr/bin/env bash
# Start dexter-metal (--keep-running), wait for readiness, run open-skydive,
# and always stop dexter-server on exit.  Launch open-skydive from its checkout:
#   /Users/danilamalafeev/Documents/dexter-metal/scripts/run_with_skydive.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SKYDIVE_DIR="${SKYDIVE_DIR:-/Users/danilamalafeev/Documents/open-skydive}"
WEIGHTS_DIR="${DEXTER_WEIGHTS_DIR:-$ROOT/models/dexter-1-0.8b}"
HOST="${DEXTER_HOST:-127.0.0.1}"
PORT="${DEXTER_PORT:-8765}"
LOG="${DEXTER_LOG:-$ROOT/build/skydive_server.log}"
SERVER_BIN="${DEXTER_SERVER_BIN:-$ROOT/build/dexter-server}"

if [ ! -x "$SERVER_BIN" ]; then
  echo "dexter-server not built: $SERVER_BIN (run: cmake -S . -B build && cmake --build build -j8)" >&2
  exit 1
fi
if [ ! -f "$WEIGHTS_DIR/weights.bin" ] || [ ! -f "$WEIGHTS_DIR/tokenizer.bin" ]; then
  echo "model not prepared in $WEIGHTS_DIR (run: python3 scripts/prepare_model.py)" >&2
  exit 1
fi
if [ ! -d "$SKYDIVE_DIR" ]; then
  echo "open-skydive checkout not found: $SKYDIVE_DIR" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"
"$SERVER_BIN" --host "$HOST" --port "$PORT" --weights-dir "$WEIGHTS_DIR" --keep-running >"$LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Wait for dexter-server TCP readiness (it loads the model before binding).
python3 - "$HOST" "$PORT" "$SERVER_PID" <<'PY'
import os, socket, sys, time
host, port, pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.time() + 120
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"dexter-server exited early (see server log)")
    try:
        with socket.create_connection((host, port), timeout=0.2):
            sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.exit("dexter-server did not become ready within 120 s")
PY

export DEXTER_SERVER_URL="${DEXTER_SERVER_URL:-ws://$HOST:$PORT/ws}"
echo "dexter-metal ready at $DEXTER_SERVER_URL (pid $SERVER_PID); launching open-skydive ..." >&2
cd "$SKYDIVE_DIR"
if [ -x ".venv/bin/open-skydive" ]; then
  ".venv/bin/open-skydive" "$@"
elif command -v uv >/dev/null 2>&1; then
  uv run --no-sync open-skydive "$@"
else
  echo "open-skydive virtualenv missing: run 'uv sync --extra gigaam' in $SKYDIVE_DIR" >&2
  exit 1
fi
