#!/usr/bin/env bash
# Print the exact one-line launch command for dexter-metal.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${DEXTER_HOST:-127.0.0.1}"
PORT="${DEXTER_PORT:-8765}"
if [ -n "${DEXTER_WEIGHTS_DIR:-}" ]; then
  WEIGHTS_DIR="$DEXTER_WEIGHTS_DIR"
elif [ -d "$ROOT/models/dexter-1-0.8b" ]; then
  WEIGHTS_DIR="$ROOT/models/dexter-1-0.8b"
else
  WEIGHTS_DIR="/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b"
fi
echo "DEXTER_SERVER_URL=ws://${HOST}:${PORT}/ws ${ROOT}/build/dexter-server --host ${HOST} --port ${PORT} --weights-dir ${WEIGHTS_DIR} --keep-running"
