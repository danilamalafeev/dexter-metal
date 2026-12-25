# Open-SkyDive integration + release prep (Phase 2.5 release)

- open-skydive cloned to `/Users/danilamalafeev/Documents/open-skydive` (`--recurse-submodules`,
  dexter submodule 12c3601, protocol v106).
- Installed with `uv sync --extra gigaam` (GigaAM extra exact name `gigaam`); model `v4_rnnt`
  (~464 MB) downloaded and loaded on CPU. Note: `uv sync --extra gigaam` resolves torch 2.16.0,
  whose CPU LSTM fails under inference on macOS 27 (`could not create a primitive`); pinned
  `uv pip install torch==2.10.0` in the venv, after which GigaAM streaming ran on CPU
  (`GIGAAM_OK`, 0.37 s for a 1 s utterance).
- `.env` created with `DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws`,
  `SPEECH_BACKEND=gigaam`, `SPEECH_MODEL=v4_rnnt`, all other defaults; `OPENAI_BASE_URL`,
  `OPENAI_API_KEY`, `OPENAI_MODEL` left empty/stubbed (required fields; Settings reports the
  exact missing names).
- Real wire compatibility test (`scripts/test_open_skydive_wire.py`, headless fake adapter,
  run with open-skydive venv python under `/tmp/m5_gpu.lock` against real dexter-server):
  `ok:true`, check_dexter found server, Desktop open→pointer ready in 0.8 s, view negotiation
  (display 1366x768 + window 1), warmup, obs streaming, pointer click `complete after 0.94 s,
  left press at pixel (600,419)` (desktop.apply button down), no-action hover exercised
  `DEXTER_IDLE_TIMEOUT_S` / `DEXTER_IDLE_REPLAYS` / timeout retries (`timed out after 1.95 s
  over 3 tries`, held batch as expected), clean disconnect (screen lock released, watch
  stopped, server SIGTERM close 4410). No protocol mismatch found; no dexter-metal protocol
  change needed. Script retained as regression test.
- `/v1/responses` contract + local bonsai2_llm bridge design: `.research/local_skydive_bridge.md`.
- Release prep: rewrote `README.md` (Phase 2.5 table, build, one-command model preparation,
  launch, DEXTER_FP16=1 fallback, open-skydive setup), added `scripts/prepare_model.py`,
  `scripts/run_with_skydive.sh` (tested with fake open-skydive; starts server, waits ready,
  cleans up on exit, no stray processes), `scripts/test_open_skydive_wire.py`.
