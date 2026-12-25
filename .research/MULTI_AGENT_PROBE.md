# Multi-agent concurrency smoke probe (final release pass, HEAD ca7823f + docs)

Command: `python3 scripts/gpu_lock.py -- python3 scripts/multi_agent_probe.py --agents 3 --frames 32`
(one `build/dexter-server --keep-running`, 3 threads released by a barrier, each sending
config → view → warmup → session_begin → instruction → 32 obs frames at 30 Hz, request every
4 frames = 8 expected model calls/agent; synthetic 1366x768 frames).

## Result: concurrent 3-session test FAILS by design (single-occupant protocol v106)
- **Concurrent accepted: 1; refused: 2.** The two refused connections were closed at config
  handshake with code **1008** `"another client is connected to this server"` (no deadlock,
  no crash, no queueing; refusal follows the official dexter-server single-occupant rule).
- Accepted agent: `ok: true`, 8/8 actions, latency min 96.94 / p50 103.23 / p95 104.34 ms
  (probe client generates frames in-loop; not the headline benchmark), aggregate
  **6.46 steps/s** for the one accepted stream during the 1.24 s block.
- **Total server peak RSS: 1365.1 MB** (same as one active session; three concurrent
  sessions never coexist, so no 3-session RSS is applicable). Compare single official MLX
  process ~1923 MB in the clean A/B.
- **Sequential follow-up on the same server** (3 agents one after another after the first
  disconnects): all **3/3 `ok: true`**, 8/8 actions each, latency p50 101.18 / 97.10 /
  102.29 ms (min 94.26, max 107.31), no errors, no cross-session state bleed; peak RSS
  remained 1365.1 MB.

## Interpretation
`ca7823f` **serializes cleanly only across sequential sessions; it does not support three
simultaneous WebSocket clients** — the second and third are refused with 1008 BUSY rather
than queued. This matches official `dexter-server` protocol v106 behavior. No refactor was
performed in this pass (out of scope); real 3-agent sharing would need a multi-occupant
session layer/batching design (and likely different latency/RSS tradeoffs).
