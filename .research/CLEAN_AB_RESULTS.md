# Final clean contention-free A/B results (HEAD ca7823f, release pass)

Environment: no sibling `bonsai2_llm`/`mlx_vlm`/`bench_vs_mlx` running, 20 s cooldown before the
timed block, exclusive `/tmp/m5_gpu.lock` held for the whole block, 3 s cooldown between blocks,
fresh server per block. Harness: `scripts/bench_ab.py` (exact Phase 2.5 30 Hz thin-client
harness, 3 interleaved trials × 120 frames, request every 4 frames) + `scripts/run_500_steps.py`
(500 steps, 4 obs/step, pacing 0, RSS/fd sampling).

## Client A/B (3 trials per arm)

| arm | trial p50 (ms) | median p50 | trial p95 (ms) | median p95 | min |
|---|---|---:|---|---:|---:|
| Official MLX | 148.17, 148.80, 148.63 | **148.63** | 150.24, 151.46, 149.59 | **150.24** | 147.70 |
| dexter-metal FP16 (`DEXTER_FP16=1`) | 119.84, 120.17, 119.92 | **119.92** | 120.61, 120.54, 120.50 | **120.54** | 119.01 |
| dexter-metal default (`ca7823f`) | 81.46, 81.25, 80.45 | **81.25** | 87.06, 87.22, 87.01 | **87.06** | 72.61 |

Peak RSS (bench_ab 120-frame block): official 1922.5 MB, FP16 1799.3 MB, default 1368.4 MB.
Speedup vs official MLX (median p50): FP16 1.24×; default 1.83× client A/B.

## 500-step continuous runs

| arm | p50 ms | p95 ms | min ms | peak RSS (ps) | growth | errors |
|---|---:|---:|---:|---:|---:|---|
| Official MLX | 148.90 | 149.94 | 147.69 | 1029 MB (ps sampling; bench peak 1923 MB) | — | [] |
| dexter-metal FP16 | 120.30 | 120.79 | 118.73 | 1801.5 MB | 0.02% | [] |
| **dexter-metal default** | **72.55** | **72.76** | **71.55** | **1367.2 MB** | 0.25% | [] |

Speedup vs official MLX (500-step p50): FP16 1.24×; default **2.05×**.
Golden parity default: 19/19 PASS pointer max 0.9894 px; WS replay 8/8 max 0.2769 px;
FP16 fallback: 19/19, replay 0.0385 px (from merged-gate runs; unchanged by this pass).
