# Phase 3 results — sub-60 ms push (HEAD final: Phase 3b merge + wiring)

Date: 2026-12-25. Host: Apple M5 Pro (20-core GPU, 48 GB, macOS 27.2.1 / Metal 4.1). All GPU
work under `/tmp/m5_gpu.lock`, shared port with Wave-8 `bonsai2_llm` activity (A/B interleaved
numbers include contention; quiet 500-step numbers are the clean steady-state measure).

## Final clean quiet-machine A/B (Step 2 of release pass; no sibling GPU jobs, cooldown respected)
3 interleaved trials/arm × 120 frames at 30 Hz, fresh server per block, plus 500-step runs:
| implementation | client p50 trials → median | client p95 trials → median | min ms | 500-step p50 / p95 | peak RSS | speedup vs MLX |
|---|---:|---:|---:|---:|---:|---:|
| Official MLX server | 148.17/148.80/148.63 → **148.63** | 150.24/151.46/149.59 → **150.24** | 147.70 | 148.90 / 149.94 | 1922.5 MB | 1.00× |
| dexter-metal FP16 (`DEXTER_FP16=1`) | 119.84/120.17/119.92 → **119.92** | 120.61/120.54/120.50 → **120.54** | 119.01 | 120.30 / 120.79 | 1799–1802 MB | 1.24× |
| **dexter-metal default (Phase 3)** | 81.46/81.25/80.45 → **81.25** | 87.06/87.22/87.01 → **87.06** | 72.61 | **72.55 / 72.76** | **1368.4 MB** | **1.83× A/B / 2.05× 500-step** |

The clean 500-step floor is 72.55 ms p50 (min 71.55), confirming the quiet ~73 ms floor; the
30 Hz paced client A/B includes harness pacing/detection overhead and lands at 81.25 ms p50 /
87.06 ms p95 consistently across trials. 3-agent probe (`.research/MULTI_AGENT_PROBE.md`):
single-occupant at v106 (2/3 concurrent clients refused 1008; sequential sessions clean,
peak RSS 1365 MB).

## Outcome (honest)
- Final clean quiet-machine numbers: **72.55 / 72.76 ms** 500-step p50/p95 (min 71.55), client
  A/B p50 **81.25** / p95 **87.06** (min 72.61), peak RSS **1368 MB**; **1.83× client A/B /
  2.05× 500-step** vs official MLX (148.63 / 148.90 ms). Earlier contention-polluted runs are
  retained in the tables below but are superseded by the clean Step 2 block above.
- **Target <60 ms p50 was NOT reached.** Best clean step is 72.96 ms (replay min 71.57 ms);
  speedup vs official MLX is **2.04×** on quiet 500-step p50 (1.85× on contended A/B p50).
  Per the promotion rules no gate was lowered; INT8 attention / chunkwise GDN / expanded FP16
  linear INT8 all failed strict parity or were slower and were reverted/logged below.
- All strict parity/wire gates pass on merged main: golden 19/19, replay 8/8, e2e, open-skydive
  wire test, 500-step, MTL_SHADER_VALIDATION=1.

## Step 0 vs Phase 3 per-stage breakdown (p50 ms, click_save_f002, T=1117)

| bucket | Step 0 (7de70c4) | Phase 3 | delta | notes |
|---|---:|---:|---:|---|
| CPU prep + patchify | 1.51 | 1.51 | 0.00 | bit-exact, unchanged |
| ViT frame+fovea (packed pair in single CB) | 29.35 | **25.34** | **−4.01** | Track2 packed encode_pair_into (sequential 26.62); fused INT8 QKV+RoPE, BQ64/BK128/SG8 attention, faster LN/FWHT/residual |
| Language backbone | 51.94 | **44.28** | **−7.66** | Track1 expanded FWHT W8A8 (17/18 GDN + q_proj + all MLP; k/v/o + layer1/2 GDN exceptions FP16), BM32 int8 GEMM, 128-key MPP flash, fused gates/conv+L2/gated-norm+FWHT/half-y/attn-gate |
| Heads + postprocess (CPU) | 0.71 | 0.69 | −0.02 | persistent HeadScratch + vDSP |
| Stage sum | 83.51 | **71.82** | **−11.69** | |
| Orchestration/upload/sync/WS | ~2.8 | **~1.1** | −1.7 | single CB/step (vision pair + backbone, 1 wait), no fp16→fp32 token roundtrip, persistent buffers, MRoPE cache |
| **Client step p50 / p95 (500-step quiet)** | **85.41 / 85.96** | **72.96 / 73.65** | **−12.45 / −12.31** | p95−p50 0.55 → 0.69 ms |
| **Client A/B p50 / p95 vs 7de70c4 (shared GPU)** | **82.4 / 90.0** | **81.0 / 87.6** | **−1.37 / −2.38** | 3×120 frames vs `/tmp/dexter_p25_baseline`; min 74.1→72.8 ms; trial median 82.9→80.8 |
| Client A/B vs Phase-1 137 ms server (`phase2_gate`) | 137.12 / 137.43 | 80.81 / 87.52 | 1.697× | in gate report |
| Peak RSS | 1528.3 MB | **1369.0 MB** | −159 MB | |

Language sub-bucket after Phase 3 (Track1 profile, ms): W8A8/FP16 GEMMs 19.57, GDN delta
recurrence 13.82, flash attention 2.35, conv1d+SiLU+L2 2.22, swiglu+FWHT+quant 1.98, GDN
gated-norm+FWHT 1.33, RMSNorm/FWHT/final norm 0.65, GDN gates 0.36, attn prep/gate 0.19,
embed/residual/dispatch ~2.46. ViT after Phase 3: FP16 attention ~10.4 ms (~24 TFLOPS of
31.6 peak), INT8 GEMMs ~13 ms (~54 TOPS), epilogue/quant ~2 ms.

## Summary table

| implementation | client p50/p95 | 500-step p50/p95 | peak RSS | golden max px | replay max px | speedup vs MLX |
|---|---:|---:|---:|---:|---:|---:|
| Official MLX server | 149.2 / 153.1 | — | 1948.7 MB | baseline | baseline | 1.00× |
| dexter-metal FP16 (`DEXTER_FP16=1`) | 122.5 / 123.0 | 123.6 / 124.4 | 1801–1806 MB | 0.16 | 0.0385 | 1.22× |
| Phase 2.5 default (FWHT hybrid) | 87.0 / 95.0 | 85.4 / 86.0 | 1528.3 MB | 0.6375 | 0.2294 | 1.71× |
| **Phase 3 default** | vs 7de70c4 A/B: **82.4→81.0 / 90.0→87.6**; quiet **72.96 / 73.65** | **72.96 / 73.65** | **1369.0 MB** | **0.9894** | **0.2769** | **2.04× (quiet) / 1.85× (A/B vs Phase-1)** |

## Promotion gate verification (merged main, full `phase2_gate.py` PASS)
1. Golden fixtures: **19/19 PASS**, gesture/status 19/19 exact, pointer max **0.9894 px** (≤1.0),
   hidden meanAbs avg 0.0472, layout/pixels bit-exact.
2. WS trace replay: **8/8 actions, 90/90 acks**, gesture/status exact, pointer max **0.2769 px**
   (≤1.5), errors `[]`, infer median 72.32 ms (min 71.57).
3. Official `dexter_client` e2e PASS; `scripts/test_open_skydive_wire.py` PASS (`ok:true, errors:[]`).
4. 500 steps: **500/500**, RSS growth 0.25%, peak **1369.0 MB** (≤1650), p50 72.96 / p95 73.65
   (**p95−p50 = 0.69 ms** ≤2), fds stable, SIGTERM close 4410 rc0; `MTL_SHADER_VALIDATION=1`
   **5/5 PASS rc0**.
5. Interleaved A/B vs `7de70c4` baseline: client p50 137.12→80.81 ms (1.697× vs Phase-1 baseline;
   p95 87.52), infer p50 79.75/p95 86.24, RSS 1368.8 MB. FP16 fallback (`DEXTER_FP16=1`):
   19/19 parity, replay 8/8 max 0.059 px, latency ~120.9 ms. Sidecar format unchanged;
   `scripts/prepare_model.py` unchanged/1-command reproducible.

## Dead ends logged in this phase (see DEAD_ENDS.md)
- Chunkwise parallel GDN (C=32 WY): numerically close but 8.7 ms precompute + 13.9 ms chunk state =
  22.6 ms vs 14.1 ms sequential → language 54.5 ms (+8.5 ms); reverted. Other direct GDN recurrence
  layouts (8-lane, warp-4-lane, no-shared, stride-36, cached-k) all slower.
- Full INT8 expansion to FullAttn k/v/o / GDN out_proj: saves only ~0.7–1.0 ms but flips
  drag_slider_f001 ~111–122 px; only tiny layer23.o_proj passed (~0.08 ms, rejected).
- INT8 ViT attention QK (int8×int8 QK + FP16 PV): −0.8 ms pair but flips drag_slider_f001 111.7 px;
  INT8 QK+PV gross −1.5 ms minus 0.6–0.7 ms V-quant → <1 ms net, reverted; attention tile/barrier
  variants neutral/slower; RoPE standalone slower (bandwidth-bound).
- Single-CB pipeline saved ~1–2 ms (not 4+); after FP16 kernels it is at the tensor-core ceiling
  (~24 TFLOPS attention, ~54 TOPS int8 GEMMs). Additional register/threadgroup micro-opts <1.5 ms
  reverted; MTL timestamp counter sampling unsupported on this device (xctrace not usable headless).
- P95 residual in 30 Hz A/B is shared-host CPU preemption bursts (GPU time steady ~80 ms while CPU
  prep/heads/encode spike together); 500-step p95−p50 is 0.69 ms.

## Final commit & launch
- Final commit: see `git log -1` (Phase 3 docs commit on top of `651354c`).
- Launch (default FWHT hybrid, single-CB): `DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running`
- FP16 fallback: prepend `DEXTER_FP16=1`.
- `scripts/run_with_skydive.sh` and `scripts/test_open_skydive_wire.py` pass cleanly.
