# Phase 2 results — optimized dexter-metal server (M5 Pro, macOS 27.2.1, Metal 4.1)

Date: 2026-12-25. All timings were taken under `/tmp/m5_gpu.lock`; another optimization swarm
was active on the same GPU throughout the session, so interleaved A/B medians/minima are reported
alongside quiet-window absolute numbers. Golden fixtures: 19 fires across 5 trajectories
(`tests/golden/`) plus recorded official WS trace (`tests/golden/ws_trace.bin`, 8 actions, 90 obs).

## What shipped (default = parity-clean optimized FP16)
1. **CPU preprocessing rewritten** (Track prep_opt): NEON bit-exact JPEG decode/IDCT/resampler,
   fused row RGB conversion + fovea crop + AA-bilinear resize, NEON vertical resize, vectorized
   fp16 patchify, persistent worker pool, reusable thread_local buffers, tokenization caches.
   Prep p50: **5.30 ms → 1.49 ms** (1366×768, 30 iters; 6.59 → ~1.70 ms at 1512×982), still
   **bit-exact** on 19/19 fixtures (all diffs 0, fp16 patch bits 0 mismatches).
2. **Vision FP16 path improvements** (from Track vision_int8 branch): removed duplicate `proj` GEMM
   dispatch per block (~52 GFLOP/step), precomputed cooperative-tensor index maps + full-tile fast
   path in attention, paired RoPE kernel, private storage buffers. Without duplicate GEMM it was
   ~2.6 ms; with attention/RoPE opts vision FP16 p50 **48.66 → 41.71 ms** at identical parity
   (maxAbs 0.0078–0.0156, min cosine 0.9999993 vs golden).
3. **W8A8 INT8 MPP engines implemented but gated OUT of default** (see Dead Ends):
   - Language: all 150 linear weights int8 per-output-channel + per-token activation quant,
     fused norm/quant, MPP `matmul2d<int8_t,int8_t>` int32->half epilogue; 82.1 → **46.4 ms** (1.77×).
   - Vision: 51 linear weights int8, fused LN+quant/residual, specialized epilogue GEMMs;
     FP16 21.75+19.96 → **15.3+14.0 ms** (1.42–1.62×).
   - Sidecars: `models/dexter-1-0.8b/weights_i8_lang.bin` (498.6 MB, `scripts/convert_int8_lang.py`)
     and `weights_i8_vision.bin` (99.1 MB, `scripts/convert_int8_vision.py`); opt-in via
     `DEXTER_LANG_INT8=1 DEXTER_VISION_INT8=1` (default off after strict parity gate).
4. **Server / harness**: lock-guarded interleaved A/B bench (`scripts/bench_ab.py`), stage bench
   (`scripts/stage_bench.py`), full candidate gate (`scripts/phase2_gate.py`: parity, replay, e2e,
   500-step RSS/fd, MTL_SHADER_VALIDATION=1, A/B), flat ~0.34 ms WS overhead.

## Final end-to-end step latency (p50 / p95, ms)

| variant | prep | ViT frame+fovea | language | heads | server inference p50/p95 | client step p50/p95 | 500-step p50/p95 | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official MLX server (`--device mlx`, quiet) | 8.06* | 27.52+25.31* | 93.02* | 2.50* | **148.54 / 150.12** | **149.22 / 153.14** | — | 1948.7 MB |
| Official MLX runner in-process (Phase 0) | 8.06 | 52.83 | 93.02 | 2.50 | 153.54 (runner p50) | — | — | — |
| dexter-metal FP16 Phase-1 | 6.85 | 48.66 | 83.29 | 1.72 | **136.49 / 136.89** | **136.83 / 137.37** | — | 3406.8 MB |
| **dexter-metal optimized default (FP16)** | **1.49** | **41.71** | **82.35** | **1.57** | **127.09 / 127.41** | **127.44 / 127.83** | **128.21 / 129.23** | **3430.6 MB** |
| W8A8 INT8 opt-in (not parity-clean) | 1.49 | 29.60 | 46.40 | 1.51 | 83.18 / 92.59 | 83.78 / 93.63 | 79.89 / 80.35 | 1876.8 MB |

\* Phase-0 in-process official MlxRunner breakdown (same weights/frames); official server bench was
4–5 calls per 90-frame run, quiet-window client p50/p95 149.22/153.14 ms. Interleaved A/B in the
final gate: baseline Phase-1 136.83 → default optimized **127.44 ms** p50 (1.074×), p95 137.37 →
127.83 ms; primary RTX-4090 real-time budget **<=133 ms met** (client p50 127.4, p95 127.8).
Stretch <90 ms was achieved only by W8A8, which fails the strict pointer-parity gate.

## Strict parity report — default optimized build (`build/dexter_parity`, full gate PASS)
- **Golden fixtures: 19/19 PASS** — layout exact (token_ids compact TEXT bank, segment, index,
  positions, image_positions/sizes bit-exact), pixels maxAbs 0 (bit-exact), vision token maxAbs
  <=0.01562 & cosine >=0.9999990, hidden meanAbs ~0.0033 / cosine >=0.9999994, gesture 19/19 exact,
  step_status 19/19 exact, pointer error max ~0.19 px (gate <=2 px), actions maxAbs <1e-3.
- **Recorded official WS trace replay**: actions 8/8 OK, obs_ack 90/90, max pointer error **0.0385 px**,
  errors [].
- **Official Python `dexter_client` e2e** (fake adapter, synthetic Save button): PASS,
  model dexter-1-0.8b, protocol 106, BatchStatus.COMPLETE, PointerEnd released, left press (600,419),
  no errors.
- **500 continuous steps**: 500/500 calls, 2000 obs, RSS growth 0.19% after warmup (peak 3430.6 MB),
  fds constant 20, SIGTERM close 4410 rc 0.
- **`MTL_SHADER_VALIDATION=1`**: 5/5 PASS (test_preproc, test_vision, test_text, dexter_parity first
  fixture, 3-step server smoke) rc 0.
- W8A8 opt-in result: 19/19 golden fixtures PASS (pointer max 1.19 px, gesture/status exact), but
  recorded WS trace replay FAILS 2/8 actions (pointer px 16.25 and 5.49 at read_frame_id 72/84)
  due to discrete soft-argmax near-tie flips from hidden drift meanAbs ~0.108 vs 0.003 FP16; see
  `DEAD_ENDS.md`. Therefore default stays FP16 optimized; INT8 remains opt-in experimental.

## Deliverable
- **Peak RSS**: 3430.6 MB default FP16 optimized (official MLX 1948.7 MB; W8A8 opt-in 1876.8 MB).
- **One-line launch (compatible with open-skydive / official dexter_client)**:
  ```
  DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
  ```
- W8A8 experimental launch (after generating sidecars):
  ```
  DEXTER_LANG_INT8=1 DEXTER_VISION_INT8=1 ./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
  ```
- Rebuild: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8`.
- Final gate command: `python3 scripts/phase2_gate.py --workdir . --candidate-cmd "<server cmd>" --baseline-cmd "/tmp/dexter_baseline_server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" --steps 500 --trials 3 --frames 120`.

## Ranked remaining headroom (not taken, time-boxed)
1. FP16 effective throughput is ~14.5–19.7 TFLOPS vs ~31 TFLOPS MPP peak; better GEMM tiling
   (BM/BN/BK, double-buffer, persistent weights, fused residual/norm) could cut language+vision
   FP16 by ~1.3–1.5× (~95–100 ms total) while preserving exact parity.
2. Accuracy-preserving INT8: SmoothQuant calibration or per-K-group scales (64–128) to reduce
   hidden drift below ~0.01 so near-tie pointer flips disappear; or two-term residual activation
   quant. Current per-row W8A8 is too lossy for strict pointer parity.
3. Single command buffer per step (currently 3 CBs + 3 waits: ViT frame, ViT fovea, backbone) and
   GPU->CPU token roundtrip/CPU heads fusion: estimated ~2–4 ms, not a 2× lever.
4. Cross-step full-frame ViT cache is not applicable (temporal stack in one ViT pass; see DEAD_ENDS).
   B=2..4 batching not recommended (single occupant, 30 Hz single outstanding request, M=1117
   already large, latency would worsen).
5. RSS: avoid duplicate weight copies (1.71 GB mmap touched + 1.71 GB Metal copies; zero-copy
   page-aligned weight buffers could cut RSS ~1.5 GB) — no speed impact.
