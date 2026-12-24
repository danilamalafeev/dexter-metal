# Phase 2 baseline snapshot — Phase-1 main (`d4c5663`) + verification tooling

Host: Apple M5 Pro (20-core GPU, 48 GB unified memory, measured DRAM read ceiling 289.30 GB/s).
Worktree: `w2_verify_ab` (branch off Phase-1 main `d4c5663`, no core C++ edits).

## 1. Snapshot artifacts & hashes

Build command (worktree):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8
cp build/dexter-server /tmp/dexter_baseline_server
```

| artifact | path | sha256 |
|---|---|---|
| baseline server | `/tmp/dexter_baseline_server` | `909502f44e0ff7c88e8e9bda2b0ba44f4b034472bec2d2be3d47a5a7a8ad035b` |
| worktree server | `build/dexter-server` | `909502f44e0ff7c88e8e9bda2b0ba44f4b034472bec2d2be3d47a5a7a8ad035b` |
| parity binary | `build/dexter_parity` | `962c199d2f9d3897891cc7f80787f2c5869ab420505c29f95eba61e0fbcc779f` |
| text bench | `build/test_text` | `88c50ee20d11ecb3dc405872ceef1f7804c04f7a726ed40440b989da8a8a3e8e` |
| vision bench | `build/test_vision` | `ab2c5621e59998bcd9108be10aaba0deac9df4030774e076f5eead7fbfe520dc` |
| preproc test | `build/test_preproc` | `636cf2a21f782e22d800055273c99752c2dd65688ed362485caf75120ca2cd70` |
| weights.bin (model) | `/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b/weights.bin` | `13365338130bd1f4494d6a854d84d5c776751fc9864be9d131619a7972daee31` |
| tokenizer.bin | `.../dexter-1-0.8b/tokenizer.bin` | `13f174435e5b53b8bba2ef995c603b2fd091ac958023be96b2bcb0593f34e292` |
| model manifest.json | `.../dexter-1-0.8b/manifest.json` | `24b597be8c1e332d399a13e3dff3b8d7f0d97cf753f1bda10eeef233f7dfe7bc` |
| model_settings.json | `.../dexter-1-0.8b/model_settings.json` | `146b585d31163b9bcbf77fc222749784cab5456b2e82eda86dbd9467027a5f3c` |

Build commit: `d4c5663b87842ff16af6a51d8320f9517beba022` (Phase 1 results report).
Weights: 486 tensors, 1710.4 MB (`vis` 201.2 MB, `embed_tokens` 508.6 MB, language excl. embed 996.3 MB, heads 4.3 MB; 1705.9 MB fp16 + 4.5 MB fp32).
Golden fixtures (read-only): `/Users/danilamalafeev/Documents/dexter-metal/tests/golden/` (19 fixtures + `ws_trace.bin`).

## 2. GPU contention context (important)

The GPU is shared with another active swarm (`bonsai2_llm` from `ternary module/.worktrees/w6_*`).
All runs were wrapped with `python3 /Users/danilamalafeev/Documents/dexter-metal/scripts/gpu_lock.py -- <cmd>`
and the harnesses were called with `--no-lock` to keep a single lock acquisition. The other swarm does
not take `/tmp/m5_gpu.lock`, so it inflates absolute timings intermittently:

- Quiet windows (measured below): our FP16 server inference **p50 136.4 ms** / client **136.7 ms**;
  official MLX server inference p50 **148.5 ms** / client **149.2 ms**.
- Contended window (during `bench_ab --ab` baseline-vs-baseline): our FP16 server p50 **193–506 ms** in
  individual 90-frame trials; Phase-1 record notes official MLX server p50 ~262 ms under the same
  contention. Contention varies trial-to-trial by >3x, so only interleaved A/B comparisons are
  trustworthy; absolute numbers should be re-measured in a quiet window for final reporting.

## 3. Official MLX reference

Quiet in-process runner (Phase 0, 1366×768, 1117-token prefix, 12 iters after 3 warmups):

| phase | p50 ms | p95 ms |
|---|---:|---:|
| prep | 8.06 | 8.87 |
| ViT frame | 27.52 | 27.79 |
| ViT fovea | 25.31 | 26.08 |
| language backbone | 93.02 | 94.12 |
| heads + decode | 2.50 | 3.10 |
| **runner total** | **153.54** | **154.90** |

Official `dexter-server --device mlx --keep-running`, measured with `scripts/bench_ab.py --official`
(quiet window, 90 frames, 30 Hz single-outstanding client, 18 requests):

| metric | value |
|---|---:|
| client latency p50 / p95 (ms) | 149.22 / 153.14 |
| client latency min / max (ms) | 148.52 / 153.99 |
| server inference_ms p50 / p95 (ms) | 148.54 / 150.12 |
| server inference_ms min / max (ms) | 147.93 / 153.36 |
| peak RSS (MB) | 1948.7 |
| ready / handshake / warmup (s) | 3.408 / 0.180 / 0.178 |
| actions / requests | 18 / 18, errors `[]` |

(Phase 0 also recorded official WS client p50 191–237 ms / server call median ~165 ms in an earlier
window; current quiet window is faster at ~149 ms.)

## 4. dexter-metal FP16 stage timings

Measured with `scripts/stage_bench.py` (single fixture `click_save_f002`, 1366×768, T=1117).
`dexter_parity` is one fire per fresh process (cold first kernel dispatch per process), so its
per-stage numbers include ~+15 ms on the first ViT encode and ~+22 ms on the first backbone per process
(server warmup hides this). `test_text --bench` and `test_vision --bench` are warmed steady-state.

**Steady-state compute (warmed, canonical):**

| stage | n | p50 ms | p95 ms | min ms | max ms | mean ms |
|---|---:|---:|---:|---:|---:|---:|
| prep (`dexter_parity`) | 9 | 6.85 | 7.27 | 6.68 | 7.34 | 6.92 |
| ViT frame (`test_vision` 10 iters) | 10 | 25.48 (med) | - | 25.28 | - | 25.48 |
| ViT fovea (`test_vision` 10 iters) | 10 | 23.18 (med) | - | 23.10 | - | 23.18 |
| ViT total (`test_vision`) | 10 | 48.66 (sum med) | - | 48.39 | - | 48.67 |
| language backbone (`test_text --bench`) | 16 | 83.29 | 84.34 | 82.44 | 84.48 | 83.2 |
| heads (`test_text --bench`) | 16 | 1.72 | 1.92 | 1.67 | 1.96 | 1.76 |
| **sum of warm stages** | - | **~140.5** | - | - | - | - |

Server-measured inference p50 is 136.39 ms (see §5); difference from the sum is measurement/clock noise
between separate processes. Both agree on the breakdown: prep ~5%, ViT ~35%, backbone ~61%, heads ~1%.

**Single-fire per-process (`dexter_parity`, 9 iterations):**

| stage | n | p50 ms | p95 ms | min ms | max ms | mean ms |
|---|---:|---:|---:|---:|---:|---:|
| prep | 9 | 6.85 | 7.27 | 6.68 | 7.34 | 6.92 |
| vision frame | 9 | 39.99 | 41.37 | 29.71 | 41.51 | 39.09 |
| vision fovea | 9 | 23.62 | 24.47 | 23.19 | 24.65 | 23.64 |
| vision total | 9 | 63.23 | 65.77 | 52.95 | 65.82 | 62.73 |
| backbone | 9 | 105.49 | 111.71 | 95.36 | 111.95 | 105.32 |
| heads | 9 | 2.25 | 2.50 | 2.23 | 2.51 | 2.31 |
| total | 9 | 177.89 | 186.95 | 157.35 | 187.34 | 177.28 |

Golden fixture `meta.json` (official MLX single fire timings for this fixture): prep 10.55,
vit_frame 46.16, vit_fovea 28.13, language 96.17, heads 2.69, total 183.70 ms.
All 19/19 parity fixtures PASS with the baseline binary.

## 5. Server latency, stability, RSS, startup

`phase2_gate.py` plumbing run against the baseline server (`--steps 30 --trials 1 --frames 90`,
quiet window, single lock acquisition, duration 41.38 s, overall **PASS**):

| phase | result |
|---|---|
| parity (19 fixtures) | PASS 19/19 |
| WS trace replay | PASS actions=8, obs_acks=90, max_pointer_px=0.0415, errors=[] |
| official `dexter_client` e2e | PASS model=dexter-1-0.8b, protocol=106, batch=complete, frames=28, PointerEnd released, press (604,418), errors=[] |
| 30-step stability | PASS steps=30/30, lat p50=137.14 ms / p95=138.81 ms, RSS peak 3,488,432 KB (~3406.7 MiB), growth 0.0%, fds 20 constant, SIGTERM close 4410 rc=0 |
| validation (MTL_SHADER_VALIDATION=1) | PASS 5/5 (test_preproc, test_vision, test_text, dexter_parity first fixture, server_smoke_3steps) |
| A/B baseline vs baseline | PASS 136.73 → 136.69 ms client p50 (1.000x) |

Baseline 90-frame benchmark trial (quiet, from the gate run, 18 requests):

| metric | value |
|---|---:|
| client latency p50 / p95 (ms) | 136.73 / 136.96 |
| client latency min / max (ms) | 136.31 / 137.04 |
| server inference_ms p50 / p95 (ms) | 136.39 / 136.62 |
| server inference_ms min / max (ms) | 136.02 / 136.74 |
| peak RSS (MB) | 3406.8 (steps run measured 3488432 KB) |
| ready / handshake / warmup (s) | 0.539 / 0.562 / 0.167 |
| client total for 90 frames (18 requests) | 3.166 s |
| actions / errors | 18 / 0 |

WS round-trip overhead (client latency − server inference_ms) ≈ **0.3–0.5 ms** (vs official Python
server ~20–25 ms overhead in Phase 0).

Interleaved A/B self-check under a contended interval (3 alternating 90-frame trials/arm,
`baseline` vs `baseline`): pooled client p50 224.0 vs 225.7 ms (0.992x), pooled p95 519.2 vs 509.1 ms
(1.020x), trial-median client p50 226.59 vs 225.10 ms (1.007x); individual trial p50s swung
193 → 506 ms. This validates the interleaved AB harness's ability to absorb drift and matches the
~±1-2% noise floor expected for 3×90-frame trials.

RSS contributors (source audit, see `PHASE2_PROFILE.md`): ~1.71 GB shared Metal weight buffers
(text 1.50 GB incl. 509 MB `embed_tokens`, ViT 201 MB), ~1.7 GB mapped `weights.bin` pages (two
independent mmaps, one per engine), ~167 MB scratch/grid/per-run buffers. Official MLX server RSS is
1.95 GB quiet.

Startup: server ready (TCP listen) 0.30–0.54 s; warmup probe 0.17–0.27 s; full handshake
~0.5–0.8 s (official MLX server ready 3.41 s + warmup 0.18 s).

## 6. Tool validation summary

- `scripts/bench_ab.py`: single, `--official`, and `--ab` modes validated; fixed RSS sampler /
  markdown field bugs during validation; 30 Hz single-outstanding request pacing verified
  (e.g. 90 frames @ 136 ms → 18 requests; 30 frames @ 455 ms contended → 3 requests).
- `scripts/stage_bench.py`: validated on parity + `test_text --bench` + `test_vision --bench`
  (JSON/markdown parsing, env overrides, p50/p95 aggregation).
- `scripts/phase2_gate.py`: validated with the full 6-phase gate above (`--steps 30`, overall PASS);
  all reports under `build/phase2_gate_smoke/` (gitignored).
- All GPU runs executed under `/Users/danilamalafeev/Documents/dexter-metal/scripts/gpu_lock.py -- ...`
  with `--no-lock` passed to harnesses to avoid nested lock acquisition.

### Reproduce commands

```bash
LOCK=/Users/danilamalafeev/Documents/dexter-metal/scripts/gpu_lock.py
GOLD=/Users/danilamalafeev/Documents/dexter-metal/tests/golden
MODEL=/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b

# stage timings
python3 $LOCK -- python3 scripts/stage_bench.py --no-lock --build-dir build \
  --golden-dir $GOLD --model-dir $MODEL --iters 9 --text-iters 2 --vision-iters 10

# official MLX row
python3 $LOCK -- python3 scripts/bench_ab.py --no-lock --official --label official --frames 90

# A/B baseline vs candidate (baseline cmd default points at /tmp/dexter_baseline_server)
python3 $LOCK -- python3 scripts/bench_ab.py --no-lock --ab --trials 3 --frames 120 \
  --candidate-cmd "/path/to/candidate/dexter-server --host 127.0.0.1 --port {port} --weights-dir $MODEL --keep-running" \
  --candidate-env DEXTER_LANG_INT8=1

# full gate (self-locks if gpu_lock wrapper is omitted; pass --no-lock when wrapped)
python3 $LOCK -- python3 scripts/phase2_gate.py --no-lock --workdir /path/to/candidate \
  --candidate-cmd "/path/to/candidate/build/dexter-server --host 127.0.0.1 --port {port} --weights-dir $MODEL --keep-running" \
  --env DEXTER_LANG_INT8=1 --steps 500 --trials 3 --frames 120
```
