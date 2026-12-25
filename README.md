# dexter-metal

Standalone zero-dependency C++20 + Metal 4.1 inference server for [`SteelmanLabs/Dexter-1-0.8B`](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) (`Qwen3.5` ViT + GatedDeltaNet/GQA) — a drop-in binary MessagePack WebSocket replacement for the official MLX server and [`Steelman-Labs/open-skydive`](https://github.com/Steelman-Labs/open-skydive).

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square)
![Metal 4.1](https://img.shields.io/badge/Metal-4.1-000000?style=flat-square)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-arm64-555555?style=flat-square)
![Zero Runtime Dependencies](https://img.shields.io/badge/runtime%20deps-zero-2ea44f?style=flat-square)
![Drop-in open-skydive](https://img.shields.io/badge/open--skydive-drop--in%20v106-1f6feb?style=flat-square)
[![License: Apache 2.0-NC](https://img.shields.io/badge/license-Apache%202.0--NC-red?style=flat-square)](https://github.com/try-works/apachenc/blob/main/LICENSE)

- **`72.55 ms` sustained p50 (`2.05×` faster than MLX)** / **`81.25 ms` paced 30 Hz client A/B (`1.83×`)**
- **`1368 MB` peak RSS** (`−555 MB` / `−29%` vs official MLX `1922.5 MB`)
- **Strict parity:** `19/19` golden frames (`0.9894 px` max drift), `8/8` WS replay actions (`0.2769 px` max), `MTL_SHADER_VALIDATION=1` clean
- **Drop-in `open-skydive` integration** (`DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws`, 1-command launcher `./scripts/run_with_skydive.sh`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/latency_and_rss_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/latency_and_rss_light.png">
  <img alt="dexter-metal vs. Official MLX — Latency and Peak RSS" src="docs/assets/latency_and_rss_light.png" width="100%">
</picture>

## Benchmarks vs. Official MLX

Measured on Apple M5 Pro (20-core GPU, 48 GB unified memory, macOS 27.2.1 / Metal 4.1) under exclusive `/tmp/m5_gpu.lock` with no sibling GPU jobs, 20 s cooldown before the timed block, 3 s cooldown between blocks, and a fresh server per block. Full protocol and logs: [`.research/CLEAN_AB_RESULTS.md`](.research/CLEAN_AB_RESULTS.md) and [`.research/PHASE3_RESULTS.md`](.research/PHASE3_RESULTS.md).

| Implementation | Client A/B p50 / p95 (3×120) | Sustained 500-step p50 / p95 | Peak RSS (A/B) | Golden / Replay max px | Speedup vs MLX (A/B / 500-step) |
|---|---:|---:|---:|---:|---:|
| Official MLX | 148.63 / 150.24 ms | 148.90 / 149.94 ms | 1922.5 MB | baseline | 1.00× / 1.00× |
| `dexter-metal` FP16 (`DEXTER_FP16=1`) | 119.92 / 120.54 ms | 120.30 / 120.79 ms | 1799.3 MB | 0.16 / 0.0385 px | 1.24× / 1.24× |
| **`dexter-metal` Default (W8A8)** | **81.25 / 87.06 ms** | **72.55 / 72.76 ms** | **1368.4 MB** | **0.9894 / 0.2769 px** | **1.83× / 2.05×** |

Sustained 500-step back-to-back inference (`pacing 0`) hits `72.55 ms` p50 (`min 71.55 ms`, `p95 − p50 = 0.21 ms`, `ps` peak RSS `1367.2 MB`). The paced 30 Hz client A/B requests every 4 frames (`~133 ms` intervals), so it reads `81.25 ms` p50 (`min 72.61 ms`, `p95 87.06 ms`) due to inter-frame GPU idle / P-state wake and pacing overhead between request chunks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stage_breakdown_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stage_breakdown_light.png">
  <img alt="dexter-metal Step 0 vs. Phase 3 Stage Breakdown" src="docs/assets/stage_breakdown_light.png" width="100%">
</picture>

Charts are regenerated from the verified benchmark logs with `uv run --with matplotlib --with numpy --with pillow python3 scripts/generate_readme_charts.py`.

<details>
<summary>Trial-by-trial A/B logs, Phase 3 stage breakdown, and dead ends</summary>

### Clean A/B trials (`scripts/bench_ab.py`, HEAD `ca7823f`)

| Arm | Trial p50 (ms) | Median p50 | Trial p95 (ms) | Median p95 | Min |
|---|---|---:|---|---:|---:|
| Official MLX | 148.17, 148.80, 148.63 | **148.63** | 150.24, 151.46, 149.59 | **150.24** | 147.70 |
| `dexter-metal` FP16 (`DEXTER_FP16=1`) | 119.84, 120.17, 119.92 | **119.92** | 120.61, 120.54, 120.50 | **120.54** | 119.01 |
| `dexter-metal` Default (`ca7823f`) | 81.46, 81.25, 80.45 | **81.25** | 87.06, 87.22, 87.01 | **87.06** | 72.61 |

500-step continuous runs (`scripts/run_500_steps.py`, 4 obs/step, pacing 0):

| Arm | p50 ms | p95 ms | Min ms | Peak RSS (`ps`) | Growth | Errors |
|---|---:|---:|---:|---:|---:|---|
| Official MLX | 148.90 | 149.94 | 147.69 | 1029 MB (bench peak 1922.5 MB) | — | `[]` |
| `dexter-metal` FP16 | 120.30 | 120.79 | 118.73 | 1801.5 MB | 0.02% | `[]` |
| `dexter-metal` Default | **72.55** | **72.76** | **71.55** | **1367.2 MB** | 0.25% | `[]` |

The stretch target of `<60 ms` p50 was not reached; additional precision/kernel cuts failed strict parity or regressed latency.

### Step 0 (`7de70c4`) to Phase 3 (`ca7823f` / `95d23d7`) per-stage breakdown

Measured on golden fixture `click_save_f002` (`T=1117`, `1366×768` capture). Details in [`.research/PHASE3_STEP0.md`](.research/PHASE3_STEP0.md) and [`.research/PHASE3_RESULTS.md`](.research/PHASE3_RESULTS.md).

| Bucket | Step 0 (`7de70c4`) | Phase 3 | Delta | Notes |
|---|---:|---:|---:|---|
| CPU prep + patchify | 1.51 ms | 1.51 ms | 0.00 ms | bit-exact, unchanged |
| ViT frame+fovea (packed pair) | 29.35 ms | **25.34 ms** | **−4.01 ms** | packed `encode_pair_into`, fused INT8 QKV+RoPE, `BQ64/BK128/SG8` attention |
| Language backbone | 51.94 ms | **44.28 ms** | **−7.66 ms** | expanded FWHT W8A8 (17/18 GDN + `q_proj` + MLP), `BM32` INT8 GEMM, 128-key MPP flash |
| Heads + postprocess (CPU) | 0.71 ms | 0.69 ms | −0.02 ms | persistent `HeadScratch` + vDSP |
| Stage sum | 83.51 ms | **71.82 ms** | **−11.69 ms** | |
| Orchestration / upload / sync / WS | ~2.8 ms | **~1.1 ms** | −1.7 ms | single CB/step, no fp16→fp32 roundtrip, persistent buffers, MRoPE cache |
| 500-step quiet p50 / p95 | 85.41 / 85.96 ms | 72.96 / 73.65 ms | −12.45 / −12.31 ms | Phase 3 merge gate (`ca7823f` clean block: 72.55 / 72.76 ms) |
| Peak RSS | 1528.3 MB | **1369.0 MB** | −159 MB | `ca7823f` clean block: 1368.4 MB |

Phase 3 language sub-buckets (ms): W8A8/FP16 GEMMs `19.57`, GDN delta recurrence `13.82`, flash attention `2.35`, conv1d+SiLU+L2 `2.22`, swiglu+FWHT+quant `1.98`, GDN gated-norm+FWHT `1.33`, RMSNorm/FWHT/final norm `0.65`, GDN gates `0.36`, attn prep/gate `0.19`, embed/residual/dispatch `~2.46`. ViT sub-buckets: FP16 attention `~10.4 ms` (`~24 TFLOPS` of `31.6` peak), INT8 GEMMs `~13 ms` (`~54 TOPS`), epilogue/quant `~2 ms`.

### Key dead ends (reverted / gated out)

See [`.research/DEAD_ENDS.md`](.research/DEAD_ENDS.md) for the full log:

- **Naive unrotated W8A8:** fast (~83.8 ms), but fails recorded WS replay (`16.25 px` and `5.49 px` drift, `6/8` pass) due to near-tie soft-argmax flips; superseded by FWHT `B=256` rotation.
- **Chunkwise parallel GDN (`C=32` WY):** `8.7 ms` precompute + `13.9 ms` chunk state = `22.6 ms` vs `14.1 ms` sequential recurrence (language `54.5 ms`, `+8.5 ms`). Alternative direct recurrence layouts (8-lane, warp 4-lane, no-shared, stride-36, cached-k) were all slower.
- **INT8 ViT attention:** `int8×int8` QK + FP16 PV saved `0.8 ms`/pair but flipped `drag_slider_f001` by `111.7 px`; INT8 QK+PV netted `<1 ms` after `0.6–0.7 ms` V-quant overhead.
- **FullAttn `k/v/o` / extra GDN INT8 expansion:** saved only `~0.7–1.0 ms` language and flipped `drag_slider_f001` by `~111–122 px` (only `layer23.o_proj` passed at `~0.08 ms`, rejected).
- **Cross-step full-frame ViT cache:** inapplicable because Dexter-1 stacks `F(t−200ms)` and `F(t)` along `temporal_patch_size=2` into a single ViT pass; only linear `patch_embed` (`<1 ms`) is cacheable.
- **Vectorized conv+L2:** changes L2 reduction order and flips `drag_slider_f001`.
- **Fused 2048-wide FWHT producers:** caused nondeterministic threadgroup corruption (`~30%` of runs).

</details>

## Architecture & Why It's Fast

```mermaid
flowchart LR
  Prep["CPU Prep & Patchify (1.51 ms)"]
  subgraph CB["Single Metal 4.1 Command Buffer"]
    direction LR
    ViT["Packed Frame+Fovea ViT (25.34 ms, fused INT8 QKV+RoPE)"]
    Lang["FWHT W8A8 Language Backbone (44.28 ms, 17/18 GDN + BM32 INT8 GEMM + 128-key MPP FlashAttention, FP16 skip-list)"]
    ViT --> Lang
  end
  Heads["FP32 Heads & MessagePack WS Response (0.69 ms)"]
  Prep --> CB --> Heads
```

- **Zero runtime dependencies:** pure C++20/ObjC++ against macOS system frameworks (Metal 4.1 / MPP headers, Foundation, Accelerate, ImageIO/CoreGraphics) plus an in-tree patched `stb_image.h` for bit-exact JPEG decoding; POSIX HTTP/1.1 + RFC6455 WebSocket + MessagePack server (`~0.34 ms` WS overhead).
- **FWHT `B=256` W8A8 + surgical FP16 skip-list:** offline block-wise Fast Walsh-Hadamard Transform rotation suppresses activation outliers so `int8×int8` MPP tensor-core GEMMs hold strict pointer parity. Language runs MLP, FullAttn `q_proj`, and 17/18 GDN projections in INT8 while keeping FullAttn `k/v/o` and small GDN layer-1/2 exceptions in FP16; ViT runs all 12 blocks and merger in INT8 with FP16 `patch_embed`.
- **Single command buffer, zero token roundtrip:** `encode_pair_into` packs frame (`N=1920`) and fovea (`N=1764`) ViT passes ahead of the 24-layer backbone in one Metal CB with one `waitUntilCompleted`. Heads read the shared hidden buffer directly with no FP16-to-FP32 token roundtrip or DtoH copy; MRoPE tables and scratch buffers stay persistent across steps.
- **Peak RSS release (`1368 MB`):** staging Metal buffers releases per-tensor source `mmap` pages immediately and unmaps `weights.bin` after initialization (FP32 head weights live on the heap), cutting peak RSS by `−555 MB` (`−29%`) vs official MLX (`1922.5 MB`).
- **Protocol v106 concurrency:** single-occupant by protocol spec — in the 3-agent probe ([`.research/MULTI_AGENT_PROBE.md`](.research/MULTI_AGENT_PROBE.md)), 2 of 3 simultaneous clients are refused with close `1008` (`"another client is connected to this server"`), while sequential sessions run cleanly at `~1365 MB` RSS with no state bleed. Multi-cursor setups run parallel `dexter-server` instances on separate ports (`~1.37 GB` each vs `~1.92 GB` MLX).

## Quickstart & `open-skydive` Drop-in

Requirements: macOS arm64, Xcode command-line tools (`clang++`, Metal SDK headers supporting `MTLLanguageVersion4_1`), CMake ≥ 3.20. Offline `/usr/bin/metal` is not required; shaders compile at runtime via `MTLDevice`.

### 1. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

Produces `build/dexter-server`, `build/dexter_parity`, `build/test_preproc`, `build/test_vision`, and `build/test_text`.

### 2. Prepare model weights

```bash
python3 scripts/prepare_model.py
# -> models/dexter-1-0.8b/{weights.bin,tokenizer.bin,manifest.json,model_settings.json,
#                          weights_i8_lang.bin,weights_i8_vision.bin}
```

Downloads `SteelmanLabs/Dexter-1-0.8B` from Hugging Face (resumable; pass `--raw-dir DIR` to reuse a local snapshot or `--force` to rebuild), converts the checkpoint into mmap `weights.bin` + `tokenizer.bin`, and generates the FWHT `B=256` INT8 sidecars. All converters (`scripts/convert_dexter.py`, `scripts/convert_int8_lang.py`, `scripts/convert_int8_vision.py`) use Python stdlib.

### 3. Run

Start the standalone drop-in server (auto-enables FWHT W8A8 when sidecars exist):

```bash
DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server \
  --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
```

Or launch both `dexter-server` and `open-skydive` in one command (waits for readiness, tears down `dexter-server` on exit):

```bash
./scripts/run_with_skydive.sh
```

For the pure FP16 fallback (no INT8 sidecars required; `119.92 ms` client / `120.30 ms` sustained, `1801 MB` RSS):

```bash
DEXTER_FP16=1 DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server \
  --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
```

<details>
<summary><code>open-skydive</code> <code>.env</code> template and CLI / environment overrides</summary>

Clone and install [`Steelman-Labs/open-skydive`](https://github.com/Steelman-Labs/open-skydive) next to this repo (or point `SKYDIVE_DIR` at your checkout):

```bash
git clone --recurse-submodules https://github.com/Steelman-Labs/open-skydive.git
cd open-skydive
uv sync --extra gigaam
# macOS 27 workaround: torch 2.16.0 fails LSTM under inference on CPU; 2.10.0 works.
uv pip install "torch==2.10.0"

cat > .env <<'EOF'
# REQUIRED: planner LLM endpoint (OpenAI-compatible Responses API)
OPENAI_BASE_URL=
OPENAI_API_KEY=
OPENAI_MODEL=
OPENAI_MODEL_PARAMS={}

# dexter-metal (default FWHT W8A8)
DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws
DEXTER_POINTER_TIMEOUT_S=2
DEXTER_IDLE_TIMEOUT_S=0.5
WAIT_STILL_S=1.0
DEXTER_POINTER_RETRIES=4
DEXTER_IDLE_REPLAYS=3
DEXTER_API_KEY=

# Local CPU speech: GigaAM v4_rnnt (Russian + English streaming)
SPEECH_BACKEND=gigaam
SPEECH_MODEL=v4_rnnt
LISTEN_SHORTCUT=alt_r
EOF
```

`open-skydive` requests macOS Screen Recording and Accessibility permissions on first launch. See [`.research/local_skydive_bridge.md`](.research/local_skydive_bridge.md) for the Responses API contract and local bridge design.

| Flag / Env var | Default | Purpose |
|---|---|---|
| `--keep-running` | off | Keep server alive indefinitely instead of idle auto-stop |
| `--idle-stop-min M` | `15` | Stop automatically after `M` idle minutes (when not `--keep-running`) |
| `--key KEY` / `DEXTER_SERVER_KEY` | unset | Require bearer auth matching `KEY` |
| `--settings FILE` / `DEXTER_MODEL_SETTINGS` | `<weights>/model_settings.json` | Override model settings JSON |
| `DEXTER_FP16=1` | `0` | Force pure FP16 path (bypass INT8 sidecars) |
| `DEXTER_LANG_INT8=0\|1` | auto | Force-disable or enable language W8A8 sidecar |
| `DEXTER_VISION_INT8=0\|1` | auto | Force-disable or enable vision W8A8 sidecar |
| `DEXTER_LANG_INT8_PATH` | `<weights>/weights_i8_lang.bin` | Custom path to language INT8 sidecar |
| `DEXTER_VISION_INT8_PATH` | `<weights>/weights_i8_vision.bin` | Custom path to vision INT8 sidecar |
| `DEXTER_NO_SINGLE_CB=1` | `0` | Disable single-CB fusion and use legacy multi-CB dispatch |
| `SKYDIVE_DIR` | `../open-skydive` | Checkout path used by `./scripts/run_with_skydive.sh` |
| `DEXTER_PORT` | `8765` | Port used by `./scripts/run_with_skydive.sh` / launcher script |

</details>

## Correctness & Verification

All promotion gates pass on merged `main` (see [`.research/PHASE3_RESULTS.md`](.research/PHASE3_RESULTS.md) and [`.research/CLEAN_AB_RESULTS.md`](.research/CLEAN_AB_RESULTS.md)):

| Gate | Result | Notes |
|---|---|---|
| Golden fixtures (`tests/golden/`) | **19/19 PASS** | gesture/status 19/19 exact, pointer max `0.9894 px` (`≤ 1.0 px`), hidden meanAbs avg `0.0472`, layout/pixels bit-exact |
| Recorded WS trace replay | **8/8 actions, 90/90 acks** | gesture/status exact, pointer max `0.2769 px` (`≤ 1.5 px`), errors `[]`, infer median `72.32 ms` (min `71.57 ms`) |
| 500-step soak (`pacing 0`) | **500/500 PASS** | `0.25%` RSS growth, peak `1367.2 MB` (`ca7823f` clean) / `1369.0 MB` (merge gate), `SIGTERM` close `4410` rc `0` |
| Official `dexter_client` e2e | **PASS** | unchanged official client against `dexter-server` |
| `scripts/test_open_skydive_wire.py` | **PASS** | `ok: true, errors: []` with headless fake desktop adapter |
| `MTL_SHADER_VALIDATION=1` | **5/5 PASS (rc 0)** | clean shader validation run |
| FP16 fallback (`DEXTER_FP16=1`) | **19/19 golden, 8/8 replay** | `0.16 px` golden / `0.0385 px` replay, `120.30 ms` sustained p50 |

```bash
python3 scripts/check_parity.py --binary build/dexter_parity \
  --golden-dir tests/golden --model-dir models/dexter-1-0.8b
bash scripts/validate_shaders.sh
python3 scripts/replay_ws_trace.py --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" --server-cwd .
python3 scripts/run_e2e_client.py --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running"
python3 scripts/run_500_steps.py --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" --steps 500
python3 scripts/phase2_gate.py --workdir . --candidate-cmd "<server cmd>" --steps 500
"$OPEN_SKYDIVE_DIR/.venv/bin/python" scripts/test_open_skydive_wire.py \
  --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running"
```

Golden fixtures (`tests/golden/`, 19 captures + recorded official WS trace) are generated with `scripts/gen_golden.py` from the official MLX server and are gitignored due to size. Wrap GPU benchmarks in `python3 scripts/gpu_lock.py -- <cmd>` to serialize access via `/tmp/m5_gpu.lock`.

## Layout

- `docs/assets/` — light/dark README charts (`latency_and_rss_{dark,light}.png`, `stage_breakdown_{dark,light}.png`).
- `src/`, `include/dexter/` — C++20/ObjC++ engine, preprocessing, BPE tokenizer, MessagePack codec, POSIX WebSocket server.
- `shaders/` — Metal 4.1 MPP kernels (vision, language backbone, FWHT-rotated W8A8).
- `scripts/` — model converters, parity/bench/gate harnesses, chart generator, `open-skydive` launcher.
- `tests/golden/` — generated golden fixtures and recorded WS trace (gitignored).
- `.research/` — protocol/architecture spec (`dexter_spec.md`), clean A/B logs (`CLEAN_AB_RESULTS.md`), Phase 0–3 reports, 3-agent probe (`MULTI_AGENT_PROBE.md`), dead ends (`DEAD_ENDS.md`), local bridge notes (`local_skydive_bridge.md`).
