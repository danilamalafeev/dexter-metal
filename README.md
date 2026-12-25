# dexter-metal

A standalone, zero-dependency C++20 + Metal 4.1 native WebSocket server for
[`SteelmanLabs/Dexter-1-0.8B`](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B), the
open Apache-2.0 vision-language-action model for computer use. It is a drop-in replacement
for the Python/MLX `dexter-server` on `ws://127.0.0.1:8765/ws` (protocol v106, binary
MessagePack) and speaks to the official `dexter_client` and
[`Steelman-Labs/open-skydive`](https://github.com/Steelman-Labs/open-skydive) unchanged.

Target: Apple M5 Pro (20-core GPU, 48 GB unified memory, macOS 27.2.1 / Metal 4.1). No
third-party libraries are linked or required at build or runtime — only macOS system
frameworks (Metal, MetalPerformancePrimitives headers, Foundation, Accelerate, ImageIO/CoreGraphics)
and the C++20 standard library. A single vendored `stb_image.h` (patched for bit-exact
libjpeg-compatible JPEG decoding) is compiled in-tree.

## Phase 2.5 performance (final)

All figures on M5 Pro with `/tmp/m5_gpu.lock` held; another benchmark shared the GPU during
the session, so latencies are interleaved A/B medians/quiet-window p50/p95. The official MLX
row is the Python/MLX `dexter-server --device mlx` reference.

| implementation | client step p50 / p95 (clean 3×120 A/B) | 500-step p50 / p95 | peak RSS | golden fixtures | WS trace replay | speedup vs MLX |
|---|---:|---:|---:|---:|---:|---:|
| Official MLX server | 148.6 / 150.2 ms | 148.9 / 149.9 ms | 1923 MB | baseline | baseline | 1.00× |
| **dexter-metal FP16** (`DEXTER_FP16=1`) | 119.9 / 120.5 ms | 120.3 / 120.8 ms | **1801 MB** | 19/19, max **0.16 px** | 8/8, max **0.04 px** | 1.24× |
| **dexter-metal default** (Phase 3: packed ViT + expanded FWHT W8A8 + single CB) | **81.3 / 87.1 ms** | **72.55 / 72.76 ms** | **1368 MB** | 19/19, max **0.99 px** | 8/8, max **0.28 px** | **1.83× client / 2.05× 500-step** |

Quiet-machine clean run (3 interleaved trials/arm, 30 Hz client; 15–20 s cooldown and no sibling
GPU jobs; full data in `.research/CLEAN_AB_RESULTS.md`). Phase 2.5 progression was 87.0 / 95.0 ms
client and 85.4 / 86.0 ms 500-step at 1528 MB; Phase 3 moved it to the table above. Concurrent
multi-session probe: dexter-metal is single-occupant (protocol v106): 2 of 3 simultaneous clients
get close 1008 "another client is connected"; sequential sessions run cleanly (~1365 MB RSS, no
state bleed) — see `.research/MULTI_AGENT_PROBE.md`.

Default hybrid (Phase 3): offline block-wise FWHT (B=256) rotated W8A8 INT8 MPP for language
MLP + `q_proj` + 17/18 GDN projections (FP16 `k,v,o` plus small GDN layer-1/2 exceptions) and
vision all blocks + merger (FP16 `patch_embed`), packed frame+fovea ViT pass, fused online
FWHT+quant/epilogue kernels, FP32 heads, bit-exact CPU preprocessing (1.5 ms), and a single
Metal command buffer per step. Strict gates all pass: golden 19/19 (gesture/status exact,
pointer max 0.99 px), recorded WS trace replay 8/8 (0.28 px, 90/90 acks), official
`dexter_client` e2e, open-skydive wire test, 500 steps (p50 72.96 / p95 73.65 ms, 0.25% RSS
growth, peak 1369 MB), `MTL_SHADER_VALIDATION=1` 5/5 rc 0. Phase 3 2.04× official MLX on
quiet 500-step p50 (149.2 → 72.96 ms); the sub-60 ms stretch remains open (see dead ends).
Full ablation and gate details: `.research/PHASE2_5_RESULTS.md`, `.research/PHASE3_RESULTS.md`,
`.research/dexter_spec.md`.

## Architecture

- **Protocol/server**: zero-dependency POSIX HTTP/1.1 + RFC6455 WebSocket server; protocol
  v106 wire messages (config/server_config/view/warmup/session/instruction/obs/actions/
  keepalive), single-client occupancy, idle auto-stop (`--keep-running` / `--idle-stop-min`),
  optional `DEXTER_SERVER_KEY` bearer auth, SIGTERM close 4410. ~0.34 ms WS overhead.
- **Preprocessing**: native bit-exact JPEG decode + ATen-matching antialias bilinear resize,
  temporal-2 frame stack, 224→672 fovea crop around the cursor, Qwen3.5 BPE tokenizer,
  history/timestamp/state layout (60 state rows, 15 timestamps, 4 learned head tokens).
- **Vision encoder**: Qwen3.5 ViT, 12 blocks, hidden 768, 12 heads (hd 64), MLP 3072,
  patch 16 / temporal 2 / merge 2, 48×48 interpolated pos embed, 2D RoPE, merger 3072→3072→1024.
  Metal 4.1 `mpp::tensor_ops::matmul2d` FP16 + fused online-softmax flash attention (or
  FWHT-rotated W8A8 INT8 in hybrid mode).
- **Backbone**: Qwen3.5-0.8B prefill, 24 layers (18 GatedDeltaNet with fp32 gated delta
  recurrence + 6 FullAttention with q-gate and partial MRoPE 64, 8 q / 2 kv heads d=256),
  SwiGLU MLP 3584, centred RMSNorm, FP16 with FP32 sensitive tensors (or FWHT-rotated W8A8
  hybrid).
- **Heads (FP32)**: pointer soft-argmax (global-first over frame/fovea, 256-d query),
  task-status (3 classes, 0.6 thresholds), step-expert gesture (7 classes), decoded into 4×5
  action rows at 30 Hz (`first_frame_id = read_frame_id + 2`).

## Build

Requirements: macOS arm64, Xcode command-line tools (clang++, Metal SDK headers), CMake ≥3.20.
Offline `/usr/bin/metal` is not required — shaders compile at runtime via `MTLDevice`;
`MTLLanguageVersion4_1` is used for MPP kernels.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

Produces `build/dexter-server`, `build/dexter_parity`, and the unit test binaries
`build/test_preproc`, `build/test_vision`, `build/test_text`.

## Model preparation (one command)

Downloads `SteelmanLabs/Dexter-1-0.8B` from Hugging Face (resumable, reuses an existing
`/tmp/dexter-model` snapshot if present), converts the 4.43 GB FP32 checkpoint into the
1.71 GB mmap `weights.bin` + compact `tokenizer.bin`, and generates the FWHT-rotated INT8
sidecars used by the default hybrid engine:

```bash
python3 scripts/prepare_model.py
# -> models/dexter-1-0.8b/{weights.bin,tokenizer.bin,manifest.json,model_settings.json,
#                          weights_i8_lang.bin,weights_i8_vision.bin}
```

Pass `--raw-dir DIR` to reuse a local snapshot or `--force` to rebuild. The underlying
converters are `scripts/convert_dexter.py`, `scripts/convert_int8_lang.py` and
`scripts/convert_int8_vision.py` (all Python stdlib; the two INT8 converters default to
FWHT B=256 and accept `--fwht-block 0` for legacy unrotated sidecars).

## Run

Default (FWHT-rotated hybrid W8A8; auto-enabled when the rotated sidecars exist in the
weights directory) — one-line launch compatible with `dexter_client` / `open-skydive`:

```bash
DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server \
  --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
```

FP16 fallback (no INT8 sidecars needed; 122.5 ms, 1.80 GB RSS):

```bash
DEXTER_FP16=1 DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server \
  --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
```

Options: `--keep-running` or `--idle-stop-min M` (default 15 min without use), `--key` /
`DEXTER_SERVER_KEY` bearer auth, `--settings FILE` / `DEXTER_MODEL_SETTINGS`. Env toggles:
`DEXTER_FP16=1`, `DEXTER_LANG_INT8=0|1`, `DEXTER_VISION_INT8=0|1`,
`DEXTER_LANG_INT8_PATH`, `DEXTER_VISION_INT8_PATH` (legacy unrotated sidecars stay opt-in).

## Open-skydive setup (copy-paste)

`open-skydive` is the voice-driven Mac agent that uses a planner LLM plus Dexter-1 for mouse
control. Install it next to this repo, then point it at `dexter-metal`:

```bash
cd ~/Documents
git clone --recurse-submodules https://github.com/Steelman-Labs/open-skydive.git
cd open-skydive
# GigaAM extra is required for Russian+English CPU streaming STT (v4_rnnt, ~486 MB)
uv sync --extra gigaam
# macOS 27 workaround: torch 2.16.0 fails LSTM under inference on CPU; 2.10.0 works.
uv pip install "torch==2.10.0"

cat > .env <<'EOF'
# REQUIRED: fill in these three fields for your planner endpoint
OPENAI_BASE_URL=
OPENAI_API_KEY=
OPENAI_MODEL=
OPENAI_MODEL_PARAMS={}

# dexter-metal (default FWHT W8A8, ~87 ms/step)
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

Then either launch open-skydive yourself with a running `dexter-server`, or use the helper
that starts `dexter-server --keep-running`, waits for readiness, launches `open-skydive`, and
always stops `dexter-server` on exit:

```bash
cd ~/Documents/dexter-metal
./scripts/run_with_skydive.sh
```

`open-skydive` needs macOS Screen Recording and Accessibility permissions (requested on
first launch). Set `SKYDIVE_DIR` if the checkout is elsewhere. The planner can point at any
OpenAI-compatible Responses API (`POST {OPENAI_BASE_URL}/responses`, streaming SSE). The
exact contract open-skydive uses — and the design for a 100% local `bonsai2_llm` bridge — is
in `.research/local_skydive_bridge.md`.

## Verification

```bash
python3 scripts/check_parity.py --binary build/dexter_parity \
  --golden-dir tests/golden --model-dir models/dexter-1-0.8b
bash scripts/validate_shaders.sh        # MTL_SHADER_VALIDATION=1, 5/5 rc 0
python3 scripts/replay_ws_trace.py --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" --server-cwd .
python3 scripts/run_e2e_client.py --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running"
python3 scripts/run_500_steps.py --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" --steps 500
python3 scripts/phase2_gate.py --workdir . --candidate-cmd "<server cmd>" --steps 500
# real open-skydive Desktop + dexter_client wire test (headless fake adapter)
~/Documents/open-skydive/.venv/bin/python scripts/test_open_skydive_wire.py \
  --server-cmd "./build/dexter-server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running"
```

Golden fixtures (`tests/golden/`, 19 fires + recorded official WS trace) are generated with
`scripts/gen_golden.py` from the official MLX server; golden data is gitignored because of
size. `scripts/gpu_lock.py` wraps any GPU run in an exclusive `/tmp/m5_gpu.lock` flock.

## Layout

- `src/`, `include/dexter/` — C++20/ObjC++ engine, preprocessing, tokenizer, msgpack, WebSocket server.
- `shaders/` — Metal 4.1 MPP kernels (vision, text backbone, FWHT-rotated W8A8).
- `scripts/` — model conversion, parity/bench/gate harnesses, open-skydive helper.
- `tests/golden/` — golden fixtures and recorded WS trace (generated, not committed).
- `.research/` — `dexter_spec.md` (exact protocol/preprocessing/architecture),
  `PHASE0_RESULTS.md`, `PHASE1_RESULTS.md`, `PHASE2_RESULTS.md`, `PHASE2_5_RESULTS.md`,
  `local_skydive_bridge.md`, `DEAD_ENDS.md`.
