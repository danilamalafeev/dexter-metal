# Phase 1 results — correctness-first native C++20 + Metal 4.1 engine + WS server

## Build & artifacts
- Standalone repo `/Users/danilamalafeev/Documents/dexter-metal`, zero third-party C++ deps
  (system frameworks only; vendored patched stb_image for exact libjpeg-compatible decode,
  Tokenizer BPE in C++, Metal 4.1 MPP runtime-compiled shaders with MTLLanguageVersion4_1).
- Launch (compatible with `DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws`):
  `./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running`
- Converted weights: 1.71 GB (360 fp16 + 126 fp32 tensors) mmap.

## Unit / preprocessing parity (`build/test_preproc` + scripts/check_preproc.py)
- 19/19 golden fixtures: token_ids (compact TEXT bank), segment, index, positions, image_positions,
  image_sizes all bit-exact; fovea_box/projection_state maxAbs 0; frame_pixels/fovea_pixels maxAbs 0
  (bit-exact JPEG decode + torchvision AA bilinear port); fp16 patch bits 0 mismatches.
- Prep latency ~5.3-8 ms per fire (2 JPEG decodes parallel ~2.5 ms + resize/fovea ~2.8 ms).

## Vision encoder (`src/vision_engine.mm` + `shaders/vision_ops.metal`)
- Metal 4.1 MPP matmul2d FP16 GEMM (BM64/BN128/BK256), fused bias/pos/GELU epilogues, fused
  online-softmax non-causal flash attention (mixed float x half relaxed_precision MPP).
- 38/38 frame+fovea golden checks: maxAbs 0.01562, meanAbs 0.000121, min cosine 0.9999990.
- Quiet timing: frame 24.8 ms + fovea 22.6 ms = 47.4 ms total (MLX 52.8 ms).

## Text backbone + heads (`src/text_engine.mm` + `shaders/text_backbone.metal`)
- Metal 4.1 MPP FP16 GEMM (BM64/BM128, BN64, BK128) for all big linears; GDN conv4+silu, gates,
  L2, fp32 gated-delta recurrence, gated RMSNorm; MRoPE partial 64-dim; causal GQA flash attention
  with q-gate; SwiGLU; all 24 layers. Heads + decode in CPU FP32 (Accelerate cblas).
- Backbone hidden vs golden: meanAbs <= 0.00329, maxAbs <= 0.0781, cosine >= 0.99999938.
- Heads given golden hidden: pointerXY <= 6e-8, status_probs <= 1.2e-7, actions <= 6e-8, gesture 19/19.
- Full run on golden fixtures: gesture 19/19 exact, step_status 19/19 exact, pointer px <= ~0.2 px,
  actions maxAbs <= 2.4e-4.
- Quiet timing (Track 3): language p50 82.2 ms, heads 1.6 ms (MLX 93.0 / 2.5 ms).

## End-to-end parity (`build/dexter_parity`, scripts/check_parity.py)
- **19/19 PASS** (layout exact, pixels maxAbs 0, vision maxAbs<=0.01562, hidden<=0.09375,
  pointer px max <=0.189 px, gesture exact, step_status exact, actions<=2.4e-4).
- Recorded WS trace replay (`scripts/replay_ws_trace.py` against real dexter-server):
  actions 8/8 OK, obs_ack 90/90, max pointer error 0.0415 px, errors [].
- Official Python `dexter_client` e2e (`scripts/run_e2e_client.py` fake adapter):
  ok=true, protocol 106, model dexter-1-0.8b, BatchStatus.COMPLETE, PointerEnd released,
  left press at (600,419), frames_sent=39, close reason null, errors [].
- `validate_shaders.sh` (MTL_SHADER_VALIDATION=1): 5/5 PASS (test_preproc, test_vision, test_text,
  dexter_parity first fixture, server_smoke_3steps) rc 0.
- 500 continuous steps (`scripts/run_500_steps.py`): 500 calls / 2000 obs, RSS 3.47 GB with
  0.09% growth after warmup, fds constant 20, SIGTERM close 4410 rc 0, no errors.

## Phase 1 latency (FP16 baseline, quiet single fixture; server WS run under contention)
- Runner per-stage quiet (from parity/track benches): prep ~6-8 ms, vision ~47 ms,
  language ~82 ms, heads ~1.6-2.3 ms -> ~138 ms compute, near 133 ms budget before Phase 2.
- Server WS (`bench_ab.py`, 90 frames): quiet-ish min step 140.3 ms; median 157-223 ms and p95
  217-443 ms depending on concurrent GPU contention from the other swarm (official MLX server in
  the same window had inference p50 262 ms / p95 482 ms, so relative comparison is valid; absolute
  timings need a quiet GPU window for final reporting).
- Peak RSS ~3.40 GB (weights mmap + Metal buffers/copies; official MLX server ~1.02 GB).
