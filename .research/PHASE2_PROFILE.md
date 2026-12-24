# Phase-2 profile — where the FP16 baseline time goes (read-only source audit)

Scope: Phase-1 main `d4c5663` (worktree `w2_verify_ab`), source files inspected read-only:
`src/main.cpp`, `src/preprocess.cpp`, `src/vision_engine.mm`, `src/text_engine.mm`,
`src/ws_server.cpp`, `shaders/text_backbone.metal`.

Measured baseline (quiet window, 1366×768, T=1117; details in `PHASE2_BASELINE.md`):

| stage | steady p50 ms | share | notes |
|---|---:|---:|---|
| prep (2× JPEG decode, resize/fovea, layout) | 6.85 | 5.0% | `dexter_parity` |
| ViT frame (N=1920) | 25.48 | 18.7% | `test_vision` warmed med |
| ViT fovea (N=1764) | 23.18 | 17.0% | `test_vision` warmed med |
| language backbone (24 layers, T=1117) | 83.29 | 61.1% | `test_text --bench` warmed |
| heads + decode (CPU FP32) | 1.72 | 1.3% | `test_text --bench` warmed |
| **sum of warm stages** | **~140.5** | 100% | server inference p50 **136.39 ms** |
| WS/server overhead (client − inference) | ~0.34 | - | native C++ server |

Official MLX quiet reference: prep 8.06, ViT frame 27.52, fovea 25.31, backbone 93.02, heads 2.50,
total 153.54 ms (Phase 0); official server bench under the same quiet window: inference p50 148.54 ms.

Cold start note: `dexter_parity` measures one fire per fresh process and shows ViT frame ~40 ms and
backbone ~105 ms (+~15 ms and +~22 ms vs warmed), while fovea (second encode) is already warm
(23.6 ms). This is one-time per-process Metal kernel/first-dispatch warmup (~37–45 ms), not steady
compute; the server's warmup probe absorbs it (`warmup_s` 0.17–0.27 s) before `session_begin`.

## 1. FLOPs, compute throughput and bandwidth

Assumes T=1117, 1366×768 capture (frame grid 32×60 → N=1920 patches, fovea grid 42×42 → N=1764).

| component | GFLOP/step | notes |
|---|---:|---|
| ViT frame | 505.8 | patch 4.5, qkv 81.5, attention 135.9, proj 27.2 (+**27.2 duplicate**), MLP 217.4, merger 12.1 |
| ViT fovea | 454.6 | patch 4.2, qkv 74.9, attention 114.7, proj 25.0 (+**25.0 duplicate**), MLP 199.8, merger 11.1 |
| **ViT total** | **960.4** | incl. **52.2 GFLOP duplicate projection GEMM** (5.4% of ViT) |
| language MLP (SwiGLU) | 590.3 | 24 layers × (gate+up 16.4 + down 8.2) |
| GDN in_proj_qkv | 253.0 | 18 layers |
| GDN in_proj_z + out_proj | 168.7 | 18 layers |
| FullAttention q/k/v/o projections | 98.4 | 6 layers (q 56.2, kv 14.1, o 28.1) |
| FullAttention SDPA (causal GQA) | 61.3 | 6 layers |
| GDN fp32 gated-delta recurrence | ~37 | 18 layers; sequential over T (latency-bound, small FLOP count) |
| **language total** | **~1209** | |
| heads (CPU FP32) | ~0.5 | pointer key/query GEMMs + LayerNorms |
| **full step** | **~2.17 TFLOP** | |

- Effective compute throughput at server p50 136.4 ms: **~15.9 TFLOPS**.
  ViT alone: 960.4 GFLOP / 48.67 ms = **19.7 TFLOPS**; language: 1209 / 83.29 ms = **14.5 TFLOPS**.
  Official MLX at ~148.5 ms (≈140 ms compute after 8 ms prep) is also ~15.5 TFLOPS.
- Weight bytes per step: 1.71 GB → **12.5 GB/s** effective; DRAM ceiling is 289.3 GB/s.
  ViT weights 201 MB / 48.7 ms = 4.1 GB/s; text weights 1.50 GB / 83.3 ms = 18 GB/s.
  **The step is compute-bound (large-M prefill GEMMs), not DRAM-bandwidth-bound.**
- Implication: the FP16 MPP path is already running near the FP16 tensor-core ceiling on this GPU.
  Big wins must come from lower-precision tensor throughput (INT8 W8A8, ~2× peak), removing wasted
  work (duplicate ViT projection), and the CPU/sync/copy overheads below — not from bandwidth tricks.

## 2. Command buffers, sync points, buffer copies, and CPU work per step

Per model call (`src/main.cpp:26-60` `RealModelRunner::run`):
`preprocess_fire` (CPU) → `vision_.encode(frame)` → `vision_.encode(fovea)` → `text_.run` =
`run_backbone` (GPU) + `run_heads` (CPU).

### Command-buffer / sync audit (**3 CB commits + 3 `waitUntilCompleted` per step**)

| # | location | dispatches | sync / copies |
|---|---|---|---|
| 1 | `vision_engine.mm:471-632` frame encode | 136 dispatches (12 blocks × 11 + patch_embed + merger ln/fc1/fc2; only 124 unique — see duplicate below) | 1 CB (`:497`), commit+wait (`:619-620`); `memcpy` patches 5.9 MB (`:495`); CPU fp16→fp32 of 480×1024 tokens (`:628-630`) |
| 2 | `vision_engine.mm:471-632` fovea encode | 136 dispatches | 1 CB, commit+wait; `memcpy` patches 5.4 MB; CPU fp16→fp32 of 441×1024 tokens |
| 3 | `text_engine.mm:668-818` backbone | **386 dispatches** (18 GDN × 16 + 6 Attn × 16 + embed + final norm) in 1 CB (`:675`), commit+wait (`:809-810`) | `prepare_inputs` (`:567-625`) creates ~8 new `MTLBuffer`s per step via `newBufferWithBytes` (~3.9 MB: segment/index/token ids/projection_state/frame_tokens 1.97 MB/fovea_tokens 1.81 MB/cos+sin 143 KB) + CPU builds MRoPE table (1117×32 sin/cos pairs, `:604-623`); after completion copies hidden 1117×1024 fp32 = 4.57 MB to CPU vector (`:815-817`) |
| 4 | `text_engine.mm:838-1094` heads (CPU) | 0 GPU dispatches | FP32 LayerNorm loops over ~921×1024 image tokens + cblas sgemm; 1.7 ms warm / 2.25 ms cold |

Total **658 GPU dispatches (634 unique after removing the duplicate ViT GEMM) in 3 command buffers,
3 waits, per step**. There are no explicit
barriers between the hundreds of dispatches in one encoder, and parity passes bit-tight, so Metal
serializes dependent dispatches within an encoder on this path.

### Server loop (`src/ws_server.cpp`)

- Single-threaded `poll()` loop (`:2019-2165`); `maybe_run_model` (`:1650-1700`) runs the whole
  `runner->run` synchronously inline (`:1670`). While a call runs (136 ms), the process does not read
  incoming WS frames; they queue in the socket buffer. For the real single-outstanding client this is
  fine (no request is sent while awaiting). If a client pipelines `request=True` frames, the server
  will process queued obs after the reply and may immediately launch another call for the newest
  pending request (no async worker/coalescing like official Python).
- `inference_ms` sent to the client = full wall time of `runner->run` (`:1665/1678/1699`), i.e.
  includes prep + vision + backbone + heads. Measured client sample p50 136.73 vs inference p50
  136.39 ms → native WS envelope/decode/encode overhead is only **~0.3–0.5 ms**.

## 3. Startup and RSS contributors

Measured: server ready (TCP accept) **0.30–0.54 s**, warmup first call **0.17–0.27 s** (quiet),
handshake ~0.5–0.8 s; peak RSS **~3.39–3.41 GB** (official MLX: ready 3.41 s, warmup 0.18 s,
RSS 1.95 GB).

| contributor | size / cost | source |
|---|---|---|
| Metal weight buffers (copied from mmap via `newBufferWithBytes`) | **1.71 GB** total: text 1.50 GB (incl. `embed_tokens` **509 MB**), ViT 201 MB, heads CPU 4.3 MB | `text_engine.mm:370-452`, `vision_engine.mm:426-446` |
| `weights.bin` mmap pages | up to 1.71 GB resident file-backed pages; **the same file is mmapped independently by VisionEngine and TextEngine** (`Weights::load` in `weights.cpp`) | `text_engine.mm:321`, `vision_engine.mm:388` |
| text scratch (`ensure_scratch`, allocated on first backbone call) | ~111 MB (`cap=1152`, 24 buffers) | `text_engine.mm:456-498` |
| ViT preallocated buffers | ~56 MB (`kMaxNP=2048`) | `vision_engine.mm:448-461` |
| grid tables cached per (gh,gw) | ~7.5 MB for 32×60 + 42×42 | `vision_engine.mm:350-366` |
| per-run transient MTLBuffers | ~4 MB allocated/freed every step | `text_engine.mm:589-623` |
| shader compilation at init | embedded text shader + runtime-compiled vision shader | `vision_engine.mm:401-420`, `text_engine.mm:335-345` |

Notable: `embed_tokens` is 248320×1024 fp16 = **509 MB**, copied to a Metal buffer, while only a
few dozen token IDs are looked up per step (~20–30 prompt/state/timestamp tokens). It accounts for
~30% of weight buffer RSS and a chunk of startup copy time.

## 4. Preprocessing breakdown (`src/preprocess.cpp`, 6.85 ms)

- 2 JPEG decodes in parallel via `stb_image` with `STBI_NO_SIMD`, plus `rgb.assign` copies
  (`preprocess.cpp:291-296`, `jpeg_decode.cpp`). ~2.5 ms.
- Torchvision-exact antialias bilinear resize (`resize_normalize_rgb:172-232`), 2-pass, called for
  earlier frame, newest frame (×2 planes each? separately: earlier into first 3-plane slot, newest into
  second) and fovea 224×224→672×672. `compute_axis_weights` rebuilds tap tables every call (could be
  cached per shape).
- Debug/golden-only pixel materialization is always done in the server path:
  `out.frame_pixels` = 2×3×512×960 float = **11.8 MB** and `out.fovea_pixels` = 3×672×672 float =
  **5.4 MB** (`:334-337`, `:387-389`). `patchify_to_fp16` then reads those float buffers to produce
  fp16 patches (`:392-395`) — ~17 MB written and re-read per step for data the model never uses.
- `parallel_for_rows` (`:139-157`) creates up to 8 fresh `std::thread`s per call (not pooled); with
  ~8 calls (2 resizes × 2 passes? each resize has 2 passes; fovea 2; patchify 2) that is dozens of
  thread create/join per fire, plus the decode thread.
- Layout/tokenizer (`build_layout`) is small (token ids, 60 state rows, timestamp strings).

## 5. Ranked optimization opportunities

1. **INT8 W8A8 MPP GEMMs for language backbone and ViT (main lever, ~2× tensor throughput).**
   At 136 ms with FP16 already at 15.9 TFLOPS (~19.7 ViT, ~14.5 language), doubling tensor peak
   could bring backbone 83 → ~40–48 ms and ViT 49 → ~25–30 ms, i.e. total ~75–90 ms, before
   prep/heads/overhead. Must keep golden parity thresholds (gesture/status exact, pointer ≤2 px,
   hidden cosine > 0.9995) and can keep sensitive layers/heads in FP16/FP32 as tracks do.
   Feasibility: high impact, medium risk; being implemented by parallel Phase-2 tracks.
2. **Remove duplicate attention output-projection GEMM in ViT (trivial, bit-exact).**
   `vision_engine.mm:592-596` dispatches the identical `bind_gemm(attn_buf, bw.proj_w, bw.proj_b,
   nil, proj_buf, N, kHidden, kHidden, kFlagBias)` **twice per block**. 12 extra GEMMs per encode,
   12×27.2 + 12×25.0 = **52.2 GFLOP/step (~2.6 ms at 19.7 TFLOPS, ~5.4% of ViT)**; identical inputs
   and outputs overwrite the same buffer, so removal is bit-exact. Feasibility: trivial.
3. **One command buffer per step + GPU-side handoff + persistent input buffers (est. 2–4 ms + jitter).**
   - Merge the 3 CBs into 1 (needs VisionEngine and TextEngine to share a command queue/CB or expose
     encode-into-CB APIs). Vision frame/fovea can be sequential dispatches in one encoder (reuse
     activation scratch in order; keep two small token output buffers ~1.8 MB each), then backbone
     dispatches in the same CB. The 386-dispatch backbone CB proves large single-encoder graphs work.
   - Avoid the GPU→CPU→GPU token round trip: currently vision converts 921×1024 fp16 tokens to fp32
     on CPU, then `prepare_inputs` re-uploads frame/fovea tokens (3.8 MB fp32) into new MTLBuffers.
     Let `embed_gather` read half tokens from the vision token buffers (with offsets) instead.
   - Keep `segment`, `index`, `token_ids`, `projection_state`, `cos/sin` tables in persistent
     buffers (or compute MRoPE on GPU) instead of ~8 MTLBuffer allocations + CPU trig per step.
   - Avoid copying 4.57 MB hidden to CPU: either feed the GPU `hidden_f32` buffer to GPU heads, or do
     heads in a fused GPU kernel in the same CB (CPU heads are 1.7–2.25 ms; GPU fused ~0.2–0.4 ms
     estimated). Keep CPU FP32 path as parity reference.
   - Direct communication/CPU overhead removed: ~3.8 MB copies + 8 allocations + 35k sin/cos +
     4.57 MB hidden copy + ~0.3–1 ms submit/sync overhead. Total estimated ~2–4 ms (2–3%) plus lower
     tail latency. Feasibility: medium (API refactor, care with FP32 head parity); worth doing after
     INT8 because CB sync overhead is small compared to compute.
4. **ViT attention / dispatch efficiency.** Attention is 250.6 GFLOP (26% of ViT) in a mixed
   float×half relaxed-precision online-softmax flash kernel (`vision_ops.metal`), running as one
   dispatch per block over N=1920/1764 non-causal. With INT8 GEMMs, attention share rises; options:
   use MPP tensor ops / half precision where parity allows, tune threadgroups, or fuse RoPE/QKV
   layout with attention prep. Also merger adds 23.2 GFLOP. Feasibility: medium, measure first
   with kernel timing / counters.
5. **Prep acceleration 6.85 → ~3–4 ms.** Drop debug pixel materialization in the server path (or
   fuse normalize→fp16 patchify directly), cache resize axis weights per (capture,grid), reuse a
   small thread pool or dispatch resize/fovea as one Metal compute graph. JPEG decode ~2.5 ms is
   stb_image scalar (no SIMD); ImageIO/vImage could be faster but must keep bit-exact pixels
   (or pass pixel parity gate). Feasibility: medium; parallel prep-opt track.
6. **Heads fusion (1.7 ms → ~0.3 ms).** Fold LayerNorm + key GEMM + soft-argmax into one Metal
   dispatch in the main CB; ties into item 3. Feasibility: medium, FP32 precision-sensitive.
7. **Startup/RSS reduction.** Do not upload the full 509 MB `embed_tokens` buffer; gather only the
   needed rows on CPU or keep a small fp16 lookup table / slice loaded lazily. Share one
   `weights.bin` mapping / staging path between VisionEngine and TextEngine. Could cut RSS by
   ~0.5–1 GB and startup copy time; does not affect steady latency. Feasibility: low risk.
8. **Server model-call concurrency (robustness, not latency).** Moving `runner->run` off the poll
   loop to a worker thread with newest-request coalescing would match official async behavior if
   clients pipeline requests; for the single-outstanding protocol client it gives ~0 steady win.
   Feasibility: low–medium.

## 6. Feasibility assessment: 1-command-buffer/step and B=2..4 batching

**1 CB/step:** feasible and clean for our own engines. Both engines already encode their entire
compute graph into one `MTLComputeCommandEncoder` per stage; Metal ordering within an encoder is
already relied on by the 386-dispatch backbone. Plan: share a single `MTLCommandQueue`/CB, copy
frame+fovea tokens into two device buffers, keep activation scratch sequential (frame then fovea
then backbone), feed half tokens directly into `embed_gather`, and append either GPU heads or leave
CPU heads between wait and reply. Expectation: eliminates 2 commit/wait round trips (~0.3–1 ms),
4 MB CPU→GPU re-uploads, ~0.9M fp16→fp32 conversions, 8 buffer allocations, MRoPE trig, and the
4.57 MB hidden readback if heads move to GPU — realistically **~2–4 ms** (plus tail stability) on a
136 ms step; not a substitute for INT8.

**B=2..4 batching:** not useful for this protocol/objective.
- Each fire is stateless across steps (no persistent KV cache or GDN state across calls; history
  window is re-tokenized as 60 states + timestamps and 2 stacked frames), so batching only applies to
  independent fires.
- Server allows one active client (occupant) and the client is single-outstanding at 30 Hz; a
  batched reply would delay every action by B× inference time (hundreds of ms), and the server
  coalesces pending requests to the newest obs anyway.
- Prefill GEMMs already have M=1117 (9×BM128 row tiles; 18–36 tiles for qkv/MLP), so batching to
  M=2234–4468 gives at most a few percent better tile efficiency while multiplying latency; ViT
  patch batches are similarly large (N=1920/1764) and already large enough to saturate tensor cores.
- Memory/scratch scales ~+110 MB (text) / +56 MB (ViT) buffers per batch slot if double-buffered.
- Only relevant for offline throughput evaluation or if protocol/multi-session support changed
  (forbidden by spec's single occupant and 30 Hz closed loop). Verdict: **not recommended** for
  Phase-2 latency targets.

## 7. Practical verification workflow (tools added)

- `scripts/stage_bench.py` — stage p50/p95 for any build dir + env (`DEXTER_LANG_INT8=1`, etc.),
  parsing `dexter_parity` JSON and `test_text`/`test_vision` BENCH lines.
- `scripts/bench_ab.py` — 30 Hz single-outstanding client; single/official/`--ab` interleaved
  baseline-vs-candidate with pooled p50/p95/min/max, peak RSS, ready/warmup/handshake, markdown+JSON.
- `scripts/phase2_gate.py` — one-lock orchestrator: 19-fixture parity, WS replay, official e2e,
  N-step stability, MTL_SHADER_VALIDATION=1 checks, interleaved A/B; prints consolidated PASS/FAIL
  plus JSON report + markdown summary.
- Always wrap GPU commands with
  `python3 /Users/danilamalafeev/Documents/dexter-metal/scripts/gpu_lock.py -- <cmd>` and pass
  `--no-lock` to these tools to avoid nested lock acquisition; use interleaved A/B under contention.
