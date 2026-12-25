# DEAD_ENDS — dexter-metal

(append each failed optimization with `dead_end: true` + lesson)

- **Cross-step full-frame ViT cache ("encode F(t-200ms) once, reuse ViT tokens")** — not applicable as
  described: Dexter-1 stacks F(t-200ms) and F(t) along the temporal patch axis into ONE ViT input
  (temporal_patch_size=2, patch_embed 1536->768 is linear over both frames' 6-channel patch).
  The ViT attention/MLP sees both frames jointly, so the earlier frame's ViT output cannot be reused
  across steps. Only the linear patch_embed contribution per frame is cacheable (~4.5 GFLOP, <1 ms).
  Lesson: verify tensor shapes/temporal handling before planning caches.
- **Metadata says hidden_act=gelu_pytorch_tanh but MLX merger uses exact GELU** — follow MLX
  `nn.gelu` (erf) in merger, tanh approx in ViT MLP; golden traces are MLX-based.

## Phase 2 dead ends / gated-out optimizations

- **Per-row W8A8 INT8 MPP (language + vision) as default** — dead_end: true.
  - Speed excellent: server client p50 127.4 → 83.8 ms (language 82.1→46.4 ms, vision 41.7→29.6 ms),
    500-step p50 79.9 ms, RSS 1877 MB; 19/19 golden fixtures pass (pointer max 1.19 px,
    gesture/status exact).
  - BUT strict parity fails recorded official WS trace replay (`ws_trace.bin`): 2/8 actions with
    pointer px error 16.25 and 5.49 (gate <=2 px), caused by discrete soft-argmax argmax flips on
    near-tie patches once hidden drift reaches ~0.1 meanAbs (FP16 ~0.003). Skipping gdn/attn/mlp,
    first/last blocks, single layers, or keeping vision FP16 all still produce chaotic near-tie
    flips on some fixture/trace (e.g. drag_slider_f001 75 px, drag_slider_f025 2.67 px).
  - Lesson: for strict pointer parity, W8A8 needs ~10× lower hidden drift (SmoothQuant calibration
    or per-K-group scales / residual 2-term activation quant), not precision-subset tuning.
    INT8 is shipped opt-in (`DEXTER_LANG_INT8=1 DEXTER_VISION_INT8=1`) only; default is FP16.
- **`DEXTER_VISION_INT8_SKIP=blocks`** — fixed parsing bug: token prefix check for `block<N>` caught
  `blocks` and cleared only block 0. (Not a perf dead end; noted for reproducibility.)
- **FP16 duplicate ViT projection GEMM** — removed: `vision_engine.mm` dispatched identical `proj`
  GEMM twice per block (52.2 GFLOP/step, ~2.6 ms bit-exact win).
- **B=2..4 multi-client batching** — not pursued: single occupant/30 Hz single-outstanding-request
  protocol, stateless fires, M=1117 GEMMs already large; batching would increase latency for most
  clients.

## Phase 2.5 update (supersedes the naive-W8A8 dead end)
- **Naive per-row W8A8 (unrotated) remains gated out** (replay 16.25 px, 6/8), but the dead end was
  resolved by **FWHT B=256 rotated hybrid W8A8** (`p25_w8a8_parity`): language MLP + FullAttn
  q_proj INT8 with FP16 GDN/k/v/o, vision all blocks+merger INT8 with FP16 patch_embed.
  Hidden drift 0.117 → 0.036, golden 19/19 max 0.6375 px, replay 8/8 max 0.2294 px, client
  p50/p95 87.01/94.95 ms, 500-step peak RSS 1528 MB. Promoted to default (DEXTER_FP16=1 fallback).
- **FP16 RSS anomaly fixed** (`p25_rss_fix`): 3430.6 → 1806 MB by releasing per-tensor source mmap
  pages while staging Metal buffers and unmapping weights.bin after init (heads copied to heap);
  FP16 fallback now 122.47/123.01 ms, 1800.9 MB peak, replay 0.0385 px.

## Phase 3 dead ends (Sub-60 ms push)
- **Chunkwise parallel GDN (chunk 32 WY, 2 kernels)**: numerically acceptable but 8.7 ms precompute
  + 13.9 ms chunk state = 22.6 ms vs 14.1 ms sequential recurrence → language 54.5 ms (+8.5 ms).
  Reverted. Direct recurrence alternatives (8-lane/row, warp 4-lane, no-shared barrier-free,
  stride-36, cached-k, wider groups) all slower (+0.2 to +6 ms).
- **INT8 ViT attention**: int8×int8 QK + FP16 PV gave pair 25.36→24.65 ms (−0.8 ms) but flipped
  drag_slider_f001 pointer 111.7 px; INT8 QK+PV gross −1.5 ms minus 0.6–0.7 ms V-quant left
  <1 ms net and failed parity risk. Attention tile/barrier variants (BQ16/32/64, BK64/128, SG4/8/16,
  stride 128–140, 2-barrier variant) neutral or slower; standalone RoPE is bandwidth-bound.
- **Expanding W8A8 to FullAttn k/v/o / more GDN ops**: only −0.7 to −1.0 ms language and flips
  drag_slider_f001 ~111–122 px in golden (near-tie soft-argmax); only layer23.o_proj passed
  (+0.08 ms, rejected). Default remains parity-safe skip list including GDN layer 1/2 FP16 exceptions.
- **WD16 / W8A16 mixed MPP** (half × int8) microbench equal/slower than FP16; **vectorized conv+L2**
  changes L2 sum order and flips drag_slider_f001; **fused 2048-wide FWHT producers** produced
  nondeterministic threadgroup corruption (~30% runs); all reverted.
- **MTL timestamp counter sampling** not supported on this device (MTLComputeCommandEncoder
  sampleCountersInBuffer assertion); xctrace not usable headless; per-kernel profiling used
  CB-split/differential ablation instead.
- **30 Hz A/B p95 tail**: GPU time is steady (~80 ms) during slow steps; slow steps are shared-host
  CPU preemption bursts (prep/heads/encode spike together), not shader/enqueue warmup. 500-step
  p95−p50 = 0.69 ms; default user-interactive QoS hint reduces tail; cannot be eliminated under
  external contention.
