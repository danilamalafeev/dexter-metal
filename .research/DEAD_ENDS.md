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
