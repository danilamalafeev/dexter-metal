# BOARD — dexter-metal

## DONE
- Phase 0: exact spec, 19 golden fixtures + ws_trace, converter (1.71 GB), baseline MLX.
- Phase 1: C++20/Metal 4.1 WS server + ViT + Qwen3.5 backbone + heads + prep; 19/19 parity,
  replay 0.04 px, official dexter_client e2e, 500-step, MTL_SHADER_VALIDATION=1. Baseline 136.4 ms.
- Phase 2: prep 5.3→1.49 ms bit-exact; vision FP16 48.7→41.7 ms (duplicate GEMM + attention/RoPE);
  W8A8 MPP lang 46.4 ms / vision 29.6 ms implemented but gated out (near-tie pointer flips on
  recorded replay); verification framework (bench_ab/stage_bench/phase2_gate) + baseline profile.
- FINAL default: FP16 optimized server 127.4 ms client p50/p95 127.8 ms (<=133 ms RTX budget),
  RSS 3431 MB, full gate PASS (parity, replay 0.0385 px, e2e, 500 steps, validation, A/B 1.074x).
