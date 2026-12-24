# BOARD — dexter-metal

## Phase 0 (DONE)
- Spec, golden 19 fixtures + ws_trace, converter (1.71GB), baseline MLX p50 153.5ms runner / ~190ms WS.
- Ranked: language 93ms > ViT 52.8ms > prep 8ms > heads 2.5ms > WS overhead.

## Phase 1 (running)
- w1_ws_preproc (Track 1): tokenizer, layout/preproc, msgpack, zero-dep WS server
- w1_vit_metal (Track 2): Metal 4.1 MPP ViT
- w1_qwen35_backbone (Track 3): Metal 4.1 MPP Qwen3.5 prefill + heads
- w1_e2e_parity (Track 4): CMake, parity, official dexter_client e2e, 500-step, shader validation

## Phase 2 (planned)
- INT8 W8A8 MPP GEMM (pattern: kernels_mpp.metal gemm_wa8_mpp_perch_impl)
- Fuse kernels, minimize command buffer commits (1 cb/step)
- Prep -> Metal/vImage; frame/prefix caching for what actually repeats
