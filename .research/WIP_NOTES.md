# WIP notes

## Integration plan (after Track 1-4 return)
1. Merge/cherry-pick worktree branches into main:
   - w1_ws_preproc: tokenizer, layout/preprocess, msgpack, ws server, main, tests
   - w1_vit_metal: src/vision_engine.mm + shaders
   - w1_qwen35_backbone: src/text_engine.mm + shaders
   - w1_e2e_parity: CMakeLists.txt, include/dexter/npy.h, tests/parity_main.cpp, scripts/*
2. Build with scripts/build.sh; fix compile/link issues (dedupe shaders, source lists).
3. Run unit tests: test_preproc (19 fixtures), test_vision (19), test_text (19), under gpu_lock.
4. Run build/dexter_parity per fixture via scripts/check_parity.py.
5. Run server: `./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running`.
   - scripts/replay_ws_trace.py
   - scripts/run_e2e_client.py (official dexter_client fake adapter)
   - scripts/run_500_steps.py
   - scripts/validate_shaders.sh (MTL_SHADER_VALIDATION=1 rc 0)
   - scripts/bench_harness.py dexter-metal-ws
6. Phase 2: profile per-stage ms; optimize top bottlenecks (INT8 W8A8 MPP for language + ViT,
   kernel fusion / one command buffer per step, prep acceleration, heads fusion), each gated by
   parity harness + 500-step stability + gpu lock A/B. Log experiments in experiments/.

## Known facts for Phase 2
- W8A8 MPP pattern from ternary kernels_mpp.metal lines 264-335: int8_t x int8_t -> int32_t
  cooperative_tensor with dynamic_extent BK, per-row activation scale (absmax/127), per-output-channel
  weight scale, multiply by scales when converting int32 -> half. int8 weight packing/quantization can be
  precomputed in converter (extra section or side file) to avoid runtime weight quant.
- Golden-level parity gates: layout exact; pixels maxAbs <=0.02; gesture exact; step_status exact;
  pointer xy error <= 2 px (in capture pixels); actions maxAbs <=0.05; hidden cosine > 0.9995.
- MLX baseline: prep 8.06ms, ViT frame 27.52, ViT fovea 25.31, language 93.02, heads 2.50, total 153.54;
  server WS round-trip p50 ~190-237ms.
