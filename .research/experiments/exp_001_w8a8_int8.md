# exp_001 — W8A8 INT8 MPP for language (150 linears) + vision (51 linears)

- hypothesis: Metal 4.1 `mpp::tensor_ops::matmul2d` int8×int8→int32 with per-output-channel weight
  scales and per-token activation scales can run the 0.8B backbone + ViT ~1.8× faster while keeping
  action/status parity (pointer <=2 px drift).
- implementation: `scripts/convert_int8_lang.py`, `scripts/convert_int8_vision.py`,
  `src/text_engine.mm` + `shaders/text_backbone.metal`, `src/vision_engine.mm` +
  `shaders/vision_ops.metal`. Runtime env toggles `DEXTER_LANG_INT8`, `DEXTER_VISION_INT8`
  (+SKIP/PATH/FULL variants), FP16 fallback preserved.
- result:
  - language: 82.1 → **46.4 ms** p50 (1.77×), hidden meanAbs drift 0.107 vs golden, cosine 0.9993–0.9995.
  - vision: 41.7 → **29.6 ms** p50 (1.42×), token maxAbs 0.445, meanAbs 0.0043, min cosine 0.9986.
  - combined: 19/19 golden fixtures PASS (gesture 19/19 exact, status 19/19 exact, pointer max 1.19 px,
    actions maxAbs 1.1e-3), server 127.4 → **83.8 ms client p50** / 83.2 ms inference p50, 500-step
    p50 79.9 ms, peak RSS 1876.8 MB.
  - **FAIL strict replay gate**: recorded official WS trace `tests/golden/ws_trace.bin` fails 2/8
    actions: pointer px error 16.25 (read_frame_id=72) and 5.49 (read_frame_id=84), gate <=2 px.
- analysis: hidden drift ~0.108 (lang) + 0.036 (vision) moves logsumexp heatmap scores enough to
  flip the discrete argmax candidate in `compute_global_first_pointer` on near-tie patches →
  pointer jumps to another 1.5×patch-size neighbourhood. Mixed-precision subsets (skipping gdn/attn/
  mlp/first/last blocks, individual layers) only reduce hidden drift to ~0.08–0.10 and still flip
  random near-tie cases (e.g. drag_slider_f001 75 px, replay action 84 5–38 px).
- decision: **dead_end for strict parity as-is**; INT8 is opt-in only; default stays FP16 optimized
  (127.4 ms p50, parity clean). Next accuracy attempt would need SmoothQuant calibration or
  per-K-group scales (drift target <~0.01) — not completed in time-box.
