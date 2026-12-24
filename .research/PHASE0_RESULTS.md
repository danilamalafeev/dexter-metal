# Phase 0 results (recon, protocol spec, golden reference, official baseline)

Date: 2026-12-25. Host: Apple M5 Pro, 20-core GPU, 48 GB, macOS 27.2.1, Xcode 26 SDK.

## Sources
- `/tmp/dexter-ref`: Steelman-Labs/dexter @ protocol v106, dexter-server 0.1.5.
- `/tmp/dexter-model`: SteelmanLabs/Dexter-1-0.8B @ `af3ca1d275c6dbde87c8848fa14e76214d22e91e` (4.43 GB FP32 safetensors, 486 tensors).
- Official dexter-server venv: `/tmp/dexter-ref/src/server/.venv` (python 3.13, torch 2.10, transformers 5.3, lerobot 0.5.1, mlx 0.32.5).

## Protocol corrections found (important!)
The task brief assumed JSON frames / HTTP endpoints / two separately encoded ViT frames / ~1280 tokens. The
shipped protocol is **binary MessagePack over `/ws` only** (protocol_version 106) with session/view/warmup/obs/
actions messages; exact schemas in `dexter_spec.md`. The two input frames (newest and 200 ms earlier) are
stacked along the temporal axis as **one** ViT image (temporal_patch_size=2); fovea is a 224x224 crop around
the newest cursor rendered to 672x672. Token count is 1115-1124 in golden traces (instruction + markers + frame
tokens + 441 fovea + 60 state + 15 timestamp strings x 7 + 4 head tokens).

## Exact architecture summary
- Vision: Qwen3.5 ViT, depth 12, hidden 768, 12 heads (hd 64), MLP 3072, patch 16, temporal 2, merge 2,
  output 1024, learned 48x48 pos embed bilinear-interpolated, 2D RoPE (theta 1e4), patch_embed linear
  1536->768, merger LayerNorm + 3072->3072 (exact GELU) + 3072->1024. fp16.
- Text: Qwen3.5 0.8B, hidden 1024, 24 layers = 18 GatedDeltaNet (`linear_attention`, conv4 depthwise, 16
  key/16 value heads d=128, fp32 gated delta recurrence, gated RMSNorm) + 6 FullAttention (layers 3,7,11,15,
  19,23; 8 q heads / 2 kv heads d=256, q+output gate, partial MRoPE dim 64, theta 1e7, mrope_section
  (11,11,10) interleaved), SwiGLU MLP 3584, centred RMSNorm (1+w, eps 1e-6), final norm; fp16 backbone
  with FP32 A_log/dt_bias/norms.
- Heads (FP32): pointer head (256-dim query over last 2 head tokens + prompt tokens, keys from 1024-dim image
  tokens + 2D centres, global-first soft-argmax over frame unless fovea covers), task-status head (3 classes,
  2 status tokens, 0.6 thresholds), step-expert gesture head (7 classes, shared 2 action tokens). Decoded to
  4x5 action rows at 30 Hz, action_offset=2 → first_frame_id=read_frame_id+2.
- Weights: 486 tensors; converter excludes unused lm_head; 360 fp16 + 126 fp32 = 1.71 GB (vs 4.43 GB FP32).

## Official MLX baseline (measured on M5 Pro under /tmp/m5_gpu.lock)
In-process official MlxRunner, 1366x768 capture, 1117-token prefix, 12 iters after 3 warmups:

| phase | p50 ms | p95 ms |
|---|---:|---:|
| prep (JPEG decode, resize, fovea, tokenizer/layout) | 8.06 | 8.87 |
| ViT frame (1920 patches) | 27.52 | 27.79 |
| ViT fovea (1764 patches) | 25.31 | 26.08 |
| language backbone (gather+24 layers+final norm) | 93.02 | 94.12 |
| heads + decode | 2.50 | 3.10 |
| **runner.run total** | **153.54** | **154.90** |

Official `dexter-server --device mlx --keep-running` WS round-trip (same client loop, 30 Hz, 90 frames,
8 model calls): client-measured p50 = **191-237 ms**, p95 = 270-300 ms; server log "model call took" median
~165 ms (first call + compile ~175-180 ms; later calls 152-270 ms due to MLX cache/contention).
README's "700 ms+" is not reproduced on this M5 Pro with mlx 0.32.5; baseline is ~154 ms compute / ~190 ms
WS round trip. Target <=133 ms and stretch 60-90 ms therefore require ~2x over MLX, not 5x.

Note: official MLX model runs backbone in FP16, heads in FP32; golden fixtures are from this MLX path
(the macOS self-hosted server path).

## Golden fixtures
`tests/golden/` (19 fires across 5 synthetic trajectories: click_save 5, drag_slider 4, scroll_page 3,
hover_menu 4, done_impossible 3; captures 1366x768, 1280x800, 1512x982, 1024x768). Each fixture dir has
`meta.json`, `in_0.jpg`, `in_1.jpg`, `token_ids.npy`, `segment.npy`, `index.npy`, `pad_masks.npy`,
`att_masks.npy`, `positions.npy`, `image_positions.npy`, `image_sizes.npy`, `frame_pixels.npy` [2,3,H,W],
`fovea_pixels.npy` [3,672,672], `fovea_box.npy`, `source_wh.npy`, `projection_state.npy` [60,5],
`vit_frame_tokens.npy` [480/476/486/475,1024], `vit_fovea_tokens.npy` [441,1024], `embeds.npy`,
`hidden.npy` [T,1024], `pointer_xy.npy`, `status_probs.npy`, `status_logits.npy`, `gesture_logits.npy`,
`raw.npy`, `actions.npy` [4,5]. `tests/golden/ws_trace.bin`: recorded official server WS conversation
(config/view/warmup/session/instruction + 90 obs + replies) for end-to-end replay parity.

## Ranked bottleneck plan
1. **Language backbone 93 ms (60%)** — prefill M=1117 through 24 layers. MPP FP16 GEMMs fused (in_proj_qkv,
   gate/up, qkv) + GDN recurrence kernel (fp32) + Flash/naive causal attention with q-gate + fused norms.
   Target <50 ms FP16; INT8 W8A8 MPP (sensitive layers/heads fp16/fp32) target <30 ms.
2. **ViT 52.8 ms (34%)** — 3684 patches through 12 blocks. MPP FP16 GEMMs with fused QKV, attention +
   RoPE, GELU, merger. Target <25 ms FP16, <15 ms INT8. (Cross-step full-frame ViT cache as described in
   the brief does NOT apply: temporal stacking means the pair shares one ViT pass; only the linear
   patch_embed contribution of the earlier frame is cacheable, a small win.)
3. **Prep 8 ms (5%)** — native ImageIO decode + antialias bilinear resize/fovea + tokenizer/layout.
   Target <3 ms (Accelerate/vImage or Metal compute), must match golden pixels strictly.
4. **Heads 2.5 ms (1.6%)** — fp32 pointer/status/gesture with soft-argmax; fuse into one command buffer.
5. **WS/session overhead ~20-25 ms in official Python** — native C++ single-loop server target <2 ms.
   Single command buffer per step / minimize CPU-GPU syncs; W8A8 in Phase 2 gated on parity.
