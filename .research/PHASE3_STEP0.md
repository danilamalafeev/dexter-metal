# Phase 3 Step 0 — mandatory breakdown of the 87.0 ms default step (HEAD 7de70c4)

Measured on M5 Pro under `/tmp/m5_gpu.lock` with the default FWHT-rotated hybrid W8A8
(`models/dexter-1-0.8b/weights_i8_{lang,vision}.bin`), golden fixture `click_save_f002`
(T=1117, 1366x768 capture), `test_preproc --bench 30`, `test_vision --bench-iters 8`,
`test_text --bench`, and Phase-2.5 gate A/B (client/infer p50/p95).

## Measured top-level buckets (p50 ms)

| bucket | measured ms | share | notes |
|---|---:|---:|---|
| CPU prep + patchify (+ state/layout) | **1.51** | 1.8% | test_preproc p50 1.508 / p95 1.620; bit-exact |
| ViT frame (N=1920, hybrid INT8) | **15.35** | 18.0% | test_vision frame p50 15.35 / p95 15.40 |
| ViT fovea (N=1764, hybrid INT8) | **14.01** | 16.4% | test_vision fovea p50 14.01 / p95 14.03; total ViT 29.35 ms (p95 29.43) |
| Language backbone (T=1117, hybrid) | **51.94** | 60.9% | test_text lang p50 51.94 / p95 51.98 |
| Heads + postprocess (CPU FP32) | **0.71** | 0.8% | test_text heads p50 0.707 / p95 0.907 |
| **Stage sum** | **83.51** | — | 1.51 + 29.35 + 51.94 + 0.71 |
| Server orchestration / uploads / sync / WS | **~2.8** | 3.3% | infer p50 86.30 minus stage sum; client-WS adds ~0.7 -> client p50 87.01 |
| **End-to-end client p50 / p95** | **87.01 / 94.95** | 100% | 500-step p50 85.41 / p95 85.96 (no 30 Hz pacing) |

Ablations (same lock, measured): full FP16 language 77.50 ms (hybrid saves 25.56 ms);
full FP16 ViT 41.78 ms (hybrid saves 12.43 ms); FP16 vision merger vs INT8 0.5 ms.

## Sub-bucket attribution (from FLOPs / dispatch audit / Phase-2 kernel data)

ViT hybrid 29.35 ms (frame 15.35 + fovea 14.01; 3 command buffers total per step = one per
vision encode + one backbone):
- MPP INT8 GEMMs (qkv/proj/fc1/fc2 ×12 blocks + merger fc1/fc2): ~7–8 ms (326+121 GFLOP int8;
  Qwen3.5 ViT has **no output gate**, attention 12 heads × hd 64, N=1920/1764 per image).
- ViT FlashAttention + RoPE (FP16/mixed; 12 blocks, non-causal, 2×N²·hd): ~11–13 ms
  (frame ~6–7 ms, fovea ~5–6 ms) — the single largest ViT sub-bucket.
- LN/FWHT/quant/residual epilogues + patch_embed (FP16) + merger tail: ~6–8 ms.
- Two separate vision command buffers (frame then fovea) serialize; linear GEMMs could be
  packed M=1920+1764 into one batched pass.

Language hybrid 51.94 ms (one backbone CB; 24 layers = 18 GDN + 6 FullAttn):
- GDN FP16 projections (`in_proj_qkv` 1024→6144, `in_proj_z` 1024→2048, `out_proj` 2048→1024,
  ×18) + small b/a: ~18–22 ms (largest bucket; ~189M params FP16).
- INT8 MLP GEMMs (`gate/up/down` ×24, FWHT-rotated) + `q_proj` INT8 ×6: ~12–15 ms
  (~590 GFLOP MLP int8 at ~50–54 TOPS + fused swiglu/FWHT).
- GDN conv1d+SiLU + gated-delta recurrence (fp32, sequential over T=1117, 18 layers): ~11–14 ms
  (Phase-2 measured ~13.7 ms for delta recurrence; conv ~2.4 ms).
- FullAttn (`k/v/o` FP16, GQA causal flash attention ×6, RoPE/gate/norms): ~6–8 ms.
- Residual/norm/FWHT/quant/epilogues: remainder ~2–4 ms.

Command buffers / syncs: **3 commits + 3 `waitUntilCompleted`** per step (vision frame CB,
vision fovea CB, backbone CB); CPU heads run after backbone wait; no DtoH hidden copy (heads read
the shared hidden buffer directly). p95 tail (`94.95` client in 30 Hz A/B vs `85.96` 500-step):
30 Hz paced client + occasional GPU/DVFS/scheduling jitter under shared-GPU contention; all
PSOs are compiled at init and the warmup probe runs the full path, so no cold-shader miss.

## Ranked Phase-3 targets
1. **Language GDN FP16 projections (~20 ms)** — expand FWHT-rotated W8A8 safely to GDN
   `in_proj_qkv/z`, `out_proj` and FullAttn `k/v/o` (Track 1), plus fast GDN recurrence.
2. **ViT attention + LN/FWHT/quant overhead (~17–20 ms) and serial frame/fovea CBs** —
   optimize attention tiles / pack linear GEMMs across frame+fovea / fuse norms+GELU+FWHT+
   quant (Track 2).
3. **Command-buffer/sync orchestration + p95 tail (~2–5 ms)** — collapse to 1 CB per step
   (frame+fovea+backbone or fovea/frame parallel), remove sync bubbles, preallocate all shapes
   and warm every PSO/buffer (Track 3).
