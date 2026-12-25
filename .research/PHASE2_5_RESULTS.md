# Phase 2.5 results — RSS fix + W8A8 parity recovery (merged HEAD c0f6877)

Date: 2026-12-25. Host: Apple M5 Pro (20-core GPU, 48 GB, macOS 27.2.1 / Metal 4.1). All GPU runs
used `/tmp/m5_gpu.lock`; another benchmark was active during the session, so interleaved A/B numbers
and quiet-window measurements are both reported. Final full gate: `build/phase2_5_gate/` (PASS).

## 1. FP16 peak-RSS root cause and fix
Root cause (confirmed by `vmmap --summary`): **the 1.71 GB weights file was resident twice**:
- both engines kept a 1.59 GiB resident `mmap` of `weights.bin` (`VisionEngine::weights_`, and
  `TextEngine::OwnWeights` for CPU heads/lazy vision pos_embed tables);
- both engines had additionally copied all tensors into Metal `MTLResourceStorageModeShared`
  buffers (1623.9 MiB `IOAccelerator (graphics)`).

Fix (branch `p25_rss_fix`, no converter/weights-format/shader/hot-path changes):
- `Weights::unload()` (`munmap` + clear tensor table); VisionEngine copies the tiny 3.5 MB pos_embed
  to heap, then unloads the mmap after staging vision weights.
- TextEngine keeps an fd, stages each tensor with `newBufferWithBytes` and releases each source
  page range via `MAP_FIXED` remap (avoids a transient 3.4 GB peak), copies the 11 FP32 head tensors
  (~4.3 MB) into heap storage, then unmaps `weights.bin`; INT8 sidecar mmap already released.
- Workspace audit: vision activations ~60.8 MB, text scratch ~131.9 MB — left unchanged (not
  over-allocated; target already exceeded by ~590 MB).

| metric | before (Phase 2) | after (RSS fix) |
|---|---:|---:|
| FP16 peak RSS (gate 500-step / A/B) | 3430.6 MB | **1800.9–1806.4 MB** (below MLX 1948.7 MB) |
| FP16 `/usr/bin/time -l` max RSS | 3427 MiB | **1803 MiB** |
| vmmap mapped-file resident | 1639.8 MiB | **1.5 MiB** |
| hybrid default peak RSS (500-step / A/B) | — | **1528.3 / 1534.2 MB** |

## 2. W8A8 parity recovery (branch `p25_w8a8_parity`)
Diagnostic ablation showed naive per-row W8A8 passes 19/19 golden but flips near-tie soft-argmax
candidates on the recorded WS trace (hidden drift meanAbs 0.117 vs 0.0034 FP16). Outlier audit
(FP16 activations, per-row max/RMS): language pre-norm mean 12.5 / peak 29.4, GDN gated mean 16.7 /
peak 45.2, swiglu mean 17.4 / peak 59.7; ViT mlp_h mean 22.3 / peak 55.4. Activation quantization
before `out_proj`/`down_proj` dominated the drift.

Chosen scheme (Option C, now default): **offline block-wise orthonormal FWHT (B=256) rotated W8A8
hybrid**:
- Language: INT8 all 24 MLP (`gate/up/down`) + FullAttn `q_proj`; FP16 GDN (`in_proj_qkv/z`,
  `out_proj`) + `k/v/o_proj`. Fused online FWHT kernels (`rmsnorm_centred_add_fwht_q_1024`,
  `swiglu_fwht_q_3584`, `fwht_quant_256`).
- Vision: FWHT-rotated INT8 for all 12 blocks (`qkv/proj/fc1/fc2`) + merger; FP16 `patch_embed`.
  Fused `layernorm_fwht_q_f16` / `layernorm_res_fwht_q_f16`.
- Additional safe wins: FP16 text GEMM tiling 64×128×256, vDSP head LayerNorm (heads 1.57→0.71 ms),
  persistent input buffers/MRoPE cache, removed hidden readback copy; mmap pages dropped after init.
- Sidecar formats: language `DXI8LANG` v1 `quant_mode=3` (FWHT B=256, 498.6 MB); vision
  `DXT1I8V` v2 `fwht_block=256` (99.1 MB). Regenerate:
  ```
  python3 scripts/convert_int8_lang.py --weights models/dexter-1-0.8b/weights.bin \
    --manifest models/dexter-1-0.8b/manifest.json --out models/dexter-1-0.8b/weights_i8_lang.bin
  python3 scripts/convert_int8_vision.py --model-dir models/dexter-1-0.8b \
    --out models/dexter-1-0.8b/weights_i8_vision.bin
  ```
- Env toggles: `DEXTER_FP16=1` forces FP16 fallback; rotated sidecars auto-enable hybrid when
  present; `DEXTER_LANG_INT8=0|1`, `DEXTER_VISION_INT8=0|1` override; legacy unrotated sidecars
  remain opt-in via `DEXTER_*_INT8=1`. Warmup executes the full frame+fovea+backbone path with all
  PSOs compiled at init; 500-step p95−p50 = +0.55 ms; 30 Hz A/B tail p95 94.95 ms (gate <100).

## 3. Ablation table
| variant | hidden meanAbs drift | golden max pointer px | WS replay max px (pass) | client p50 / p95 ms | 500-step p50 / p95 ms | peak RSS MB | promoted default? |
|---|---:|---:|---:|---:|---:|---:|---|
| FP16 default old (Phase 2) | 0.00337 | 0.1566 (19/19) | 0.0385 (8/8) | 127.44 / 127.83 | 128.21 / 129.23 | 3430.6 | superseded |
| FP16 RSS-fixed (`DEXTER_FP16=1`, merged) | 0.00337 | 0.1566 (19/19) | 0.0385 (8/8) | 122.47 / 123.01 | 123.61 / 124.37 | 1800.9–1806.4 | fallback (`DEXTER_FP16=1`) |
| naive W8A8 legacy (old opt-in) | 0.11732 | 1.1901 (19/19) | 16.2537 (6/8) | 83.78 / 93.63 | 79.89 / 80.35 | 1876.8 | no (replay fail) |
| `LANG_INT8` only (legacy lang, FP16 ViT) | 0.10784 | 2.6699 (18/19) | 0.8696 (8/8) | 91.2 / 100.4 | — | 1336.7 | no (golden fail) |
| Selective-FP16 (FWHT lang hybrid, FP16 ViT) | 0.02789 | 74.315 (18/19) | 0.1631 (8/8) | 97.3 / 98.5 | — | 1527.4 | no (golden fail) |
| **FWHT W8A8 hybrid (new default)** | **0.03631** | **0.6375 (19/19)** | **0.2294 (8/8)** | **87.01 / 94.95** | **85.41 / 85.96** | **1528.3–1534.2** | **YES** |

Note: same-binary FP16 fallback (122.47/123.01 ms) vs hybrid default (87.01/94.95 ms) = 1.41× p50.
Official MLX reference: hidden drift 0, client 149.22 / 153.14 ms, peak RSS 1948.7 MB.

## 4. Strict promotion gate — merged default FWVH hybrid (all PASS)
1. Golden fixtures: **19/19 PASS**, gesture/status 19/19 exact, pointer max **0.6375 px** (≤1.0);
   layout/pixels bit-exact; hidden meanAbs 0.03631; actions maxAbs 7.97e-4.
2. WS trace replay: **8/8 actions, 90/90 acks**, gesture/status exact, pointer max **0.2294 px**
   (≤1.5), errors `[]` (hidden drift 0.036 vs 0.0034 FP16 / 0.117 old W8A8).
3. Official Python `dexter_client` e2e: **PASS** (protocol 106, model dexter-1-0.8b, COMPLETE,
   PointerEnd released, no errors).
4. 500 steps: **500/500**, RSS growth **0.02%** (<1%), peak **1528.3 MB** (≤2.2 GB), fds stable,
   SIGTERM close 4410 rc0; `MTL_SHADER_VALIDATION=1` **5/5 PASS rc0**.
5. Interleaved A/B under lock (3×120 frames): client p50 **87.01 ms** (<95), p95 **94.95 ms**
   (<100), infer p50 86.30 / p95 94.21; speedup 1.573× vs Phase-1 baseline (1.41× vs same-binary
   FP16). Stretch p50 <85 ms not met (gate p50 87.01; 500-step p50 85.41).
- Full gate command: `python3 scripts/phase2_gate.py --workdir . --candidate-cmd "<server cmd>" --baseline-cmd "/tmp/dexter_baseline_server --host 127.0.0.1 --port {port} --weights-dir models/dexter-1-0.8b --keep-running" --steps 500 --trials 3 --frames 120`
- FP16 fallback full gate (`--env DEXTER_FP16=1`): ALL PASS, replay 0.0385 px, 500-step
  123.61/124.37 ms, peak RSS 1800.9 MB.

## 5. Launch commands
Default (FWHT-rotated hybrid W8A8; requires regenerated sidecars in weights dir):
```
DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
```
FP16 fallback:
```
DEXTER_FP16=1 DEXTER_SERVER_URL=ws://127.0.0.1:8765/ws ./build/dexter-server --host 127.0.0.1 --port 8765 --weights-dir models/dexter-1-0.8b --keep-running
```
