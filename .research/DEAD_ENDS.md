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
