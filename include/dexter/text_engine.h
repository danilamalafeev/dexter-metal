#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "dexter/api.h"

namespace dexter {

// Inputs to the Qwen3.5-0.8B text decoder + heads (Track 3).
struct TextInputs {
  int seq_len = 0;
  int prompt_len = 0;
  const int32_t* token_ids = nullptr;        // [T]
  const int32_t* segment = nullptr;          // [T]
  const int32_t* index = nullptr;            // [T]
  const int32_t* positions = nullptr;        // [T,3] t,h,w
  const float* projection_state = nullptr;   // [60,5]
  // ViT outputs as float32 values (already fp16-rounded from ViT); arrays as in golden:
  const float* vit_frame_tokens = nullptr;   // [frame_tokens,1024]
  int frame_tokens = 0;
  const float* vit_fovea_tokens = nullptr;   // [fovea_tokens,1024]
  int fovea_tokens = 0;
  const float* image_positions = nullptr;    // [T,2]
  const float* image_sizes = nullptr;        // [T,2]
  float capture_w = 0, capture_h = 0;
  float newest_state_raw[5] = {0, 0, 0, 0, 0};  // raw newest state row (for gesture masking)
};

class TextEngine {
 public:
  TextEngine();
  ~TextEngine();
  TextEngine(const TextEngine&) = delete;
  TextEngine& operator=(const TextEngine&) = delete;

  bool init(const std::string& weights_bin_path, std::string* err);

  // Backbone only: returns final hidden state [T,1024] float32.
  bool run_backbone(const TextInputs& in, std::vector<float>& hidden, std::string* err);

  // Heads only: given hidden [T,1024] fp32 from run_backbone, returns pointer,
  // status logits/probs, gesture logits/id, outgoing actions rows (step_status=0;
  // session layer applies thresholds). All head math is FP32.
  bool run_heads(const TextInputs& in, const float* hidden, StepResult& res, std::string* err);

  // Convenience: backbone + heads.
  bool run(const TextInputs& in, StepResult& res, std::string* err);

  // Phase 3 Track 3 additive single-command-buffer plumbing.
  // Record embed + 24 backbone layers into caller-owned command buffer `cb`
  // (opaque id<MTLCommandBuffer>) without committing/waiting. When
  // frame_tokens_dev / fovea_tokens_dev are non-null (opaque id<MTLBuffer>
  // holding fp16 tokens [M,1024] with matching counts) and embed_pso is the
  // half-input embed pipeline, the vision token buffers are consumed directly
  // on the GPU (no CPU fp32 conversion or re-upload).
  bool encode_backbone_into(void* cb, const TextInputs& in,
                            const void* frame_tokens_dev, int frame_tokens_n,
                            const void* fovea_tokens_dev, int fovea_tokens_n,
                            void* embed_pso, std::string* err);

  // Run the FP32 CPU heads on the final hidden buffer produced by the last
  // encode_backbone_into / run_backbone call (valid after the command buffer
  // has completed).
  bool run_heads_after_backbone(const TextInputs& in, StepResult& res, std::string* err);

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace dexter
