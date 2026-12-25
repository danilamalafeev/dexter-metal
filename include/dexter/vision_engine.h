#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace dexter {

// Native Metal 4.1 Vision Encoder (Qwen3.5 ViT, 12 blocks) - Track 2.
// Takes patchified fp16 inputs (see Preprocessed) and produces merged tokens.
class VisionEngine {
 public:
  VisionEngine();
  ~VisionEngine();
  VisionEngine(const VisionEngine&) = delete;
  VisionEngine& operator=(const VisionEngine&) = delete;

  // weights_bin_path: path to models/dexter-1-0.8b/weights.bin (mmap).
  bool init(const std::string& weights_bin_path, std::string* err);

  // patches: [gh*gw, 1536] fp16 bit patterns; gh, gw patch grid (e.g. 32x60 or 42x42).
  // out: [ (gh/2)*(gw/2), 1024 ] float32 token values (the fp16 ViT output cast to float).
  bool encode(const uint16_t* patches, int gh, int gw, std::vector<float>& out, std::string* err);

  // Batched two-image encode (e.g. frame + fovea) in one Metal command buffer:
  // linear GEMMs/norms/FWHT/quant run over concatenated token rows while RoPE
  // and non-causal attention run per-image segments. Outputs match encode().
  bool encode_pair(const uint16_t* patches1, int gh1, int gw1,
                   const uint16_t* patches2, int gh2, int gw2,
                   std::vector<float>& out1, std::vector<float>& out2, std::string* err);

  // Phase 3 Track 3 additive single-command-buffer plumbing.
  // Encode one input into caller-owned command buffer `cb` (opaque
  // id<MTLCommandBuffer>) without committing/waiting and without the CPU
  // fp16->fp32 token conversion. `slot` selects 0 or 1, each with its own
  // persistent patch-input and token-output buffers so frame + fovea can be
  // recorded into one command buffer without aliasing. `tokens_buffer(slot)`
  // returns the opaque id<MTLBuffer> holding fp16 tokens [M,1024] once the
  // command buffer has completed.
  bool encode_into(void* cb, int slot, const uint16_t* patches, int gh, int gw, std::string* err);
  const void* tokens_buffer(int slot) const;

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace dexter
