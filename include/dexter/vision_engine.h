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

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace dexter
