#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "dexter/tokenizer.h"

namespace dexter {

// Raw model call input built by the session layer from the observation history
// (see .research/dexter_spec.md §1.3).
struct RawFire {
  std::vector<uint8_t> jpeg_earlier;  // earlier input frame (or same as newest)
  std::vector<uint8_t> jpeg_newest;   // newest input frame
  std::vector<std::array<float, 5>> states;  // 60 rows, raw client values [0,1]
  std::vector<float> times;                  // 60 window times (s)
  float instruction_start = 0.0f;
  std::string task;  // full formatted prompt e.g. "Device: pc. Screen: 1366x768. Task: Click Save"
  int capture_w = 0;
  int capture_h = 0;
};

// Everything the engines need after CPU preprocessing and layout construction.
struct Preprocessed {
  int capture_w = 0, capture_h = 0;
  // Resized native frame pixels (e.g. 960x512 for 1366x768 capture) and patch grid (16px patches)
  int frame_w = 0, frame_h = 0;
  int frame_gh = 0, frame_gw = 0;  // frame_h/16, frame_w/16 (e.g. 32, 60)
  int fovea_render = 672;
  int fovea_gh = 42, fovea_gw = 42;
  std::array<float, 4> fovea_box{};  // [ox/W, oy/H, 224/W, 224/H]

  // Patchified fp16 (bit pattern in uint16_t), flattened rows:
  // order = (merged-block row, merged-block col, merge_h, merge_w), each row 1536 values
  // ordered (C, T, patch_h, patch_w).
  std::vector<uint16_t> frame_patches;  // [frame_gh*frame_gw, 1536]
  std::vector<uint16_t> fovea_patches;  // [fovea_gh*fovea_gw, 1536]

  // Debug / golden comparison copies of normalized pixels (float32).
  std::vector<float> frame_pixels;  // [2,3,frame_h,frame_w]
  std::vector<float> fovea_pixels;  // [3,672,672]

  // State projection input: [60,5] after coordinate encoding (state_proj input).
  std::vector<float> projection_state;

  // Prefix layout (single sample, all pad/att masks true).
  int seq_len = 0;
  int prompt_len = 0;  // number of instruction text tokens (P)
  std::vector<int32_t> token_ids;        // [T]
  std::vector<int32_t> segment;          // [T]  TEXT=0 STATE=1 FOVEA=2 HEAD=4 FRAME=5
  std::vector<int32_t> index;            // [T]
  std::vector<int32_t> positions;        // [T,3] row-major t,h,w
  std::vector<float> image_positions;    // [T,2] (0 for non-image tokens)
  std::vector<float> image_sizes;        // [T,2] (0 for non-image tokens)

  double prep_ms = 0.0;
};

struct StepResult {
  float pointer_xy[2] = {0, 0};
  float status_probs[3] = {0, 0, 0};
  float status_logits[3] = {0, 0, 0};
  float gesture_logits[7] = {0, 0, 0, 0, 0, 0, 0};
  int gesture = 0;       // 0..6
  float actions[4][5] = {};  // outgoing rows: x,y in [0,1], left/right 0/1, scroll -1/0/1
  int step_status = 0;   // 0 none, 1 complete, 2 impossible (thresholds from settings)
  double ms_prep = 0, ms_vision = 0, ms_text = 0, ms_heads = 0, ms_total = 0;
};

// CPU preprocessing + layout (Track 1). Must reproduce golden fixture arrays
// (frame_pixels, fovea_pixels, fovea_box, token_ids, segment, index, positions,
// image_positions, image_sizes, projection_state).
bool preprocess_fire(const RawFire& fire, const Tokenizer& tok, Preprocessed& out, std::string* err);

}  // namespace dexter
