#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "dexter/api.h"

namespace dexter {

// Preprocessor / policy constants (model config + processor config).
struct GridSpec {
  int factor = 32;
  int min_pixels = 65536;
  int max_pixels = 518400;
};

constexpr GridSpec kNativeGridSpec{};

struct RectI {
  int x = 0, y = 0, w = 0, h = 0;
};

// Returns the four served capture grids in the order used by the server's
// ServedSizes (sorted ascending by (w, h)): (800,608), (864,576), (896,544),
// (960,512) where each pair is (grid_w, grid_h).
const std::vector<std::pair<int, int>>& served_grids();

// Qwen2-VL smart_resize(h, w, factor, min_pixels, max_pixels), returning
// (grid_w, grid_h) in pixels (multiples of factor). On invalid input returns
// false and sets err.
bool native_grid(int width, int height, int& grid_w, int& grid_h, std::string* err,
                 const GridSpec& spec = kNativeGridSpec);

// Server view fitting (dexter_model.episode.fit_target with the served grids).
// On success returns true and fills capture. On refusal returns false and fills
// refuse_reason with the exact official TargetNotServed message.
bool fit_view(const RectI& display, const RectI& wanted, RectI& capture,
              std::string* refuse_reason);

struct LayoutInputs {
  const Tokenizer* tokenizer = nullptr;
  std::string task;
  std::vector<std::array<float, 5>> states;  // window states (raw [0,1] etc)
  std::vector<float> times;                  // window times (seconds)
  std::array<float, 4> fovea_box{};          // [ox/W, oy/H, 224/W, 224/H]
  int frame_gh = 0, frame_gw = 0;            // frame patch grid (16 px patches)
  int fovea_gh = 0, fovea_gw = 0;            // fovea patch grid (16 px patches)
};

// Builds the v2 prefix layout (token_ids compact text bank, segment/index/
// positions/image_positions/image_sizes) into out.
bool build_layout(const LayoutInputs& in, Preprocessed& out, std::string* err);

}  // namespace dexter
