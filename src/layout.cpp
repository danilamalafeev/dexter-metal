#include "dexter/layout.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dexter {
namespace {

constexpr int kActionOffset = 2;
constexpr int kChunkSize = 4;

// Segment ids from dexter_model/prefix.py.
constexpr int kSegText = 0;
constexpr int kSegState = 1;
constexpr int kSegFovea = 2;
constexpr int kSegHead = 4;
constexpr int kSegFrame = 5;

int floor_div(int a, int b) {
  // Python floor division for b > 0.
  int q = a / b;
  int r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}

long long round_half_even(double x) {
  // std::nearbyint uses the current rounding mode (nearest-even by default),
  // matching Python round()/numpy rint.
  return static_cast<long long>(std::nearbyint(x));
}

bool smart_resize(int height, int width, const GridSpec& spec, int& out_h, int& out_w,
                  std::string* err) {
  if (height < spec.factor || width < spec.factor) {
    if (err)
      *err = "height:" + std::to_string(height) + " or width:" + std::to_string(width) +
             " must be larger than factor:" + std::to_string(spec.factor);
    return false;
  }
  int max_hw = std::max(height, width);
  int min_hw = std::min(height, width);
  if (static_cast<double>(max_hw) / static_cast<double>(min_hw) > 200.0) {
    if (err)
      *err = "absolute aspect ratio must be smaller than 200, got " +
             std::to_string(static_cast<double>(max_hw) / static_cast<double>(min_hw));
    return false;
  }
  double h_bar = static_cast<double>(round_half_even(static_cast<double>(height) / spec.factor)) *
                 spec.factor;
  double w_bar = static_cast<double>(round_half_even(static_cast<double>(width) / spec.factor)) *
                 spec.factor;
  double pixels = static_cast<double>(height) * static_cast<double>(width);
  if (h_bar * w_bar > spec.max_pixels) {
    double beta = std::sqrt(pixels / static_cast<double>(spec.max_pixels));
    h_bar = std::max<double>(
        spec.factor,
        std::floor(static_cast<double>(height) / beta / spec.factor) * spec.factor);
    w_bar = std::max<double>(
        spec.factor,
        std::floor(static_cast<double>(width) / beta / spec.factor) * spec.factor);
  } else if (h_bar * w_bar < spec.min_pixels) {
    double beta = std::sqrt(static_cast<double>(spec.min_pixels) / pixels);
    h_bar = std::ceil(static_cast<double>(height) * beta / spec.factor) * spec.factor;
    w_bar = std::ceil(static_cast<double>(width) * beta / spec.factor) * spec.factor;
  }
  out_h = static_cast<int>(h_bar);
  out_w = static_cast<int>(w_bar);
  return true;
}

bool native_grid_spec(int width, int height, const GridSpec& spec, int& grid_w, int& grid_h,
                      std::string* err) {
  int h = 0, w = 0;
  if (!smart_resize(height, width, spec, h, w, err)) return false;
  grid_w = w;
  grid_h = h;
  return true;
}

int64_t area(int w, int h) { return static_cast<int64_t>(w) * static_cast<int64_t>(h); }

std::pair<int, int> landing_widths(int height, int grid_w, int grid_h, const GridSpec& spec) {
  double slack = static_cast<double>(spec.factor) / grid_w +
                 static_cast<double>(spec.factor) / grid_h;
  double exact = static_cast<double>(height) * grid_w / grid_h;
  int narrowest = std::max(1, static_cast<int>(std::floor(exact * (1.0 - slack))));
  int widest = static_cast<int>(std::ceil(exact * (1.0 + slack)));
  return {narrowest, widest};
}

struct SizeI {
  int w = 0, h = 0;
};

bool largest_crop(int width, int height, int grid_w, int grid_h, const GridSpec& spec,
                  SizeI& out) {
  bool has_best = false;
  SizeI best;
  int stop_min = grid_h - spec.factor / 2;
  for (int crop_h = height; crop_h >= stop_min; --crop_h) {
    auto [narrowest, widest0] = landing_widths(crop_h, grid_w, grid_h, spec);
    int widest = std::min(width, widest0);
    if (has_best && area(widest, crop_h) <= area(best.w, best.h)) break;
    int crop_w = -1;
    for (int w = widest; w >= narrowest; --w) {
      int gw = 0, gh = 0;
      if (!native_grid_spec(w, crop_h, spec, gw, gh, nullptr)) continue;
      if (gw == grid_w && gh == grid_h) {
        crop_w = w;
        break;
      }
    }
    if (crop_w != -1 && (!has_best || area(crop_w, crop_h) > area(best.w, best.h))) {
      best = {crop_w, crop_h};
      has_best = true;
    }
  }
  if (has_best) out = best;
  return has_best;
}

bool smallest_grow(int width, int height, int grid_w, int grid_h, const GridSpec& spec,
                   int room_w, int room_h, SizeI& out) {
  bool has_best = false;
  SizeI best;
  for (int grow_h = height; grow_h <= room_h; ++grow_h) {
    auto [narrowest0, widest0] = landing_widths(grow_h, grid_w, grid_h, spec);
    int narrowest = std::max(width, narrowest0);
    if (has_best && area(narrowest, grow_h) >= area(best.w, best.h)) break;
    int max_w = std::min(widest0, room_w);
    int grow_w = -1;
    for (int w = narrowest; w <= max_w; ++w) {
      int gw = 0, gh = 0;
      if (!native_grid_spec(w, grow_h, spec, gw, gh, nullptr)) continue;
      if (gw == grid_w && gh == grid_h) {
        grow_w = w;
        break;
      }
    }
    if (grow_w != -1 && (!has_best || area(grow_w, grow_h) < area(best.w, best.h))) {
      best = {grow_w, grow_h};
      has_best = true;
    }
  }
  if (has_best) out = best;
  return has_best;
}

struct PatchGeometry {
  std::vector<float> cx, cy, sx, sy;
};

PatchGeometry build_patch_geometry(int gh_tok, int gw_tok, const std::array<float, 4>& box) {
  PatchGeometry g;
  const int n = gh_tok * gw_tok;
  g.cx.resize(n);
  g.cy.resize(n);
  g.sx.resize(n);
  g.sy.resize(n);
  const float size_x = box[2] / static_cast<float>(gw_tok);
  const float size_y = box[3] / static_cast<float>(gh_tok);
  int idx = 0;
  for (int row = 0; row < gh_tok; ++row) {
    for (int col = 0; col < gw_tok; ++col, ++idx) {
      // make_patch_positions returns [row, col]; build_patch_geometry flips to
      // [col, row], i.e. xy is (x=col, y=row).
      const float x = static_cast<float>(col);
      const float y = static_cast<float>(row);
      g.cx[idx] = box[0] + (x + 0.5f) * size_x;
      g.cy[idx] = box[1] + (y + 0.5f) * size_y;
      g.sx[idx] = size_x;
      g.sy[idx] = size_y;
    }
  }
  return g;
}

// patch_under(points, grid=(rows=gh_tok, columns=gw_tok)): clamp points to
// [0,1], multiply by (columns, rows), floor, clamp to grid-1, flip to (row,col).
std::pair<int, int> patch_under(float x, float y, int gh_tok, int gw_tok) {
  float cx = std::min(std::max(x, 0.0f), 1.0f);
  float cy = std::min(std::max(y, 0.0f), 1.0f);
  int col = static_cast<int>(std::floor(cx * static_cast<float>(gw_tok)));
  int row = static_cast<int>(std::floor(cy * static_cast<float>(gh_tok)));
  col = std::min(col, gw_tok - 1);
  row = std::min(row, gh_tok - 1);
  return {row, col};
}

// Bounded per-thread memoization of tokenizer results. Task prompts repeat for
// every fire of an action and timestamp strings come from a finite set
// ("<0.00 seconds>".."<2.00 seconds>").
const std::vector<int>& cached_encode(const Tokenizer& tok, const std::string& text,
                                      bool is_task) {
  static thread_local std::unordered_map<std::string, std::vector<int>> task_cache;
  static thread_local std::unordered_map<std::string, std::vector<int>> ts_cache;
  auto& cache = is_task ? task_cache : ts_cache;
  auto it = cache.find(text);
  if (it != cache.end()) return it->second;
  std::vector<int> ids = tok.encode(text);
  const size_t cap = is_task ? 64 : 1024;
  if (cache.size() >= cap) cache.clear();
  auto res = cache.emplace(text, std::move(ids));
  return res.first->second;
}

}  // namespace

const std::vector<std::pair<int, int>>& served_grids() {
  static const std::vector<std::pair<int, int>> grids = {
      {800, 608}, {864, 576}, {896, 544}, {960, 512}};
  return grids;
}

bool native_grid(int width, int height, int& grid_w, int& grid_h, std::string* err,
                 const GridSpec& spec) {
  return native_grid_spec(width, height, spec, grid_w, grid_h, err);
}

bool fit_view(const RectI& display, const RectI& wanted, RectI& capture,
              std::string* refuse_reason) {
  auto refuse = [&](const std::string& msg) {
    if (refuse_reason) *refuse_reason = msg;
    return false;
  };
  if (wanted.w < 1 || wanted.h < 1) {
    return refuse("a rect needs a positive size, got Rect(x=" + std::to_string(wanted.x) +
                  ", y=" + std::to_string(wanted.y) + ", w=" + std::to_string(wanted.w) +
                  ", h=" + std::to_string(wanted.h) + ")");
  }
  if (display.w < 1 || display.h < 1) {
    return refuse("a rect needs a positive size, got Rect(x=" + std::to_string(display.x) +
                  ", y=" + std::to_string(display.y) + ", w=" + std::to_string(display.w) +
                  ", h=" + std::to_string(display.h) + ")");
  }
  const auto& grids = served_grids();
  int own_w = 0, own_h = 0;
  if (!native_grid_spec(wanted.w, wanted.h, kNativeGridSpec, own_w, own_h, nullptr)) {
    return refuse("a " + std::to_string(wanted.w) + "x" + std::to_string(wanted.h) +
                  " capture fits none of the served grids inside a " +
                  std::to_string(display.w) + "x" + std::to_string(display.h) + " display");
  }
  for (const auto& g : grids) {
    if (g.first == own_w && g.second == own_h) {
      capture = wanted;
      return true;
    }
  }
  // display_holding
  int center_x = wanted.x + floor_div(wanted.w, 2);
  int center_y = wanted.y + floor_div(wanted.h, 2);
  if (!(display.x <= center_x && center_x < display.x + display.w && display.y <= center_y &&
        center_y < display.y + display.h)) {
    return refuse("no display holds the center of the target Rect(x=" + std::to_string(wanted.x) +
                  ", y=" + std::to_string(wanted.y) + ", w=" + std::to_string(wanted.w) +
                  ", h=" + std::to_string(wanted.h) + ")");
  }
  // fit_capture: largest_crop first, then smallest_grow.
  bool has_crop = false;
  SizeI best_crop;
  for (const auto& g : grids) {
    SizeI crop;
    if (largest_crop(wanted.w, wanted.h, g.first, g.second, kNativeGridSpec, crop)) {
      if (!has_crop || area(crop.w, crop.h) > area(best_crop.w, best_crop.h)) {
        best_crop = crop;
        has_crop = true;
      }
    }
  }
  SizeI fit;
  bool has_fit = false;
  if (has_crop) {
    fit = best_crop;
    has_fit = true;
  } else {
    bool has_grow = false;
    SizeI best_grow;
    for (const auto& g : grids) {
      SizeI grow;
      if (smallest_grow(wanted.w, wanted.h, g.first, g.second, kNativeGridSpec, display.w,
                        display.h, grow)) {
        if (!has_grow || area(grow.w, grow.h) < area(best_grow.w, best_grow.h)) {
          best_grow = grow;
          has_grow = true;
        }
      }
    }
    if (has_grow) {
      fit = best_grow;
      has_fit = true;
    }
  }
  if (!has_fit) {
    std::string served;
    for (size_t i = 0; i < grids.size(); ++i) {
      if (i) served += ", ";
      served += std::to_string(grids[i].first) + "x" + std::to_string(grids[i].second);
    }
    return refuse("a " + std::to_string(wanted.w) + "x" + std::to_string(wanted.h) +
                  " capture fits none of the served grids " + served + ", inside a " +
                  std::to_string(display.w) + "x" + std::to_string(display.h) + " display");
  }
  // place_centered
  if (fit.w > display.w || fit.h > display.h) {
    return refuse("a " + std::to_string(fit.w) + "x" + std::to_string(fit.h) +
                  " capture does not fit the " + std::to_string(display.w) + "x" +
                  std::to_string(display.h) + " display");
  }
  int x = wanted.x + floor_div(wanted.w - fit.w, 2);
  int y = wanted.y + floor_div(wanted.h - fit.h, 2);
  x = std::min(std::max(x, display.x), display.x + display.w - fit.w);
  y = std::min(std::max(y, display.y), display.y + display.h - fit.h);
  capture = {x, y, fit.w, fit.h};
  return true;
}

bool build_layout(const LayoutInputs& in, Preprocessed& out, std::string* err) {
  if (in.tokenizer == nullptr) {
    if (err) *err = "layout needs a tokenizer";
    return false;
  }
  const int n_states = static_cast<int>(in.states.size());
  if (n_states <= 0 || static_cast<int>(in.times.size()) != n_states) {
    if (err) *err = "layout needs matching non-empty states and times";
    return false;
  }
  if (in.frame_gh <= 0 || in.frame_gw <= 0 || in.fovea_gh <= 0 || in.fovea_gw <= 0 ||
      (in.frame_gh % 2) || (in.frame_gw % 2) || (in.fovea_gh % 2) || (in.fovea_gw % 2)) {
    if (err) *err = "layout patch grids must be positive and even";
    return false;
  }
  const int frame_gh_tok = in.frame_gh / 2;
  const int frame_gw_tok = in.frame_gw / 2;
  const int fovea_gh_tok = in.fovea_gh / 2;
  const int fovea_gw_tok = in.fovea_gw / 2;
  if (fovea_gh_tok != fovea_gw_tok) {
    // Official build_patch_geometry works on (h, w) grids; handled generically anyway.
  }

  out.token_ids.clear();
  out.segment.clear();
  out.index.clear();
  out.positions.clear();
  out.image_positions.clear();
  out.image_sizes.clear();

  int pos = 0;
  int text_count = 0;
  int32_t* dummy = nullptr;
  (void)dummy;

  // SmolVLANewLineProcessor ensures the task description ends with a newline
  // before it reaches the tokenizer (golden layouts include the trailing 198).
  std::string prompt_text = in.task;
  if (prompt_text.empty() || prompt_text.back() != '\n') prompt_text.push_back('\n');
  const std::vector<int>& prompt_ids = cached_encode(*in.tokenizer, prompt_text, true);
  if (prompt_ids.empty()) {
    if (err) *err = "tokenizer produced no prompt tokens";
    return false;
  }
  out.prompt_len = static_cast<int>(prompt_ids.size());

  int vision_start = in.tokenizer->added_token_id("<|vision_start|>");
  int vision_end = in.tokenizer->added_token_id("<|vision_end|>");
  if (vision_start < 0 || vision_end < 0) {
    if (err) *err = "tokenizer lacks vision start/end tokens";
    return false;
  }

  const int frame_tokens = frame_gh_tok * frame_gw_tok;
  const int fovea_tokens = fovea_gh_tok * fovea_gw_tok;

  // Histories: official obs_frame_dt -> rebase_obs_dt pipeline in float32.
  std::vector<float> tf(n_states);
  for (int i = 0; i < n_states; ++i) tf[i] = static_cast<float>(in.times[i]);
  std::vector<float> odt(n_states);
  const double last_t = static_cast<double>(tf[n_states - 1]);
  for (int i = 0; i < n_states; ++i) {
    odt[i] = static_cast<float>(static_cast<double>(tf[i]) - last_t);
  }
  const float odt0 = odt[0];
  std::vector<float> rebased(n_states);
  for (int i = 0; i < n_states; ++i) rebased[i] = odt[i] - odt0;

  // Pre-tokenize timestamp strings from the bounded cache and count slots.
  std::vector<const std::vector<int>*> ts_per_row(n_states, nullptr);
  int ts_tokens = 0;
  int ts_rows = 0;
  for (int row = 0; row < n_states; ++row) {
    int rows_before_newest = n_states - 1 - row;
    if (rows_before_newest > 0 && ((rows_before_newest - kActionOffset) % kChunkSize) == 0) {
      char tsbuf[64];
      std::snprintf(tsbuf, sizeof(tsbuf), "<%.2f seconds>", static_cast<double>(rebased[row]));
      const std::vector<int>& ids = cached_encode(*in.tokenizer, std::string(tsbuf), false);
      if (ids.empty()) {
        if (err) *err = "tokenizer produced no ids for timestamp";
        return false;
      }
      ts_per_row[static_cast<size_t>(row)] = &ids;
      ts_tokens += static_cast<int>(ids.size());
      ++ts_rows;
    }
  }

  const int total_tokens = out.prompt_len + 4 + frame_tokens + fovea_tokens + n_states +
                           ts_tokens + ts_rows + 4;
  out.token_ids.reserve(static_cast<size_t>(total_tokens));
  out.segment.reserve(static_cast<size_t>(total_tokens));
  out.index.reserve(static_cast<size_t>(total_tokens));
  out.positions.reserve(static_cast<size_t>(total_tokens) * 3);
  out.image_positions.reserve(static_cast<size_t>(total_tokens) * 2);
  out.image_sizes.reserve(static_cast<size_t>(total_tokens) * 2);

  auto push_token = [&](int seg, int idx, int t, int h, int w, float ipx, float ipy, float isx,
                        float isy) {
    out.segment.push_back(seg);
    out.index.push_back(idx);
    out.positions.push_back(t);
    out.positions.push_back(h);
    out.positions.push_back(w);
    out.image_positions.push_back(ipx);
    out.image_positions.push_back(ipy);
    out.image_sizes.push_back(isx);
    out.image_sizes.push_back(isy);
  };
  auto add_text = [&](const std::vector<int>& ids) {
    for (int id : ids) {
      out.token_ids.push_back(static_cast<int32_t>(id));
      int t = pos;
      push_token(kSegText, text_count, t, t, t, 0.0f, 0.0f, 0.0f, 0.0f);
      ++text_count;
      ++pos;
    }
  };
  auto add_text_one = [&](int id) {
    out.token_ids.push_back(static_cast<int32_t>(id));
    int t = pos;
    push_token(kSegText, text_count, t, t, t, 0.0f, 0.0f, 0.0f, 0.0f);
    ++text_count;
    ++pos;
  };

  add_text(prompt_ids);

  // Frame image group.
  add_text_one(vision_start);
  const int frame_start = pos;
  const float frame_sx = 1.0f / static_cast<float>(frame_gw_tok);
  const float frame_sy = 1.0f / static_cast<float>(frame_gh_tok);
  {
    int i = 0;
    for (int row = 0; row < frame_gh_tok; ++row) {
      const float fy = static_cast<float>(row);
      const float cy = (fy + 0.5f) * frame_sy;
      for (int col = 0; col < frame_gw_tok; ++col, ++i) {
        const float fx = static_cast<float>(col);
        const float cx = (fx + 0.5f) * frame_sx;
        push_token(kSegFrame, i, frame_start, frame_start + row, frame_start + col, cx, cy,
                   frame_sx, frame_sy);
      }
    }
  }
  pos += std::max(frame_gh_tok, frame_gw_tok);
  add_text_one(vision_end);

  // Fovea image group, positioned through the frame span.
  add_text_one(vision_start);
  {
    const std::array<float, 4> box = in.fovea_box;
    const float fovea_sx = box[2] / static_cast<float>(fovea_gw_tok);
    const float fovea_sy = box[3] / static_cast<float>(fovea_gh_tok);
    int i = 0;
    for (int row = 0; row < fovea_gh_tok; ++row) {
      const float fy = static_cast<float>(row);
      const float cy = box[1] + (fy + 0.5f) * fovea_sy;
      for (int col = 0; col < fovea_gw_tok; ++col, ++i) {
        const float fx = static_cast<float>(col);
        const float cx = box[0] + (fx + 0.5f) * fovea_sx;
        auto [fr, fc] = patch_under(cx, cy, frame_gh_tok, frame_gw_tok);
        push_token(kSegFovea, i, frame_start, frame_start + fr, frame_start + fc, cx, cy,
                   fovea_sx, fovea_sy);
      }
    }
  }
  pos += std::max(fovea_gh_tok, fovea_gw_tok);
  add_text_one(vision_end);

  for (int row = 0; row < n_states; ++row) {
    const std::vector<int>* ts = ts_per_row[static_cast<size_t>(row)];
    if (ts != nullptr) add_text(*ts);
    auto [r, c] = patch_under(in.states[row][0], in.states[row][1], frame_gh_tok, frame_gw_tok);
    push_token(kSegState, row, frame_start, frame_start + r, frame_start + c, 0.0f, 0.0f, 0.0f,
               0.0f);
  }

  // 4 learned head tokens.
  for (int i = 0; i < 4; ++i) {
    int t = pos;
    push_token(kSegHead, i, t, t, t, 0.0f, 0.0f, 0.0f, 0.0f);
    ++pos;
  }

  out.seq_len = static_cast<int>(out.segment.size());
  if (static_cast<int>(out.index.size()) != out.seq_len ||
      static_cast<int>(out.positions.size()) != out.seq_len * 3 ||
      static_cast<int>(out.image_positions.size()) != out.seq_len * 2 ||
      static_cast<int>(out.image_sizes.size()) != out.seq_len * 2) {
    if (err) *err = "layout length mismatch";
    return false;
  }
  return true;
}

}  // namespace dexter
