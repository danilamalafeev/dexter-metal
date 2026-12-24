#include "dexter/api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "dexter/jpeg_decode.h"
#include "dexter/layout.h"

namespace dexter {
namespace {

constexpr int kPatch = 16;
constexpr int kTemporalPatch = 2;
constexpr int kFoveaCrop = 224;
constexpr int kFoveaRender = 672;

// ---------------------------------------------------------------------------
// fp16 conversion (round-to-nearest-even, matches torch/numpy .astype(float16))
// ---------------------------------------------------------------------------
uint16_t f32_to_f16_bits(float value) {
#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__FLT16_MANT_DIG__)
  // Hardware fcvt h,s uses round-to-nearest-even and matches numpy/torch.
  _Float16 h = static_cast<_Float16>(value);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
#else
  uint32_t x = 0;
  std::memcpy(&x, &value, sizeof(x));
  uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  uint32_t abs = x & 0x7FFFFFFFu;
  if (abs >= 0x7F800000u) {
    uint16_t nan_bit = (abs > 0x7F800000u) ? 0x0200u : 0u;
    return static_cast<uint16_t>(sign | 0x7C00u | nan_bit);
  }
  // Half max finite is 65504 (0x477FE000); values >= 65520 round to inf.
  if (abs >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t exp = (abs >> 23) & 0xFFu;
  uint32_t mant = abs & 0x7FFFFFu;
  if (exp == 0) return sign;  // float subnormals are far below f16 subnormals
  int32_t e = static_cast<int32_t>(exp) - 112;  // half biased exponent
  if (e <= 0) {
    if (e < -10) return sign;  // underflow to signed zero
    uint32_t m = mant | 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t half_bit = 1u << (shift - 1);
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = m & mask;
    uint32_t q = m >> shift;
    if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
  }
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t out_mant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (out_mant & 1u))) {
    ++out_mant;
    if (out_mant == 0x400u) {
      out_mant = 0;
      ++e;
      if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e) << 10) |
                               static_cast<uint16_t>(out_mant));
#endif
}

// ---------------------------------------------------------------------------
// Torchvision bilinear antialias resize (align_corners=False, antialias=True).
// Faithful port of ATen's separable HelperInterpLinear AA path:
//   * float32 scale/support/weights computed with the exact C++ promotion rules
//   * horizontal pass (float32) then vertical pass (float32) over the intermediate
//   * uint8 rounding (round-half-to-even) then normalize (x/255-0.5)/0.5
// ---------------------------------------------------------------------------
struct Tap {
  int index;
  float weight;
};

struct AxisWeights {
  std::vector<int> offsets;  // size out_size + 1
  std::vector<Tap> taps;
};

AxisWeights compute_axis_weights(int in_size, int out_size) {
  AxisWeights aw;
  aw.offsets.resize(out_size + 1);
  const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
  const float support = scale >= 1.0f ? scale : 1.0f;
  const float invscale = scale >= 1.0f ? static_cast<float>(1.0 / static_cast<double>(scale)) : 1.0f;
  const int max_interp_size = static_cast<int>(std::ceil(static_cast<double>(support))) * 2 + 1;
  aw.taps.reserve(static_cast<size_t>(out_size) * max_interp_size);
  for (int i = 0; i < out_size; ++i) {
    aw.offsets[i] = static_cast<int>(aw.taps.size());
    // scalar_t center = scale * (i + 0.5);  (float * double -> double -> float)
    const float center = static_cast<float>(static_cast<double>(scale) *
                                            (static_cast<double>(i) + 0.5));
    int64_t xmin = std::max<int64_t>(
        static_cast<int64_t>(static_cast<double>(center - support) + 0.5), 0);
    int64_t xmax_raw = std::min<int64_t>(
        static_cast<int64_t>(static_cast<double>(center + support) + 0.5), in_size);
    int64_t xsize = std::clamp<int64_t>(xmax_raw - xmin, 0, max_interp_size);
    if (xsize <= 0) {
      xmin = std::min<int64_t>(std::max<int64_t>(xmin, 0), in_size - 1);
      xsize = 1;
    }
    std::vector<float> local(static_cast<size_t>(xsize), 0.0f);
    float total_w = 0.0f;
    for (int64_t j = 0; j < xsize; ++j) {
      // aa_filter((j + xmin - center + 0.5) * invscale) with scalar_t=float.
      float base = static_cast<float>(j + xmin) - center;
      double arg_d = (static_cast<double>(base) + 0.5) * static_cast<double>(invscale);
      float arg = static_cast<float>(arg_d);
      float ax = std::fabs(arg);
      float w = 0.0f;
      if (ax < 1.0f) w = static_cast<float>(1.0 - static_cast<double>(ax));
      local[static_cast<size_t>(j)] = w;
      total_w += w;
    }
    if (total_w != 0.0f) {
      for (float& w : local) w /= total_w;
    }
    for (int64_t j = 0; j < xsize; ++j) {
      aw.taps.push_back({static_cast<int>(xmin + j), local[static_cast<size_t>(j)]});
    }
  }
  aw.offsets[out_size] = static_cast<int>(aw.taps.size());
  return aw;
}

template <typename Fn>
void parallel_for_rows(int total_rows, Fn&& fn) {
  int hw = static_cast<int>(std::thread::hardware_concurrency());
  int n_threads = std::min({std::max(hw, 1), 8, std::max(total_rows, 1)});
  if (total_rows < 32 || n_threads <= 1) {
    for (int y = 0; y < total_rows; ++y) fn(y);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_threads));
  for (int t = 0; t < n_threads; ++t) {
    int begin = static_cast<int>((static_cast<int64_t>(total_rows) * t) / n_threads);
    int end = static_cast<int>((static_cast<int64_t>(total_rows) * (t + 1)) / n_threads);
    threads.emplace_back([&, begin, end]() {
      for (int y = begin; y < end; ++y) fn(y);
    });
  }
  for (auto& th : threads) th.join();
}

uint8_t round_clamp_u8(float v) {
  float r = std::nearbyint(v);
  if (r < 0.0f) r = 0.0f;
  if (r > 255.0f) r = 255.0f;
  return static_cast<uint8_t>(r);
}

inline float normalize_pixel_u8(uint8_t q) {
  float v = static_cast<float>(q) / 255.0f;
  return (v - 0.5f) / 0.5f;
}

// Resize uint8 RGB HWC -> normalized float32 CHW (out points to [3, outH, outW]).
void resize_normalize_rgb(const uint8_t* rgb, int in_w, int in_h, int out_w, int out_h,
                          float* out_chw) {
  if (in_w == out_w && in_h == out_h) {
    parallel_for_rows(out_h, [&](int y) {
      for (int x = 0; x < out_w; ++x) {
        const uint8_t* px = rgb + (static_cast<size_t>(y) * in_w + x) * 3;
        for (int c = 0; c < 3; ++c) {
          out_chw[(static_cast<size_t>(c) * out_h + y) * out_w + x] =
              normalize_pixel_u8(px[c]);
        }
      }
    });
    return;
  }
  AxisWeights wy = compute_axis_weights(in_h, out_h);
  AxisWeights wx = compute_axis_weights(in_w, out_w);

  // Pass 1 (horizontal, W): input RGB HWC uint8 -> intermediate float32 [3, in_h, out_w].
  const size_t h_plane = static_cast<size_t>(in_h) * out_w;
  std::vector<float> tmp(3 * h_plane);
  parallel_for_rows(in_h * 3, [&](int row_id) {
    int c = row_id % 3;
    int y = row_id / 3;
    const uint8_t* row = rgb + (static_cast<size_t>(y) * in_w) * 3;
    float* dst = tmp.data() + static_cast<size_t>(c) * h_plane + static_cast<size_t>(y) * out_w;
    for (int ox = 0; ox < out_w; ++ox) {
      const int x0 = wx.offsets[ox], x1 = wx.offsets[ox + 1];
      float output = 0.0f;
      if (x0 < x1) {
        output = static_cast<float>(row[wx.taps[x0].index * 3 + c]) * wx.taps[x0].weight;
        for (int xi = x0 + 1; xi < x1; ++xi) {
          const Tap& tx = wx.taps[xi];
          output = std::fma(static_cast<float>(row[tx.index * 3 + c]), tx.weight, output);
        }
      }
      dst[ox] = output;
    }
  });

  // Pass 2 (vertical, H) + uint8 rounding + normalization.
  parallel_for_rows(out_h * 3, [&](int row_id) {
    int c = row_id % 3;
    int oy = row_id / 3;
    const int y0 = wy.offsets[oy], y1 = wy.offsets[oy + 1];
    const float* src_plane = tmp.data() + static_cast<size_t>(c) * h_plane;
    float* dst = out_chw + (static_cast<size_t>(c) * out_h + oy) * out_w;
    for (int ox = 0; ox < out_w; ++ox) {
      float output = 0.0f;
      if (y0 < y1) {
        output = src_plane[static_cast<size_t>(wy.taps[y0].index) * out_w + ox] *
                 wy.taps[y0].weight;
        for (int yi = y0 + 1; yi < y1; ++yi) {
          const Tap& ty = wy.taps[yi];
          output = std::fma(src_plane[static_cast<size_t>(ty.index) * out_w + ox], ty.weight,
                            output);
        }
      }
      dst[ox] = normalize_pixel_u8(round_clamp_u8(output));
    }
  });
}

// Patchify normalized pixels into fp16 rows in Qwen vision order:
// (merged-block row, merged-block col, merge_h, merge_w), each row 1536 values
// ordered (C, T, patch_h, patch_w) with T=2 (fovea duplicates its single frame).
void patchify_to_fp16(const float* chw, int channels, int Tslots, int H, int W, int channels_in,
                      int temporal_in, std::vector<uint16_t>& out) {
  (void)Tslots;
  const int gh = H / kPatch;
  const int gw = W / kPatch;
  const int mw_b = gw / 2;
  const int row_len = channels_in * temporal_in * kPatch * kPatch;
  const int n_patches = gh * gw;
  const bool is_frame = (channels == 3 * 2);
  out.resize(static_cast<size_t>(n_patches) * row_len);
  const size_t frame_plane = static_cast<size_t>(H) * W;
  parallel_for_rows(n_patches, [&](int k) {
    uint16_t* dst = out.data() + static_cast<size_t>(k) * row_len;
    int block_idx = k / 4;
    int rem = k % 4;
    int mh = rem / 2;
    int mw = rem % 2;
    int by = block_idx / mw_b;
    int bx = block_idx % mw_b;
    const int py0 = (by * 2 + mh) * kPatch;
    const int px0 = (bx * 2 + mw) * kPatch;
    for (int c = 0; c < channels_in; ++c) {
      for (int t = 0; t < temporal_in; ++t) {
        const float* plane;
        if (is_frame) {
          plane = chw + (static_cast<size_t>(t) * 3 + c) * frame_plane;
        } else {
          plane = chw + static_cast<size_t>(c) * frame_plane;
        }
        uint16_t* base = dst + (c * temporal_in + t) * kPatch * kPatch;
        for (int ph = 0; ph < kPatch; ++ph) {
          const float* src = plane + static_cast<size_t>(py0 + ph) * W + px0;
          uint16_t* drow = base + ph * kPatch;
          for (int pw = 0; pw < kPatch; ++pw) {
            drow[pw] = f32_to_f16_bits(src[pw]);
          }
        }
      }
    }
  });
}

}  // namespace

bool preprocess_fire(const RawFire& fire, const Tokenizer& tok, Preprocessed& out,
                     std::string* err) {
  auto t_start = std::chrono::steady_clock::now();
  out = Preprocessed();

  // Decode both JPEG inputs in parallel (independent scalar decoders).
  int w0 = 0, h0 = 0, w1 = 0, h1 = 0;
  std::vector<uint8_t> rgb0, rgb1;
  std::string err0, err1;
  bool ok0 = false, ok1 = false;
  std::thread decode_thread([&]() {
    ok0 = decode_jpeg_rgb8(fire.jpeg_earlier.data(), fire.jpeg_earlier.size(), w0, h0, rgb0,
                           &err0);
  });
  ok1 = decode_jpeg_rgb8(fire.jpeg_newest.data(), fire.jpeg_newest.size(), w1, h1, rgb1, &err1);
  decode_thread.join();
  if (!ok1) {
    if (err) *err = err1;
    return false;
  }
  if (!ok0) {
    if (err) *err = err0;
    return false;
  }
  if (fire.capture_w > 0 && fire.capture_h > 0) {
    if (w1 != fire.capture_w || h1 != fire.capture_h) {
      if (err)
        *err = "the frame is " + std::to_string(w1) + "x" + std::to_string(h1) + ", the capture is " +
               std::to_string(fire.capture_w) + "x" + std::to_string(fire.capture_h);
      return false;
    }
    out.capture_w = fire.capture_w;
    out.capture_h = fire.capture_h;
  } else {
    out.capture_w = w1;
    out.capture_h = h1;
  }
  // find_stackable_input_frames: use both in order if same shape, else newest twice.
  const bool stack_both = (w0 == w1 && h0 == h1);
  const int W = w1, H = h1;

  // Frame resize/normalize into [2,3,frame_h,frame_w].
  int grid_w = 0, grid_h = 0;
  if (!native_grid(W, H, grid_w, grid_h, err)) return false;
  out.frame_w = grid_w;
  out.frame_h = grid_h;
  out.frame_gh = grid_h / kPatch;
  out.frame_gw = grid_w / kPatch;
  out.fovea_render = kFoveaRender;
  out.fovea_gh = kFoveaRender / kPatch;
  out.fovea_gw = kFoveaRender / kPatch;

  const size_t frame_plane = static_cast<size_t>(grid_h) * grid_w;
  out.frame_pixels.resize(2 * 3 * frame_plane);
  resize_normalize_rgb(stack_both ? rgb0.data() : rgb1.data(), stack_both ? w0 : w1,
                       stack_both ? h0 : h1, grid_w, grid_h, out.frame_pixels.data());
  resize_normalize_rgb(rgb1.data(), W, H, grid_w, grid_h, out.frame_pixels.data() + 3 * frame_plane);

  // Fovea crop from newest raw frame using newest raw state XY.
  if (fire.states.empty()) {
    if (err) *err = "fovea needs a newest state row";
    return false;
  }
  const float cursor_x = fire.states.back()[0];
  const float cursor_y = fire.states.back()[1];
  if (!std::isfinite(cursor_x) || !std::isfinite(cursor_y)) {
    if (err) *err = "fovea cursor is not finite";
    return false;
  }
  int center_x = static_cast<int>(std::nearbyint(cursor_x * static_cast<float>(W)));
  int center_y = static_cast<int>(std::nearbyint(cursor_y * static_cast<float>(H)));
  int slack_x = W - kFoveaCrop;
  int slack_y = H - kFoveaCrop;
  int origin_x = center_x - kFoveaCrop / 2;
  int origin_y = center_y - kFoveaCrop / 2;
  origin_x = std::min(std::max(origin_x, std::min(0, slack_x)), std::max(0, slack_x));
  origin_y = std::min(std::max(origin_y, std::min(0, slack_y)), std::max(0, slack_y));
  out.fovea_box[0] = static_cast<float>(origin_x) / static_cast<float>(W);
  out.fovea_box[1] = static_cast<float>(origin_y) / static_cast<float>(H);
  // PyTorch evaluates Python-int / float32-tensor as tensor.reciprocal() * int,
  // which rounds differently from a direct float division for some sizes.
  out.fovea_box[2] = (1.0f / static_cast<float>(W)) * static_cast<float>(kFoveaCrop);
  out.fovea_box[3] = (1.0f / static_cast<float>(H)) * static_cast<float>(kFoveaCrop);

  std::vector<uint8_t> crop(static_cast<size_t>(kFoveaCrop) * kFoveaCrop * 3, 0);
  const bool crop_inside = (origin_x >= 0 && origin_y >= 0 && origin_x + kFoveaCrop <= W &&
                            origin_y + kFoveaCrop <= H);
  if (crop_inside) {
    for (int y = 0; y < kFoveaCrop; ++y) {
      const uint8_t* src = rgb1.data() +
                           (static_cast<size_t>(origin_y + y) * W + origin_x) * 3;
      std::memcpy(crop.data() + static_cast<size_t>(y) * kFoveaCrop * 3, src,
                  static_cast<size_t>(kFoveaCrop) * 3);
    }
  } else {
    int src_x0 = std::max(origin_x, 0), src_y0 = std::max(origin_y, 0);
    int end_x = std::min(origin_x + kFoveaCrop, W), end_y = std::min(origin_y + kFoveaCrop, H);
    for (int sy = src_y0; sy < end_y; ++sy) {
      for (int sx = src_x0; sx < end_x; ++sx) {
        int dy = (sy - origin_y) * kFoveaCrop + (sx - origin_x);
        const uint8_t* sp = rgb1.data() + (static_cast<size_t>(sy) * W + sx) * 3;
        std::memcpy(crop.data() + static_cast<size_t>(dy) * 3, sp, 3);
      }
    }
  }
  const size_t fovea_plane = static_cast<size_t>(kFoveaRender) * kFoveaRender;
  out.fovea_pixels.resize(3 * fovea_plane);
  resize_normalize_rgb(crop.data(), kFoveaCrop, kFoveaCrop, kFoveaRender, kFoveaRender,
                       out.fovea_pixels.data());

  // Patchify normalized pixels to fp16 (frame T=2, fovea T=2 duplicated).
  patchify_to_fp16(out.frame_pixels.data(), 6, 2, grid_h, grid_w, 3, kTemporalPatch,
                   out.frame_patches);
  patchify_to_fp16(out.fovea_pixels.data(), 3, 1, kFoveaRender, kFoveaRender, 3,
                   kTemporalPatch, out.fovea_patches);

  // State projection: state_norm = (raw - 0.5)/0.5, then pixel-space XY encode.
  const int n_states = static_cast<int>(fire.states.size());
  out.projection_state.resize(static_cast<size_t>(n_states) * 5);
  const float mean_x = static_cast<float>(650.0169387569567);
  const float mean_y = static_cast<float>(382.25309131441554);
  const float scale_px = static_cast<float>(296.3851072094528);
  const float fw = static_cast<float>(W), fh = static_cast<float>(H);
  for (int i = 0; i < n_states; ++i) {
    float norm[5];
    for (int j = 0; j < 5; ++j) norm[j] = (fire.states[i][j] - 0.5f) / 0.5f;
    float* dst = out.projection_state.data() + static_cast<size_t>(i) * 5;
    dst[0] = (((norm[0] + 1.0f) * 0.5f) * fw - mean_x) / scale_px;
    dst[1] = (((norm[1] + 1.0f) * 0.5f) * fh - mean_y) / scale_px;
    dst[2] = norm[2];
    dst[3] = norm[3];
    dst[4] = norm[4];
  }

  // Sequence layout.
  LayoutInputs li;
  li.tokenizer = &tok;
  li.task = fire.task;
  li.states = fire.states;
  li.times = fire.times;
  li.fovea_box = out.fovea_box;
  li.frame_gh = out.frame_gh;
  li.frame_gw = out.frame_gw;
  li.fovea_gh = out.fovea_gh;
  li.fovea_gw = out.fovea_gw;
  if (!build_layout(li, out, err)) return false;

  auto t_end = std::chrono::steady_clock::now();
  out.prep_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return true;
}

}  // namespace dexter
