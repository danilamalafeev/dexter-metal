#include "dexter/api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "dexter/jpeg_decode.h"
#include "dexter/layout.h"
#include "dexter/parallel.h"

namespace dexter {
namespace {

constexpr int kPatch = 16;
constexpr int kTemporalPatch = 2;
constexpr int kFoveaCrop = 224;
constexpr int kFoveaRender = 672;

// 8 threads including the caller is enough to saturate the memory-bound
// resize/patchify passes without starving the decode or other process work.
constexpr int kPrepThreads = 16;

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

inline void store_f16_row16(uint16_t* dst, const float* src) {
#if defined(__ARM_NEON)
  float32x4_t a0 = vld1q_f32(src);
  float32x4_t a1 = vld1q_f32(src + 4);
  float32x4_t a2 = vld1q_f32(src + 8);
  float32x4_t a3 = vld1q_f32(src + 12);
  float16x8_t h0 = vcvt_high_f16_f32(vcvt_f16_f32(a0), a1);
  float16x8_t h1 = vcvt_high_f16_f32(vcvt_f16_f32(a2), a3);
  vst1q_u16(dst, vreinterpretq_u16_f16(h0));
  vst1q_u16(dst + 8, vreinterpretq_u16_f16(h1));
#else
  for (int i = 0; i < 16; ++i) dst[i] = f32_to_f16_bits(src[i]);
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

const AxisWeights& get_axis_weights(int in_size, int out_size) {
  static std::mutex mu;
  static std::unordered_map<uint64_t, std::unique_ptr<AxisWeights>> cache;
  const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(in_size)) << 32) |
                       static_cast<uint32_t>(out_size);
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
  }
  auto aw = std::make_unique<AxisWeights>(compute_axis_weights(in_size, out_size));
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return *it->second;
  const AxisWeights* ptr = aw.get();
  cache.emplace(key, std::move(aw));
  return *ptr;
}

uint8_t round_clamp_u8(float v) {
  float r = std::nearbyint(v);
  if (r < 0.0f) r = 0.0f;
  if (r > 255.0f) r = 255.0f;
  return static_cast<uint8_t>(r);
}

// Precomputed normalize_pixel_u8(uint8) table (bit-exact same expression).
const std::array<float, 256>& normalize_lut() {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int q = 0; q < 256; ++q) {
      float v = static_cast<float>(q) / 255.0f;
      t[static_cast<size_t>(q)] = (v - 0.5f) / 0.5f;
    }
    return t;
  }();
  return lut;
}

#if defined(__ARM_NEON)
inline void u8_to_f32_row(const uint8_t* src, int n, float* dst) {
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    uint8x16_t b = vld1q_u8(src + i);
    uint16x8_t lo = vmovl_u8(vget_low_u8(b));
    uint16x8_t hi = vmovl_high_u8(b);
    vst1q_f32(dst + i, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
    vst1q_f32(dst + i + 4, vcvtq_f32_u32(vmovl_high_u16(lo)));
    vst1q_f32(dst + i + 8, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
    vst1q_f32(dst + i + 12, vcvtq_f32_u32(vmovl_high_u16(hi)));
  }
  for (; i < n; ++i) dst[i] = static_cast<float>(src[i]);
}
#endif

struct ResizeTask {
  const uint8_t* rgb = nullptr;
  int in_w = 0, in_h = 0;
  int out_w = 0, out_h = 0;
  float* out_chw = nullptr;
  float* out_chw_dup = nullptr;  // optional copy destination for same input
  float* tmp = nullptr;          // [3, in_h, out_w]
  const AxisWeights* wx = nullptr;
  const AxisWeights* wy = nullptr;
};

static thread_local std::vector<float> g_resize_scratch;

void prepare_resize_tasks(ResizeTask* tasks, int ntasks) {
  size_t scratch_size = 0;
  for (int t = 0; t < ntasks; ++t) {
    ResizeTask& tk = tasks[t];
    tk.wx = &get_axis_weights(tk.in_w, tk.out_w);
    tk.wy = &get_axis_weights(tk.in_h, tk.out_h);
    tk.tmp = nullptr;
    scratch_size += static_cast<size_t>(3) * tk.in_h * tk.out_w;
  }
  if (g_resize_scratch.size() < scratch_size) g_resize_scratch.resize(scratch_size);
  size_t off = 0;
  for (int t = 0; t < ntasks; ++t) {
    ResizeTask& tk = tasks[t];
    tk.tmp = g_resize_scratch.data() + off;
    off += static_cast<size_t>(3) * tk.in_h * tk.out_w;
  }
}

void resize_horizontal_row(const ResizeTask& tk, int y, const uint8_t* row,
                           std::vector<float>& row_f_buf) {
  const size_t h_plane = static_cast<size_t>(tk.in_h) * tk.out_w;
  float* dst_r = tk.tmp + static_cast<size_t>(y) * tk.out_w;
  float* dst_g = dst_r + h_plane;
  float* dst_b = dst_g + h_plane;
  const AxisWeights& wx = *tk.wx;
  const int* offsets = wx.offsets.data();
  const Tap* taps = wx.taps.data();
#if defined(__ARM_NEON)
  if (row_f_buf.size() < static_cast<size_t>(tk.in_w) * 3 + 4) {
    row_f_buf.resize(static_cast<size_t>(tk.in_w) * 3 + 4);
  }
  float* rowf = row_f_buf.data();
  u8_to_f32_row(row, tk.in_w * 3, rowf);
  for (int ox = 0; ox < tk.out_w; ++ox) {
    const int x0 = offsets[ox], x1 = offsets[ox + 1];
    float32x4_t acc = vdupq_n_f32(0.0f);
    if (x0 < x1) {
      const Tap& t0 = taps[x0];
      acc = vmulq_f32(vld1q_f32(rowf + t0.index * 3), vdupq_n_f32(t0.weight));
      for (int xi = x0 + 1; xi < x1; ++xi) {
        const Tap& tx = taps[xi];
        acc = vfmaq_f32(acc, vld1q_f32(rowf + tx.index * 3), vdupq_n_f32(tx.weight));
      }
    }
    vst1q_lane_f32(dst_r + ox, acc, 0);
    vst1q_lane_f32(dst_g + ox, acc, 1);
    vst1q_lane_f32(dst_b + ox, acc, 2);
  }
#else
  (void)row_f_buf;
  for (int ox = 0; ox < tk.out_w; ++ox) {
    const int x0 = offsets[ox], x1 = offsets[ox + 1];
    float or_ = 0.0f, og = 0.0f, ob = 0.0f;
    if (x0 < x1) {
      const Tap& t0 = taps[x0];
      const uint8_t* p = row + t0.index * 3;
      or_ = static_cast<float>(p[0]) * t0.weight;
      og = static_cast<float>(p[1]) * t0.weight;
      ob = static_cast<float>(p[2]) * t0.weight;
      for (int xi = x0 + 1; xi < x1; ++xi) {
        const Tap& tx = taps[xi];
        const uint8_t* q = row + tx.index * 3;
        or_ = std::fma(static_cast<float>(q[0]), tx.weight, or_);
        og = std::fma(static_cast<float>(q[1]), tx.weight, og);
        ob = std::fma(static_cast<float>(q[2]), tx.weight, ob);
      }
    }
    dst_r[ox] = or_;
    dst_g[ox] = og;
    dst_b[ox] = ob;
  }
#endif
}

void resize_horizontal_all(ResizeTask* tasks, int ntasks) {
  int total_h_rows = 0;
  for (int t = 0; t < ntasks; ++t) total_h_rows += tasks[t].in_h;
  parallel_for(total_h_rows, kPrepThreads, [&](int row_id) {
    int t = 0;
    int y = row_id;
    while (t < ntasks - 1 && y >= tasks[t].in_h) {
      y -= tasks[t].in_h;
      ++t;
    }
    ResizeTask& tk = tasks[t];
    static thread_local std::vector<float> row_f_buf;
    const uint8_t* row = tk.rgb + static_cast<size_t>(y) * tk.in_w * 3;
    resize_horizontal_row(tk, y, row, row_f_buf);
  });
}

void resize_vertical_all(ResizeTask* tasks, int ntasks) {
  int total_v_rows = 0;
  for (int t = 0; t < ntasks; ++t) total_v_rows += tasks[t].out_h * 3;
  const auto& lut = normalize_lut();
  parallel_for(total_v_rows, kPrepThreads, [&](int row_id) {
    int t = 0;
    int local = row_id;
    while (t < ntasks - 1 && local >= tasks[t].out_h * 3) {
      local -= tasks[t].out_h * 3;
      ++t;
    }
    ResizeTask& tk = tasks[t];
    const int c = local % 3;
    const int oy = local / 3;
    const AxisWeights& wy = *tk.wy;
    const int y0 = wy.offsets[oy], y1 = wy.offsets[oy + 1];
    const size_t h_plane = static_cast<size_t>(tk.in_h) * tk.out_w;
    const float* src_plane = tk.tmp + static_cast<size_t>(c) * h_plane;
    float* dst = tk.out_chw + (static_cast<size_t>(c) * tk.out_h + oy) * tk.out_w;
    float* dst2 = tk.out_chw_dup
                      ? tk.out_chw_dup +
                            (static_cast<size_t>(c) * tk.out_h + oy) * tk.out_w
                      : nullptr;
    const int ow = tk.out_w;
    const Tap* taps = wy.taps.data();
    int ox = 0;
#if defined(__ARM_NEON)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t v255 = vdupq_n_f32(255.0f);
    const float32x4_t v05 = vdupq_n_f32(0.5f);
    const float32x4_t vdiv255 = vdupq_n_f32(255.0f);
    const float32x4_t v2 = vdupq_n_f32(2.0f);
    for (; ox + 4 <= ow; ox += 4) {
      float32x4_t acc = vdupq_n_f32(0.0f);
      if (y0 < y1) {
        const Tap& ty0 = taps[y0];
        acc = vmulq_f32(vld1q_f32(src_plane + static_cast<size_t>(ty0.index) * ow + ox),
                        vdupq_n_f32(ty0.weight));
        for (int yi = y0 + 1; yi < y1; ++yi) {
          const Tap& ty = taps[yi];
          acc = vfmaq_f32(acc,
                          vld1q_f32(src_plane + static_cast<size_t>(ty.index) * ow + ox),
                          vdupq_n_f32(ty.weight));
        }
      }
      float32x4_t r = vrndnq_f32(acc);
      r = vmaxq_f32(r, vzero);
      r = vminq_f32(r, v255);
      float32x4_t v = vdivq_f32(r, vdiv255);
      v = vsubq_f32(v, v05);
      v = vmulq_f32(v, v2);
      vst1q_f32(dst + ox, v);
      if (dst2) vst1q_f32(dst2 + ox, v);
    }
#endif
    for (; ox < ow; ++ox) {
      float output = 0.0f;
      if (y0 < y1) {
        output = src_plane[static_cast<size_t>(taps[y0].index) * ow + ox] * taps[y0].weight;
        for (int yi = y0 + 1; yi < y1; ++yi) {
          const Tap& ty = taps[yi];
          output = std::fma(src_plane[static_cast<size_t>(ty.index) * ow + ox], ty.weight,
                            output);
        }
      }
      const float v = lut[round_clamp_u8(output)];
      dst[ox] = v;
      if (dst2) dst2[ox] = v;
    }
  });
}

// Resize one or more uint8 RGB images to normalized float32 CHW.
void resize_normalize_tasks(ResizeTask* tasks, int ntasks) {
  prepare_resize_tasks(tasks, ntasks);
  resize_horizontal_all(tasks, ntasks);
  resize_vertical_all(tasks, ntasks);
}

// Patchify normalized pixels into fp16 rows in Qwen vision order:
// (merged-block row, merged-block col, merge_h, merge_w), each row 1536 values
// ordered (C, T, patch_h, patch_w) with T=2 (fovea duplicates its single frame).
void patchify_patch(const float* chw, bool is_frame, int H, int W, int k, uint16_t* dst) {
  const int mw_b = (W / kPatch) / 2;
  const int row_len = 3 * kTemporalPatch * kPatch * kPatch;  // 1536
  const size_t frame_plane = static_cast<size_t>(H) * W;
  const int block_idx = k / 4;
  const int rem = k % 4;
  const int mh = rem / 2;
  const int mw = rem % 2;
  const int by = block_idx / mw_b;
  const int bx = block_idx % mw_b;
  const int py0 = (by * 2 + mh) * kPatch;
  const int px0 = (bx * 2 + mw) * kPatch;
  for (int c = 0; c < 3; ++c) {
    for (int t = 0; t < kTemporalPatch; ++t) {
      const float* plane =
          is_frame ? chw + (static_cast<size_t>(t) * 3 + c) * frame_plane
                   : chw + static_cast<size_t>(c) * frame_plane;
      uint16_t* base = dst + (c * kTemporalPatch + t) * kPatch * kPatch;
      for (int ph = 0; ph < kPatch; ++ph) {
        const float* src = plane + static_cast<size_t>(py0 + ph) * W + px0;
        store_f16_row16(base + ph * kPatch, src);
      }
    }
  }
  (void)row_len;
}

void patchify_multi(const float* frame_chw, int frame_h, int frame_w,
                    const float* fovea_chw, int fovea_h, int fovea_w,
                    std::vector<uint16_t>& frame_out, std::vector<uint16_t>& fovea_out) {
  const int frame_n = (frame_h / kPatch) * (frame_w / kPatch);
  const int fovea_n = (fovea_h / kPatch) * (fovea_w / kPatch);
  const int row_len = 3 * kTemporalPatch * kPatch * kPatch;
  frame_out.resize(static_cast<size_t>(frame_n) * row_len);
  fovea_out.resize(static_cast<size_t>(fovea_n) * row_len);
  parallel_for(frame_n + fovea_n, kPrepThreads, [&](int k) {
    if (k < frame_n) {
      patchify_patch(frame_chw, true, frame_h, frame_w, k,
                     frame_out.data() + static_cast<size_t>(k) * row_len);
    } else {
      const int fk = k - frame_n;
      patchify_patch(fovea_chw, false, fovea_h, fovea_w, fk,
                     fovea_out.data() + static_cast<size_t>(fk) * row_len);
    }
  });
}

}  // namespace

bool preprocess_fire(const RawFire& fire, const Tokenizer& tok, Preprocessed& out,
                     std::string* err) {
  static const bool prof = std::getenv("DEXTER_PREP_PROFILE") != nullptr;
  auto now = []() { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  auto t_start = now();
  double p_decode = 0, p_resize = 0, p_crop = 0, p_patch = 0, p_proj = 0, p_layout = 0;
  out = Preprocessed();

  // Decode both JPEG inputs in parallel. Fast path runs entropy + parallel
  // IDCT for both images and returns YCbCr planes; RGB row conversion is then
  // fused with horizontal resize. Unsupported JPEGs fall back to the exact
  // per-image stb decode path.
  std::vector<uint8_t> rgb0, rgb1;
  static thread_local JpegFastScratch jpeg_scratch;
  JpegPlanesDecoded jp;
  struct PlaneGuard {
    JpegPlanesDecoded* jp;
    ~PlaneGuard() { jpeg_planes_free(*jp); }
  } plane_guard{&jp};
  int w0 = 0, h0 = 0, w1 = 0, h1 = 0;
  std::string err0, err1;
  bool ok0 = false, ok1 = false;
  auto decode_start = now();
  const int fast_rc = decode_two_jpegs_planes_fast(
      fire.jpeg_earlier.data(), fire.jpeg_earlier.size(), fire.jpeg_newest.data(),
      fire.jpeg_newest.size(), jp, jpeg_scratch);
  const bool fast_planes = (fast_rc == 0);
  if (fast_planes) {
    w0 = jp.width[0];
    h0 = jp.height[0];
    w1 = jp.width[1];
    h1 = jp.height[1];
    ok0 = ok1 = true;
  } else {
    parallel_for(2, 2, [&](int which) {
      if (which == 0) {
        ok0 = decode_jpeg_rgb8(fire.jpeg_earlier.data(), fire.jpeg_earlier.size(), w0, h0, rgb0,
                               &err0);
      } else {
        ok1 = decode_jpeg_rgb8(fire.jpeg_newest.data(), fire.jpeg_newest.size(), w1, h1, rgb1,
                               &err1);
      }
    });
  }
  p_decode = ms(decode_start, now());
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

  static thread_local std::vector<uint8_t> crop_buf;
  crop_buf.resize(static_cast<size_t>(kFoveaCrop) * kFoveaCrop * 3);
  uint8_t* crop = crop_buf.data();
  const bool crop_inside = (origin_x >= 0 && origin_y >= 0 && origin_x + kFoveaCrop <= W &&
                            origin_y + kFoveaCrop <= H);
  const int src_x0 = std::max(origin_x, 0);
  const int src_y0 = std::max(origin_y, 0);
  const int src_x1 = std::min(origin_x + kFoveaCrop, W);
  const int src_y1 = std::min(origin_y + kFoveaCrop, H);
  if (!crop_inside) {
    std::memset(crop, 0, static_cast<size_t>(kFoveaCrop) * kFoveaCrop * 3);
  }
  double p_crop_start = 0;
  auto crop_start = now();
  if (!fast_planes) {
    if (crop_inside) {
      for (int y = 0; y < kFoveaCrop; ++y) {
        const uint8_t* src = rgb1.data() +
                             (static_cast<size_t>(origin_y + y) * W + origin_x) * 3;
        std::memcpy(crop + static_cast<size_t>(y) * kFoveaCrop * 3, src,
                    static_cast<size_t>(kFoveaCrop) * 3);
      }
    } else {
      for (int sy = src_y0; sy < src_y1; ++sy) {
        for (int sx = src_x0; sx < src_x1; ++sx) {
          int dy = (sy - origin_y) * kFoveaCrop + (sx - origin_x);
          const uint8_t* sp = rgb1.data() + (static_cast<size_t>(sy) * W + sx) * 3;
          std::memcpy(crop + static_cast<size_t>(dy) * 3, sp, 3);
        }
      }
    }
    p_crop_start = ms(crop_start, now());
  }
  p_crop = p_crop_start;

  const size_t fovea_plane = static_cast<size_t>(kFoveaRender) * kFoveaRender;
  out.fovea_pixels.resize(3 * fovea_plane);

  ResizeTask tasks[3];
  int ntasks = 0;
  if (stack_both) {
    ResizeTask& t0 = tasks[ntasks++];
    t0.rgb = fast_planes ? nullptr : rgb0.data();
    t0.in_w = w0;
    t0.in_h = h0;
    t0.out_w = grid_w;
    t0.out_h = grid_h;
    t0.out_chw = out.frame_pixels.data();
  }
  {
    ResizeTask& tn = tasks[ntasks++];
    tn.rgb = fast_planes ? nullptr : rgb1.data();
    tn.in_w = W;
    tn.in_h = H;
    tn.out_w = grid_w;
    tn.out_h = grid_h;
    // When stack_both is false both temporal slots are the newest frame; use
    // one task with a duplicate destination.
    tn.out_chw = stack_both ? out.frame_pixels.data() + 3 * frame_plane
                            : out.frame_pixels.data();
    tn.out_chw_dup = stack_both ? nullptr : out.frame_pixels.data() + 3 * frame_plane;
  }
  {
    ResizeTask& tf = tasks[ntasks++];
    tf.rgb = crop;
    tf.in_w = kFoveaCrop;
    tf.in_h = kFoveaCrop;
    tf.out_w = kFoveaRender;
    tf.out_h = kFoveaRender;
    tf.out_chw = out.fovea_pixels.data();
  }
  auto resize_start = now();
  prepare_resize_tasks(tasks, ntasks);
  if (fast_planes) {
    // Fused RGB row conversion + fovea crop + horizontal resize for the frame
    // temporal tasks.
    const int jobs0 = stack_both ? h0 : 0;
    const int total_rows_jobs = jobs0 + h1;
    parallel_for(total_rows_jobs, kPrepThreads, [&](int rid) {
      int which, y, task_idx;
      if (rid < jobs0) {
        which = 0;
        y = rid;
        task_idx = 0;
      } else {
        which = 1;
        y = rid - jobs0;
        task_idx = stack_both ? 1 : 0;
      }
      static thread_local std::vector<uint8_t> row_rgb;
      static thread_local std::vector<float> row_f_buf;
      const size_t rn = static_cast<size_t>(jp.width[which]) * 3;
      if (row_rgb.size() < rn) row_rgb.resize(rn);
      jpeg_planes_to_rgb_row(jp, which, y, row_rgb.data());
      if (which == 1 && y >= src_y0 && y < src_y1 && src_x1 > src_x0) {
        uint8_t* dstc =
            crop + (static_cast<size_t>(y - origin_y) * kFoveaCrop + (src_x0 - origin_x)) * 3;
        std::memcpy(dstc, row_rgb.data() + static_cast<size_t>(src_x0) * 3,
                    static_cast<size_t>(src_x1 - src_x0) * 3);
      }
      resize_horizontal_row(tasks[task_idx], y, row_rgb.data(), row_f_buf);
    });
    jpeg_planes_free(jp);
    // Horizontal pass for fovea crop rows.
    ResizeTask& tf = tasks[ntasks - 1];
    parallel_for(tf.in_h, kPrepThreads, [&](int y) {
      static thread_local std::vector<float> row_f_buf_f;
      resize_horizontal_row(tf, y, crop + static_cast<size_t>(y) * kFoveaCrop * 3,
                            row_f_buf_f);
    });
    resize_vertical_all(tasks, ntasks);
  } else {
    resize_horizontal_all(tasks, ntasks);
    resize_vertical_all(tasks, ntasks);
  }
  p_resize = ms(resize_start, now());

  // Patchify normalized pixels to fp16 (frame T=2, fovea T=2 duplicated).
  auto patch_start = now();
  patchify_multi(out.frame_pixels.data(), grid_h, grid_w, out.fovea_pixels.data(),
                 kFoveaRender, kFoveaRender, out.frame_patches, out.fovea_patches);
  p_patch = ms(patch_start, now());

  // State projection: state_norm = (raw - 0.5)/0.5, then pixel-space XY encode.
  auto proj_start = now();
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
  p_proj = ms(proj_start, now());

  // Sequence layout.
  auto layout_start = now();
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
  p_layout = ms(layout_start, now());

  auto t_end = now();
  out.prep_ms = ms(t_start, t_end);
  if (prof) {
    std::fprintf(stderr,
                 "PROF total=%.3f decode=%.3f crop=%.3f resize=%.3f "
                 "patch=%.3f proj=%.3f layout=%.3f ms\n",
                 out.prep_ms, p_decode, p_crop, p_resize, p_patch, p_proj, p_layout);
  }
  return true;
}

}  // namespace dexter
