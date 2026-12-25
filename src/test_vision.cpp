// Standalone test/benchmark for the native Metal 4.1 VisionEngine.
// Compares against golden MLX ViT tokens in tests/golden/*.
#include "dexter/vision_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>

namespace {

static inline uint16_t f32_to_f16_bits(float f) {
  _Float16 h = (_Float16)f;
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

struct Npy {
  std::vector<int64_t> shape;
  std::string descr;
  std::vector<uint8_t> data;
};

bool read_npy(const std::string& path, Npy& out, std::string* err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (buf.size() < 10 || buf[0] != 0x93 || std::memcmp(&buf[1], "NUMPY", 5) != 0) {
    if (err) *err = "bad npy magic: " + path;
    return false;
  }
  int major = buf[6];
  size_t pos = 8;
  uint32_t hlen = 0;
  if (major == 1) {
    hlen = uint32_t(buf[8]) | (uint32_t(buf[9]) << 8);
    pos = 10;
  } else {
    if (buf.size() < 12) {
      if (err) *err = "bad npy header: " + path;
      return false;
    }
    hlen = uint32_t(buf[8]) | (uint32_t(buf[9]) << 8) | (uint32_t(buf[10]) << 16) |
           (uint32_t(buf[11]) << 24);
    pos = 12;
  }
  if (pos + hlen > buf.size()) {
    if (err) *err = "truncated npy header: " + path;
    return false;
  }
  std::string hdr(reinterpret_cast<const char*>(&buf[pos]), hlen);
  // parse descr
  size_t dpos = hdr.find("'descr'");
  if (dpos == std::string::npos) dpos = hdr.find("\"descr\"");
  if (dpos != std::string::npos) {
    size_t q1 = hdr.find_first_of("'\"", hdr.find(':', dpos) + 1);
    if (q1 != std::string::npos) {
      char quote = hdr[q1];
      size_t q2 = hdr.find(quote, q1 + 1);
      out.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    }
  }
  size_t spos = hdr.find("'shape'");
  if (spos == std::string::npos) spos = hdr.find("\"shape\"");
  if (spos == std::string::npos) {
    if (err) *err = "missing shape in npy: " + path;
    return false;
  }
  size_t lp = hdr.find('(', spos);
  size_t rp = hdr.find(')', lp);
  out.shape.clear();
  if (lp != std::string::npos && rp != std::string::npos) {
    std::string s = hdr.substr(lp + 1, rp - lp - 1);
    size_t i = 0;
    while (i < s.size()) {
      while (i < s.size() && !isdigit((unsigned char)s[i]) && s[i] != '-') ++i;
      if (i >= s.size()) break;
      size_t j = i;
      if (s[j] == '-') ++j;
      while (j < s.size() && isdigit((unsigned char)s[j])) ++j;
      out.shape.push_back(std::stoll(s.substr(i, j - i)));
      i = j;
    }
  }
  size_t data_pos = pos + hlen;
  if (data_pos > buf.size()) {
    if (err) *err = "truncated npy data: " + path;
    return false;
  }
  out.data.assign(buf.begin() + data_pos, buf.end());
  return true;
}

std::vector<float> npy_to_f32(const Npy& a) {
  size_t n = 1;
  for (auto d : a.shape) n *= size_t(d);
  std::vector<float> out(n);
  if (a.descr == "<f4" || a.descr == "=f4") {
    std::memcpy(out.data(), a.data.data(), n * sizeof(float));
  } else if (a.descr == "<f8" || a.descr == "=f8") {
    const double* p = reinterpret_cast<const double*>(a.data.data());
    for (size_t i = 0; i < n; ++i) out[i] = float(p[i]);
  } else if (a.descr == "|u1" || a.descr == "<u1") {
    for (size_t i = 0; i < n; ++i) out[i] = float(a.data[i]);
  } else if (a.descr == "<i4" || a.descr == "=i4") {
    const int32_t* p = reinterpret_cast<const int32_t*>(a.data.data());
    for (size_t i = 0; i < n; ++i) out[i] = float(p[i]);
  } else if (a.descr == "<i8") {
    const int64_t* p = reinterpret_cast<const int64_t*>(a.data.data());
    for (size_t i = 0; i < n; ++i) out[i] = float(p[i]);
  } else {
    std::fprintf(stderr, "unsupported npy descr: %s\n", a.descr.c_str());
    std::exit(1);
  }
  return out;
}

// Official normalize_pixels: to_unit_float (uint8 /255) then (x-0.5)/0.5 in fp32.
// Golden fixtures store the pre-normalized resized uint8-valued pixels (0..255).
static inline uint16_t normalize_pixel_to_f16(float p, bool raw_255) {
  float v;
  if (raw_255) {
    float u = p / 255.0f;
    v = (u - 0.5f) / 0.5f;
  } else {
    v = p;
  }
  return f32_to_f16_bits(v);
}

// frame_pixels: [T=2, C=3, H, W] (T is temporal_patch_size=2)
std::vector<uint16_t> patchify_frame(const std::vector<float>& pix, int T, int C, int H, int W,
                                     int gh, int gw, bool raw_255) {
  const int ph = 16, pw = 16, merge = 2;
  std::vector<uint16_t> out(size_t(gh) * gw * C * T * 256);
  size_t off = 0;
  for (int br = 0; br < gh / merge; ++br) {
    for (int bc = 0; bc < gw / merge; ++bc) {
      for (int ir = 0; ir < merge; ++ir) {
        for (int ic = 0; ic < merge; ++ic) {
          const int y0 = (br * merge + ir) * ph;
          const int x0 = (bc * merge + ic) * pw;
          for (int c = 0; c < C; ++c) {
            for (int t = 0; t < T; ++t) {
              const float* plane = pix.data() + (size_t(t) * C + c) * H * W;
              for (int yy = 0; yy < ph; ++yy) {
                const float* rowp = plane + size_t(y0 + yy) * W + x0;
                for (int xx = 0; xx < pw; ++xx) {
                  out[off++] = normalize_pixel_to_f16(rowp[xx], raw_255);
                }
              }
            }
          }
        }
      }
    }
  }
  return out;
}

// fovea_pixels: [C=3, H=672, W=672], single image duplicated along temporal axis.
std::vector<uint16_t> patchify_fovea(const std::vector<float>& pix, int C, int H, int W, int gh,
                                     int gw, bool raw_255) {
  const int ph = 16, pw = 16, merge = 2;
  std::vector<uint16_t> out(size_t(gh) * gw * C * 2 * 256);
  size_t off = 0;
  for (int br = 0; br < gh / merge; ++br) {
    for (int bc = 0; bc < gw / merge; ++bc) {
      for (int ir = 0; ir < merge; ++ir) {
        for (int ic = 0; ic < merge; ++ic) {
          const int y0 = (br * merge + ir) * ph;
          const int x0 = (bc * merge + ic) * pw;
          for (int c = 0; c < C; ++c) {
            const float* plane = pix.data() + size_t(c) * H * W;
            for (int t = 0; t < 2; ++t) {
              for (int yy = 0; yy < ph; ++yy) {
                const float* rowp = plane + size_t(y0 + yy) * W + x0;
                for (int xx = 0; xx < pw; ++xx) {
                  out[off++] = normalize_pixel_to_f16(rowp[xx], raw_255);
                }
              }
            }
          }
        }
      }
    }
  }
  return out;
}

struct Metrics {
  double max_abs = 0;
  double mean_abs = 0;
  double cosine = 0;
  double rms = 0;
  size_t max_idx = 0;
  double max_a = 0;
  double max_b = 0;
};

Metrics compare(const std::vector<float>& a, const std::vector<float>& b) {
  Metrics m;
  if (a.size() != b.size()) {
    m.max_abs = 1e9;
    m.cosine = -1;
    return m;
  }
  double sabs = 0, saa = 0, sbb = 0, sab = 0, sse = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = double(a[i]) - double(b[i]);
    double ad = std::fabs(d);
    if (ad > m.max_abs) { m.max_abs = ad; m.max_idx = i; m.max_a = a[i]; m.max_b = b[i]; }
    sabs += ad;
    sse += d * d;
    saa += double(a[i]) * double(a[i]);
    sbb += double(b[i]) * double(b[i]);
    sab += double(a[i]) * double(b[i]);
  }
  m.mean_abs = sabs / double(a.size());
  m.rms = std::sqrt(sse / double(a.size()));
  m.cosine = (saa > 0 && sbb > 0) ? sab / std::sqrt(saa * sbb) : 0;
  return m;
}

bool dir_exists(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights_path = "/Users/danilamalafeev/Documents/dexter-metal/models/dexter-1-0.8b/weights.bin";
  std::string golden_root = "/Users/danilamalafeev/Documents/dexter-metal/tests/golden";
  int only = -1;
  int bench_iters = 10;
  bool do_bench = true;
  bool frame_only = false;
  std::vector<std::string> fixture_args;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
    else if (a == "--golden" && i + 1 < argc) golden_root = argv[++i];
    else if (a == "--only" && i + 1 < argc) only = std::atoi(argv[++i]);
    else if (a == "--bench-iters" && i + 1 < argc) bench_iters = std::atoi(argv[++i]);
    else if (a == "--no-bench") do_bench = false;
    else if (a == "--frame-only") frame_only = true;
    else if (a[0] == '-') {
      std::fprintf(stderr, "unknown option: %s\n", a.c_str());
      return 2;
    } else fixture_args.push_back(a);
  }

  std::vector<std::string> fixtures = fixture_args;
  if (fixtures.empty()) {
    DIR* d = opendir(golden_root.c_str());
    if (!d) {
      std::fprintf(stderr, "cannot open golden root: %s\n", golden_root.c_str());
      return 1;
    }
    while (dirent* e = readdir(d)) {
      std::string name = e->d_name;
      if (name == "." || name == "..") continue;
      std::string p = golden_root + "/" + name;
      if (dir_exists(p) && dir_exists(p) && std::ifstream(p + "/vit_frame_tokens.npy").good()) {
        fixtures.push_back(p);
      }
    }
    closedir(d);
    std::sort(fixtures.begin(), fixtures.end());
  }
  if (only >= 0 && only < (int)fixtures.size()) fixtures.resize(only);

  dexter::VisionEngine engine;
  std::string err;
  if (!engine.init(weights_path, &err)) {
    std::fprintf(stderr, "VisionEngine init failed: %s\n", err.c_str());
    return 1;
  }

  double global_max_abs = 0;
  double global_mean_abs_sum = 0;
  double global_cos_min = 1.0;
  size_t global_count = 0;
  int failures = 0;

  std::vector<uint16_t> bench_frame_patches;
  int bench_gh = 0, bench_gw = 0, bench_fgh = 0, bench_fgw = 0;
  std::vector<uint16_t> bench_fovea_patches;

  for (const auto& fdir : fixtures) {
    Npy frame_npy, fovea_npy, golden_frame_npy, golden_fovea_npy;
    if (!read_npy(fdir + "/frame_pixels.npy", frame_npy, &err) ||
        !read_npy(fdir + "/fovea_pixels.npy", fovea_npy, &err) ||
        !read_npy(fdir + "/vit_frame_tokens.npy", golden_frame_npy, &err) ||
        !read_npy(fdir + "/vit_fovea_tokens.npy", golden_fovea_npy, &err)) {
      std::fprintf(stderr, "%s: %s\n", fdir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    auto frame_pix = npy_to_f32(frame_npy);
    auto fovea_pix = npy_to_f32(fovea_npy);
    auto golden_frame = npy_to_f32(golden_frame_npy);
    auto golden_fovea = npy_to_f32(golden_fovea_npy);

    // shapes: frame [T=2, C=3, H, W]; fovea [C=3, H, W]
    int T = frame_npy.shape.size() >= 4 ? int(frame_npy.shape[0]) : 1;
    int C = frame_npy.shape.size() >= 4 ? int(frame_npy.shape[1]) : int(frame_npy.shape[0]);
    int H = frame_npy.shape.size() >= 4 ? int(frame_npy.shape[2]) : int(frame_npy.shape[1]);
    int W = frame_npy.shape.size() >= 4 ? int(frame_npy.shape[3]) : int(frame_npy.shape[2]);
    int fC = int(fovea_npy.shape[0]);
    int fH = int(fovea_npy.shape[1]);
    int fW = int(fovea_npy.shape[2]);
    int gh = H / 16, gw = W / 16;
    int fgh = fH / 16, fgw = fW / 16;
    bool raw_frame = !frame_pix.empty() && *std::max_element(frame_pix.begin(), frame_pix.end()) > 2.0f;
    bool raw_fovea = !fovea_pix.empty() && *std::max_element(fovea_pix.begin(), fovea_pix.end()) > 2.0f;

    auto frame_patches = patchify_frame(frame_pix, T, C, H, W, gh, gw, raw_frame);
    auto fovea_patches = patchify_fovea(fovea_pix, fC, fH, fW, fgh, fgw, raw_fovea);

    std::vector<float> out_frame, out_fovea;
    auto t0 = std::chrono::steady_clock::now();
    if (!engine.encode(frame_patches.data(), gh, gw, out_frame, &err)) {
      std::fprintf(stderr, "%s frame encode failed: %s\n", fdir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (!frame_only && !engine.encode(fovea_patches.data(), fgh, fgw, out_fovea, &err)) {
      std::fprintf(stderr, "%s fovea encode failed: %s\n", fdir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    auto t2 = std::chrono::steady_clock::now();
    if (frame_only) {
      out_fovea = golden_fovea;  // skip fovea comparison
    }
    double frame_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double fovea_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    std::vector<float> pair_frame, pair_fovea;
    auto tp0 = std::chrono::steady_clock::now();
    bool pair_ok = false;
    if (!frame_only) {
      pair_ok = engine.encode_pair(frame_patches.data(), gh, gw, fovea_patches.data(), fgh, fgw,
                                   pair_frame, pair_fovea, &err);
      if (!pair_ok) {
        std::fprintf(stderr, "%s pair encode failed: %s\n", fdir.c_str(), err.c_str());
        ++failures;
      }
    }
    auto tp1 = std::chrono::steady_clock::now();
    const double pair_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    Metrics mf = compare(out_frame, golden_frame);
    Metrics mv = compare(out_fovea, golden_fovea);
    Metrics pmf, pmv;
    if (pair_ok) {
      pmf = compare(pair_frame, golden_frame);
      pmv = compare(pair_fovea, golden_fovea);
    }
    const char* base = std::strrchr(fdir.c_str(), '/');
    base = base ? base + 1 : fdir.c_str();
    std::printf("%-24s frame(N=%4d) maxAbs=%.5f meanAbs=%.6f cos=%.7f %6.2fms | "
                "fovea(N=%4d) maxAbs=%.5f meanAbs=%.6f cos=%.7f %6.2fms",
                base, gh * gw, mf.max_abs, mf.mean_abs, mf.cosine, frame_ms,
                fgh * fgw, mv.max_abs, mv.mean_abs, mv.cosine, fovea_ms);
    if (pair_ok) {
      std::printf(" | pair(maxAbs=%.5f/%.5f cos=%.7f/%.7f) %.2fms",
                  pmf.max_abs, pmv.max_abs, pmf.cosine, pmv.cosine, pair_ms);
    }
    std::printf("\n");
    std::fflush(stdout);

    for (const Metrics* m : {&mf, &mv, &pmf, &pmv}) {
      global_max_abs = std::max(global_max_abs, m->max_abs);
      global_mean_abs_sum += m->mean_abs;
      global_cos_min = std::min(global_cos_min, m->cosine);
      ++global_count;
    }
    // INT8 W8A8 vision path (sidecar present and not disabled) has inherent
    // ~0.45 maxAbs / ~0.9986 cosine token drift; end-to-end action parity is
    // enforced by dexter_parity/check_parity. FP16 path keeps strict limits.
    bool int8_mode = false;
    {
      auto truthy = [](const char* s) {
        if (!s) return false;
        std::string v(s);
        return !(v.empty() || v == "0" || v == "false" || v == "off");
      };
      const bool force_fp16 = truthy(std::getenv("DEXTER_FP16"));
      const char* e = std::getenv("DEXTER_VISION_INT8");
      const bool explicit_int8 = (e && std::string(e).size() > 0);
      bool want = force_fp16 ? false : (explicit_int8 ? truthy(e) : true);
      std::string sp;
      if (const char* p = std::getenv("DEXTER_VISION_INT8_PATH")) sp = p;
      if (sp.empty()) {
        size_t sl = weights_path.find_last_of('/');
        sp = (sl == std::string::npos ? std::string(".") : weights_path.substr(0, sl)) +
             "/weights_i8_vision.bin";
      }
      bool rotated = false;
      if (access(sp.c_str(), R_OK) == 0) {
        FILE* f = std::fopen(sp.c_str(), "rb");
        if (f) {
          uint8_t hdr[28] = {0};
          size_t n = std::fread(hdr, 1, sizeof(hdr), f);
          std::fclose(f);
          if (n >= 28 && std::memcmp(hdr, "DXT1I8V\0", 8) == 0) {
            uint32_t ver = 0, block = 0;
            std::memcpy(&ver, hdr + 8, 4);
            std::memcpy(&block, hdr + 16, 4);
            rotated = (ver == 2 && block == 256);
          }
        }
      }
      if (want && access(sp.c_str(), R_OK) == 0 &&
          (explicit_int8 || force_fp16 == false && rotated)) {
        if (explicit_int8 && !truthy(e)) {
          int8_mode = false;
        } else {
          int8_mode = true;
        }
      }
    }
    const double max_abs_limit = int8_mode ? 0.60 : 0.03;
    const double cos_limit = int8_mode ? 0.9980 : 0.9999;
    if (mf.max_abs > max_abs_limit || mv.max_abs > max_abs_limit || mf.cosine < cos_limit || mv.cosine < cos_limit ||
        pmf.max_abs > max_abs_limit || pmv.max_abs > max_abs_limit ||
        pmf.cosine < cos_limit || pmv.cosine < cos_limit) {
      ++failures;
      if (mf.max_abs > max_abs_limit) std::printf("  frame worst idx=%zu row=%zu col=%zu out=%.6f golden=%.6f\n", mf.max_idx, mf.max_idx/1024, mf.max_idx%1024, mf.max_a, mf.max_b);
      if (mv.max_abs > max_abs_limit) std::printf("  fovea worst idx=%zu row=%zu col=%zu out=%.6f golden=%.6f\n", mv.max_idx, mv.max_idx/1024, mv.max_idx%1024, mv.max_a, mv.max_b);
      if (pair_ok && pmf.max_abs > max_abs_limit) std::printf("  pair-frame worst idx=%zu out=%.6f golden=%.6f\n", pmf.max_idx, pmf.max_a, pmf.max_b);
      if (pair_ok && pmv.max_abs > max_abs_limit) std::printf("  pair-fovea worst idx=%zu out=%.6f golden=%.6f\n", pmv.max_idx, pmv.max_a, pmv.max_b);
    }
    if (bench_frame_patches.empty()) {
      bench_frame_patches = frame_patches;
      bench_fovea_patches = fovea_patches;
      bench_gh = gh; bench_gw = gw; bench_fgh = fgh; bench_fgw = fgw;
    }
  }

  std::printf("SUMMARY fixtures=%zu checks=%zu maxAbs=%.5f meanAbs=%.6f minCos=%.7f failures=%d\n",
              fixtures.size(), global_count, global_max_abs,
              global_count ? global_mean_abs_sum / double(global_count) : 0.0, global_cos_min,
              failures);

  if (do_bench && !bench_frame_patches.empty()) {
    std::vector<float> out;
    // warmup
    for (int i = 0; i < 2; ++i) {
      if (!engine.encode(bench_frame_patches.data(), bench_gh, bench_gw, out, &err)) {
        std::fprintf(stderr, "warmup frame failed: %s\n", err.c_str());
        return 1;
      }
      if (!engine.encode(bench_fovea_patches.data(), bench_fgh, bench_fgw, out, &err)) {
        std::fprintf(stderr, "warmup fovea failed: %s\n", err.c_str());
        return 1;
      }
    }
    std::vector<double> ft, vt;
    for (int i = 0; i < bench_iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      engine.encode(bench_frame_patches.data(), bench_gh, bench_gw, out, &err);
      auto t1 = std::chrono::steady_clock::now();
      engine.encode(bench_fovea_patches.data(), bench_fgh, bench_fgw, out, &err);
      auto t2 = std::chrono::steady_clock::now();
      ft.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      vt.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    auto stats = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      double mean = 0;
      for (double x : v) mean += x;
      mean /= double(v.size());
      size_t i50 = v.size() / 2;
      size_t i95 = (size_t)std::ceil(0.95 * double(v.size())) - 1;
      if (i95 >= v.size()) i95 = v.size() - 1;
      return std::tuple<double, double, double, double>(mean, v[i50], v[i95], v[0]);
    };
    auto fs = stats(ft);
    auto vs = stats(vt);
    std::printf("BENCH iters=%d frame_mean=%.2fms frame_med=%.2fms frame_p50=%.2fms frame_p95=%.2fms "
                "frame_min=%.2fms fovea_mean=%.2fms fovea_med=%.2fms fovea_p50=%.2fms "
                "fovea_p95=%.2fms fovea_min=%.2fms total_mean=%.2fms total_p50=%.2fms "
                "total_p95=%.2fms total_min=%.2fms\n",
                bench_iters, std::get<0>(fs), std::get<1>(fs), std::get<1>(fs), std::get<2>(fs),
                std::get<3>(fs), std::get<0>(vs), std::get<1>(vs), std::get<1>(vs), std::get<2>(vs),
                std::get<3>(vs), std::get<0>(fs) + std::get<0>(vs), std::get<1>(fs) + std::get<1>(vs),
                std::get<2>(fs) + std::get<2>(vs), std::get<3>(fs) + std::get<3>(vs));

    std::vector<float> out1, out2;
    for (int i = 0; i < 2; ++i) {
      if (!engine.encode_pair(bench_frame_patches.data(), bench_gh, bench_gw,
                              bench_fovea_patches.data(), bench_fgh, bench_fgw, out1, out2, &err)) {
        std::fprintf(stderr, "warmup pair failed: %s\n", err.c_str());
        return 1;
      }
    }
    std::vector<double> pt;
    for (int i = 0; i < bench_iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      engine.encode_pair(bench_frame_patches.data(), bench_gh, bench_gw,
                         bench_fovea_patches.data(), bench_fgh, bench_fgw, out1, out2, &err);
      auto t1 = std::chrono::steady_clock::now();
      pt.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    auto ps = stats(pt);
    std::printf("PAIRBENCH iters=%d pair_mean=%.2fms pair_p50=%.2fms pair_p95=%.2fms pair_min=%.2fms\n",
                bench_iters, std::get<0>(ps), std::get<1>(ps), std::get<2>(ps), std::get<3>(ps));
  }

  return failures == 0 ? 0 : 1;
}
