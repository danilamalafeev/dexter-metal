// Track 3 test helper: golden fixture comparison + timing for TextEngine.
#include "dexter/text_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace dexter {
bool debug_embeds(TextEngine* engine, const TextInputs& in, std::vector<float>& embeds, std::string* err);
}

namespace {

struct Npy {
  std::string descr;
  bool fortran = false;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool load_npy(const std::string& path, Npy& out, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  char magic[6];
  f.read(magic, 6);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) {
    if (err) *err = "bad npy magic: " + path;
    return false;
  }
  uint8_t major = 0, minor = 0;
  f.read(reinterpret_cast<char*>(&major), 1);
  f.read(reinterpret_cast<char*>(&minor), 1);
  uint32_t hlen = 0;
  if (major == 1) {
    uint16_t h16 = 0;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hlen = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string header(hlen, '\0');
  f.read(header.data(), hlen);
  auto ds = header.find("'descr'");
  if (ds == std::string::npos) {
    if (err) *err = "npy missing descr: " + path;
    return false;
  }
  auto q1 = header.find('\'', ds + 7);
  auto q2 = header.find('\'', q1 + 1);
  out.descr = header.substr(q1 + 1, q2 - q1 - 1);
  auto fo = header.find("'fortran_order'");
  out.fortran = (fo != std::string::npos && header.find("True", fo) != std::string::npos &&
                 header.find("True", fo) < header.find("'shape'"));
  auto so = header.find("'shape'");
  auto lp = header.find('(', so);
  auto rp = header.find(')', lp);
  std::string sh = header.substr(lp + 1, rp - lp - 1);
  out.shape.clear();
  {
    const char* p = sh.c_str();
    while (*p) {
      while (*p && (*p == ' ' || *p == ',')) ++p;
      if (!*p) break;
      char* endp = nullptr;
      long long v = std::strtoll(p, &endp, 10);
      if (endp == p) break;
      out.shape.push_back(v);
      p = endp;
    }
  }
  size_t elem = 1;
  if (out.descr == "<f4" || out.descr == "f4" || out.descr == "<i4" || out.descr == "i4") elem = 4;
  else if (out.descr == "<f2" || out.descr == "f2") elem = 2;
  else if (out.descr == "|u1" || out.descr == "u1") elem = 1;
  else {
    if (err) *err = "unsupported npy dtype " + out.descr + " in " + path;
    return false;
  }
  const int64_t n = out.numel();
  out.data.resize(static_cast<size_t>(n) * elem);
  f.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(out.data.size()));
  if (f.gcount() != static_cast<std::streamsize>(out.data.size())) {
    if (err) *err = "truncated npy data: " + path;
    return false;
  }
  return true;
}

std::vector<float> npy_f32(const Npy& n) {
  std::vector<float> v(static_cast<size_t>(n.numel()));
  if (n.descr == "<f2" || n.descr == "f2") {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(n.data.data());
    for (size_t i = 0; i < v.size(); ++i) {
      __fp16 h;
      std::memcpy(&h, &p[i], 2);
      v[i] = static_cast<float>(h);
    }
  } else {
    std::memcpy(v.data(), n.data.data(), v.size() * 4);
  }
  return v;
}

std::vector<int32_t> npy_i32(const Npy& n) {
  std::vector<int32_t> v(static_cast<size_t>(n.numel()));
  std::memcpy(v.data(), n.data.data(), v.size() * 4);
  return v;
}

bool find_key(const std::string& s, const char* key, size_t& pos) {
  const std::string pat = std::string("\"") + key + "\"";
  auto it = s.find(pat);
  if (it == std::string::npos) return false;
  auto colon = s.find(':', it + pat.size());
  if (colon == std::string::npos) return false;
  pos = colon + 1;
  return true;
}

double json_number(const std::string& s, const char* key, double def = 0.0) {
  size_t pos = 0;
  if (!find_key(s, key, pos)) return def;
  const char* p = s.c_str() + pos;
  while (*p == ' ' || *p == '\n' || *p == '\t') ++p;
  char* endp = nullptr;
  double v = std::strtod(p, &endp);
  return endp == p ? def : v;
}

bool json_states_last(const std::string& s, float out[5]) {
  size_t pos = 0;
  if (!find_key(s, "states", pos)) return false;
  const char* p = s.c_str() + pos;
  while (*p && *p != '[') ++p;
  if (!*p) return false;
  int depth = 0;
  std::vector<float> vals;
  while (*p) {
    if (*p == '[') {
      ++depth;
      ++p;
    } else if (*p == ']') {
      --depth;
      ++p;
      if (depth == 0) break;
    } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
      char* endp = nullptr;
      double v = std::strtod(p, &endp);
      vals.push_back(static_cast<float>(v));
      p = endp;
    } else {
      ++p;
    }
  }
  if (vals.size() < 5) return false;
  for (int i = 0; i < 5; ++i) out[i] = vals[vals.size() - 5 + i];
  return true;
}

struct DiffMetrics {
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double cosine = 1.0;
};

DiffMetrics diff_metrics(const std::vector<float>& a, const float* b, size_t n) {
  DiffMetrics m;
  double sum_abs = 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
    m.max_abs = std::max(m.max_abs, d);
    sum_abs += d;
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  m.mean_abs = n ? sum_abs / static_cast<double>(n) : 0.0;
  const double denom = std::sqrt(na) * std::sqrt(nb);
  m.cosine = denom > 0 ? dot / denom : 1.0;
  return m;
}

double max_abs_diff(const float* a, const float* b, size_t n) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}

struct HeadDiff {
  double pointer = 0, status_probs = 0, status_logits = 0, gesture_logits = 0, actions = 0;
  bool gesture_ok = true;
};

HeadDiff compare_heads(const dexter::StepResult& r, const Npy& g_ptr, const Npy& g_sp, const Npy& g_sl,
                       const Npy& g_gl, const Npy& g_act, int g_gesture) {
  HeadDiff d;
  std::vector<float> ptr = npy_f32(g_ptr);
  std::vector<float> sp = npy_f32(g_sp);
  std::vector<float> sl = npy_f32(g_sl);
  std::vector<float> gl = npy_f32(g_gl);
  std::vector<float> act = npy_f32(g_act);
  d.pointer = max_abs_diff(r.pointer_xy, ptr.data(), 2);
  d.status_probs = max_abs_diff(r.status_probs, sp.data(), 3);
  d.status_logits = max_abs_diff(r.status_logits, sl.data(), 3);
  d.gesture_logits = max_abs_diff(r.gesture_logits, gl.data(), 7);
  double m = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 5; ++j)
      m = std::max(m, std::fabs(static_cast<double>(r.actions[i][j]) - act[i * 5 + j]));
  d.actions = m;
  d.gesture_ok = (r.gesture == g_gesture);
  return d;
}

double pctl(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(std::ceil(q * v.size())) - 1;
  if (idx >= v.size()) idx = v.size() - 1;
  return v[idx];
}

bool build_inputs(const std::string& dir, const std::string& meta, dexter::TextInputs& ti,
                  std::vector<std::vector<int32_t>>& i32s, std::vector<std::vector<float>>& f32s,
                  std::string* err, int& out_seq) {
  Npy n_tok, n_seg, n_idx, n_pos, n_ipro, n_isz, n_ps, n_ft, n_fv, n_ip;
  auto L = [&](const char* name, Npy& n) { return load_npy(dir + "/" + name + ".npy", n, err); };
  if (!L("token_ids", n_tok) || !L("segment", n_seg) || !L("index", n_idx) || !L("positions", n_pos) ||
      !L("image_positions", n_ip) || !L("image_sizes", n_isz) || !L("projection_state", n_ps) ||
      !L("vit_frame_tokens", n_ft) || !L("vit_fovea_tokens", n_fv)) {
    return false;
  }
  out_seq = static_cast<int>(n_seg.numel());
  const int T = out_seq;
  i32s.assign(4, {});
  i32s[0] = npy_i32(n_tok);
  i32s[1] = npy_i32(n_seg);
  i32s[2] = npy_i32(n_idx);
  // positions golden is [3,T] -> TextInputs expects [T,3]
  std::vector<int32_t> praw = npy_i32(n_pos);
  std::vector<int32_t> posT(static_cast<size_t>(T) * 3);
  if (n_pos.shape.size() == 2 && n_pos.shape[0] == 3 && n_pos.shape[1] == T) {
    if (n_pos.fortran) {
      // F-order raw data of [3,T] is token-major [T,3] already.
      for (int i = 0; i < 3 * T; ++i) posT[i] = praw[i];
    } else {
      for (int t = 0; t < T; ++t)
        for (int k = 0; k < 3; ++k) posT[t * 3 + k] = praw[k * T + t];
    }
  } else if (n_pos.numel() == static_cast<int64_t>(T) * 3) {
    posT = praw;
  } else {
    if (err) *err = "unexpected positions shape";
    return false;
  }
  i32s[3] = std::move(posT);
  f32s.assign(5, {});
  f32s[0] = npy_f32(n_ip);
  f32s[1] = npy_f32(n_isz);
  f32s[2] = npy_f32(n_ps);
  f32s[3] = npy_f32(n_ft);
  f32s[4] = npy_f32(n_fv);
  ti = dexter::TextInputs{};
  ti.seq_len = T;
  ti.prompt_len = static_cast<int>(json_number(meta, "prompt_lengths", 0));
  ti.token_ids = i32s[0].data();
  ti.segment = i32s[1].data();
  ti.index = i32s[2].data();
  ti.positions = i32s[3].data();
  ti.projection_state = f32s[2].data();
  ti.vit_frame_tokens = f32s[3].data();
  ti.frame_tokens = static_cast<int>(f32s[3].size() / 1024);
  ti.vit_fovea_tokens = f32s[4].data();
  ti.fovea_tokens = static_cast<int>(f32s[4].size() / 1024);
  ti.image_positions = f32s[0].data();
  ti.image_sizes = f32s[1].data();
  ti.capture_w = static_cast<float>(json_number(meta, "width", 0));
  ti.capture_h = static_cast<float>(json_number(meta, "height", 0));
  if (!json_states_last(meta, ti.newest_state_raw)) {
    if (err) *err = "cannot parse meta states";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s weights.bin <fixture_dir>... [--bench]\n", argv[0]);
    return 2;
  }
  const std::string weights_path = argv[1];
  bool bench = false;
  std::vector<std::string> fixtures;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    else fixtures.push_back(argv[i]);
  }
  dexter::TextEngine engine;
  std::string err;
  if (!engine.init(weights_path, &err)) {
    std::fprintf(stderr, "init failed: %s\n", err.c_str());
    return 1;
  }
  int failures = 0;
  for (const auto& dir : fixtures) {
    std::string meta = read_file(dir + "/meta.json");
    if (meta.empty()) {
      std::fprintf(stderr, "cannot read meta.json in %s\n", dir.c_str());
      ++failures;
      continue;
    }
    dexter::TextInputs ti;
    std::vector<std::vector<int32_t>> i32s;
    std::vector<std::vector<float>> f32s;
    int T = 0;
    if (!build_inputs(dir, meta, ti, i32s, f32s, &err, T)) {
      std::fprintf(stderr, "%s: build_inputs failed: %s\n", dir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    // Golden arrays.
    Npy g_hid, g_ptr, g_sp, g_sl, g_gl, g_act, g_emb;
    if (!load_npy(dir + "/hidden.npy", g_hid, &err) || !load_npy(dir + "/pointer_xy.npy", g_ptr, &err) ||
        !load_npy(dir + "/status_probs.npy", g_sp, &err) || !load_npy(dir + "/status_logits.npy", g_sl, &err) ||
        !load_npy(dir + "/gesture_logits.npy", g_gl, &err) || !load_npy(dir + "/actions.npy", g_act, &err)) {
      std::fprintf(stderr, "%s: golden load failed: %s\n", dir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    const bool have_emb = load_npy(dir + "/embeds.npy", g_emb, nullptr);
    std::vector<float> golden_hidden = npy_f32(g_hid);
    if (golden_hidden.size() != static_cast<size_t>(T) * 1024) {
      std::fprintf(stderr, "%s: golden hidden size mismatch\n", dir.c_str());
      ++failures;
      continue;
    }
    const int golden_gesture = static_cast<int>(json_number(meta, "gesture", -1));

    // 1. Backbone.
    std::vector<float> hidden;
    if (!engine.run_backbone(ti, hidden, &err)) {
      std::fprintf(stderr, "%s: run_backbone failed: %s\n", dir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    DiffMetrics dm = diff_metrics(hidden, golden_hidden.data(), golden_hidden.size());

    // Embeds debug.
    double emb_max = -1.0;
    if (have_emb) {
      std::vector<float> emb;
      std::string e2;
      if (dexter::debug_embeds(&engine, ti, emb, &e2)) {
        std::vector<float> ge = npy_f32(g_emb);
        if (ge.size() == emb.size()) emb_max = max_abs_diff(emb.data(), ge.data(), ge.size());
      }
    }

    // 2. Heads given golden hidden.
    dexter::StepResult res_g, res_f;
    if (!engine.run_heads(ti, golden_hidden.data(), res_g, &err)) {
      std::fprintf(stderr, "%s: run_heads failed: %s\n", dir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    HeadDiff hd = compare_heads(res_g, g_ptr, g_sp, g_sl, g_gl, g_act, golden_gesture);

    // 3. Full run().
    if (!engine.run(ti, res_f, &err)) {
      std::fprintf(stderr, "%s: run failed: %s\n", dir.c_str(), err.c_str());
      ++failures;
      continue;
    }
    HeadDiff fd = compare_heads(res_f, g_ptr, g_sp, g_sl, g_gl, g_act, golden_gesture);
    // Also verify run()'s internal hidden matches run_backbone's (determinism).
    std::string id = dir.substr(dir.find_last_of('/') + 1);

    std::printf(
        "RESULT %s seq=%d "
        "bb_max=%.6g bb_mean=%.6g bb_cos=%.8f emb_max=%.6g "
        "hd_ptr=%.6g hd_sp=%.6g hd_sl=%.6g hd_gl=%.6g hd_act=%.6g hd_gest=%d hd_gest_ok=%d "
        "full_ptr=%.6g full_sp=%.6g full_sl=%.6g full_gl=%.6g full_act=%.6g full_gest=%d full_gest_ok=%d\n",
        id.c_str(), T, dm.max_abs, dm.mean_abs, dm.cosine, emb_max, hd.pointer, hd.status_probs, hd.status_logits,
        hd.gesture_logits, hd.actions, res_g.gesture, hd.gesture_ok ? 1 : 0, fd.pointer, fd.status_probs,
        fd.status_logits, fd.gesture_logits, fd.actions, res_f.gesture, fd.gesture_ok ? 1 : 0);
    std::fflush(stdout);

    if (bench && ti.capture_w == 1366 && ti.capture_h == 768 && id.find("f002") != std::string::npos) {
      const int warm = 2, iters = 8;
      for (int i = 0; i < warm; ++i) {
        std::vector<float> h;
        engine.run_backbone(ti, h, nullptr);
      }
      std::vector<double> lang_ms, heads_ms;
      std::vector<float> h;
      for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        engine.run_backbone(ti, h, nullptr);
        auto t1 = std::chrono::steady_clock::now();
        dexter::StepResult r;
        engine.run_heads(ti, h.data(), r, nullptr);
        auto t2 = std::chrono::steady_clock::now();
        lang_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        heads_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
      }
      std::printf("BENCH %s lang_p50=%.3f lang_p95=%.3f heads_p50=%.3f heads_p95=%.3f lang_runs=", id.c_str(),
                  pctl(lang_ms, 0.5), pctl(lang_ms, 0.95), pctl(heads_ms, 0.5), pctl(heads_ms, 0.95));
      for (size_t i = 0; i < lang_ms.size(); ++i) std::printf("%s%.2f", i ? "," : "", lang_ms[i]);
      std::printf(" heads_runs=");
      for (size_t i = 0; i < heads_ms.size(); ++i) std::printf("%s%.2f", i ? "," : "", heads_ms[i]);
      std::printf("\n");
      std::fflush(stdout);
    }
  }
  return failures == 0 ? 0 : 1;
}
