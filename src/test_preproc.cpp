// Loads every golden fixture, reconstructs a RawFire from meta.json + JPEGs,
// runs preprocess_fire, and dumps the result for scripts/check_preproc.py
// (numpy comparisons happen in Python). Also validates tokenizer examples.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "dexter/api.h"
#include "dexter/json.h"
#include "dexter/tokenizer.h"

namespace fs = std::filesystem;
using namespace dexter;

static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

static bool read_text(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

struct Writer {
  std::ofstream f;
  explicit Writer(const std::string& path) : f(path, std::ios::binary) {}
  bool ok() const { return static_cast<bool>(f); }
  void u32(uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
  void i32(int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
  void f32(float v) { f.write(reinterpret_cast<const char*>(&v), 4); }
  void bytes(const void* p, size_t n) { f.write(static_cast<const char*>(p), n); }
  template <typename T>
  void vec(const std::vector<T>& v) {
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
};

static int tokenizer_self_test(const Tokenizer& tok) {
  auto eq = [](const std::vector<int>& a, const std::vector<int>& b) { return a == b; };
  auto ids = tok.encode("Device: pc. Screen: 960x512. Task: Click Save");
  std::vector<int> exp1 = {6768, 25, 12927, 13, 13548, 25, 220, 24, 21, 15,
                           87,   20, 16,    17, 13,    5261, 25, 8916, 9949};
  if (!eq(ids, exp1)) {
    std::cerr << "tokenizer self-test failed for prompt example\n";
    return 1;
  }
  auto ids2 = tok.encode("<0.00 seconds>");
  std::vector<int> exp2 = {27, 15, 13, 15, 15, 6283, 29};
  if (!eq(ids2, exp2)) {
    std::cerr << "tokenizer self-test failed for timestamp example\n";
    return 1;
  }
  auto ids3 = tok.encode("Device: pc. Screen: 1366x768. Task: Click the Save button\n");
  std::vector<int> exp3 = {6768, 25, 12927, 13, 13548, 25, 220, 16, 18, 21, 21, 87,
                           22,   21, 23,    13, 5261,  25, 8916, 279, 9949, 3037, 198};
  if (!eq(ids3, exp3)) {
    std::cerr << "tokenizer self-test failed for layout prompt example\n";
    return 1;
  }
  if (!eq(tok.encode("<|vision_start|>"), {248053})) {
    std::cerr << "tokenizer self-test failed for added token split\n";
    return 1;
  }
  if (!eq(tok.encode("Hello, world!  Two  spaces"),
           {9419, 11, 1814, 0, 220, 8771, 220, 12258})) {
    std::cerr << "tokenizer self-test failed for whitespace splitting\n";
    return 1;
  }
  if (!eq(tok.encode("café naïve"), {895, 56868, 91603, 571})) {
    std::cerr << "tokenizer self-test failed for Unicode basic\n";
    return 1;
  }
  if (tok.added_token_id("<|vision_start|>") != 248053 ||
      tok.added_token_id("<|vision_end|>") != 248054 ||
      tok.added_token_id("<|image_pad|>") != 248056) {
    std::cerr << "tokenizer self-test failed for added token ids\n";
    return 1;
  }
  std::cout << "TOKENIZER_OK\n";
  return 0;
}

struct Fixture {
  std::string name;
  RawFire fire;
};

static bool load_fixture(const fs::path& dir, Fixture& fx) {
  fx.name = dir.filename().string();
  std::string meta_text, err;
  if (!read_text((dir / "meta.json").string(), meta_text)) {
    std::cerr << fx.name << ": cannot read meta.json\n";
    return false;
  }
  JsonValue meta;
  if (!parse_json(meta_text, meta, &err) || !meta.is_object()) {
    std::cerr << fx.name << ": bad meta.json: " << err << "\n";
    return false;
  }
  RawFire& fire = fx.fire;
  auto get_num = [&](const char* key) -> double {
    const JsonValue* v = meta.find(key);
    return (v && v->is_number()) ? v->number : 0.0;
  };
  const JsonValue* task = meta.find("task");
  if (task && task->is_string()) fire.task = task->string;
  fire.capture_w = static_cast<int>(get_num("width"));
  fire.capture_h = static_cast<int>(get_num("height"));
  fire.instruction_start = static_cast<float>(get_num("instruction_start"));
  const JsonValue* times = meta.find("times");
  const JsonValue* states = meta.find("states");
  if (!times || !times->is_array() || !states || !states->is_array() ||
      times->array.size() != states->array.size()) {
    std::cerr << fx.name << ": bad times/states in meta.json\n";
    return false;
  }
  fire.times.reserve(times->array.size());
  for (const auto& t : times->array) fire.times.push_back(static_cast<float>(t.number));
  fire.states.reserve(states->array.size());
  for (const auto& row : states->array) {
    if (!row.is_array() || row.array.size() != 5) {
      std::cerr << fx.name << ": bad state row in meta.json\n";
      return false;
    }
    std::array<float, 5> s{};
    for (int i = 0; i < 5; ++i) s[i] = static_cast<float>(row.array[i].number);
    fire.states.push_back(s);
  }
  if (!read_file((dir / "in_0.jpg").string(), fire.jpeg_earlier) ||
      !read_file((dir / "in_1.jpg").string(), fire.jpeg_newest)) {
    std::cerr << fx.name << ": cannot read input jpegs\n";
    return false;
  }
  return true;
}

static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5);
  return v[std::min(idx, v.size() - 1)];
}

static int run_bench(const Tokenizer& tok, const std::vector<fs::path>& fixtures,
                     const std::string& filter, int iters, int warmup) {
  std::string err;
  int matched = 0;
  for (const auto& dir : fixtures) {
    Fixture fx;
    if (!load_fixture(dir, fx)) return 1;
    if (!filter.empty() && fx.name.find(filter) == std::string::npos) continue;
    ++matched;
    for (int i = 0; i < warmup; ++i) {
      Preprocessed pre;
      if (!preprocess_fire(fx.fire, tok, pre, &err)) {
        std::cerr << fx.name << ": preprocess_fire failed: " << err << "\n";
        return 1;
      }
    }
    std::vector<double> ms;
    ms.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
      Preprocessed pre;  // fresh per fire, same as server RealModelRunner::run
      if (!preprocess_fire(fx.fire, tok, pre, &err)) {
        std::cerr << fx.name << ": preprocess_fire failed: " << err << "\n";
        return 1;
      }
      ms.push_back(pre.prep_ms);
    }
    double sum = 0.0;
    for (double t : ms) sum += t;
    std::printf("BENCH %s iters=%d min=%.4f p50=%.4f p95=%.4f mean=%.4f ms\n",
                fx.name.c_str(), iters, percentile(ms, 0.0), percentile(ms, 0.5),
                percentile(ms, 0.95), sum / static_cast<double>(ms.size()));
  }
  if (matched == 0) {
    std::cerr << "--bench matched no fixture (filter=" << filter << ")\n";
    return 1;
  }
  return 0;
}

int main(int argc, char** argv) {
  std::string golden_dir;
  std::string tokenizer_path;
  std::string dump_path;
  std::string bench_filter;
  int bench_iters = 0;
  int bench_warmup = 5;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--golden" && i + 1 < argc)
      golden_dir = argv[++i];
    else if (a == "--tokenizer" && i + 1 < argc)
      tokenizer_path = argv[++i];
    else if (a == "--dump" && i + 1 < argc)
      dump_path = argv[++i];
    else if (a == "--bench" && i + 1 < argc)
      bench_iters = std::atoi(argv[++i]);
    else if (a == "--bench-fixture" && i + 1 < argc)
      bench_filter = argv[++i];
    else if (a == "--bench-warmup" && i + 1 < argc)
      bench_warmup = std::atoi(argv[++i]);
    else {
      std::cerr << "usage: test_preproc --golden DIR --tokenizer PATH --dump FILE\n"
                   "       test_preproc --golden DIR --tokenizer PATH --bench N "
                   "[--bench-fixture SUBSTR] [--bench-warmup W]\n";
      return 2;
    }
  }
  if (golden_dir.empty() || tokenizer_path.empty() ||
      (dump_path.empty() && bench_iters <= 0)) {
    std::cerr << "usage: test_preproc --golden DIR --tokenizer PATH --dump FILE\n";
    return 2;
  }
  Tokenizer tok;
  std::string err;
  if (!tok.load(tokenizer_path, &err)) {
    std::cerr << "tokenizer load failed: " << err << "\n";
    return 1;
  }
  if (int rc = tokenizer_self_test(tok)) return rc;

  std::vector<fs::path> fixtures;
  for (const auto& entry : fs::directory_iterator(golden_dir)) {
    if (entry.is_directory() && fs::exists(entry.path() / "meta.json")) {
      fixtures.push_back(entry.path());
    }
  }
  std::sort(fixtures.begin(), fixtures.end());
  if (bench_iters > 0) return run_bench(tok, fixtures, bench_filter, bench_iters, bench_warmup);
  Writer w(dump_path);
  if (!w.ok()) {
    std::cerr << "cannot open dump file " << dump_path << "\n";
    return 1;
  }
  w.bytes("DXPRE001", 8);
  w.u32(static_cast<uint32_t>(fixtures.size()));
  for (const auto& dir : fixtures) {
    std::string name = dir.filename().string();
    std::string meta_text;
    if (!read_text((dir / "meta.json").string(), meta_text)) {
      std::cerr << name << ": cannot read meta.json\n";
      return 1;
    }
    JsonValue meta;
    if (!parse_json(meta_text, meta, &err)) {
      std::cerr << name << ": bad meta.json: " << err << "\n";
      return 1;
    }
    if (!meta.is_object()) {
      std::cerr << name << ": meta.json is not an object\n";
      return 1;
    }
    RawFire fire;
    auto get_num = [&](const char* key) -> double {
      const JsonValue* v = meta.find(key);
      return (v && v->is_number()) ? v->number : 0.0;
    };
    const JsonValue* task = meta.find("task");
    if (task && task->is_string()) fire.task = task->string;
    fire.capture_w = static_cast<int>(get_num("width"));
    fire.capture_h = static_cast<int>(get_num("height"));
    fire.instruction_start = static_cast<float>(get_num("instruction_start"));
    const JsonValue* times = meta.find("times");
    const JsonValue* states = meta.find("states");
    if (!times || !times->is_array() || !states || !states->is_array() ||
        times->array.size() != states->array.size()) {
      std::cerr << name << ": bad times/states in meta.json\n";
      return 1;
    }
    fire.times.reserve(times->array.size());
    for (const auto& t : times->array) fire.times.push_back(static_cast<float>(t.number));
    fire.states.reserve(states->array.size());
    for (const auto& row : states->array) {
      if (!row.is_array() || row.array.size() != 5) {
        std::cerr << name << ": bad state row in meta.json\n";
        return 1;
      }
      std::array<float, 5> s{};
      for (int i = 0; i < 5; ++i) s[i] = static_cast<float>(row.array[i].number);
      fire.states.push_back(s);
    }
    if (!read_file((dir / "in_0.jpg").string(), fire.jpeg_earlier) ||
        !read_file((dir / "in_1.jpg").string(), fire.jpeg_newest)) {
      std::cerr << name << ": cannot read input jpegs\n";
      return 1;
    }
    Preprocessed pre;
    if (!preprocess_fire(fire, tok, pre, &err)) {
      std::cerr << name << ": preprocess_fire failed: " << err << "\n";
      return 1;
    }
    std::cout << "PREPROCESSED " << name << " seq=" << pre.seq_len << " prep_ms=" << pre.prep_ms
              << "\n";
    w.u32(static_cast<uint32_t>(name.size()));
    w.bytes(name.data(), name.size());
    w.i32(pre.capture_w);
    w.i32(pre.capture_h);
    w.i32(pre.frame_w);
    w.i32(pre.frame_h);
    w.i32(pre.frame_gh);
    w.i32(pre.frame_gw);
    w.i32(pre.fovea_render);
    w.i32(pre.fovea_gh);
    w.i32(pre.fovea_gw);
    w.i32(pre.seq_len);
    w.i32(pre.prompt_len);
    for (float v : pre.fovea_box) w.f32(v);
    w.i32(static_cast<int32_t>(pre.token_ids.size()));
    w.vec(pre.token_ids);
    w.i32(pre.seq_len);
    w.vec(pre.segment);
    w.vec(pre.index);
    w.vec(pre.positions);
    w.vec(pre.image_positions);
    w.vec(pre.image_sizes);
    w.i32(static_cast<int32_t>(pre.projection_state.size()));
    w.vec(pre.projection_state);
    w.i32(static_cast<int32_t>(pre.frame_pixels.size()));
    w.vec(pre.frame_pixels);
    w.i32(static_cast<int32_t>(pre.fovea_pixels.size()));
    w.vec(pre.fovea_pixels);
    w.i32(static_cast<int32_t>(pre.frame_patches.size()));
    w.vec(pre.frame_patches);
    w.i32(static_cast<int32_t>(pre.fovea_patches.size()));
    w.vec(pre.fovea_patches);
  }
  std::cout << "DUMP_OK " << fixtures.size() << "\n";
  return 0;
}
