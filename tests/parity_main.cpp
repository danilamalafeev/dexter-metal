// dexter_parity: per-fixture scoring harness for dexter-metal.
//
// Usage:
//   build/dexter_parity --golden <fixture_dir> [--model-dir models/dexter-1-0.8b]
//                       [--dump-prefix out] [--report-only]
//                       [--no-vision | --from-golden-vit]
//
// Emits a single JSON line with per-stage comparisons against the golden MLX
// fixture arrays and exits nonzero if any hard gate fails (unless --report-only).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "dexter/api.h"
#include "dexter/npy.h"
#include "dexter/text_engine.h"
#include "dexter/tokenizer.h"
#include "dexter/vision_engine.h"
#include "dexter/weights.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool read_text_file(const std::string& path, std::string& out, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

// ---------------- tiny JSON parser (for meta.json / model_settings.json) ----------------
struct JVal {
  enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  bool has(const std::string& k) const { return type == OBJ && obj.count(k) > 0; }
  const JVal& at(const std::string& k) const {
    static const JVal nullv;
    if (type != OBJ) return nullv;
    auto it = obj.find(k);
    return it == obj.end() ? nullv : it->second;
  }
  double as_num(double def = 0.0) const { return type == NUM ? num : def; }
  int as_int(int def = 0) const { return type == NUM ? static_cast<int>(std::llround(num)) : def; }
  std::string as_str(const std::string& def = "") const { return type == STR ? str : def; }
};

struct JParser {
  const std::string& s;
  size_t p = 0;
  std::string err;

  explicit JParser(const std::string& s_) : s(s_) {}

  void ws() {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
  }
  bool parse(JVal& out) {
    ws();
    if (!value(out)) return false;
    ws();
    if (p != s.size()) {
      err = "trailing JSON data";
      return false;
    }
    return true;
  }
  bool value(JVal& out) {
    ws();
    if (p >= s.size()) {
      err = "unexpected end of JSON";
      return false;
    }
    char c = s[p];
    if (c == '{') return object(out);
    if (c == '[') return array(out);
    if (c == '"') {
      out.type = JVal::STR;
      return string(out.str);
    }
    if (c == 't' && s.compare(p, 4, "true") == 0) {
      p += 4;
      out.type = JVal::BOOL;
      out.b = true;
      return true;
    }
    if (c == 'f' && s.compare(p, 5, "false") == 0) {
      p += 5;
      out.type = JVal::BOOL;
      out.b = false;
      return true;
    }
    if (c == 'n' && s.compare(p, 4, "null") == 0) {
      p += 4;
      out.type = JVal::NUL;
      return true;
    }
    return number(out);
  }
  bool number(JVal& out) {
    size_t start = p;
    if (p < s.size() && (s[p] == '-' || s[p] == '+')) ++p;
    while (p < s.size() && ((s[p] >= '0' && s[p] <= '9') || s[p] == '.' || s[p] == 'e' ||
                            s[p] == 'E' || s[p] == '+' || s[p] == '-'))
      ++p;
    if (p == start) {
      err = "bad JSON token";
      return false;
    }
    try {
      out.num = std::stod(s.substr(start, p - start));
    } catch (...) {
      err = "bad JSON number";
      return false;
    }
    out.type = JVal::NUM;
    return true;
  }
  bool string(std::string& out) {
    if (p >= s.size() || s[p] != '"') {
      err = "expected string";
      return false;
    }
    ++p;
    out.clear();
    while (p < s.size()) {
      char c = s[p++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (p >= s.size()) break;
      char e = s[p++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (p + 4 > s.size()) {
            err = "bad unicode escape";
            return false;
          }
          unsigned cp = 0;
          for (int i = 0; i < 4; ++i) {
            char h = s[p++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else {
              err = "bad unicode hex";
              return false;
            }
          }
          if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default:
          err = "bad escape";
          return false;
      }
    }
    err = "unterminated string";
    return false;
  }
  bool array(JVal& out) {
    out.type = JVal::ARR;
    ++p;  // [
    ws();
    if (p < s.size() && s[p] == ']') {
      ++p;
      return true;
    }
    while (true) {
      JVal v;
      if (!value(v)) return false;
      out.arr.push_back(std::move(v));
      ws();
      if (p >= s.size()) {
        err = "unterminated array";
        return false;
      }
      if (s[p] == ',') {
        ++p;
        continue;
      }
      if (s[p] == ']') {
        ++p;
        return true;
      }
      err = "bad array separator";
      return false;
    }
  }
  bool object(JVal& out) {
    out.type = JVal::OBJ;
    ++p;  // {
    ws();
    if (p < s.size() && s[p] == '}') {
      ++p;
      return true;
    }
    while (true) {
      ws();
      std::string key;
      if (!string(key)) return false;
      ws();
      if (p >= s.size() || s[p] != ':') {
        err = "expected ':'";
        return false;
      }
      ++p;
      JVal v;
      if (!value(v)) return false;
      out.obj[std::move(key)] = std::move(v);
      ws();
      if (p >= s.size()) {
        err = "unterminated object";
        return false;
      }
      if (s[p] == ',') {
        ++p;
        continue;
      }
      if (s[p] == '}') {
        ++p;
        return true;
      }
      err = "bad object separator";
      return false;
    }
  }
};

bool parse_json_file(const std::string& path, JVal& out, std::string* err) {
  std::string text;
  if (!read_text_file(path, text, err)) return false;
  JParser p(text);
  if (!p.parse(out)) {
    if (err) *err = path + ": " + p.err;
    return false;
  }
  return true;
}

// ---------------- comparison helpers ----------------
struct DiffStats {
  bool present = false;
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double cosine = 0.0;
  size_t n = 0;
  size_t compared = 0;
  bool size_match = false;
};

DiffStats diff_f32(const float* a, size_t na, const float* b, size_t nb) {
  DiffStats d;
  d.present = true;
  d.n = na;
  d.compared = std::min(na, nb);
  d.size_match = (na == nb);
  double sum_abs = 0.0;
  double dot = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < d.compared; ++i) {
    double x = a[i], y = b[i];
    double e = std::fabs(x - y);
    if (!(e == e) || e == INFINITY) e = 1e30;  // NaN/inf -> huge mismatch
    if (std::isnan(a[i]) || std::isnan(b[i])) {
      d.max_abs = 1e30;
      sum_abs += 1e30;
      continue;
    }
    d.max_abs = std::max(d.max_abs, e);
    sum_abs += e;
    dot += x * y;
    aa += x * x;
    bb += y * y;
  }
  d.mean_abs = d.compared ? sum_abs / static_cast<double>(d.compared) : 0.0;
  if (!d.size_match) d.max_abs = std::max(d.max_abs, 1e30), d.mean_abs = std::max(d.mean_abs, 1e30);
  if (aa == 0.0 && bb == 0.0) d.cosine = (d.size_match ? 1.0 : 0.0);
  else if (aa == 0.0 || bb == 0.0) d.cosine = 0.0;
  else d.cosine = dot / (std::sqrt(aa) * std::sqrt(bb));
  return d;
}

DiffStats diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
  return diff_f32(a.data(), a.size(), b.data(), b.size());
}

double max_abs_f32(const float* a, size_t na, const std::vector<float>& b) {
  if (na != b.size()) return 1e30;
  double m = 0.0;
  for (size_t i = 0; i < na; ++i) {
    double e = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (std::isnan(e)) return 1e30;
    m = std::max(m, e);
  }
  return m;
}

bool exact_i32(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

// ---------------- JSON output helpers ----------------
std::string jstr(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out += "\"";
  return out;
}

std::string jnum(double v, int prec = 9) {
  if (std::isnan(v) || std::isinf(v)) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
  return std::string(buf);
}

std::string jbool(bool b) { return b ? "true" : "false"; }

std::string jopt(const DiffStats& d, const char* field) {
  if (!d.present) return "null";
  if (std::string(field) == "max_abs") return jnum(d.max_abs, 8);
  if (std::string(field) == "mean_abs") return jnum(d.mean_abs, 8);
  if (std::string(field) == "cosine") return jnum(d.cosine, 9);
  return "null";
}

bool file_exists(const std::string& p) {
  std::ifstream f(p);
  return f.good();
}

std::string join_path(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
  if (a.back() == '/') return a + b;
  return a + "/" + b;
}

std::string basename_of(std::string p) {
  while (p.size() > 1 && p.back() == '/') p.pop_back();
  size_t k = p.find_last_of('/');
  return k == std::string::npos ? p : p.substr(k + 1);
}

std::string status_name(int s) {
  if (s == 1) return "complete";
  if (s == 2) return "impossible";
  return "none";
}

int decide_status(const float probs[3], double t_complete, double t_impossible) {
  double complete = probs[1];
  double impossible = probs[2];
  bool crosses_complete = complete >= t_complete;
  bool crosses_impossible = impossible >= t_impossible;
  if (crosses_complete && crosses_impossible) return complete >= impossible ? 1 : 2;
  if (crosses_complete) return 1;
  if (crosses_impossible) return 2;
  return 0;
}

struct Options {
  std::string golden;
  std::string model_dir = "models/dexter-1-0.8b";
  std::string dump_prefix;
  bool report_only = false;
  bool no_vision = false;
  bool from_golden_vit = false;
};

bool parse_args(int argc, char** argv, Options& opt, std::string* err) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) {
        if (err) *err = "missing value for " + a;
        return false;
      }
      dst = argv[++i];
      return true;
    };
    if (a == "--golden") {
      if (!need(opt.golden)) return false;
    } else if (a == "--model-dir") {
      if (!need(opt.model_dir)) return false;
    } else if (a == "--dump-prefix") {
      if (!need(opt.dump_prefix)) return false;
    } else if (a == "--report-only") {
      opt.report_only = true;
    } else if (a == "--no-vision") {
      opt.no_vision = true;
    } else if (a == "--from-golden-vit") {
      opt.from_golden_vit = true;
    } else if (a == "--help" || a == "-h") {
      std::printf(
          "usage: dexter_parity --golden <fixture_dir> [--model-dir DIR] [--dump-prefix OUT] "
          "[--report-only] [--no-vision] [--from-golden-vit]\n");
      std::exit(0);
    } else {
      if (err) *err = "unknown argument: " + a;
      return false;
    }
  }
  if (opt.golden.empty()) {
    if (err) *err = "--golden <fixture_dir> is required";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  std::string arg_err;
  if (!parse_args(argc, argv, opt, &arg_err)) {
    std::fprintf(stderr, "dexter_parity: %s\n", arg_err.c_str());
    return 2;
  }

  const std::string dir = opt.golden;
  const std::string meta_path = join_path(dir, "meta.json");
  const std::string fixture_name = basename_of(dir);

  // Report skeleton values (filled in progressively; always printed as one JSON line).
  std::string error;
  std::string scenario;
  int capture_w = 0, capture_h = 0;
  bool layout_ok = false, pixels_ok = false, gesture_ok = false, step_status_ok = false;
  bool pointer_ok = false, actions_ok = false;

  // Layout fields
  int seq_len = 0, golden_seq_len = 0, prompt_len = 0, golden_prompt_len = 0;
  bool token_prefix_exact = false, segment_exact = false, index_exact = false,
       positions_exact = false, grids_ok = false, pad_masks_all_true = false,
       att_masks_all_true = false;
  size_t text_token_count = 0;
  double image_positions_max = 0.0, image_sizes_max = 0.0, fovea_box_max = 0.0;
  double projection_state_max = 0.0, projection_state_cosine = 0.0;
  std::vector<int> frame_grid, golden_frame_grid, fovea_grid, golden_fovea_grid;

  // Pixels
  DiffStats frame_pix_diff, fovea_pix_diff;

  // Vision
  bool vision_skipped = false;
  DiffStats vit_frame_diff, vit_fovea_diff;

  // Hidden
  DiffStats hidden_diff;

  // Heads
  float pointer_xy[2] = {0, 0};
  float golden_pointer_xy[2] = {0, 0};
  double pointer_abs_err[2] = {0, 0};
  double pointer_px_err[2] = {0, 0};
  double pointer_px_max = 0.0;
  float status_probs[3] = {0, 0, 0};
  float golden_status_probs[3] = {0, 0, 0};
  double status_probs_max = 0.0, status_probs_cosine = 0.0, status_logits_max = 0.0,
         gesture_logits_max = 0.0;
  int gesture = -1, golden_gesture = -1;
  std::string step_status = "none", golden_step_status = "none";
  double actions_max = 0.0, actions_xy_px_max = 0.0, actions_buttons_max = 0.0;
  bool heads_ran = false;

  // Timings (ms)
  double t_prep = 0.0, t_vision_frame = 0.0, t_vision_fovea = 0.0, t_backbone = 0.0,
         t_heads = 0.0, t_total = 0.0;
  double t_gold_prep = -1, t_gold_vit_frame = -1, t_gold_vit_fovea = -1, t_gold_language = -1,
         t_gold_heads = -1, t_gold_total = -1;

  std::vector<float> out_frame_tokens, out_fovea_tokens, out_hidden;
  float out_status_logits[3] = {0, 0, 0};
  float out_gesture_logits[7] = {0, 0, 0, 0, 0, 0, 0};
  float out_actions[20] = {0};

  auto dump_outputs = [&]() {
    if (opt.dump_prefix.empty()) return;
    std::string e2;
    if (!out_frame_tokens.empty()) {
      size_t rows = out_frame_tokens.size() / 1024;
      dexter::npy::write_f32(opt.dump_prefix + "_vit_frame_tokens.npy", out_frame_tokens,
                             {static_cast<int64_t>(rows), 1024}, &e2);
    }
    if (!out_fovea_tokens.empty()) {
      size_t rows = out_fovea_tokens.size() / 1024;
      dexter::npy::write_f32(opt.dump_prefix + "_vit_fovea_tokens.npy", out_fovea_tokens,
                             {static_cast<int64_t>(rows), 1024}, &e2);
    }
    if (!out_hidden.empty()) {
      dexter::npy::write_f32(opt.dump_prefix + "_hidden.npy", out_hidden,
                             {1, static_cast<int64_t>(out_hidden.size() / 1024), 1024}, &e2);
    }
    if (heads_ran) {
      dexter::npy::write_f32(opt.dump_prefix + "_pointer_xy.npy",
                             {pointer_xy[0], pointer_xy[1]}, {2}, &e2);
      dexter::npy::write_f32(opt.dump_prefix + "_status_probs.npy",
                             {status_probs[0], status_probs[1], status_probs[2]}, {3}, &e2);
      dexter::npy::write_f32(opt.dump_prefix + "_status_logits.npy",
                             {out_status_logits[0], out_status_logits[1], out_status_logits[2]},
                             {3}, &e2);
      dexter::npy::write_f32(opt.dump_prefix + "_gesture_logits.npy",
                             std::vector<float>(out_gesture_logits, out_gesture_logits + 7),
                             {7}, &e2);
      dexter::npy::write_f32(opt.dump_prefix + "_actions.npy",
                             std::vector<float>(out_actions, out_actions + 20), {4, 5}, &e2);
    }
  };

  auto emit = [&]() {
    if (error.empty()) {
      bool all = layout_ok && pixels_ok && gesture_ok && step_status_ok && pointer_ok &&
                 actions_ok;
      std::ostringstream o;
      o << "{";
      o << "\"fixture\":" << jstr(fixture_name) << ",";
      o << "\"scenario\":" << jstr(scenario) << ",";
      o << "\"ok\":" << jbool(all) << ",";
      o << "\"report_only\":" << jbool(opt.report_only) << ",";
      o << "\"error\":null,";
      o << "\"gates\":{";
      o << "\"layout_exact\":" << jbool(layout_ok) << ",";
      o << "\"pixels_ok\":" << jbool(pixels_ok) << ",";
      o << "\"gesture_ok\":" << jbool(gesture_ok) << ",";
      o << "\"step_status_ok\":" << jbool(step_status_ok) << ",";
      o << "\"pointer_ok\":" << jbool(pointer_ok) << ",";
      o << "\"actions_ok\":" << jbool(actions_ok);
      o << "},";
      o << "\"layout\":{";
      o << "\"seq_len\":" << seq_len << ",\"golden_seq_len\":" << golden_seq_len << ",";
      o << "\"prompt_len\":" << prompt_len << ",\"golden_prompt_len\":" << golden_prompt_len
        << ",";
      o << "\"token_ids_exact\":" << jbool(token_prefix_exact) << ",";
      o << "\"text_token_count\":" << text_token_count << ",";
      o << "\"segment_exact\":" << jbool(segment_exact) << ",";
      o << "\"index_exact\":" << jbool(index_exact) << ",";
      o << "\"positions_exact\":" << jbool(positions_exact) << ",";
      o << "\"image_positions_maxAbs\":" << jnum(image_positions_max, 8) << ",";
      o << "\"image_sizes_maxAbs\":" << jnum(image_sizes_max, 8) << ",";
      o << "\"fovea_box_maxAbs\":" << jnum(fovea_box_max, 8) << ",";
      o << "\"projection_state_maxAbs\":" << jnum(projection_state_max, 8) << ",";
      o << "\"projection_state_cosine\":" << jnum(projection_state_cosine, 9) << ",";
      o << "\"pad_masks_all_true\":" << jbool(pad_masks_all_true) << ",";
      o << "\"att_masks_all_true\":" << jbool(att_masks_all_true) << ",";
      o << "\"grids_ok\":" << jbool(grids_ok) << ",";
      o << "\"frame_grid\":[";
      for (size_t i = 0; i < frame_grid.size(); ++i)
        o << (i ? "," : "") << frame_grid[i];
      o << "],\"golden_frame_grid\":[";
      for (size_t i = 0; i < golden_frame_grid.size(); ++i)
        o << (i ? "," : "") << golden_frame_grid[i];
      o << "],\"fovea_grid\":[";
      for (size_t i = 0; i < fovea_grid.size(); ++i) o << (i ? "," : "") << fovea_grid[i];
      o << "],\"golden_fovea_grid\":[";
      for (size_t i = 0; i < golden_fovea_grid.size(); ++i)
        o << (i ? "," : "") << golden_fovea_grid[i];
      o << "]},";
      o << "\"pixels\":{";
      o << "\"frame_maxAbs\":" << jopt(frame_pix_diff, "max_abs") << ",";
      o << "\"frame_meanAbs\":" << jopt(frame_pix_diff, "mean_abs") << ",";
      o << "\"frame_cosine\":" << jopt(frame_pix_diff, "cosine") << ",";
      o << "\"fovea_maxAbs\":" << jopt(fovea_pix_diff, "max_abs") << ",";
      o << "\"fovea_meanAbs\":" << jopt(fovea_pix_diff, "mean_abs") << ",";
      o << "\"fovea_cosine\":" << jopt(fovea_pix_diff, "cosine");
      o << "},";
      o << "\"vision\":{";
      o << "\"skip\":" << jbool(vision_skipped) << ",";
      o << "\"frame_maxAbs\":" << jopt(vit_frame_diff, "max_abs") << ",";
      o << "\"frame_cosine\":" << jopt(vit_frame_diff, "cosine") << ",";
      o << "\"fovea_maxAbs\":" << jopt(vit_fovea_diff, "max_abs") << ",";
      o << "\"fovea_cosine\":" << jopt(vit_fovea_diff, "cosine");
      o << "},";
      o << "\"hidden\":{";
      o << "\"maxAbs\":" << jopt(hidden_diff, "max_abs") << ",";
      o << "\"meanAbs\":" << jopt(hidden_diff, "mean_abs") << ",";
      o << "\"cosine\":" << jopt(hidden_diff, "cosine");
      o << "},";
      o << "\"heads\":{";
      o << "\"pointer_xy\":[" << jnum(pointer_xy[0]) << "," << jnum(pointer_xy[1]) << "],";
      o << "\"golden_pointer_xy\":[" << jnum(golden_pointer_xy[0]) << ","
        << jnum(golden_pointer_xy[1]) << "],";
      o << "\"pointer_abs_err\":[" << jnum(pointer_abs_err[0], 8) << ","
        << jnum(pointer_abs_err[1], 8) << "],";
      o << "\"pointer_px_err\":[" << jnum(pointer_px_err[0], 8) << ","
        << jnum(pointer_px_err[1], 8) << "],";
      o << "\"pointer_px_max\":" << jnum(pointer_px_max, 8) << ",";
      o << "\"status_probs\":[" << jnum(status_probs[0]) << "," << jnum(status_probs[1]) << ","
        << jnum(status_probs[2]) << "],";
      o << "\"golden_status_probs\":[" << jnum(golden_status_probs[0]) << ","
        << jnum(golden_status_probs[1]) << "," << jnum(golden_status_probs[2]) << "],";
      o << "\"status_probs_maxAbs\":" << jnum(status_probs_max, 8) << ",";
      o << "\"status_probs_cosine\":" << jnum(status_probs_cosine, 9) << ",";
      o << "\"status_logits_maxAbs\":" << jnum(status_logits_max, 8) << ",";
      o << "\"gesture_logits_maxAbs\":" << jnum(gesture_logits_max, 8) << ",";
      o << "\"gesture\":" << gesture << ",\"golden_gesture\":" << golden_gesture << ",";
      o << "\"step_status\":" << jstr(step_status) << ",";
      o << "\"golden_step_status\":" << jstr(golden_step_status) << ",";
      o << "\"actions_maxAbs\":" << jnum(actions_max, 8) << ",";
      o << "\"actions_xy_px_max\":" << jnum(actions_xy_px_max, 8) << ",";
      o << "\"actions_buttons_maxAbs\":" << jnum(actions_buttons_max, 8);
      o << "},";
      o << "\"timings\":{";
      o << "\"prep_ms\":" << jnum(t_prep, 6) << ",";
      o << "\"vision_frame_ms\":" << jnum(t_vision_frame, 6) << ",";
      o << "\"vision_fovea_ms\":" << jnum(t_vision_fovea, 6) << ",";
      o << "\"backbone_ms\":" << jnum(t_backbone, 6) << ",";
      o << "\"heads_ms\":" << jnum(t_heads, 6) << ",";
      o << "\"total_ms\":" << jnum(t_total, 6);
      o << "},";
      o << "\"golden_timings\":{";
      o << "\"prep_ms\":" << (t_gold_prep < 0 ? "null" : jnum(t_gold_prep, 6)) << ",";
      o << "\"vision_frame_ms\":" << (t_gold_vit_frame < 0 ? "null" : jnum(t_gold_vit_frame, 6))
        << ",";
      o << "\"vision_fovea_ms\":" << (t_gold_vit_fovea < 0 ? "null" : jnum(t_gold_vit_fovea, 6))
        << ",";
      o << "\"backbone_ms\":" << (t_gold_language < 0 ? "null" : jnum(t_gold_language, 6))
        << ",";
      o << "\"heads_ms\":" << (t_gold_heads < 0 ? "null" : jnum(t_gold_heads, 6)) << ",";
      o << "\"total_ms\":" << (t_gold_total < 0 ? "null" : jnum(t_gold_total, 6));
      o << "}}";
      std::cout << o.str() << "\n";
    } else {
      std::ostringstream o;
      o << "{\"fixture\":" << jstr(fixture_name) << ",\"scenario\":" << jstr(scenario)
        << ",\"ok\":false,\"report_only\":" << jbool(opt.report_only)
        << ",\"error\":" << jstr(error) << ",\"gates\":{\"layout_exact\":false,"
        << "\"pixels_ok\":false,\"gesture_ok\":false,\"step_status_ok\":false,"
        << "\"pointer_ok\":false,\"actions_ok\":false}}";
      std::cout << o.str() << "\n";
    }
  };

  auto fail = [&](const std::string& msg) {
    if (error.empty()) error = msg;
  };

  Clock::time_point t_all = Clock::now();

  // ---- read meta.json ----
  JVal meta;
  std::string perr;
  if (!parse_json_file(meta_path, meta, &perr)) {
    fail(perr);
    emit();
    return 1;
  }
  scenario = meta.at("scenario").as_str("");
  capture_w = meta.at("width").as_int(0);
  capture_h = meta.at("height").as_int(0);
  const std::string task = meta.at("task").as_str("");
  double instruction_start = meta.at("instruction_start").as_num(0.0);
  golden_seq_len = meta.at("seq_len").as_int(0);
  const int meta_prompt_len = meta.at("prompt_lengths").as_int(0);
  golden_prompt_len = meta_prompt_len;
  golden_gesture = meta.at("gesture").as_int(-1);
  for (int i = 0; i < 2; ++i) {
    golden_pointer_xy[i] =
        static_cast<float>(meta.at("pointer_xy").arr.size() > static_cast<size_t>(i)
                               ? meta.at("pointer_xy").arr[i].as_num(0.0)
                               : 0.0);
  }
  for (int i = 0; i < 3; ++i) {
    golden_status_probs[i] =
        static_cast<float>(meta.at("status_probs").arr.size() > static_cast<size_t>(i)
                               ? meta.at("status_probs").arr[i].as_num(0.0)
                               : 0.0);
  }
  if (meta.at("frame_grid").arr.size() == 2) {
    golden_frame_grid = {meta.at("frame_grid").arr[0].as_int(), meta.at("frame_grid").arr[1].as_int()};
  }
  if (meta.at("fovea_grid").arr.size() == 2) {
    golden_fovea_grid = {meta.at("fovea_grid").arr[0].as_int(), meta.at("fovea_grid").arr[1].as_int()};
  }
  if (meta.has("timings_ms")) {
    const JVal& gt = meta.at("timings_ms");
    t_gold_prep = gt.at("prep").as_num(-1.0);
    t_gold_vit_frame = gt.at("vit_frame").as_num(-1.0);
    t_gold_vit_fovea = gt.at("vit_fovea").as_num(-1.0);
    t_gold_language = gt.at("language").as_num(-1.0);
    t_gold_heads = gt.at("heads").as_num(-1.0);
    t_gold_total = gt.at("total").as_num(-1.0);
  }

  // ---- model settings thresholds ----
  double t_complete = 0.6, t_impossible = 0.6;
  {
    const std::string sp = join_path(opt.model_dir, "model_settings.json");
    if (file_exists(sp)) {
      JVal settings;
      std::string serr;
      if (!parse_json_file(sp, settings, &serr)) {
        fail(serr);
        emit();
        return 1;
      }
      const JVal& ss = settings.at("step_status");
      t_complete = ss.has("complete_threshold")
                       ? ss.at("complete_threshold").as_num(0.6)
                       : ss.at("complete").as_num(0.6);
      t_impossible = ss.has("impossible_threshold")
                         ? ss.at("impossible_threshold").as_num(0.6)
                         : ss.at("impossible").as_num(0.6);
    }
  }

  // ---- load model weights / tokenizer ----
  const std::string weights_path = join_path(opt.model_dir, "weights.bin");
  const std::string tokenizer_path = join_path(opt.model_dir, "tokenizer.bin");
  dexter::Weights weights;
  std::string werr;
  if (!weights.load(weights_path, &werr)) {
    fail("weights: " + werr);
    emit();
    return 1;
  }
  dexter::Tokenizer tokenizer;
  if (!tokenizer.load(tokenizer_path, &werr)) {
    fail("tokenizer: " + werr);
    emit();
    return 1;
  }

  // ---- fixture JPEG inputs + RawFire ----
  std::vector<uint8_t> jpg0, jpg1;
  auto read_bytes = [&](const std::string& path, std::vector<uint8_t>& out) -> bool {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
  };
  if (!read_bytes(join_path(dir, "in_0.jpg"), jpg0) ||
      !read_bytes(join_path(dir, "in_1.jpg"), jpg1)) {
    fail("missing in_0.jpg or in_1.jpg in " + dir);
    emit();
    return 1;
  }
  dexter::RawFire fire;
  fire.jpeg_earlier = jpg0;
  fire.jpeg_newest = jpg1;
  fire.task = task;
  fire.instruction_start = static_cast<float>(instruction_start);
  fire.capture_w = capture_w;
  fire.capture_h = capture_h;
  const JVal& st_arr = meta.at("states");
  const JVal& tm_arr = meta.at("times");
  if (st_arr.arr.size() != 60 || st_arr.arr[0].arr.size() != 5 || tm_arr.arr.size() != 60) {
    fail("meta states/times malformed (expected 60x5)");
    emit();
    return 1;
  }
  fire.states.resize(60);
  fire.times.resize(60);
  for (int i = 0; i < 60; ++i) {
    for (int j = 0; j < 5; ++j)
      fire.states[i][j] = static_cast<float>(st_arr.arr[i].arr[j].as_num(0.0));
    fire.times[i] = static_cast<float>(tm_arr.arr[i].as_num(0.0));
  }

  // Golden recommended step status from golden probabilities.
  {
    float gp[3] = {golden_status_probs[0], golden_status_probs[1], golden_status_probs[2]};
    golden_step_status = status_name(decide_status(gp, t_complete, t_impossible));
  }

  // ---- preprocess ----
  dexter::Preprocessed prep;
  Clock::time_point t0 = Clock::now();
  if (!dexter::preprocess_fire(fire, tokenizer, prep, &perr)) {
    fail("preprocess: " + perr);
    emit();
    return 1;
  }
  t_prep = ms_since(t0);

  // ---- load golden arrays ----
  auto load_f = [&](const std::string& name, dexter::npy::Array<float>& a) -> bool {
    std::string e;
    if (!dexter::npy::load_f32(join_path(dir, name + ".npy"), a, &e)) {
      fail(e);
      return false;
    }
    return true;
  };
  auto load_i = [&](const std::string& name, dexter::npy::Array<int32_t>& a) -> bool {
    std::string e;
    if (!dexter::npy::load_i32(join_path(dir, name + ".npy"), a, &e)) {
      fail(e);
      return false;
    }
    return true;
  };
  auto load_u = [&](const std::string& name, dexter::npy::Array<uint8_t>& a) -> bool {
    std::string e;
    if (!dexter::npy::load_u8(join_path(dir, name + ".npy"), a, &e)) {
      fail(e);
      return false;
    }
    return true;
  };

  dexter::npy::Array<int32_t> g_token_ids, g_segment, g_index, g_positions;
  dexter::npy::Array<uint8_t> g_pad, g_att;
  dexter::npy::Array<float> g_image_positions, g_image_sizes, g_fovea_box, g_proj_state;
  dexter::npy::Array<float> g_frame_pixels, g_fovea_pixels, g_vit_frame, g_vit_fovea, g_hidden;
  dexter::npy::Array<float> g_pointer, g_status_probs, g_status_logits, g_gesture_logits, g_actions;
  bool have_layout = true;
  have_layout &= load_i("token_ids", g_token_ids);
  have_layout &= load_i("segment", g_segment);
  have_layout &= load_i("index", g_index);
  have_layout &= load_i("positions", g_positions);
  have_layout &= load_u("pad_masks", g_pad);
  have_layout &= load_u("att_masks", g_att);
  have_layout &= load_f("image_positions", g_image_positions);
  have_layout &= load_f("image_sizes", g_image_sizes);
  have_layout &= load_f("fovea_box", g_fovea_box);
  have_layout &= load_f("projection_state", g_proj_state);
  if (!have_layout) {
    emit();
    return 1;
  }
  if (!load_f("frame_pixels", g_frame_pixels) || !load_f("fovea_pixels", g_fovea_pixels) ||
      !load_f("vit_frame_tokens", g_vit_frame) || !load_f("vit_fovea_tokens", g_vit_fovea) ||
      !load_f("hidden", g_hidden) || !load_f("pointer_xy", g_pointer) ||
      !load_f("status_probs", g_status_probs) || !load_f("status_logits", g_status_logits) ||
      !load_f("gesture_logits", g_gesture_logits) || !load_f("actions", g_actions)) {
    emit();
    return 1;
  }

  // ---- layout comparison ----
  seq_len = prep.seq_len;
  prompt_len = prep.prompt_len;
  frame_grid = {prep.frame_gh, prep.frame_gw};
  fovea_grid = {prep.fovea_gh, prep.fovea_gw};
  grids_ok = (prep.frame_h == prep.frame_gh * 16 && prep.frame_w == prep.frame_gw * 16 &&
              prep.fovea_render == 672 && prep.fovea_gh == 42 && prep.fovea_gw == 42 &&
              (golden_frame_grid.size() != 2 ||
               (prep.frame_gh == golden_frame_grid[0] && prep.frame_gw == golden_frame_grid[1])) &&
              (golden_fovea_grid.size() != 2 ||
               (prep.fovea_gh == golden_fovea_grid[0] && prep.fovea_gw == golden_fovea_grid[1])));
  pad_masks_all_true = g_pad.data.size() == static_cast<size_t>(golden_seq_len) &&
                       std::all_of(g_pad.data.begin(), g_pad.data.end(), [](uint8_t v) { return v != 0; });
  att_masks_all_true = g_att.data.size() == static_cast<size_t>(golden_seq_len) &&
                       std::all_of(g_att.data.begin(), g_att.data.end(), [](uint8_t v) { return v != 0; });

  if (seq_len != golden_seq_len ||
      prep.segment.size() != static_cast<size_t>(seq_len) ||
      prep.index.size() != static_cast<size_t>(seq_len) ||
      prep.positions.size() != static_cast<size_t>(seq_len) * 3 ||
      prep.token_ids.size() != g_token_ids.data.size()) {
    fail("layout size mismatch");
  } else {
    // Preprocessed.token_ids is the compact TEXT token bank (as in MLX
    // PrefixInputs / golden token_ids.npy). TEXT segment slots index into it
    // via index[t]; FRAME/FOVEA/STATE/HEAD slots use their own ordinals.
    std::vector<int32_t> text_ids;
    text_ids.reserve(g_token_ids.data.size());
    for (int t = 0; t < seq_len; ++t)
      if (prep.segment[t] == 0) {
        if (prep.index[t] < 0 || static_cast<size_t>(prep.index[t]) >= prep.token_ids.size()) {
          text_ids.push_back(-1);
        } else {
          text_ids.push_back(prep.token_ids[prep.index[t]]);
        }
      }
    text_token_count = text_ids.size();
    token_prefix_exact = (prompt_len == meta_prompt_len) &&
                         (static_cast<size_t>(meta_prompt_len) <= text_ids.size()) &&
                         (text_ids.size() == g_token_ids.data.size()) &&
                         std::equal(text_ids.begin(), text_ids.end(), g_token_ids.data.begin());
    segment_exact = exact_i32(prep.segment, g_segment.data);
    index_exact = exact_i32(prep.index, g_index.data);
    // Golden positions.npy is stored [3, T] (t,h,w rows); accept [T,3] too.
    positions_exact = false;
    if (g_positions.shape.size() == 2) {
      if (g_positions.shape[0] == 3 && g_positions.shape[1] == golden_seq_len) {
        positions_exact = true;
        for (int t = 0; t < golden_seq_len && positions_exact; ++t)
          for (int a = 0; a < 3; ++a)
            if (prep.positions[static_cast<size_t>(t) * 3 + a] !=
                g_positions.data[static_cast<size_t>(a) * golden_seq_len + t]) {
              positions_exact = false;
              break;
            }
      } else if (g_positions.shape[0] == golden_seq_len && g_positions.shape[1] == 3) {
        positions_exact = std::equal(g_positions.data.begin(), g_positions.data.end(),
                                     prep.positions.begin());
      }
    }
    if (prep.image_positions.size() == g_image_positions.data.size()) {
      image_positions_max =
          max_abs_f32(prep.image_positions.data(), prep.image_positions.size(), g_image_positions.data);
    } else {
      image_positions_max = 1e30;
    }
    if (prep.image_sizes.size() == g_image_sizes.data.size()) {
      image_sizes_max =
          max_abs_f32(prep.image_sizes.data(), prep.image_sizes.size(), g_image_sizes.data);
    } else {
      image_sizes_max = 1e30;
    }
    if (g_fovea_box.data.size() == 4) {
      double m = 0;
      for (int i = 0; i < 4; ++i)
        m = std::max(m, std::fabs(static_cast<double>(prep.fovea_box[i]) - g_fovea_box.data[i]));
      fovea_box_max = m;
    } else {
      fovea_box_max = 1e30;
    }
    if (prep.projection_state.size() == g_proj_state.data.size()) {
      DiffStats pd = diff_f32(prep.projection_state, g_proj_state.data);
      projection_state_max = pd.max_abs;
      projection_state_cosine = pd.cosine;
    } else {
      projection_state_max = 1e30;
    }
    layout_ok = grids_ok && token_prefix_exact && segment_exact && index_exact && positions_exact &&
                image_positions_max <= 1e-5 && image_sizes_max <= 1e-5 &&
                fovea_box_max <= 1e-5 && projection_state_max <= 1e-4 && pad_masks_all_true &&
                att_masks_all_true;
  }

  // ---- pixels comparison ----
  // Golden frame_pixels/fovea_pixels store resized uint8 as float32 (0..255);
  // compare against our normalized [-1,1] tensors using (v/255-0.5)/0.5.
  auto normalize_golden = [](const std::vector<float>& g) {
    std::vector<float> out(g.size());
    for (size_t i = 0; i < g.size(); ++i) out[i] = (g[i] / 255.0f - 0.5f) / 0.5f;
    return out;
  };
  {
    std::vector<float> g_fp_norm = normalize_golden(g_frame_pixels.data);
    std::vector<float> g_vp_norm = normalize_golden(g_fovea_pixels.data);
    if (g_frame_pixels.shape.size() == 4) {
      size_t expect = static_cast<size_t>(g_frame_pixels.shape[0]) *
                      static_cast<size_t>(g_frame_pixels.shape[1]) *
                      static_cast<size_t>(g_frame_pixels.shape[2]) *
                      static_cast<size_t>(g_frame_pixels.shape[3]);
      if (g_frame_pixels.data.size() == expect && prep.frame_pixels.size() == expect &&
          g_frame_pixels.shape[2] == prep.frame_h && g_frame_pixels.shape[3] == prep.frame_w) {
        frame_pix_diff = diff_f32(prep.frame_pixels, g_fp_norm);
      } else {
        frame_pix_diff = diff_f32(prep.frame_pixels, g_fp_norm);
        frame_pix_diff.max_abs = 1e30;
      }
    } else {
      frame_pix_diff.max_abs = 1e30;
    }
    if (g_fovea_pixels.data.size() == prep.fovea_pixels.size() && prep.fovea_pixels.size() ==
        static_cast<size_t>(3 * 672 * 672)) {
      fovea_pix_diff = diff_f32(prep.fovea_pixels, g_vp_norm);
    } else {
      fovea_pix_diff = diff_f32(prep.fovea_pixels, g_vp_norm);
      fovea_pix_diff.max_abs = 1e30;
    }
  }
  pixels_ok = frame_pix_diff.size_match && fovea_pix_diff.size_match &&
              frame_pix_diff.max_abs <= 0.02 && fovea_pix_diff.max_abs <= 0.02;

  // ---- vision ----
  vision_skipped = opt.no_vision || opt.from_golden_vit;
  int frame_tokens = 0, fovea_tokens = 0;
  if (!vision_skipped) {
    dexter::VisionEngine vision;
    std::string verr;
    if (!vision.init(weights_path, &verr)) {
      fail("vision init: " + verr);
      emit();
      return 1;
    }
    Clock::time_point tv = Clock::now();
    if (!vision.encode(prep.frame_patches.data(), prep.frame_gh, prep.frame_gw, out_frame_tokens,
                       &verr)) {
      fail("vision frame encode: " + verr);
      emit();
      return 1;
    }
    t_vision_frame = ms_since(tv);
    tv = Clock::now();
    if (!vision.encode(prep.fovea_patches.data(), prep.fovea_gh, prep.fovea_gw, out_fovea_tokens,
                       &verr)) {
      fail("vision fovea encode: " + verr);
      emit();
      return 1;
    }
    t_vision_fovea = ms_since(tv);
    frame_tokens = static_cast<int>(out_frame_tokens.size() / 1024);
    fovea_tokens = static_cast<int>(out_fovea_tokens.size() / 1024);
    vit_frame_diff = diff_f32(out_frame_tokens, g_vit_frame.data);
    vit_fovea_diff = diff_f32(out_fovea_tokens, g_vit_fovea.data);
  } else {
    out_frame_tokens = g_vit_frame.data;
    out_fovea_tokens = g_vit_fovea.data;
    frame_tokens = static_cast<int>(out_frame_tokens.size() / 1024);
    fovea_tokens = static_cast<int>(out_fovea_tokens.size() / 1024);
  }

  // ---- text backbone + heads ----
  {
    dexter::TextEngine text;
    std::string terr;
    if (!text.init(weights_path, &terr)) {
      fail("text init: " + terr);
      emit();
      return 1;
    }
    dexter::TextInputs in;
    in.seq_len = prep.seq_len;
    in.prompt_len = prep.prompt_len;
    in.token_ids = prep.token_ids.data();
    in.segment = prep.segment.data();
    in.index = prep.index.data();
    in.positions = prep.positions.data();
    in.projection_state = prep.projection_state.data();
    in.vit_frame_tokens = out_frame_tokens.data();
    in.frame_tokens = frame_tokens;
    in.vit_fovea_tokens = out_fovea_tokens.data();
    in.fovea_tokens = fovea_tokens;
    in.image_positions = prep.image_positions.data();
    in.image_sizes = prep.image_sizes.data();
    in.capture_w = static_cast<float>(capture_w);
    in.capture_h = static_cast<float>(capture_h);
    for (int j = 0; j < 5; ++j) in.newest_state_raw[j] = fire.states.back()[j];

    Clock::time_point tt = Clock::now();
    if (!text.run_backbone(in, out_hidden, &terr)) {
      fail("text backbone: " + terr);
      emit();
      return 1;
    }
    t_backbone = ms_since(tt);
    hidden_diff = diff_f32(out_hidden, g_hidden.data);

    dexter::StepResult res;
    tt = Clock::now();
    if (!text.run_heads(in, out_hidden.data(), res, &terr)) {
      fail("text heads: " + terr);
      emit();
      return 1;
    }
    t_heads = ms_since(tt);
    heads_ran = true;

    for (int i = 0; i < 2; ++i) {
      pointer_xy[i] = res.pointer_xy[i];
      pointer_abs_err[i] = std::fabs(static_cast<double>(res.pointer_xy[i]) -
                                     static_cast<double>(g_pointer.data[i]));
      double dim = (i == 0) ? capture_w : capture_h;
      pointer_px_err[i] = pointer_abs_err[i] * dim;
      pointer_px_max = std::max(pointer_px_max, pointer_px_err[i]);
      golden_pointer_xy[i] = g_pointer.data[i];
    }
    for (int i = 0; i < 3; ++i) {
      status_probs[i] = res.status_probs[i];
      out_status_logits[i] = res.status_logits[i];
      golden_status_probs[i] = g_status_probs.data[i];
    }
    status_probs_max = 0.0;
    {
      double dot = 0, aa = 0, bb = 0;
      for (int i = 0; i < 3; ++i) {
        double e = std::fabs(static_cast<double>(res.status_probs[i]) - g_status_probs.data[i]);
        if (std::isnan(e)) e = 1e30;
        status_probs_max = std::max(status_probs_max, e);
        dot += res.status_probs[i] * g_status_probs.data[i];
        aa += res.status_probs[i] * res.status_probs[i];
        bb += g_status_probs.data[i] * g_status_probs.data[i];
      }
      status_probs_cosine = (aa == 0 || bb == 0) ? 0.0 : dot / (std::sqrt(aa) * std::sqrt(bb));
    }
    status_logits_max = 0.0;
    for (int i = 0; i < 3; ++i)
      status_logits_max = std::max(
          status_logits_max,
          std::fabs(static_cast<double>(res.status_logits[i]) - g_status_logits.data[i]));
    gesture_logits_max = 0.0;
    for (int i = 0; i < 7; ++i) {
      out_gesture_logits[i] = res.gesture_logits[i];
      gesture_logits_max = std::max(
          gesture_logits_max,
          std::fabs(static_cast<double>(res.gesture_logits[i]) - g_gesture_logits.data[i]));
    }
    gesture = res.gesture;
    gesture_ok = (gesture == golden_gesture) && heads_ran;

    step_status = status_name(decide_status(res.status_probs, t_complete, t_impossible));
    step_status_ok = (step_status == golden_step_status);

    actions_max = 0.0;
    actions_xy_px_max = 0.0;
    actions_buttons_max = 0.0;
    if (g_actions.data.size() == 20) {
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 5; ++c) {
          double v = res.actions[r][c];
          out_actions[r * 5 + c] = static_cast<float>(v);
          double gv = g_actions.data[r * 5 + c];
          double e = std::fabs(v - gv);
          if (std::isnan(e)) e = 1e30;
          actions_max = std::max(actions_max, e);
          if (c < 2) {
            double dim = (c == 0) ? capture_w : capture_h;
            actions_xy_px_max = std::max(actions_xy_px_max, e * dim);
          } else {
            actions_buttons_max = std::max(actions_buttons_max, e);
          }
        }
      }
    } else {
      actions_max = 1e30;
    }
    pointer_ok = pointer_px_max <= 2.0;
    actions_ok = actions_max <= 0.05;
  }

  t_total = t_prep + t_vision_frame + t_vision_fovea + t_backbone + t_heads;
  (void)t_all;
  dump_outputs();
  emit();

  bool ok = error.empty() && layout_ok && pixels_ok && gesture_ok && step_status_ok && pointer_ok &&
            actions_ok;
  if (opt.report_only) return 0;
  return ok ? 0 : 1;
}
