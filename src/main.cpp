#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "dexter/api.h"
#include "dexter/text_engine.h"
#include "dexter/tokenizer.h"
#include "dexter/vision_engine.h"
#include "dexter/ws_server.h"

namespace dexter {
class RealModelRunner : public ModelRunner {
 public:
  bool init(const std::string& weights_dir, std::string* err) {
    if (!tokenizer_.load(weights_dir + "/tokenizer.bin", err)) return false;
    const std::string weights_bin = weights_dir + "/weights.bin";
    if (!vision_.init(weights_bin, err)) return false;
    if (!text_.init(weights_bin, err)) return false;
    return true;
  }

  bool run(const RawFire& fire, StepResult& result, std::string* err) override {
    Preprocessed pre;
    if (!preprocess_fire(fire, tokenizer_, pre, err)) return false;
    std::vector<float> frame_tokens;
    if (!vision_.encode(pre.frame_patches.data(), pre.frame_gh, pre.frame_gw, frame_tokens, err))
      return false;
    std::vector<float> fovea_tokens;
    if (!vision_.encode(pre.fovea_patches.data(), pre.fovea_gh, pre.fovea_gw, fovea_tokens, err))
      return false;

    TextInputs ti;
    ti.seq_len = pre.seq_len;
    ti.prompt_len = pre.prompt_len;
    ti.token_ids = pre.token_ids.data();
    ti.segment = pre.segment.data();
    ti.index = pre.index.data();
    ti.positions = pre.positions.data();
    ti.projection_state = pre.projection_state.data();
    ti.vit_frame_tokens = frame_tokens.data();
    ti.frame_tokens = (pre.frame_gh / 2) * (pre.frame_gw / 2);
    ti.vit_fovea_tokens = fovea_tokens.data();
    ti.fovea_tokens = (pre.fovea_gh / 2) * (pre.fovea_gw / 2);
    ti.image_positions = pre.image_positions.data();
    ti.image_sizes = pre.image_sizes.data();
    ti.capture_w = static_cast<float>(pre.capture_w);
    ti.capture_h = static_cast<float>(pre.capture_h);
    if (fire.states.empty()) {
      for (int i = 0; i < 5; ++i) ti.newest_state_raw[i] = 0.0f;
    } else {
      for (int i = 0; i < 5; ++i) ti.newest_state_raw[i] = fire.states.back()[i];
    }
    if (!text_.run(ti, result, err)) return false;
    result.ms_prep = pre.prep_ms;
    return true;
  }

 private:
  Tokenizer tokenizer_;
  VisionEngine vision_;
  TextEngine text_;
};
}  // namespace dexter

namespace {

void usage() {
  std::fprintf(stderr,
               "usage: dexter-server [--host HOST] [--port PORT] "
               "[--weights-dir DIR] [--settings FILE] [--keep-running] "
               "[--idle-stop-min MIN] [--key KEY] [--fake-model]\n");
}

bool parse_double(const std::string& s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  double v = std::strtod(s.c_str(), &end);
  if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace dexter;
  std::string host = "127.0.0.1";
  int port = 8765;
  std::string weights_dir = "models/dexter-1-0.8b";
  std::string settings_path;
  bool keep_running = false;
  bool have_idle = false;
  double idle_min = 15.0;
  bool have_key_arg = false;
  std::string key;
  bool fake_model = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need_value = [&](const char* opt) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s requires a value\n", opt);
        usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else if (a == "--host") {
      host = need_value("--host");
    } else if (a == "--port") {
      std::string v = need_value("--port");
      double d = 0;
      if (!parse_double(v, d) || d < 1 || d > 65535 || d != static_cast<int>(d)) {
        std::fprintf(stderr, "invalid --port %s\n", v.c_str());
        return 2;
      }
      port = static_cast<int>(d);
    } else if (a == "--weights-dir") {
      weights_dir = need_value("--weights-dir");
    } else if (a == "--settings") {
      settings_path = need_value("--settings");
    } else if (a == "--keep-running") {
      keep_running = true;
    } else if (a == "--idle-stop-min") {
      std::string v = need_value("--idle-stop-min");
      if (!parse_double(v, idle_min) || idle_min <= 0 || idle_min > 1e-6 * 1e18) {
        std::fprintf(stderr, "invalid --idle-stop-min %s\n", v.c_str());
        return 2;
      }
      have_idle = true;
    } else if (a == "--key") {
      key = need_value("--key");
      have_key_arg = true;
    } else if (a == "--fake-model") {
      fake_model = true;
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      usage();
      return 2;
    }
  }
  if (keep_running && have_idle) {
    std::fprintf(stderr, "Use --idle-stop-min or --keep-running, not both.\n");
    return 2;
  }
  if (have_key_arg && key.empty()) {
    std::fprintf(stderr, "the key must be None or a non-empty string\n");
    return 2;
  }
  bool has_key = have_key_arg;
  if (!have_key_arg) {
    const char* env_key = std::getenv("DEXTER_SERVER_KEY");
    if (env_key != nullptr) {
      if (*env_key == '\0') {
        std::fprintf(stderr,
                     "DEXTER_SERVER_KEY is empty. Unset it to serve without a key.\n");
        return 2;
      }
      has_key = true;
      key = env_key;
    }
  }
  if (settings_path.empty()) {
    const char* env_settings = std::getenv("DEXTER_MODEL_SETTINGS");
    if (env_settings != nullptr && *env_settings != '\0') settings_path = env_settings;
  }
  if (settings_path.empty()) settings_path = weights_dir + "/model_settings.json";

  ModelSettings settings;
  std::string err;
  if (!load_model_settings(settings_path, settings, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "model settings from %s: %s\n", settings_path.c_str(),
               settings.name.c_str());

  std::unique_ptr<ModelRunner> runner;
  if (fake_model) {
    runner = make_fake_runner();
  } else {
    auto real = std::make_unique<RealModelRunner>();
    if (!real->init(weights_dir, &err)) {
      std::fprintf(stderr, "cannot load the model from %s: %s\n", weights_dir.c_str(),
                   err.c_str());
      return 1;
    }
    runner = std::move(real);
  }

  ServerOptions opts;
  opts.host = host;
  opts.port = port;
  opts.keep_running = keep_running;
  opts.idle_stop_min = idle_min;
  opts.has_key = has_key;
  opts.key = key;
  opts.settings = settings;

  WsServer server(opts, runner.get());
  if (!server.run(&err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  return 0;
}
