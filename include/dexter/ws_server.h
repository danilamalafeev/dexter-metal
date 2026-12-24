#pragma once
#include <memory>
#include <string>

#include "dexter/api.h"

namespace dexter {

struct PlayNumbers {
  double button_threshold = 0.5;
  double cursor_deadzone = 0.0;
  double scroll_threshold = 0.05;
  double scroll_gain = 1.0;
};

struct StepThresholds {
  double complete_threshold = 0.6;
  double impossible_threshold = 0.6;
};

struct ModelSettings {
  std::string name;
  PlayNumbers play;
  std::string combine_name;
  StepThresholds step_status;
};

bool load_model_settings(const std::string& path, ModelSettings& out, std::string* err);

// Abstraction over the Metal engine so the WS/session protocol is testable
// without GPU code (--fake-model / fake_engine_stub.cpp).
class ModelRunner {
 public:
  virtual ~ModelRunner() = default;
  // Runs preprocessing + engines on a Fire. Returns false and fills err on
  // failure; the server closes 1011 "the model call failed: <err>".
  virtual bool run(const RawFire& fire, StepResult& result, std::string* err) = 0;

  virtual int control_hz() const { return 30; }
  virtual int chunk_size() const { return 4; }
  virtual int history_stride() const { return 1; }
  virtual int action_offset() const { return 2; }
  virtual int action_dim() const { return 5; }
  virtual int input_frame_stride_ms() const { return 200; }
  virtual int click_hold_ms() const { return 50; }
  virtual int n_history_cursor_states() const { return 60; }
};

struct ServerOptions {
  std::string host = "127.0.0.1";
  int port = 8765;
  bool keep_running = false;
  double idle_stop_min = 15.0;
  bool has_key = false;
  std::string key;
  ModelSettings settings;
  double ping_interval_s = 20.0;
};

// Single-client HTTP/1.1 + RFC6455 WebSocket server implementing the dexter
// protocol v106 session state machine. run() blocks until idle timeout or a
// stop signal; returns true on orderly shutdown.
class WsServer {
 public:
  WsServer(const ServerOptions& options, ModelRunner* runner);
  ~WsServer();
  WsServer(const WsServer&) = delete;
  WsServer& operator=(const WsServer&) = delete;

  bool run(std::string* err);
  void request_stop(const std::string& reason);

 private:
  struct Impl;
  Impl* impl_;
};

void install_stop_signals();
bool stop_signal_requested();

std::unique_ptr<ModelRunner> make_fake_runner();

}  // namespace dexter
