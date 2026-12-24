#include "dexter/ws_server.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dexter/json.h"
#include "dexter/jpeg_decode.h"
#include "dexter/layout.h"
#include "dexter/msgpack.h"

namespace dexter {
namespace {

constexpr int kProtocolVersion = 106;
constexpr int kRefusedCode = 4400;
constexpr int kModelFailedCode = 1011;
constexpr int kWrongKeyCode = 4401;
constexpr int kNotFoundCode = 4404;
constexpr int kSessionOverCode = 4410;
constexpr int kBusyCode = 1008;
constexpr size_t kMaxMessageBytes = 16u * 1024u * 1024u;
constexpr size_t kMaxCloseReasonBytes = 123;
constexpr double kCloseTimeoutS = 2.0;
constexpr double kTimeEpsS = 0.001;
constexpr const char* kStoppingReason = "the server is stopping";
constexpr const char* kProbeInstruction = "Move the cursor to the center of the screen.";

volatile sig_atomic_t g_stop_signal = 0;
void stop_signal_handler(int) { g_stop_signal = 1; }

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::string format_g(double v) {
  char buf[64];
  // Python's :g is close to printf %g.
  std::snprintf(buf, sizeof(buf), "%.6g", v);
  return buf;
}

std::string repr_str(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "\\'";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out.push_back(c);
  }
  out += "'";
  return out;
}

std::string optional_session_repr(const std::string& sid) {
  return sid.empty() ? "None" : repr_str(sid);
}

std::string truncate_utf8(std::string s, size_t max_bytes) {
  if (s.size() <= max_bytes) return s;
  size_t cut = max_bytes;
  // Back off to a UTF-8 character boundary.
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
  // Also make sure the byte before cut is not an incomplete lead sequence.
  s.resize(cut);
  return s;
}

std::string lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::string trim_ws_ascii(const std::string& s) {
  auto is_ws = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
  };
  size_t a = 0, b = s.size();
  while (a < b && is_ws(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && is_ws(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::vector<std::string> split_comma_tokens(const std::string& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    size_t pos = s.find(',', start);
    std::string tok = pos == std::string::npos ? s.substr(start) : s.substr(start, pos - start);
    out.push_back(lower_ascii(trim_ws_ascii(tok)));
    if (pos == std::string::npos) break;
    start = pos + 1;
  }
  return out;
}

// ---------------------------------------------------------------------------
// SHA-1 + base64 for the WebSocket handshake
// ---------------------------------------------------------------------------
uint32_t rol32(uint32_t v, int bits) { return (v << bits) | (v >> (32 - bits)); }

std::array<uint8_t, 20> sha1(const std::string& data) {
  uint32_t h0 = 0x67452301, h1 = 0xEFCDAB89, h2 = 0x98BADCFE, h3 = 0x10325476,
           h4 = 0xC3D2E1F0;
  std::vector<uint8_t> msg(data.begin(), data.end());
  uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8;
  msg.push_back(0x80);
  while (msg.size() % 64 != 56) msg.push_back(0);
  for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFF));
  for (size_t chunk = 0; chunk < msg.size(); chunk += 64) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(msg[chunk + 4 * i]) << 24) |
             (static_cast<uint32_t>(msg[chunk + 4 * i + 1]) << 16) |
             (static_cast<uint32_t>(msg[chunk + 4 * i + 2]) << 8) |
             static_cast<uint32_t>(msg[chunk + 4 * i + 3]);
    }
    for (int i = 16; i < 80; ++i) w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
    for (int i = 0; i < 80; ++i) {
      uint32_t f, k;
      if (i < 20) {
        f = (b & c) | ((~b) & d);
        k = 0x5A827999;
      } else if (i < 40) {
        f = b ^ c ^ d;
        k = 0x6ED9EBA1;
      } else if (i < 60) {
        f = (b & c) | (b & d) | (c & d);
        k = 0x8F1BBCDC;
      } else {
        f = b ^ c ^ d;
        k = 0xCA62C1D6;
      }
      uint32_t temp = rol32(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = rol32(b, 30);
      b = a;
      a = temp;
    }
    h0 += a;
    h1 += b;
    h2 += c;
    h3 += d;
    h4 += e;
  }
  std::array<uint8_t, 20> out{};
  uint32_t hs[5] = {h0, h1, h2, h3, h4};
  for (int i = 0; i < 5; ++i) {
    out[4 * i] = static_cast<uint8_t>(hs[i] >> 24);
    out[4 * i + 1] = static_cast<uint8_t>(hs[i] >> 16);
    out[4 * i + 2] = static_cast<uint8_t>(hs[i] >> 8);
    out[4 * i + 3] = static_cast<uint8_t>(hs[i]);
  }
  return out;
}

std::string base64_encode(const uint8_t* data, size_t len) {
  static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
    if (i + 2 < len) v |= data[i + 2];
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back(i + 1 < len ? tbl[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < len ? tbl[v & 63] : '=');
  }
  return out;
}

bool constant_time_equal(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  uint8_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  }
  return diff == 0;
}

// ---------------------------------------------------------------------------
// Exceptions
// ---------------------------------------------------------------------------
struct BadMessage : std::runtime_error {
  explicit BadMessage(const std::string& m) : std::runtime_error(m) {}
};
struct Refused : std::runtime_error {
  explicit Refused(const std::string& m) : std::runtime_error(m) {}
};
struct ModelFailed : std::runtime_error {
  explicit ModelFailed(const std::string& m) : std::runtime_error(m) {}
};

// ---------------------------------------------------------------------------
// Model settings loader (strict JSON validation matching dexter_server)
// ---------------------------------------------------------------------------
bool json_get_number(const JsonValue& obj, const std::string& key, double& out,
                     std::string* err) {
  const JsonValue* v = obj.find(key);
  if (!v) {
    if (err) *err = "missing field '" + key + "'";
    return false;
  }
  if (!v->is_number() || !std::isfinite(v->number)) {
    if (err) *err = "field '" + key + "' must be a finite number";
    return false;
  }
  out = v->number;
  return true;
}

}  // namespace

bool load_model_settings(const std::string& path, ModelSettings& out, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = "cannot read the model settings " + path + ": " + msg;
    return false;
  };
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail("file not found");
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  JsonValue root;
  std::string perr;
  if (!parse_json(text, root, &perr)) return fail(perr);
  if (!root.is_object()) return fail("expected a JSON object");
  std::set<std::string> keys;
  for (const auto& kv : root.object) keys.insert(kv.first);
  const std::set<std::string> expected = {"name", "play", "combine", "step_status"};
  if (keys != expected || root.object.size() != expected.size()) {
    return fail("the keys must be name, play, combine, step_status");
  }
  const JsonValue* name = root.find("name");
  if (!name || !name->is_string() || trim_ws_ascii(name->string).empty()) {
    return fail("name must be a non-blank string");
  }
  out.name = name->string;
  const JsonValue* play = root.find("play");
  if (!play || !play->is_object()) return fail("expected a map holding 'play'");
  if (!json_get_number(*play, "button_threshold", out.play.button_threshold, &perr) ||
      !json_get_number(*play, "cursor_deadzone", out.play.cursor_deadzone, &perr) ||
      !json_get_number(*play, "scroll_threshold", out.play.scroll_threshold, &perr) ||
      !json_get_number(*play, "scroll_gain", out.play.scroll_gain, &perr)) {
    return fail(perr);
  }
  const JsonValue* combine = root.find("combine");
  if (!combine || !combine->is_object()) return fail("expected a map holding 'combine'");
  const JsonValue* cname = combine->find("name");
  if (!cname || !cname->is_string()) return fail("missing field 'name'");
  out.combine_name = cname->string;
  if (out.combine_name != "play_to_end") {
    return fail("the server serves a step model, which plays to end, the settings say " +
                out.combine_name);
  }
  const JsonValue* numbers = combine->find("numbers");
  if (!numbers || !numbers->is_object()) return fail("expected a map holding 'numbers'");
  for (const auto& kv : numbers->object) {
    if (!kv.second.is_number() || !std::isfinite(kv.second.number)) {
      return fail("combine numbers must be finite numbers");
    }
  }
  const JsonValue* status = root.find("step_status");
  if (!status || !status->is_object()) return fail("expected a map holding 'step_status'");
  std::set<std::string> skeys;
  for (const auto& kv : status->object) skeys.insert(kv.first);
  const std::set<std::string> sexpected = {"complete_threshold", "impossible_threshold"};
  if (skeys != sexpected || status->object.size() != sexpected.size()) {
    return fail("step_status must have the keys complete_threshold, impossible_threshold");
  }
  if (!json_get_number(*status, "complete_threshold", out.step_status.complete_threshold, &perr) ||
      !json_get_number(*status, "impossible_threshold", out.step_status.impossible_threshold,
                       &perr)) {
    return fail(perr);
  }
  if (!(out.step_status.complete_threshold > 0.0 && out.step_status.complete_threshold <= 1.0) ||
      !(out.step_status.impossible_threshold > 0.0 &&
        out.step_status.impossible_threshold <= 1.0)) {
    return fail("step_status thresholds must be probabilities in (0, 1]");
  }
  return true;
}

void install_stop_signals() {
  g_stop_signal = 0;
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = stop_signal_handler;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);
}

bool stop_signal_requested() { return g_stop_signal != 0; }

namespace {

// ---------------------------------------------------------------------------
// Protocol message decoding / validation
// ---------------------------------------------------------------------------
enum class MsgType {
  Config,
  ServerConfig,
  View,
  ViewSet,
  ViewRefused,
  Warmup,
  WarmupDone,
  SessionBegin,
  SessionReady,
  SessionEnd,
  SessionEnded,
  Instruction,
  Obs,
  ObsAck,
  Actions,
  Keepalive,
  Unknown
};

struct RectP {
  int x = 0, y = 0, w = 0, h = 0;
};

struct ParsedMessage {
  MsgType type = MsgType::Unknown;
  // config
  std::string package_version;
  std::string platform;
  std::vector<std::string> features;
  // view
  RectP display;
  RectP wanted;
  // session/instruction
  std::string session_id;
  std::string text;
  int64_t frame_id = 0;
  // warmup/obs
  bool has_jpeg = false;
  std::vector<uint8_t> jpeg;
  // obs
  std::array<double, 5> state{};
  double t = 0.0;
  bool request = false;
};

const char* msg_type_name(MsgType t) {
  switch (t) {
    case MsgType::Config: return "ConfigMessage";
    case MsgType::ServerConfig: return "ServerConfigMessage";
    case MsgType::View: return "ViewMessage";
    case MsgType::ViewSet: return "ViewSetMessage";
    case MsgType::ViewRefused: return "ViewRefusedMessage";
    case MsgType::Warmup: return "WarmupMessage";
    case MsgType::WarmupDone: return "SignalMessage";
    case MsgType::SessionBegin: return "SessionMessage";
    case MsgType::SessionReady: return "SessionMessage";
    case MsgType::SessionEnd: return "SessionMessage";
    case MsgType::SessionEnded: return "SessionMessage";
    case MsgType::Instruction: return "InstructionMessage";
    case MsgType::Obs: return "ObsMessage";
    case MsgType::ObsAck: return "ObsAckMessage";
    case MsgType::Actions: return "ActionsMessage";
    case MsgType::Keepalive: return "SignalMessage";
    default: return "Unknown";
  }
}

int64_t read_int64_value(const msgpack::Value& v, const std::string& field) {
  if (v.type == msgpack::Value::Type::Int) return v.i;
  if (v.type == msgpack::Value::Type::Uint) {
    if (v.u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      throw std::runtime_error("field '" + field + "' is out of int64 range");
    }
    return static_cast<int64_t>(v.u);
  }
  throw std::runtime_error("field '" + field + "' must be int");
}

const msgpack::Value& read_field(const msgpack::Value& raw, const std::string& name,
                                 msgpack::Value::Type type, const char* type_name) {
  if (raw.type != msgpack::Value::Type::Map) {
    throw std::runtime_error("missing field '" + name + "'");
  }
  const msgpack::Value* v = raw.find(name);
  if (!v) throw std::runtime_error("missing field '" + name + "'");
  if (v->type != type) {
    throw std::runtime_error("field '" + name + "' must be " + type_name);
  }
  return *v;
}

std::string read_str(const msgpack::Value& raw, const std::string& name) {
  return read_field(raw, name, msgpack::Value::Type::Str, "str").s;
}

int64_t read_int(const msgpack::Value& raw, const std::string& name) {
  const msgpack::Value* v = nullptr;
  if (raw.type != msgpack::Value::Type::Map) throw std::runtime_error("missing field '" + name + "'");
  v = raw.find(name);
  if (!v) throw std::runtime_error("missing field '" + name + "'");
  if (v->type != msgpack::Value::Type::Int && v->type != msgpack::Value::Type::Uint) {
    throw std::runtime_error("field '" + name + "' must be int");
  }
  return read_int64_value(*v, name);
}

double read_float(const msgpack::Value& raw, const std::string& name) {
  if (raw.type != msgpack::Value::Type::Map) throw std::runtime_error("missing field '" + name + "'");
  const msgpack::Value* v = raw.find(name);
  if (!v) throw std::runtime_error("missing field '" + name + "'");
  double out = 0.0;
  if (v->type == msgpack::Value::Type::Float) {
    out = v->f;
  } else if (v->type == msgpack::Value::Type::Int) {
    out = static_cast<double>(v->i);
  } else if (v->type == msgpack::Value::Type::Uint) {
    out = static_cast<double>(v->u);
  } else {
    throw std::runtime_error("field '" + name + "' must be a finite number");
  }
  if (!std::isfinite(out)) {
    throw std::runtime_error("field '" + name + "' must be a finite number");
  }
  return out;
}

bool read_bool(const msgpack::Value& raw, const std::string& name) {
  const msgpack::Value& v = read_field(raw, name, msgpack::Value::Type::Bool, "bool");
  return v.b;
}

const msgpack::Value& read_bytes_field(const msgpack::Value& raw, const std::string& name) {
  return read_field(raw, name, msgpack::Value::Type::Bin, "bytes");
}

std::string validate_session_id(const std::string& sid) {
  if (sid.empty() || sid.size() > 64) throw std::runtime_error("bad session id " + repr_str(sid));
  for (unsigned char c : sid) {
    bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '-';
    if (!ok) throw std::runtime_error("bad session id " + repr_str(sid));
  }
  return sid;
}

std::string read_session_id(const msgpack::Value& raw) {
  return validate_session_id(read_str(raw, "session_id"));
}

RectP read_rect_value(const msgpack::Value& raw) {
  if (raw.type != msgpack::Value::Type::Map) {
    throw std::runtime_error("expected a map holding rect");
  }
  RectP r;
  r.x = static_cast<int>(read_int(raw, "x"));
  r.y = static_cast<int>(read_int(raw, "y"));
  r.w = static_cast<int>(read_int(raw, "w"));
  r.h = static_cast<int>(read_int(raw, "h"));
  if (r.w < 1 || r.h < 1) {
    throw std::runtime_error("a rect needs a positive size, got Rect(x=" + std::to_string(r.x) +
                             ", y=" + std::to_string(r.y) + ", w=" + std::to_string(r.w) +
                             ", h=" + std::to_string(r.h) + ")");
  }
  return r;
}

RectP read_rect_field(const msgpack::Value& raw, const std::string& name) {
  if (raw.type != msgpack::Value::Type::Map) throw std::runtime_error("missing field '" + name + "'");
  const msgpack::Value* v = raw.find(name);
  if (!v) throw std::runtime_error("missing field '" + name + "'");
  return read_rect_value(*v);
}

void read_features(const msgpack::Value& raw, std::vector<std::string>& out) {
  if (raw.type != msgpack::Value::Type::Map) throw std::runtime_error("missing field 'features'");
  const msgpack::Value* v = raw.find("features");
  if (!v) throw std::runtime_error("missing field 'features'");
  if (v->type != msgpack::Value::Type::Array) {
    throw std::runtime_error("field 'features' must be list");
  }
  std::set<std::string> seen;
  out.clear();
  for (const auto& item : v->arr) {
    if (item.type != msgpack::Value::Type::Str) {
      throw std::runtime_error("field 'features' must be list");
    }
    const std::string& f = item.s;
    if (f != "play_settings" && f != "step_mode" && f != "debug_data") {
      throw std::runtime_error("unknown feature " + repr_str(f) + " in field 'features'");
    }
    if (!seen.insert(f).second) {
      throw std::runtime_error("field 'features' names a feature twice");
    }
    out.push_back(f);
  }
}

MsgType parse_message_type(const std::string& t) {
  static const std::map<std::string, MsgType> table = {
      {"config", MsgType::Config},
      {"server_config", MsgType::ServerConfig},
      {"view", MsgType::View},
      {"view_set", MsgType::ViewSet},
      {"view_refused", MsgType::ViewRefused},
      {"warmup", MsgType::Warmup},
      {"warmup_done", MsgType::WarmupDone},
      {"session_begin", MsgType::SessionBegin},
      {"session_ready", MsgType::SessionReady},
      {"session_end", MsgType::SessionEnd},
      {"session_ended", MsgType::SessionEnded},
      {"instruction", MsgType::Instruction},
      {"obs", MsgType::Obs},
      {"obs_ack", MsgType::ObsAck},
      {"actions", MsgType::Actions},
      {"keepalive", MsgType::Keepalive},
  };
  auto it = table.find(t);
  if (it == table.end()) {
    throw std::runtime_error("unknown message type " + repr_str(t));
  }
  return it->second;
}

ParsedMessage decode_message(const msgpack::Value& raw) {
  if (raw.type != msgpack::Value::Type::Map) {
    throw std::runtime_error("a message must be a map");
  }
  const msgpack::Value* type_v = raw.find("type");
  if (!type_v || type_v->type != msgpack::Value::Type::Str) {
    throw std::runtime_error("unknown message type None");
  }
  ParsedMessage m;
  m.type = parse_message_type(type_v->s);
  switch (m.type) {
    case MsgType::Config: {
      int64_t version = read_int(raw, "protocol_version");
      if (version != kProtocolVersion) {
        throw std::runtime_error("protocol version " + std::to_string(version) +
                                 " is not one of 106");
      }
      m.package_version = read_str(raw, "package_version");
      m.platform = read_str(raw, "platform");
      read_features(raw, m.features);
      break;
    }
    case MsgType::View: {
      m.display = read_rect_field(raw, "display");
      m.wanted = read_rect_field(raw, "wanted");
      break;
    }
    case MsgType::Warmup: {
      const msgpack::Value& f = read_bytes_field(raw, "frame");
      m.has_jpeg = true;
      m.jpeg = f.bin;
      break;
    }
    case MsgType::SessionBegin:
    case MsgType::SessionEnd:
    case MsgType::SessionReady:
    case MsgType::SessionEnded:
      m.session_id = read_session_id(raw);
      break;
    case MsgType::Keepalive:
    case MsgType::WarmupDone:
      // SignalMessage ignores payload fields.
      break;
    case MsgType::Instruction: {
      m.session_id = read_session_id(raw);
      m.text = read_str(raw, "text");
      if (trim_ws_ascii(m.text).empty()) {
        throw std::runtime_error("the instruction is blank");
      }
      m.frame_id = read_int(raw, "frame_id");
      break;
    }
    case MsgType::Obs: {
      m.session_id = read_session_id(raw);
      const msgpack::Value* fv = raw.find("frame");
      if (fv && fv->type != msgpack::Value::Type::Nil) {
        if (fv->type != msgpack::Value::Type::Bin) {
          throw std::runtime_error("obs frame must be JPEG bytes or nil");
        }
        m.has_jpeg = true;
        m.jpeg = fv->bin;
      }
      const msgpack::Value& st = read_field(raw, "state", msgpack::Value::Type::Array, "list");
      if (st.arr.size() != 5) {
        throw std::runtime_error("state must have 5 values, got " +
                                 std::to_string(st.arr.size()));
      }
      for (int i = 0; i < 5; ++i) {
        msgpack::Value wrap = msgpack::Value::map_of({{"value", st.arr[i]}});
        m.state[i] = read_float(wrap, "value");
      }
      m.frame_id = read_int(raw, "frame_id");
      m.t = read_float(raw, "t");
      m.request = read_bool(raw, "request");
      break;
    }
    case MsgType::ServerConfig:
    case MsgType::ViewSet:
    case MsgType::ViewRefused:
    case MsgType::ObsAck:
    case MsgType::Actions:
      // Valid message types that the client is not allowed to send; schema
      // validation is not required because dispatch always refuses them.
      break;
    default:
      break;
  }
  return m;
}

// ---------------------------------------------------------------------------
// Message encoders (ordered maps matching Python dict insertion order)
// ---------------------------------------------------------------------------
msgpack::Value rect_to_map(const RectP& r) {
  return msgpack::Value::map_of({
      {"x", msgpack::Value::integer(r.x)},
      {"y", msgpack::Value::integer(r.y)},
      {"w", msgpack::Value::integer(r.w)},
      {"h", msgpack::Value::integer(r.h)},
  });
}

msgpack::Value make_server_config(const ModelSettings& s) {
  msgpack::Value schedule = msgpack::Value::map_of({
      {"request_stride", msgpack::Value::integer(4)},
      {"images_per_request", msgpack::Value::integer(1)},
      {"image_stride", msgpack::Value::integer(1)},
      {"image_on_every_capture", msgpack::Value::boolean(true)},
  });
  msgpack::Value play = msgpack::Value::map_of({
      {"button_threshold", msgpack::Value::floating(s.play.button_threshold)},
      {"cursor_deadzone", msgpack::Value::floating(s.play.cursor_deadzone)},
      {"scroll_threshold", msgpack::Value::floating(s.play.scroll_threshold)},
      {"scroll_gain", msgpack::Value::floating(s.play.scroll_gain)},
  });
  msgpack::Value combine = msgpack::Value::map_of({
      {"name", msgpack::Value::string("play_steps")},
      {"numbers", msgpack::Value::map_of({})},
  });
  return msgpack::Value::map_of({
      {"type", msgpack::Value::string("server_config")},
      {"protocol_version", msgpack::Value::integer(kProtocolVersion)},
      {"control_hz", msgpack::Value::integer(30)},
      {"image_schedule", schedule},
      {"play", play},
      {"combine", combine},
      {"model", msgpack::Value::string(s.name)},
      {"allowed_features", msgpack::Value::array({})},
  });
}

msgpack::Value make_view_set(const RectP& capture) {
  return msgpack::Value::map_of({
      {"type", msgpack::Value::string("view_set")},
      {"capture", rect_to_map(capture)},
  });
}

msgpack::Value make_view_refused(const std::string& reason) {
  return msgpack::Value::map_of({
      {"type", msgpack::Value::string("view_refused")},
      {"reason", msgpack::Value::string(reason)},
  });
}

msgpack::Value make_signal(const char* type) {
  return msgpack::Value::map_of({{"type", msgpack::Value::string(type)}});
}

msgpack::Value make_session_msg(const char* type, const std::string& sid) {
  return msgpack::Value::map_of({
      {"type", msgpack::Value::string(type)},
      {"session_id", msgpack::Value::string(sid)},
  });
}

msgpack::Value make_obs_ack(const std::string& sid, int64_t frame_id) {
  return msgpack::Value::map_of({
      {"type", msgpack::Value::string("obs_ack")},
      {"session_id", msgpack::Value::string(sid)},
      {"frame_id", msgpack::Value::integer(frame_id)},
  });
}

msgpack::Value make_actions(const std::string& sid, const StepResult& res, int64_t read_frame_id,
                            int action_offset, double inference_ms, const std::string& status) {
  msgpack::Value rows = msgpack::Value::array({});
  rows.type = msgpack::Value::Type::Array;
  rows.arr.reserve(4);
  for (int r = 0; r < 4; ++r) {
    msgpack::Value row = msgpack::Value::array({});
    row.arr.reserve(5);
    for (int c = 0; c < 5; ++c) {
      row.arr.push_back(msgpack::Value::floating(static_cast<double>(res.actions[r][c])));
    }
    rows.arr.push_back(std::move(row));
  }
  return msgpack::Value::map_of({
      {"type", msgpack::Value::string("actions")},
      {"session_id", msgpack::Value::string(sid)},
      {"rows", std::move(rows)},
      {"first_frame_id", msgpack::Value::integer(read_frame_id + action_offset)},
      {"read_frame_id", msgpack::Value::integer(read_frame_id)},
      {"inference_ms", msgpack::Value::floating(inference_ms)},
      {"step_status", msgpack::Value::string(status)},
  });
}

std::string decide_step_status(const StepResult& res, const StepThresholds& th) {
  double complete = res.status_probs[1];
  double impossible = res.status_probs[2];
  bool crosses_complete = complete >= th.complete_threshold;
  bool crosses_impossible = impossible >= th.impossible_threshold;
  if (crosses_complete && (!crosses_impossible || complete >= impossible)) return "complete";
  if (crosses_impossible) return "impossible";
  return "none";
}

// ---------------------------------------------------------------------------
// format_task_prompt (dexter_model.episode)
// ---------------------------------------------------------------------------
std::pair<std::optional<std::string>, std::string> split_baked_device(const std::string& task) {
  const std::string prefix = "Device: ";
  if (task.compare(0, prefix.size(), prefix) != 0) return {std::nullopt, task};
  size_t i = prefix.size();
  while (i < task.size()) {
    unsigned char c = static_cast<unsigned char>(task[i]);
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') break;
    ++i;
  }
  // Regex Device: (\S+)\. : the non-whitespace run must end with '.' and the
  // delimiter is ". " (literal space).
  if (i < task.size() && task[i] == ' ' && i > prefix.size() && task[i - 1] == '.' &&
      i - 1 > prefix.size()) {
    std::string baked = task.substr(prefix.size(), i - 1 - prefix.size());
    // \S+ cannot contain whitespace; we stopped at first whitespace so ok.
    return {baked, task.substr(i + 1)};
  }
  return {std::nullopt, task};
}

std::string format_task_prompt(const std::string& task, const std::optional<std::string>& device,
                               int width, int height) {
  auto [baked, instruction] = split_baked_device(task);
  std::optional<std::string> dev = device.has_value() ? device : baked;
  std::string prefix;
  if (dev.has_value()) prefix = "Device: " + *dev + ". ";
  return prefix + "Screen: " + std::to_string(width) + "x" + std::to_string(height) +
         ". Task: " + instruction;
}

// ---------------------------------------------------------------------------
// Observation history + click placement (dexter_model.episode)
// ---------------------------------------------------------------------------
struct HistoryConfig {
  int n_history_cursor_states = 60;
  int history_stride = 1;
  int control_hz = 30;
  int input_frame_stride_ms = 200;
  int click_hold_ms = 50;
  int action_offset = 2;
  int chunk_size = 4;
};

struct HistoryWindow {
  std::vector<std::vector<uint8_t>> frames;  // 2 frames: earlier, newest
  std::vector<std::array<float, 5>> states;  // 60 placed rows
  std::vector<int> frame_ids;                // 60
  std::vector<double> times;                 // 60
};

struct ClickPlacer {
  const std::vector<double>& src_times;
  double grid_start_s;
  double grid_period_s;
  int grid_count;
  double src_period_s;
  double hold_s;
  int hold_steps;

  ClickPlacer(const std::vector<double>& times, double start_s, double period_s, int count,
              double src_period_s_, int click_hold_ms)
      : src_times(times),
        grid_start_s(start_s),
        grid_period_s(period_s),
        grid_count(count),
        src_period_s(src_period_s_),
        hold_s(click_hold_ms / 1000.0) {
    hold_steps = static_cast<int>(std::floor((hold_s + kTimeEpsS) / grid_period_s));
    if (hold_steps < 1) throw std::runtime_error("a click is shorter than one grid step");
  }

  int snap_to_step(double time_s) const {
    return static_cast<int>(
        std::floor((time_s - grid_start_s + kTimeEpsS) / grid_period_s + 0.5));
  }
  int nearest_step(int row) const {
    int step = snap_to_step(src_times[row]);
    double first_s = src_times.front();
    double stop_s = src_times.back() + src_period_s;
    if (grid_start_s + step * grid_period_s >= stop_s - kTimeEpsS) --step;
    if (grid_start_s + step * grid_period_s < first_s - kTimeEpsS) ++step;
    return std::max(step, 0);
  }
  int release_step(int release) const {
    return release < 0 ? grid_count : nearest_step(release);
  }

  struct PlacedClick {
    int press_row;
    int first_step;
    int stop_step;
  };

  std::vector<PlacedClick> place_button(const std::vector<bool>& down) const {
    const int n = static_cast<int>(down.size());
    std::vector<int> presses;
    for (int i = 0; i < n; ++i) {
      if (down[i] && (i == 0 || !down[i - 1])) presses.push_back(i);
    }
    std::vector<int> ups;
    for (int i = 0; i < n; ++i) {
      if (!down[i]) ups.push_back(i);
    }
    std::vector<int> releases;
    releases.reserve(presses.size());
    for (int p : presses) {
      auto it = std::lower_bound(ups.begin(), ups.end(), p);
      releases.push_back(it == ups.end() ? -1 : *it);
    }
    std::vector<int> firsts;
    firsts.reserve(presses.size());
    for (int p : presses) firsts.push_back(nearest_step(p));
    for (int i = static_cast<int>(firsts.size()) - 2; i >= 0; --i) {
      firsts[i] = std::min(firsts[i], firsts[i + 1] - 2);
    }
    std::vector<PlacedClick> out;
    out.reserve(presses.size());
    for (size_t idx = 0; idx < presses.size(); ++idx) {
      int row = presses[idx];
      int release = releases[idx];
      int first = firsts[idx];
      int following = idx + 1 < firsts.size() ? firsts[idx + 1] : std::numeric_limits<int>::max();
      double up_s = release < 0 ? src_times.back() + src_period_s : src_times[release];
      bool short_hold = (up_s - src_times[row]) < hold_s - kTimeEpsS;
      int stop = short_hold ? first + hold_steps : release_step(release);
      if (idx + 1 < firsts.size()) stop = std::min(stop, following - 1);
      stop = std::max(stop, first + 1);
      out.push_back({row, first, stop});
    }
    return out;
  }
};

std::vector<std::array<float, 5>> place_history_clicks(
    const std::vector<std::array<double, 5>>& states, const std::vector<double>& times,
    double src_period_s, int control_hz, int click_hold_ms, double origin_s) {
  const int n = static_cast<int>(states.size());
  std::vector<std::array<float, 5>> placed(n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < 5; ++j) placed[i][j] = static_cast<float>(states[i][j]);
    placed[i][2] = 0.0f;
    placed[i][3] = 0.0f;
  }
  std::vector<int64_t> steps(n);
  for (int i = 0; i < n; ++i) {
    steps[i] = static_cast<int64_t>(std::nearbyint((times[i] - origin_s) * control_hz));
    if (i > 0 && steps[i] < steps[i - 1]) {
      throw std::runtime_error("history times must not go backward");
    }
  }
  double period_s = 1.0 / control_hz;
  int grid_count = static_cast<int>(steps.back()) + 1;
  double grid_start = origin_s;
  ClickPlacer placer(times, grid_start, period_s, grid_count, src_period_s, click_hold_ms);
  for (int dim = 0; dim < 2; ++dim) {
    int button = dim == 0 ? 2 : 3;
    std::vector<bool> down(n);
    for (int i = 0; i < n; ++i) down[i] = states[i][button] != 0.0;
    for (const auto& click : placer.place_button(down)) {
      auto first_it = std::lower_bound(steps.begin(), steps.end(), click.first_step);
      auto stop_it = std::lower_bound(steps.begin(), steps.end(), click.stop_step);
      int first = static_cast<int>(first_it - steps.begin());
      int stop = static_cast<int>(stop_it - steps.begin());
      for (int row = first; row < stop; ++row) placed[row][button] = 1.0f;
    }
  }
  return placed;
}

struct ObservationHistory {
  HistoryConfig cfg;
  std::vector<int> offsets;
  double horizon_s = 2.0;
  int frames_kept = 16;
  std::vector<std::optional<std::vector<uint8_t>>> frames;
  std::vector<std::array<double, 5>> states;
  std::vector<int> frame_ids;
  std::vector<double> times;
  std::vector<std::pair<int, std::string>> task_switches;
  std::vector<int> button_down_rows;

  explicit ObservationHistory(const HistoryConfig& c) : cfg(c) {
    for (int h = 0; h < cfg.n_history_cursor_states; ++h) {
      int native_off = -(cfg.n_history_cursor_states - 1 - h) * cfg.history_stride;
      // map_control_to_native_frame(control_idx, native_fps, control_hz) = round(idx*30/30)
      offsets.push_back(native_off);
    }
    horizon_s = (1 - offsets.front()) / static_cast<double>(cfg.control_hz);
    int stride_rows = static_cast<int>(std::ceil(cfg.input_frame_stride_ms * cfg.control_hz /
                                                1000.0));
    frames_kept = 2 * (stride_rows + 2 * cfg.history_stride);
  }

  int size() const { return static_cast<int>(states.size()); }

  void clear() {
    frames.clear();
    states.clear();
    frame_ids.clear();
    times.clear();
    task_switches.clear();
    button_down_rows.clear();
  }

  const std::array<double, 5>* newest_state() const {
    return states.empty() ? nullptr : &states.back();
  }

  void drop_newest() {
    if (!frames.empty()) frames.pop_back();
    if (!states.empty()) states.pop_back();
    if (!frame_ids.empty()) frame_ids.pop_back();
    if (!times.empty()) times.pop_back();
    if (!button_down_rows.empty() && button_down_rows.back() == size()) button_down_rows.pop_back();
  }

  bool was_down(int dim) const { return !states.empty() && states.back()[dim] != 0.0; }

  void append(std::vector<uint8_t> jpeg, const std::array<double, 5>& state, int frame_id,
              double t) {
    if (!times.empty() && t < times.back()) {
      std::ostringstream os;
      os << "observation " << frame_id << " at t=" << t << " is before the newest one at t="
         << times.back();
      throw std::runtime_error(os.str());
    }
    frames.push_back(std::move(jpeg));
    if (static_cast<int>(frames.size()) > frames_kept) {
      size_t idx = frames.size() - 1 - static_cast<size_t>(frames_kept);
      frames[idx].reset();
    }
    bool press = false;
    for (int dim : {2, 3}) {
      bool now_down = state[dim] != 0.0;
      bool prev_down = was_down(dim);
      if (now_down && !prev_down) press = true;
    }
    if (press) button_down_rows.push_back(size());
    states.push_back(state);
    frame_ids.push_back(frame_id);
    times.push_back(t);
  }

  void switch_task(const std::string& task, int frame_id) {
    if (!task_switches.empty() && frame_id < task_switches.back().first) {
      throw std::runtime_error("task switch at frame " + std::to_string(frame_id) +
                               " precedes the one at frame " +
                               std::to_string(task_switches.back().first));
    }
    task_switches.emplace_back(frame_id, task);
  }

  std::string task_in_force(const std::string& configured, int frame_id) const {
    std::string task = configured;
    for (const auto& sw : task_switches) {
      if (frame_id >= sw.first) task = sw.second;
    }
    return task;
  }

  double instruction_start(int frame_id) const {
    if (frame_ids.empty()) throw std::runtime_error("instruction_start needs an observation");
    bool found = false;
    int start_frame = frame_ids.front();
    for (const auto& sw : task_switches) {
      if (sw.first <= frame_id) {
        start_frame = std::max(sw.first, found ? start_frame : sw.first);
        found = true;
      }
    }
    // Because task_switches are nondecreasing, start_frame is the last switch <= frame_id.
    auto it = std::lower_bound(frame_ids.begin(), frame_ids.end(), start_frame);
    if (it == frame_ids.end()) {
      throw std::runtime_error("the instruction in force at frame " + std::to_string(frame_id) +
                               " starts at frame " + std::to_string(start_frame) +
                               ", after the newest observation");
    }
    size_t row = static_cast<size_t>(it - frame_ids.begin());
    return times[row];
  }

  std::vector<int> rows_for(int end) const {
    double cutoff = times[end] - horizon_s;
    int first = static_cast<int>(std::upper_bound(times.begin(), times.end(), cutoff) -
                                 times.begin());
    std::vector<int> rows;
    rows.reserve(offsets.size());
    for (int off : offsets) {
      int r = std::min(std::max(end + off, 0), end);
      r = std::max(r, first);
      rows.push_back(r);
    }
    return rows;
  }

  int placement_start(int first_read, int click_hold_ms) const {
    double period_s = 1.0 / cfg.control_hz;
    auto it = std::upper_bound(button_down_rows.begin(), button_down_rows.end(), first_read);
    int last_press = static_cast<int>(it - button_down_rows.begin()) - 1;
    double reach_s = times[first_read] -
                     (click_hold_ms / 1000.0 + 3.0 / static_cast<double>(cfg.control_hz));
    if (last_press >= 0) {
      reach_s = std::min(reach_s, times[button_down_rows[last_press]] - period_s);
    }
    int start = static_cast<int>(
                    std::upper_bound(times.begin(), times.end(), reach_s) - times.begin()) -
                1;
    while (start > 0 && (states[start][2] != 0.0 || states[start][3] != 0.0)) {
      auto bit = std::upper_bound(button_down_rows.begin(), button_down_rows.end(), start);
      int idx = static_cast<int>(bit - button_down_rows.begin()) - 1;
      if (idx < 0) break;
      start = button_down_rows[idx] - 1;
    }
    return std::max(start, 0);
  }

  HistoryWindow read_window(int end, int click_hold_ms) const {
    std::vector<int> rows = rows_for(end);
    int start = placement_start(rows.front(), click_hold_ms);
    if (start > end) start = end;
    std::vector<std::array<double, 5>> sub_states(states.begin() + start, states.begin() + end + 1);
    std::vector<double> sub_times(times.begin() + start, times.begin() + end + 1);
    std::vector<std::array<float, 5>> placed = place_history_clicks(
        sub_states, sub_times, 1.0 / cfg.control_hz, cfg.control_hz, click_hold_ms, times.front());

    // Input frame slots over the 60-row window times.
    std::vector<double> win_times;
    win_times.reserve(rows.size());
    for (int r : rows) win_times.push_back(times[r]);
    int newest = static_cast<int>(win_times.size()) - 1;
    double cutoff = win_times[newest] - cfg.input_frame_stride_ms / 1000.0 + kTimeEpsS;
    int earlier = static_cast<int>(
                      std::upper_bound(win_times.begin(), win_times.end(), cutoff) -
                      win_times.begin()) -
                  1;
    if (earlier < 0) earlier = newest;
    std::vector<int> input_rows = {rows[earlier], rows[newest]};

    HistoryWindow w;
    w.frames.resize(2);
    for (int i = 0; i < 2; ++i) {
      int r = input_rows[i];
      if (r >= static_cast<int>(frames.size()) || !frames[r].has_value()) {
        throw std::runtime_error("observation " + std::to_string(frame_ids[r]) +
                                 " has no frame, and the model reads it");
      }
      w.frames[i] = *frames[r];
    }
    w.states.reserve(rows.size());
    w.frame_ids.reserve(rows.size());
    w.times.reserve(rows.size());
    for (int r : rows) {
      int slot = r - start;
      if (slot < 0 || slot >= static_cast<int>(placed.size())) {
        throw std::runtime_error("history window placement slot out of range");
      }
      w.states.push_back(placed[slot]);
      w.frame_ids.push_back(frame_ids[r]);
      w.times.push_back(times[r]);
    }
    return w;
  }
};

struct ConnectionState {
  HistoryConfig cfg;
  std::string task = "no instruction yet";
  std::string session_id;  // empty means no active session
  bool request_pending = false;
  ObservationHistory history;

  explicit ConnectionState(const HistoryConfig& c) : cfg(c), history(c) {}

  void begin(const std::string& sid) {
    if (!session_id.empty()) {
      throw BadMessage("session " + repr_str(session_id) + " is still active");
    }
    session_id = sid;
    history.clear();
    request_pending = false;
  }
  void end(const std::string& sid) {
    require_session(sid);
    session_id.clear();
  }
  void require_session(const std::string& sid) const {
    if (sid != session_id || session_id.empty()) {
      throw BadMessage("session " + repr_str(sid) + " is not the active session " +
                       optional_session_repr(session_id));
    }
  }
  void observe(const std::string& sid, std::vector<uint8_t> jpeg, bool has_jpeg,
               const std::array<double, 5>& state, int frame_id, double t, bool request) {
    require_session(sid);
    if (!has_jpeg) {
      throw BadMessage("observation " + std::to_string(frame_id) +
                       " has no image, and the model reads every capture");
    }
    if (!history.frame_ids.empty() && frame_id <= history.frame_ids.back()) {
      throw BadMessage("observation " + std::to_string(frame_id) +
                       " is not after the newest one " +
                       std::to_string(history.frame_ids.back()));
    }
    // is_still_hold on raw double history states.
    bool drop = false;
    if (const auto* newest = history.newest_state()) {
      bool held = ((*newest)[2] != 0.0 && state[2] != 0.0) ||
                  ((*newest)[3] != 0.0 && state[3] != 0.0);
      if (held && (*newest)[0] == state[0] && (*newest)[1] == state[1]) drop = true;
    }
    if (drop) history.drop_newest();
    history.append(std::move(jpeg), state, frame_id, t);
    if (request) request_pending = true;
  }
};

// ---------------------------------------------------------------------------
// WebSocket connection / server implementation
// ---------------------------------------------------------------------------
struct Conn {
  int fd = -1;
  enum class Phase { Http, Open, Closing } phase = Phase::Http;
  bool ws_upgraded = false;
  bool http_parsed = false;
  bool handshake_done = false;
  bool close_sent = false;
  bool close_after_flush = false;
  double close_deadline = 0.0;

  std::string in;
  size_t in_off = 0;
  std::vector<uint8_t> out;
  size_t out_off = 0;

  // HTTP request info
  bool route_ok = false;
  bool ws_request_ok = false;
  std::string ws_key;
  std::vector<std::string> auth_headers;

  // WebSocket fragmentation
  bool in_frag = false;
  bool frag_text = false;
  std::vector<uint8_t> frag_data;

  // Protocol state
  bool has_state = false;
  ConnectionState cstate;
  bool capture_set = false;
  RectP capture;
  bool task_set = false;

  Conn() : cstate(HistoryConfig{}) {}
};

struct ServerImpl {
  ServerOptions opts;
  ModelRunner* runner = nullptr;
  HistoryConfig cfg;
  int listen_fd = -1;
  std::vector<std::unique_ptr<Conn>> conns;
  Conn* active_conn = nullptr;
  std::set<std::pair<int, int>> checked_sizes;
  bool stopping = false;
  std::string stop_reason;
  double last_use = 0.0;
  double idle_stop_s = 0.0;
  double next_ping = 0.0;
  double stop_started = 0.0;
  double stop_force_deadline = 0.0;

  void note_use() { last_use = now_s(); }

  void queue_raw(Conn& c, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    c.out.insert(c.out.end(), p, p + n);
  }

  void send_ws_frame(Conn& c, uint8_t opcode, const uint8_t* data, size_t n) {
    std::vector<uint8_t> hdr;
    hdr.push_back(static_cast<uint8_t>(0x80 | (opcode & 0x0F)));
    if (n <= 125) {
      hdr.push_back(static_cast<uint8_t>(n));
    } else if (n <= 0xFFFF) {
      hdr.push_back(126);
      hdr.push_back(static_cast<uint8_t>(n >> 8));
      hdr.push_back(static_cast<uint8_t>(n & 0xFF));
    } else {
      hdr.push_back(127);
      for (int k = 7; k >= 0; --k) hdr.push_back(static_cast<uint8_t>((n >> (8 * k)) & 0xFF));
    }
    queue_raw(c, hdr.data(), hdr.size());
    if (n) queue_raw(c, data, n);
  }

  void send_msg(Conn& c, const msgpack::Value& v) {
    std::vector<uint8_t> bytes = msgpack::encode(v);
    send_ws_frame(c, 0x2, bytes.data(), bytes.size());
    flush_conn(c);
  }

  void flush_conn(Conn& c) {
    if (c.fd < 0) return;
    while (c.out_off < c.out.size()) {
      ssize_t n = ::send(c.fd, c.out.data() + c.out_off, c.out.size() - c.out_off, 0);
      if (n > 0) {
        c.out_off += static_cast<size_t>(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        break;
      } else {
        close_fd(c);
        return;
      }
    }
    if (c.out_off == c.out.size()) {
      c.out.clear();
      c.out_off = 0;
      if (c.close_after_flush) close_fd(c);
    }
  }

  void close_fd(Conn& c) {
    if (c.fd >= 0) {
      ::close(c.fd);
      c.fd = -1;
    }
    if (active_conn == &c) active_conn = nullptr;
  }

  std::string close_reason_text(const std::string& reason) {
    return truncate_utf8(reason, kMaxCloseReasonBytes);
  }

  void close_conn(Conn& c, int code, const std::string& reason, bool raw_closing = false) {
    if (c.fd < 0) return;
    if (c.close_sent) return;
    if (!c.ws_upgraded) {
      // Raw HTTP error path handled elsewhere.
      close_fd(c);
      return;
    }
    std::string r = close_reason_text(reason);
    std::vector<uint8_t> payload;
    payload.push_back(static_cast<uint8_t>((code >> 8) & 0xFF));
    payload.push_back(static_cast<uint8_t>(code & 0xFF));
    payload.insert(payload.end(), r.begin(), r.end());
    send_ws_frame(c, 0x8, payload.data(), payload.size());
    c.close_sent = true;
    c.phase = Conn::Phase::Closing;
    c.close_deadline = now_s() + kCloseTimeoutS;
    if (raw_closing) {
      c.close_after_flush = true;
    }
    if (active_conn == &c) {
      // Occupant is effectively no longer OPEN for busy checks; keep pointer but
      // phase is Closing. New client can occupy.
      active_conn = nullptr;
    }
    flush_conn(c);
  }

  void reject_http(Conn& c, const std::string& response) {
    queue_raw(c, response.data(), response.size());
    c.close_after_flush = true;
    c.phase = Conn::Phase::Closing;
    c.close_deadline = now_s() + kCloseTimeoutS;
    flush_conn(c);
  }

  bool read_bearer(const Conn& c, std::string& out) const {
    if (c.auth_headers.size() != 1) return false;
    const std::string& h = c.auth_headers[0];
    size_t sp = h.find(' ');
    if (sp == std::string::npos) return false;
    std::string scheme = h.substr(0, sp);
    std::string token = h.substr(sp + 1);
    if (scheme != "Bearer" || token.empty()) return false;
    out = token;
    return true;
  }

  void parse_http(Conn& c) {
    size_t header_end = c.in.find("\r\n\r\n", c.in_off);
    if (header_end == std::string::npos) {
      if (c.in.size() - c.in_off > 64 * 1024) {
        reject_http(c, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      }
      return;
    }
    std::string block = c.in.substr(c.in_off, header_end - c.in_off);
    c.in_off = header_end + 4;
    c.http_parsed = true;

    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos <= block.size()) {
      size_t nl = block.find("\r\n", pos);
      if (nl == std::string::npos) {
        lines.push_back(block.substr(pos));
        break;
      }
      lines.push_back(block.substr(pos, nl - pos));
      pos = nl + 2;
    }
    if (lines.empty()) {
      reject_http(c, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    // Request line.
    std::istringstream rl(lines[0]);
    std::string method, target, version;
    if (!(rl >> method >> target >> version) || version.rfind("HTTP/1.", 0) != 0) {
      reject_http(c, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    // Route check: path == /ws and no query (urlsplit semantics).
    std::string no_fragment = target;
    size_t hash = no_fragment.find('#');
    if (hash != std::string::npos) no_fragment.resize(hash);
    std::string path = no_fragment, query;
    size_t qm = no_fragment.find('?');
    if (qm != std::string::npos) {
      path = no_fragment.substr(0, qm);
      query = no_fragment.substr(qm + 1);
    }
    c.route_ok = (path == "/ws" && query.empty());

    bool upgrade_ws = false, conn_upgrade = false;
    std::string ws_version;
    c.ws_key.clear();
    c.auth_headers.clear();
    for (size_t i = 1; i < lines.size(); ++i) {
      const std::string& line = lines[i];
      size_t colon = line.find(':');
      if (colon == std::string::npos) continue;
      std::string name = lower_ascii(trim_ws_ascii(line.substr(0, colon)));
      std::string value = trim_ws_ascii(line.substr(colon + 1));
      if (name == "upgrade") {
        for (const auto& tok : split_comma_tokens(value)) {
          if (tok == "websocket") upgrade_ws = true;
        }
      } else if (name == "connection") {
        for (const auto& tok : split_comma_tokens(value)) {
          if (tok == "upgrade") conn_upgrade = true;
        }
      } else if (name == "sec-websocket-key") {
        c.ws_key = value;
      } else if (name == "sec-websocket-version") {
        ws_version = value;
      } else if (name == "authorization") {
        c.auth_headers.push_back(value);
      }
    }
    if (method != "GET" || !upgrade_ws || !conn_upgrade || ws_version != "13" ||
        c.ws_key.empty()) {
      reject_http(c, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    std::string accept_src = c.ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    auto digest = sha1(accept_src);
    std::string accept = base64_encode(digest.data(), digest.size());
    std::string response = "HTTP/1.1 101 Switching Protocols\r\n"
                           "Upgrade: websocket\r\n"
                           "Connection: Upgrade\r\n"
                           "Sec-WebSocket-Accept: " +
                           accept + "\r\n\r\n";
    queue_raw(c, response.data(), response.size());
    c.ws_upgraded = true;

    // Refusal checks in the official order: key, route, stopping, busy.
    int refuse_code = 0;
    std::string refuse_reason;
    if (opts.has_key) {
      std::string offered;
      bool bearer_ok = c.route_ok && read_bearer(c, offered);
      if (!bearer_ok || !constant_time_equal(offered, opts.key)) {
        refuse_code = kWrongKeyCode;
        refuse_reason = "wrong or missing key";
      }
    }
    if (refuse_code == 0 && !c.route_ok) {
      refuse_code = kNotFoundCode;
      refuse_reason = "the server speaks on /ws only";
    }
    if (refuse_code == 0 && stopping) {
      refuse_code = kSessionOverCode;
      refuse_reason = stop_reason;
    }
    if (refuse_code == 0 && active_conn != nullptr && active_conn->phase == Conn::Phase::Open) {
      refuse_code = kBusyCode;
      refuse_reason = "another client is connected to this server";
    }
    if (refuse_code != 0) {
      // Send 101 response then WS close with the refusal code.
      flush_conn(c);
      close_conn(c, refuse_code, refuse_reason);
      return;
    }
    note_use();
    active_conn = &c;
    c.phase = Conn::Phase::Open;
    c.has_state = true;
    c.cstate = ConnectionState(cfg);
    c.cstate.history = ObservationHistory(cfg);
    c.capture_set = false;
    c.task_set = false;
    flush_conn(c);
    if (c.fd >= 0) process_ws_frames(c);
  }

  // ---- protocol handlers -------------------------------------------------
  void handle_config(Conn& c, const ParsedMessage& m) {
    // Logging like the Python server (stderr, minimal).
    std::fprintf(stderr, "client package %s on %s\n", m.package_version.c_str(),
                 m.platform.c_str());
    c.cstate = ConnectionState(cfg);
    c.cstate.history = ObservationHistory(cfg);
    c.cstate.task = "no instruction yet";
    c.task_set = false;
    c.handshake_done = true;
    send_msg(c, make_server_config(opts.settings));
  }

  void handle_set_view(Conn& c, const ParsedMessage& m) {
    if (!c.cstate.session_id.empty()) {
      send_msg(c, make_view_refused("the view cannot change while a session is active"));
      return;
    }
    c.capture_set = false;
    RectI display{m.display.x, m.display.y, m.display.w, m.display.h};
    RectI wanted{m.wanted.x, m.wanted.y, m.wanted.w, m.wanted.h};
    RectI fitted;
    std::string reason;
    if (!fit_view(display, wanted, fitted, &reason)) {
      send_msg(c, make_view_refused(reason));
      return;
    }
    c.capture = {fitted.x, fitted.y, fitted.w, fitted.h};
    c.capture_set = true;
    send_msg(c, make_view_set(c.capture));
  }

  RectP require_capture(Conn& c, const std::string& what) const {
    if (!c.capture_set) {
      throw Refused(what + " needs a view the server has set");
    }
    return c.capture;
  }

  std::string prompt(const ParsedMessage& m, Conn& c) const {
    RectP cap = require_capture(c, "an instruction");
    std::string text = trim_ws_ascii(m.text);
    if (text.empty()) throw Refused("the instruction is blank");
    return format_task_prompt(text, std::string("pc"), cap.w, cap.h);
  }

  bool run_probe(RawFire& fire, std::string* err) {
    StepResult res;
    bool ok = false;
    try {
      ok = runner->run(fire, res, err);
    } catch (const std::exception& e) {
      if (err) *err = e.what();
      ok = false;
    } catch (...) {
      if (err) *err = "unknown error";
      ok = false;
    }
    if (!ok) return false;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 5; ++c) {
        if (!std::isfinite(res.actions[r][c])) {
          if (err) *err = "it answered non-finite actions";
          return false;
        }
      }
    }
    return true;
  }

  void handle_warmup(Conn& c, const ParsedMessage& m) {
    if (!c.cstate.session_id.empty()) {
      throw Refused("warmup is only valid between sessions");
    }
    RectP cap = require_capture(c, "warmup");
    int w = 0, h = 0;
    std::string jerr;
    if (!read_jpeg_dimensions(m.jpeg.data(), m.jpeg.size(), w, h, &jerr)) {
      throw BadMessage(jerr);
    }
    if (h != cap.h || w != cap.w) {
      throw Refused("the warmup frame is " + std::to_string(w) + "x" + std::to_string(h) +
                    ", the capture is " + std::to_string(cap.w) + "x" + std::to_string(cap.h));
    }
    if (checked_sizes.find({h, w}) == checked_sizes.end()) {
      RawFire fire;
      fire.jpeg_earlier = m.jpeg;
      fire.jpeg_newest = m.jpeg;
      fire.states.assign(60, std::array<float, 5>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
      fire.times.assign(60, 0.0f);
      fire.instruction_start = 0.0f;
      fire.task = format_task_prompt(kProbeInstruction, std::string("pc"), cap.w, cap.h);
      fire.capture_w = cap.w;
      fire.capture_h = cap.h;
      std::string err;
      if (!run_probe(fire, &err)) {
        throw ModelFailed("the model call failed: " + err);
      }
      checked_sizes.insert({h, w});
    }
    send_msg(c, make_signal("warmup_done"));
  }

  void handle_session_begin(Conn& c, const ParsedMessage& m) {
    RectP cap = require_capture(c, "session_begin");
    if (checked_sizes.find({cap.h, cap.w}) == checked_sizes.end()) {
      throw Refused("session_begin needs a warmup of the " + std::to_string(cap.w) + "x" +
                    std::to_string(cap.h) + " capture");
    }
    c.cstate.begin(m.session_id);  // throws BadMessage if active
    c.task_set = false;
    send_msg(c, make_session_msg("session_ready", m.session_id));
  }

  void handle_session_end(Conn& c, const ParsedMessage& m) {
    c.cstate.end(m.session_id);  // BadMessage if wrong session
    c.task_set = false;
    send_msg(c, make_session_msg("session_ended", m.session_id));
  }

  void handle_instruction(Conn& c, const ParsedMessage& m) {
    c.cstate.require_session(m.session_id);
    std::string p = prompt(m, c);
    if (c.task_set) {
      c.cstate.history.switch_task(p, static_cast<int>(m.frame_id));
    } else {
      c.cstate.task = p;
      c.task_set = true;
    }
  }

  void handle_obs(Conn& c, const ParsedMessage& m) {
    c.cstate.require_session(m.session_id);
    if (!c.task_set) {
      throw Refused("an obs needs the first instruction of its session");
    }
    RectP cap = require_capture(c, "an obs");
    if (m.has_jpeg) {
      int w = 0, h = 0;
      std::string jerr;
      if (!read_jpeg_dimensions(m.jpeg.data(), m.jpeg.size(), w, h, &jerr)) {
        throw BadMessage(jerr);
      }
      if (h != cap.h || w != cap.w) {
        throw Refused("the obs frame is " + std::to_string(w) + "x" + std::to_string(h) +
                      ", the capture is " + std::to_string(cap.w) + "x" + std::to_string(cap.h));
      }
    }
    c.cstate.observe(m.session_id, m.jpeg, m.has_jpeg, m.state,
                     static_cast<int>(m.frame_id), m.t, m.request);
    send_msg(c, make_obs_ack(m.session_id, m.frame_id));
  }

  bool take_call(Conn& c, std::string& session_id, int& frame_id, RawFire& fire) {
    if (c.cstate.session_id.empty() || !c.cstate.request_pending) return false;
    HistoryWindow w = c.cstate.history.read_window(c.cstate.history.size() - 1,
                                                   cfg.click_hold_ms);
    frame_id = w.frame_ids.back();
    session_id = c.cstate.session_id;
    c.cstate.request_pending = false;
    fire.jpeg_earlier = w.frames[0];
    fire.jpeg_newest = w.frames[1];
    fire.states = w.states;
    fire.times.resize(w.times.size());
    for (size_t i = 0; i < w.times.size(); ++i) {
      fire.times[i] = static_cast<float>(w.times[i]);
    }
    fire.instruction_start = static_cast<float>(
        c.cstate.history.instruction_start(frame_id));
    fire.task = c.cstate.history.task_in_force(c.cstate.task, frame_id);
    fire.capture_w = c.capture.w;
    fire.capture_h = c.capture.h;
    return true;
  }

  void maybe_run_model(Conn& c) {
    if (c.fd < 0 || c.phase != Conn::Phase::Open || !c.handshake_done) return;
    if (c.cstate.session_id.empty() || !c.cstate.request_pending) return;
    std::string sid;
    int frame_id = 0;
    RawFire fire;
    bool has = false;
    try {
      has = take_call(c, sid, frame_id, fire);
    } catch (const std::exception& e) {
      // Official builds the call in the model task; propagate as model failure.
      close_conn(c, kModelFailedCode, "the model call failed: " + std::string(e.what()));
      return;
    }
    if (!has) return;
    double t0 = now_s();
    StepResult res;
    std::string err;
    bool ok = false;
    try {
      ok = runner->run(fire, res, &err);
    } catch (const std::exception& e) {
      err = e.what();
      ok = false;
    } catch (...) {
      err = "unknown error";
      ok = false;
    }
    double elapsed_ms = (now_s() - t0) * 1000.0;
    if (!ok) {
      close_conn(c, kModelFailedCode, "the model call failed: " + err);
      return;
    }
    bool finite = true;
    for (int r = 0; r < 4; ++r) {
      for (int k = 0; k < 5; ++k) {
        if (!std::isfinite(res.actions[r][k])) finite = false;
      }
    }
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(res.status_probs[k])) finite = false;
    }
    if (!finite) {
      close_conn(c, kModelFailedCode, "the model call failed: it answered non-finite actions");
      return;
    }
    if (stopping) return;
    if (c.fd < 0 || c.cstate.session_id.empty() || c.cstate.session_id != sid) return;
    std::string status = decide_step_status(res, opts.settings.step_status);
    send_msg(c, make_actions(sid, res, frame_id, cfg.action_offset, elapsed_ms, status));
  }

  void handle_message(Conn& c, const std::vector<uint8_t>& payload, bool is_text) {
    if (!c.handshake_done) {
      if (is_text) throw Refused("bad config: expected a binary message");
      msgpack::Value raw;
      std::string derr;
      if (!msgpack::decode(payload, raw, &derr)) {
        throw Refused("bad config: not msgpack: " + derr);
      }
      ParsedMessage m;
      try {
        m = decode_message(raw);
      } catch (const std::exception& e) {
        throw Refused("bad config: " + std::string(e.what()));
      }
      if (m.type != MsgType::Config) {
        throw Refused("the first message must be config");
      }
      handle_config(c, m);
      return;
    }
    note_use();
    if (is_text) throw Refused("expected a binary message");
    msgpack::Value raw;
    std::string derr;
    if (!msgpack::decode(payload, raw, &derr)) {
      throw BadMessage("not msgpack: " + derr);
    }
    ParsedMessage m;
    try {
      m = decode_message(raw);
    } catch (const std::exception& e) {
      throw BadMessage(e.what());
    }
    switch (m.type) {
      case MsgType::SessionBegin:
        handle_session_begin(c, m);
        break;
      case MsgType::SessionEnd:
        handle_session_end(c, m);
        break;
      case MsgType::Keepalive:
        break;
      case MsgType::View:
        handle_set_view(c, m);
        break;
      case MsgType::Warmup:
        handle_warmup(c, m);
        break;
      case MsgType::Obs:
        handle_obs(c, m);
        break;
      case MsgType::Instruction:
        handle_instruction(c, m);
        break;
      default:
        throw Refused(std::string("unexpected message ") + msg_type_name(m.type));
    }
  }

  // Handle a complete message and convert exceptions into close frames.
  // Returns false if the connection was closed.
  bool dispatch_message(Conn& c, const std::vector<uint8_t>& payload, bool is_text) {
    try {
      handle_message(c, payload, is_text);
      return c.fd >= 0 && c.phase == Conn::Phase::Open;
    } catch (const BadMessage& e) {
      close_conn(c, kRefusedCode, "bad message: " + std::string(e.what()));
    } catch (const Refused& e) {
      close_conn(c, kRefusedCode, e.what());
    } catch (const ModelFailed& e) {
      close_conn(c, kModelFailedCode, e.what());
    } catch (const std::exception& e) {
      close_conn(c, kRefusedCode, "bad message: " + std::string(e.what()));
    }
    return false;
  }

  void process_ws_frames(Conn& c) {
    while (c.fd >= 0 && (c.phase == Conn::Phase::Open || c.phase == Conn::Phase::Closing)) {
      size_t avail = c.in.size() - c.in_off;
      if (avail < 2) break;
      const uint8_t* p = reinterpret_cast<const uint8_t*>(c.in.data() + c.in_off);
      uint8_t b0 = p[0], b1 = p[1];
      bool fin = (b0 & 0x80) != 0;
      uint8_t rsv = b0 & 0x70;
      uint8_t opcode = b0 & 0x0F;
      bool masked = (b1 & 0x80) != 0;
      uint64_t len = b1 & 0x7F;
      size_t hdr = 2;
      if (rsv != 0) {
        close_conn(c, 1002, "reserved bits must be zero");
        break;
      }
      if (!masked) {
        close_conn(c, 1002, "client frames must be masked");
        break;
      }
      if (len == 126) {
        if (avail < 4) break;
        len = (static_cast<uint64_t>(p[2]) << 8) | p[3];
        hdr = 4;
      } else if (len == 127) {
        if (avail < 10) break;
        len = 0;
        for (int i = 0; i < 8; ++i) len = (len << 8) | p[2 + i];
        hdr = 10;
      }
      if (len > kMaxMessageBytes) {
        close_conn(c, 1009, "message too big");
        break;
      }
      if (hdr + 4 > avail) break;
      uint8_t mask[4] = {p[hdr], p[hdr + 1], p[hdr + 2], p[hdr + 3]};
      hdr += 4;
      if (len > static_cast<uint64_t>(avail - hdr)) break;
      std::vector<uint8_t> payload(static_cast<size_t>(len));
      for (size_t i = 0; i < static_cast<size_t>(len); ++i) {
        payload[i] = static_cast<uint8_t>(p[hdr + i] ^ mask[i & 3]);
      }
      c.in_off += hdr + static_cast<size_t>(len);

      if (opcode >= 0x8) {
        // Control frame: must be FIN and <=125.
        if (!fin || len > 125) {
          close_conn(c, 1002, "invalid control frame");
          break;
        }
        if (opcode == 0x8) {
          // Close handshake.
          if (payload.size() == 1) {
            close_conn(c, 1002, "invalid close frame");
            break;
          }
          if (c.phase == Conn::Phase::Closing) {
            // Peer replied to our close; finish the TCP close after flushing.
            if (c.out_off < c.out.size()) {
              c.close_after_flush = true;
            } else {
              close_fd(c);
            }
          } else {
            // Echo the close payload then close.
            std::vector<uint8_t> echo = payload.empty()
                                            ? std::vector<uint8_t>{0x03, 0xE8}  // 1000
                                            : payload;
            send_ws_frame(c, 0x8, echo.data(), echo.size());
            c.close_sent = true;
            c.phase = Conn::Phase::Closing;
            c.close_after_flush = true;
            c.close_deadline = now_s() + 0.5;
            if (active_conn == &c) active_conn = nullptr;
            flush_conn(c);
          }
          break;
        } else if (opcode == 0x9) {  // ping
          if (!c.close_sent) send_ws_frame(c, 0xA, payload.data(), payload.size());
          flush_conn(c);
          continue;
        } else if (opcode == 0xA) {  // pong
          continue;
        } else {
          close_conn(c, 1002, "unknown control frame");
          break;
        }
      }

      // Data frames.
      if (c.phase == Conn::Phase::Closing) {
        // Ignore data frames after sending close.
        continue;
      }
      if (opcode == 0x1 || opcode == 0x2) {
        if (c.in_frag) {
          close_conn(c, 1002, "expected continuation frame");
          break;
        }
        bool is_text = opcode == 0x1;
        if (fin) {
          if (!dispatch_message(c, payload, is_text)) break;
        } else {
          c.in_frag = true;
          c.frag_text = is_text;
          c.frag_data = std::move(payload);
        }
      } else if (opcode == 0x0) {
        if (!c.in_frag) {
          close_conn(c, 1002, "unexpected continuation frame");
          break;
        }
        if (c.frag_data.size() + payload.size() > kMaxMessageBytes) {
          close_conn(c, 1009, "message too big");
          break;
        }
        c.frag_data.insert(c.frag_data.end(), payload.begin(), payload.end());
        if (fin) {
          std::vector<uint8_t> msg = std::move(c.frag_data);
          bool is_text = c.frag_text;
          c.frag_data.clear();
          c.in_frag = false;
          if (!dispatch_message(c, msg, is_text)) break;
        }
      } else {
        close_conn(c, 1002, "unknown opcode");
        break;
      }
    }
    if (c.in_off > 0 && (c.in_off == c.in.size() || c.in_off > 64 * 1024)) {
      c.in.erase(0, c.in_off);
      c.in_off = 0;
    }
  }

  void read_conn(Conn& c) {
    if (c.fd < 0) return;
    uint8_t buf[65536];
    while (true) {
      ssize_t n = ::recv(c.fd, buf, sizeof(buf), 0);
      if (n > 0) {
        c.in.append(reinterpret_cast<const char*>(buf), static_cast<size_t>(n));
        if (!c.http_parsed && c.phase == Conn::Phase::Http) {
          parse_http(c);
          if (c.fd < 0) return;
          if (c.phase == Conn::Phase::Closing && !c.close_after_flush) {
            // Refusal close: still parse incoming close handshake below.
          }
        }
        if (c.ws_upgraded && c.fd >= 0) {
          process_ws_frames(c);
          maybe_run_model(c);
          if (c.fd < 0) return;
        }
        if (c.in.size() > kMaxMessageBytes + 1024 * 1024) {
          close_conn(c, 1009, "message too big");
          return;
        }
      } else if (n == 0) {
        close_fd(c);
        return;
      } else {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        close_fd(c);
        return;
      }
    }
  }

  void begin_stop(const std::string& reason) {
    if (stopping) return;
    stopping = true;
    stop_reason = reason;
    stop_started = now_s();
    stop_force_deadline = stop_started + kCloseTimeoutS + 0.5;
    std::fprintf(stderr, "%s\n", reason.c_str());
    for (auto& cp : conns) {
      Conn& c = *cp;
      if (c.fd < 0) continue;
      if (c.ws_upgraded && c.phase == Conn::Phase::Open) {
        close_conn(c, kSessionOverCode, reason);
      } else if (!c.ws_upgraded && c.phase == Conn::Phase::Http) {
        close_fd(c);
      }
    }
  }

  int open_listener(std::string* err) {
    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(opts.port);
    int rc = getaddrinfo(opts.host.c_str(), port_s.c_str(), &hints, &res);
    if (rc != 0) {
      if (err) *err = std::string("cannot resolve host: ") + gai_strerror(rc);
      return -1;
    }
    int fd = -1;
    for (auto* ai = res; ai != nullptr; ai = ai->ai_next) {
      fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
      if (fd < 0) continue;
      int one = 1;
      setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 16) == 0) break;
      ::close(fd);
      fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
      if (err) *err = std::string("cannot bind ") + opts.host + ":" + port_s + ": " + strerror(errno);
      return -1;
    }
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    return fd;
  }

  void accept_new() {
    while (listen_fd >= 0) {
      int fd = ::accept(listen_fd, nullptr, nullptr);
      if (fd < 0) {
        if (errno == EINTR) continue;
        break;
      }
      int flags = fcntl(fd, F_GETFL, 0);
      fcntl(fd, F_SETFL, flags | O_NONBLOCK);
      int one = 1;
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
      auto cp = std::make_unique<Conn>();
      cp->fd = fd;
      cp->cstate = ConnectionState(cfg);
      conns.push_back(std::move(cp));
    }
  }

  bool run(std::string* err) {
    cfg.n_history_cursor_states = runner->n_history_cursor_states();
    cfg.history_stride = runner->history_stride();
    cfg.control_hz = runner->control_hz();
    cfg.input_frame_stride_ms = runner->input_frame_stride_ms();
    cfg.click_hold_ms = runner->click_hold_ms();
    cfg.action_offset = runner->action_offset();
    cfg.chunk_size = runner->chunk_size();

    listen_fd = open_listener(err);
    if (listen_fd < 0) return false;
    install_stop_signals();
    idle_stop_s = opts.keep_running ? 0.0 : opts.idle_stop_min * 60.0;
    last_use = now_s();
    next_ping = now_s() + opts.ping_interval_s;

    std::string keyed = opts.has_key ? "with a key" : "without a key";
    std::string until = opts.keep_running
                            ? "keeps running"
                            : "stops after " + format_g(opts.idle_stop_min) +
                                  " minutes without use";
    std::fprintf(stderr, "serving on ws://%s:%d/ws, %s, %s\n", opts.host.c_str(), opts.port,
                 keyed.c_str(), until.c_str());
    std::fflush(stderr);

    while (true) {
      double now = now_s();
      if (stop_signal_requested() && !stopping) {
        begin_stop(kStoppingReason);
      }
      if (!stopping && !opts.keep_running && now - last_use >= idle_stop_s) {
        std::string reason = "the server stopped after " + format_g(idle_stop_s / 60.0) +
                             " minutes without use";
        begin_stop(reason);
      }
      if (stopping) {
        bool any = false;
        for (auto& cp : conns) {
          if (cp->fd >= 0) any = true;
        }
        if (!any) break;
        if (now >= stop_force_deadline) {
          for (auto& cp : conns) {
            if (cp->fd >= 0) close_fd(*cp);
          }
          break;
        }
      }

      // Compute poll timeout.
      double timeout_s = 0.1;
      now = now_s();
      if (!stopping && !opts.keep_running) {
        timeout_s = std::min(timeout_s, std::max(0.0, last_use + idle_stop_s - now));
      }
      if (stopping) timeout_s = std::min(timeout_s, std::max(0.0, stop_force_deadline - now));
      if (opts.ping_interval_s > 0) {
        timeout_s = std::min(timeout_s, std::max(0.0, next_ping - now));
      }
      for (auto& cp : conns) {
        if (cp->phase == Conn::Phase::Closing && cp->fd >= 0) {
          timeout_s = std::min(timeout_s, std::max(0.0, cp->close_deadline - now));
        }
      }

      std::vector<struct pollfd> pfds;
      pfds.push_back({listen_fd, POLLIN, 0});
      std::vector<Conn*> pconns;
      for (auto& cp : conns) {
        if (cp->fd < 0) continue;
        short ev = POLLIN;
        if (cp->out_off < cp->out.size()) ev |= POLLOUT;
        pfds.push_back({cp->fd, ev, 0});
        pconns.push_back(cp.get());
      }
      int timeout_ms = static_cast<int>(std::ceil(timeout_s * 1000.0));
      if (timeout_ms < 0) timeout_ms = 0;
      int prc = ::poll(pfds.data(), pfds.size(), timeout_ms);
      if (prc < 0 && errno != EINTR) {
        if (err) *err = std::string("poll failed: ") + strerror(errno);
        if (listen_fd >= 0) ::close(listen_fd);
        listen_fd = -1;
        return false;
      }
      now = now_s();
      // Process existing connections before accepting new ones (so a closed
      // client frees the occupant slot before a reconnect is adjudicated).
      for (size_t i = 0; i < pconns.size(); ++i) {
        Conn& c = *pconns[i];
        short re = pfds[i + 1].revents;
        if (re & (POLLERR | POLLNVAL)) {
          close_fd(c);
          continue;
        }
        if (re & (POLLIN | POLLHUP)) {
          read_conn(c);
        }
        if (c.fd >= 0 && (re & POLLOUT)) {
          flush_conn(c);
        }
        if (c.fd >= 0 && c.phase == Conn::Phase::Open && c.handshake_done) {
          maybe_run_model(c);
        }
      }
      // Closing deadlines.
      for (auto& cp : conns) {
        if (cp->fd >= 0 && cp->phase == Conn::Phase::Closing && now >= cp->close_deadline) {
          close_fd(*cp);
        }
      }
      // Accept new connections.
      if (prc > 0 && (pfds[0].revents & POLLIN)) {
        accept_new();
      }
      // Periodic ping to open connections.
      if (opts.ping_interval_s > 0 && now >= next_ping) {
        next_ping = now + opts.ping_interval_s;
        for (auto& cp : conns) {
          if (cp->fd >= 0 && cp->phase == Conn::Phase::Open && cp->ws_upgraded &&
              !cp->close_sent) {
            send_ws_frame(*cp, 0x9, nullptr, 0);
            flush_conn(*cp);
          }
        }
      }
      // Reap dead connections.
      for (auto it = conns.begin(); it != conns.end();) {
        Conn& c = **it;
        if (c.fd < 0) {
          if (active_conn == &c) active_conn = nullptr;
          it = conns.erase(it);
        } else {
          ++it;
        }
      }
    }
    if (listen_fd >= 0) {
      ::close(listen_fd);
      listen_fd = -1;
    }
    for (auto& cp : conns) {
      if (cp->fd >= 0) close_fd(*cp);
    }
    conns.clear();
    active_conn = nullptr;
    return true;
  }
};

}  // namespace

struct WsServer::Impl {
  ServerOptions opts;
  ModelRunner* runner = nullptr;
  std::unique_ptr<ServerImpl> server;
};

WsServer::WsServer(const ServerOptions& options, ModelRunner* runner) : impl_(new Impl) {
  impl_->opts = options;
  impl_->runner = runner;
  impl_->server = std::make_unique<ServerImpl>();
  impl_->server->opts = options;
  impl_->server->runner = runner;
}

WsServer::~WsServer() { delete impl_; }

bool WsServer::run(std::string* err) { return impl_->server->run(err); }

void WsServer::request_stop(const std::string& reason) { impl_->server->begin_stop(reason); }

// ---------------------------------------------------------------------------
// Deterministic fake model runner (protocol tests / --fake-model)
// ---------------------------------------------------------------------------
namespace {

class FakeRunner : public ModelRunner {
 public:
  bool run(const RawFire& fire, StepResult& res, std::string* err) override {
    (void)err;
    res = StepResult();
    float x = 0.5f, y = 0.5f;
    if (!fire.states.empty()) {
      x = std::min(std::max(fire.states.back()[0], 0.0f), 1.0f);
      y = std::min(std::max(fire.states.back()[1], 0.0f), 1.0f);
    }
    for (int r = 0; r < 4; ++r) {
      res.actions[r][0] = x;
      res.actions[r][1] = y;
      res.actions[r][2] = 0.0f;
      res.actions[r][3] = 0.0f;
      res.actions[r][4] = 0.0f;
    }
    res.pointer_xy[0] = x;
    res.pointer_xy[1] = y;
    // Deterministic status hooks for protocol tests: markers in the task text.
    float p0 = 0.9f, p1 = 0.05f, p2 = 0.05f;
    if (fire.task.find("[complete]") != std::string::npos) {
      p0 = 0.05f;
      p1 = 0.90f;
      p2 = 0.05f;
    } else if (fire.task.find("[impossible]") != std::string::npos) {
      p0 = 0.05f;
      p1 = 0.05f;
      p2 = 0.90f;
    } else if (fire.task.find("[tie]") != std::string::npos) {
      p0 = 0.0f;
      p1 = 0.6f;
      p2 = 0.6f;
    }
    res.status_probs[0] = p0;
    res.status_probs[1] = p1;
    res.status_probs[2] = p2;
    res.status_logits[0] = std::log(p0 + 1e-9f);
    res.status_logits[1] = std::log(p1 + 1e-9f);
    res.status_logits[2] = std::log(p2 + 1e-9f);
    return true;
  }
};

}  // namespace

std::unique_ptr<ModelRunner> make_fake_runner() { return std::make_unique<FakeRunner>(); }

}  // namespace dexter
