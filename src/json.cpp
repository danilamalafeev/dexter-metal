#include "dexter/json.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace dexter {
namespace {

struct Parser {
  const std::string& s;
  size_t i = 0;

  void skip_ws() {
    while (i < s.size()) {
      char c = s[i];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++i;
      } else {
        break;
      }
    }
  }

  bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg + " at byte " + std::to_string(i);
    return false;
  }

  bool parse_value(JsonValue& out, int depth, std::string* err) {
    if (depth > 128) return fail(err, "JSON nesting too deep");
    skip_ws();
    if (i >= s.size()) return fail(err, "unexpected end of JSON");
    char c = s[i];
    if (c == 'n') return literal("null", out, JsonValue::Type::Null, err);
    if (c == 't') {
      if (!literal("true", out, JsonValue::Type::Bool, err)) return false;
      out.boolean = true;
      return true;
    }
    if (c == 'f') {
      if (!literal("false", out, JsonValue::Type::Bool, err)) return false;
      out.boolean = false;
      return true;
    }
    if (c == '"') {
      out = JsonValue();
      out.type = JsonValue::Type::String;
      return parse_string(out.string, err);
    }
    if (c == '[') return parse_array(out, depth + 1, err);
    if (c == '{') return parse_object(out, depth + 1, err);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
    return fail(err, "invalid JSON value");
  }

  bool literal(const char* lit, JsonValue& out, JsonValue::Type type, std::string* err) {
    size_t n = std::strlen(lit);
    if (s.compare(i, n, lit) != 0) return fail(err, "invalid JSON literal");
    i += n;
    out = JsonValue();
    out.type = type;
    return true;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool parse_hex4(uint32_t& out, std::string* err) {
    if (i + 4 > s.size()) return fail(err, "truncated unicode escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9')
        v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f')
        v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F')
        v |= static_cast<uint32_t>(c - 'A' + 10);
      else
        return fail(err, "bad unicode escape");
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out, std::string* err) {
    if (i >= s.size() || s[i] != '"') return fail(err, "expected string");
    ++i;
    out.clear();
    while (i < s.size()) {
      unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return true;
      if (c < 0x20) return fail(err, "control character in JSON string");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        continue;
      }
      if (i >= s.size()) return fail(err, "truncated escape");
      char e = s[i++];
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
          uint32_t cp = 0;
          if (!parse_hex4(cp, err)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (i + 2 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
              i += 2;
              uint32_t lo = 0;
              if (!parse_hex4(lo, err)) return false;
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              } else {
                return fail(err, "bad surrogate pair");
              }
            } else {
              return fail(err, "unpaired high surrogate");
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            return fail(err, "unpaired low surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default: return fail(err, "bad escape");
      }
    }
    return fail(err, "unterminated string");
  }

  bool parse_number(JsonValue& out, std::string* err) {
    size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) return fail(err, "bad number");
    if (s[i] == '0') {
      ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
      return fail(err, "bad number");
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail(err, "bad number fraction");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail(err, "bad number exponent");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    std::string tok = s.substr(start, i - start);
    errno = 0;
    char* endp = nullptr;
    double v = std::strtod(tok.c_str(), &endp);
    if (endp == tok.c_str() || *endp != '\0' || !std::isfinite(v)) {
      return fail(err, "bad number value");
    }
    out = JsonValue();
    out.type = JsonValue::Type::Number;
    out.number = v;
    return true;
  }

  bool parse_array(JsonValue& out, int depth, std::string* err) {
    out = JsonValue();
    out.type = JsonValue::Type::Array;
    ++i;  // [
    skip_ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return true;
    }
    while (true) {
      JsonValue v;
      if (!parse_value(v, depth, err)) return false;
      out.array.push_back(std::move(v));
      skip_ws();
      if (i >= s.size()) return fail(err, "unterminated array");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == ']') {
        ++i;
        return true;
      }
      return fail(err, "expected ',' or ']'");
    }
  }

  bool parse_object(JsonValue& out, int depth, std::string* err) {
    out = JsonValue();
    out.type = JsonValue::Type::Object;
    ++i;  // {
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return true;
    }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (i >= s.size() || s[i] != ':') return fail(err, "expected ':'");
      ++i;
      JsonValue v;
      if (!parse_value(v, depth, err)) return false;
      out.object.emplace_back(std::move(key), std::move(v));
      skip_ws();
      if (i >= s.size()) return fail(err, "unterminated object");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == '}') {
        ++i;
        return true;
      }
      return fail(err, "expected ',' or '}'");
    }
  }
};

}  // namespace

bool parse_json(const std::string& text, JsonValue& out, std::string* err) {
  Parser p{text};
  if (!p.parse_value(out, 0, err)) return false;
  p.skip_ws();
  if (p.i != text.size()) {
    if (err) *err = "trailing bytes after JSON document at byte " + std::to_string(p.i);
    return false;
  }
  return true;
}

}  // namespace dexter
