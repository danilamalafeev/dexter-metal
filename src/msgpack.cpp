#include "dexter/msgpack.h"

#include <cstring>
#include <limits>

namespace dexter {
namespace msgpack {
namespace {

bool valid_utf8(const uint8_t* p, size_t n) {
  size_t i = 0;
  while (i < n) {
    uint8_t c = p[i];
    if (c < 0x80) {
      ++i;
    } else if ((c & 0xE0) == 0xC0) {
      if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80 || c < 0xC2) return false;
      i += 2;
    } else if ((c & 0xF0) == 0xE0) {
      if (i + 2 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80)
        return false;
      uint32_t cp = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
      if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
      i += 3;
    } else if ((c & 0xF8) == 0xF0) {
      if (i + 3 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80 ||
          (p[i + 3] & 0xC0) != 0x80)
        return false;
      uint32_t cp = ((c & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) |
                    ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
      if (cp < 0x10000 || cp > 0x10FFFF) return false;
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

struct Decoder {
  const uint8_t* p;
  size_t n;
  size_t off = 0;

  bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
  }
  bool need(size_t k, std::string* err) {
    if (k > n - off) return fail(err, "truncated msgpack");
    return true;
  }
  uint8_t u8() { return p[off++]; }
  uint16_t u16() {
    uint16_t v = static_cast<uint16_t>((static_cast<uint16_t>(p[off]) << 8) | p[off + 1]);
    off += 2;
    return v;
  }
  uint32_t u32() {
    uint32_t v = (static_cast<uint32_t>(p[off]) << 24) | (static_cast<uint32_t>(p[off + 1]) << 16) |
                 (static_cast<uint32_t>(p[off + 2]) << 8) | static_cast<uint32_t>(p[off + 3]);
    off += 4;
    return v;
  }
  uint64_t u64() {
    uint64_t v = 0;
    for (int k = 0; k < 8; ++k) v = (v << 8) | p[off + k];
    off += 8;
    return v;
  }

  bool read_str(size_t len, std::string& out, std::string* err) {
    if (!need(len, err)) return false;
    if (!valid_utf8(p + off, len)) return fail(err, "invalid UTF-8 in msgpack string");
    out.assign(reinterpret_cast<const char*>(p + off), len);
    off += len;
    return true;
  }

  bool parse(Value& out, int depth, std::string* err) {
    if (depth > 128) return fail(err, "msgpack nesting too deep");
    if (!need(1, err)) return false;
    uint8_t b = u8();
    out = Value();
    if (b <= 0x7F) {
      out.type = Value::Type::Uint;
      out.u = b;
      return true;
    }
    if (b >= 0xE0) {
      out.type = Value::Type::Int;
      out.i = static_cast<int8_t>(b);
      return true;
    }
    if (b >= 0x80 && b <= 0x8F) return parse_map(out, b & 0x0F, depth, err);
    if (b >= 0x90 && b <= 0x9F) return parse_array(out, b & 0x0F, depth, err);
    if (b >= 0xA0 && b <= 0xBF) {
      out.type = Value::Type::Str;
      return read_str(b & 0x1F, out.s, err);
    }
    switch (b) {
      case 0xC0:
        out.type = Value::Type::Nil;
        return true;
      case 0xC2:
        out.type = Value::Type::Bool;
        out.b = false;
        return true;
      case 0xC3:
        out.type = Value::Type::Bool;
        out.b = true;
        return true;
      case 0xC4: {
        if (!need(1, err)) return false;
        uint8_t len = u8();
        if (!need(len, err)) return false;
        out.type = Value::Type::Bin;
        out.bin.assign(p + off, p + off + len);
        off += len;
        return true;
      }
      case 0xC5: {
        if (!need(2, err)) return false;
        uint16_t len = u16();
        if (!need(len, err)) return false;
        out.type = Value::Type::Bin;
        out.bin.assign(p + off, p + off + len);
        off += len;
        return true;
      }
      case 0xC6: {
        if (!need(4, err)) return false;
        uint32_t len = u32();
        if (!need(len, err)) return false;
        out.type = Value::Type::Bin;
        out.bin.assign(p + off, p + off + len);
        off += len;
        return true;
      }
      case 0xCA: {
        if (!need(4, err)) return false;
        uint32_t bits = u32();
        float f;
        std::memcpy(&f, &bits, 4);
        out.type = Value::Type::Float;
        out.f = static_cast<double>(f);
        return true;
      }
      case 0xCB: {
        if (!need(8, err)) return false;
        uint64_t bits = u64();
        double d;
        std::memcpy(&d, &bits, 8);
        out.type = Value::Type::Float;
        out.f = d;
        return true;
      }
      case 0xCC: {
        if (!need(1, err)) return false;
        out.type = Value::Type::Uint;
        out.u = u8();
        return true;
      }
      case 0xCD: {
        if (!need(2, err)) return false;
        out.type = Value::Type::Uint;
        out.u = u16();
        return true;
      }
      case 0xCE: {
        if (!need(4, err)) return false;
        out.type = Value::Type::Uint;
        out.u = u32();
        return true;
      }
      case 0xCF: {
        if (!need(8, err)) return false;
        out.type = Value::Type::Uint;
        out.u = u64();
        return true;
      }
      case 0xD0: {
        if (!need(1, err)) return false;
        out.type = Value::Type::Int;
        out.i = static_cast<int8_t>(u8());
        return true;
      }
      case 0xD1: {
        if (!need(2, err)) return false;
        out.type = Value::Type::Int;
        out.i = static_cast<int16_t>(u16());
        return true;
      }
      case 0xD2: {
        if (!need(4, err)) return false;
        out.type = Value::Type::Int;
        out.i = static_cast<int32_t>(u32());
        return true;
      }
      case 0xD3: {
        if (!need(8, err)) return false;
        out.type = Value::Type::Int;
        out.i = static_cast<int64_t>(u64());
        return true;
      }
      case 0xD9: {
        if (!need(1, err)) return false;
        uint8_t len = u8();
        out.type = Value::Type::Str;
        return read_str(len, out.s, err);
      }
      case 0xDA: {
        if (!need(2, err)) return false;
        uint16_t len = u16();
        out.type = Value::Type::Str;
        return read_str(len, out.s, err);
      }
      case 0xDB: {
        if (!need(4, err)) return false;
        uint32_t len = u32();
        out.type = Value::Type::Str;
        return read_str(len, out.s, err);
      }
      case 0xDC: {
        if (!need(2, err)) return false;
        uint16_t count = u16();
        return parse_array(out, count, depth, err);
      }
      case 0xDD: {
        if (!need(4, err)) return false;
        uint32_t count = u32();
        return parse_array(out, count, depth, err);
      }
      case 0xDE: {
        if (!need(2, err)) return false;
        uint16_t count = u16();
        return parse_map(out, count, depth, err);
      }
      case 0xDF: {
        if (!need(4, err)) return false;
        uint32_t count = u32();
        return parse_map(out, count, depth, err);
      }
      default:
        return fail(err, "unsupported msgpack type");
    }
  }

  bool parse_array(Value& out, size_t count, int depth, std::string* err) {
    if (count > n - off) return fail(err, "truncated msgpack array");
    out.type = Value::Type::Array;
    out.arr.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      Value v;
      if (!parse(v, depth + 1, err)) return false;
      out.arr.push_back(std::move(v));
    }
    return true;
  }

  bool parse_map(Value& out, size_t count, int depth, std::string* err) {
    if (count > (n - off) / 2 + 1) return fail(err, "truncated msgpack map");
    out.type = Value::Type::Map;
    out.map.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      Value key;
      if (!parse(key, depth + 1, err)) return false;
      if (key.type != Value::Type::Str) {
        return fail(err, "map key must be a string");
      }
      Value val;
      if (!parse(val, depth + 1, err)) return false;
      out.map.emplace_back(std::move(key.s), std::move(val));
    }
    return true;
  }
};

void put_u16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v >> 8));
  out.push_back(static_cast<uint8_t>(v & 0xFF));
}
void put_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v >> 24));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  out.push_back(static_cast<uint8_t>(v & 0xFF));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
  for (int k = 7; k >= 0; --k) out.push_back(static_cast<uint8_t>((v >> (8 * k)) & 0xFF));
}

void encode_value(const Value& v, std::vector<uint8_t>& out) {
  switch (v.type) {
    case Value::Type::Nil:
      out.push_back(0xC0);
      break;
    case Value::Type::Bool:
      out.push_back(v.b ? 0xC3 : 0xC2);
      break;
    case Value::Type::Int:
      if (v.i >= 0) {
        uint64_t u = static_cast<uint64_t>(v.i);
        if (u <= 0x7F) {
          out.push_back(static_cast<uint8_t>(u));
        } else if (u <= 0xFF) {
          out.push_back(0xCC);
          out.push_back(static_cast<uint8_t>(u));
        } else if (u <= 0xFFFF) {
          out.push_back(0xCD);
          put_u16(out, static_cast<uint16_t>(u));
        } else if (u <= 0xFFFFFFFFu) {
          out.push_back(0xCE);
          put_u32(out, static_cast<uint32_t>(u));
        } else {
          out.push_back(0xCF);
          put_u64(out, u);
        }
      } else if (v.i >= -32) {
        out.push_back(static_cast<uint8_t>(v.i));
      } else if (v.i >= -128) {
        out.push_back(0xD0);
        out.push_back(static_cast<uint8_t>(static_cast<int8_t>(v.i)));
      } else if (v.i >= -32768) {
        out.push_back(0xD1);
        put_u16(out, static_cast<uint16_t>(static_cast<int16_t>(v.i)));
      } else if (v.i >= std::numeric_limits<int32_t>::min()) {
        out.push_back(0xD2);
        put_u32(out, static_cast<uint32_t>(static_cast<int32_t>(v.i)));
      } else {
        out.push_back(0xD3);
        put_u64(out, static_cast<uint64_t>(v.i));
      }
      break;
    case Value::Type::Uint: {
      uint64_t u = v.u;
      if (u <= 0x7F) {
        out.push_back(static_cast<uint8_t>(u));
      } else if (u <= 0xFF) {
        out.push_back(0xCC);
        out.push_back(static_cast<uint8_t>(u));
      } else if (u <= 0xFFFF) {
        out.push_back(0xCD);
        put_u16(out, static_cast<uint16_t>(u));
      } else if (u <= 0xFFFFFFFFu) {
        out.push_back(0xCE);
        put_u32(out, static_cast<uint32_t>(u));
      } else {
        out.push_back(0xCF);
        put_u64(out, u);
      }
      break;
    }
    case Value::Type::Float: {
      out.push_back(0xCB);
      uint64_t bits = 0;
      std::memcpy(&bits, &v.f, 8);
      put_u64(out, bits);
      break;
    }
    case Value::Type::Str: {
      size_t len = v.s.size();
      if (len <= 31) {
        out.push_back(static_cast<uint8_t>(0xA0 | len));
      } else if (len <= 0xFF) {
        out.push_back(0xD9);
        out.push_back(static_cast<uint8_t>(len));
      } else if (len <= 0xFFFF) {
        out.push_back(0xDA);
        put_u16(out, static_cast<uint16_t>(len));
      } else {
        out.push_back(0xDB);
        put_u32(out, static_cast<uint32_t>(len));
      }
      out.insert(out.end(), v.s.begin(), v.s.end());
      break;
    }
    case Value::Type::Bin: {
      size_t len = v.bin.size();
      if (len <= 0xFF) {
        out.push_back(0xC4);
        out.push_back(static_cast<uint8_t>(len));
      } else if (len <= 0xFFFF) {
        out.push_back(0xC5);
        put_u16(out, static_cast<uint16_t>(len));
      } else {
        out.push_back(0xC6);
        put_u32(out, static_cast<uint32_t>(len));
      }
      out.insert(out.end(), v.bin.begin(), v.bin.end());
      break;
    }
    case Value::Type::Array: {
      size_t len = v.arr.size();
      if (len <= 15) {
        out.push_back(static_cast<uint8_t>(0x90 | len));
      } else if (len <= 0xFFFF) {
        out.push_back(0xDC);
        put_u16(out, static_cast<uint16_t>(len));
      } else {
        out.push_back(0xDD);
        put_u32(out, static_cast<uint32_t>(len));
      }
      for (const Value& e : v.arr) encode_value(e, out);
      break;
    }
    case Value::Type::Map: {
      size_t len = v.map.size();
      if (len <= 15) {
        out.push_back(static_cast<uint8_t>(0x80 | len));
      } else if (len <= 0xFFFF) {
        out.push_back(0xDE);
        put_u16(out, static_cast<uint16_t>(len));
      } else {
        out.push_back(0xDF);
        put_u32(out, static_cast<uint32_t>(len));
      }
      for (const auto& kv : v.map) {
        Value key = Value::string(kv.first);
        encode_value(key, out);
        encode_value(kv.second, out);
      }
      break;
    }
  }
}

}  // namespace

const Value* Value::find(std::string_view key) const {
  for (auto it = map.rbegin(); it != map.rend(); ++it) {
    if (it->first == key) return &it->second;
  }
  return nullptr;
}

Value* Value::find(std::string_view key) {
  for (auto it = map.rbegin(); it != map.rend(); ++it) {
    if (it->first == key) return &it->second;
  }
  return nullptr;
}

bool decode(const uint8_t* data, size_t len, Value& out, std::string* err) {
  Decoder d{data, len};
  if (!d.parse(out, 0, err)) return false;
  if (d.off != len) {
    if (err) *err = "extra data after msgpack value";
    return false;
  }
  return true;
}

bool decode(const std::vector<uint8_t>& data, Value& out, std::string* err) {
  return decode(data.data(), data.size(), out, err);
}

std::vector<uint8_t> encode(const Value& v) {
  std::vector<uint8_t> out;
  encode_value(v, out);
  return out;
}

}  // namespace msgpack
}  // namespace dexter
