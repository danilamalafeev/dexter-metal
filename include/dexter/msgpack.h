#pragma once
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dexter {
namespace msgpack {

// Minimal MessagePack value covering the dexter protocol types:
// nil, bool, int/uint, float, str, bin, array, map (string keys, ordered).
struct Value {
  enum class Type { Nil, Bool, Int, Uint, Float, Str, Bin, Array, Map };

  Type type = Type::Nil;
  bool b = false;
  int64_t i = 0;
  uint64_t u = 0;
  double f = 0.0;
  std::string s;
  std::vector<uint8_t> bin;
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> map;

  Value() = default;

  static Value null() { return Value(); }
  static Value boolean(bool v) {
    Value x;
    x.type = Type::Bool;
    x.b = v;
    return x;
  }
  static Value integer(int64_t v) {
    Value x;
    x.type = Type::Int;
    x.i = v;
    return x;
  }
  static Value uint(uint64_t v) {
    Value x;
    x.type = Type::Uint;
    x.u = v;
    return x;
  }
  static Value floating(double v) {
    Value x;
    x.type = Type::Float;
    x.f = v;
    return x;
  }
  static Value string(std::string v) {
    Value x;
    x.type = Type::Str;
    x.s = std::move(v);
    return x;
  }
  static Value binary(std::vector<uint8_t> v) {
    Value x;
    x.type = Type::Bin;
    x.bin = std::move(v);
    return x;
  }
  static Value array(std::initializer_list<Value> v = {}) {
    Value x;
    x.type = Type::Array;
    x.arr.assign(v.begin(), v.end());
    return x;
  }
  static Value map_of(std::initializer_list<std::pair<std::string, Value>> v = {}) {
    Value x;
    x.type = Type::Map;
    x.map.assign(v.begin(), v.end());
    return x;
  }

  // Returns the value for the last matching key (Python dict semantics), or nullptr.
  const Value* find(std::string_view key) const;
  Value* find(std::string_view key);
};

bool decode(const uint8_t* data, size_t len, Value& out, std::string* err);
bool decode(const std::vector<uint8_t>& data, Value& out, std::string* err);
std::vector<uint8_t> encode(const Value& v);

}  // namespace msgpack
}  // namespace dexter
