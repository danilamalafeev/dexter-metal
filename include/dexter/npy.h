#pragma once
// Tiny header-only .npy v1/v2 reader/writer for C-order arrays.
// Supported input dtypes: float32 (<f4 / =f4), int32 (<i4 / =i4),
// uint8 (|u1 / <u1), bool (|b1). Fortran-order arrays are rejected.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace dexter {
namespace npy {

struct Raw {
  std::string descr;
  std::vector<int64_t> shape;
  bool fortran = false;
  std::vector<uint8_t> data;

  size_t numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
};

template <typename T>
struct Array {
  std::vector<int64_t> shape;
  std::vector<T> data;

  size_t numel() const { return data.size(); }
  int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 0; }
  size_t ndim() const { return shape.size(); }
};

namespace detail {

inline bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  std::streamsize n = f.tellg();
  if (n < 0) {
    if (err) *err = "cannot stat " + path;
    return false;
  }
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(n));
  if (n > 0 && !f.read(reinterpret_cast<char*>(out.data()), n)) {
    if (err) *err = "read failed " + path;
    return false;
  }
  return true;
}

inline bool parse_shape(const std::string& header, std::vector<int64_t>& shape, std::string* err) {
  size_t k = header.find("'shape'");
  if (k == std::string::npos) k = header.find("\"shape\"");
  if (k == std::string::npos) {
    if (err) *err = "npy header has no shape";
    return false;
  }
  size_t lp = header.find('(', k);
  size_t rp = header.find(')', lp == std::string::npos ? k : lp);
  if (lp == std::string::npos || rp == std::string::npos || rp < lp) {
    if (err) *err = "npy header bad shape";
    return false;
  }
  shape.clear();
  size_t p = lp + 1;
  while (p < rp) {
    while (p < rp && (header[p] == ' ' || header[p] == ',')) ++p;
    if (p >= rp) break;
    bool neg = false;
    if (header[p] == '-') {
      neg = true;
      ++p;
    }
    if (p >= rp || header[p] < '0' || header[p] > '9') {
      if (err) *err = "npy header bad shape digit";
      return false;
    }
    int64_t v = 0;
    while (p < rp && header[p] >= '0' && header[p] <= '9') {
      v = v * 10 + (header[p] - '0');
      ++p;
    }
    shape.push_back(neg ? -v : v);
  }
  return true;
}

}  // namespace detail

inline size_t dtype_size(const std::string& descr) {
  if (descr == "<f4" || descr == "=f4" || descr == "f4") return 4;
  if (descr == "<i4" || descr == "=i4" || descr == "i4") return 4;
  if (descr == "<u4" || descr == "=u4") return 4;
  if (descr == "<f8" || descr == "=f8") return 8;
  if (descr == "<i8" || descr == "=i8") return 8;
  if (descr == "|u1" || descr == "<u1" || descr == "=u1" || descr == "u1") return 1;
  if (descr == "|i1" || descr == "<i1" || descr == "=i1") return 1;
  if (descr == "|b1" || descr == "b1") return 1;
  return 0;
}

inline bool load_raw(const std::string& path, Raw& out, std::string* err) {
  std::vector<uint8_t> buf;
  if (!detail::read_file(path, buf, err)) return false;
  if (buf.size() < 10 || std::memcmp(buf.data(), "\x93NUMPY", 6) != 0) {
    if (err) *err = "not a npy v1/v2 file: " + path;
    return false;
  }
  uint8_t major = buf[6], minor = buf[7];
  (void)minor;
  size_t header_len = 0, header_off = 10;
  if (major == 1) {
    uint16_t hl = 0;
    std::memcpy(&hl, buf.data() + 8, 2);
    header_len = hl;
  } else if (major == 2 || major == 3) {
    if (buf.size() < 12) {
      if (err) *err = "truncated npy header";
      return false;
    }
    uint32_t hl = 0;
    std::memcpy(&hl, buf.data() + 8, 4);
    header_len = hl;
    header_off = 12;
  } else {
    if (err) *err = "unsupported npy version";
    return false;
  }
  if (header_off + header_len > buf.size()) {
    if (err) *err = "npy header exceeds file";
    return false;
  }
  std::string header(reinterpret_cast<const char*>(buf.data() + header_off), header_len);
  // descr
  size_t k = header.find("'descr'");
  if (k == std::string::npos) k = header.find("\"descr\"");
  if (k == std::string::npos) {
    if (err) *err = "npy header has no descr";
    return false;
  }
  size_t colon = header.find(':', k);
  size_t q1 = colon == std::string::npos ? std::string::npos : header.find('\'', colon);
  size_t q2 = q1 == std::string::npos ? std::string::npos : header.find('\'', q1 + 1);
  if (q1 == std::string::npos || q2 == std::string::npos) {
    size_t d1 = colon == std::string::npos ? std::string::npos : header.find('"', colon);
    size_t d2 = d1 == std::string::npos ? std::string::npos : header.find('"', d1 + 1);
    if (d1 == std::string::npos || d2 == std::string::npos) {
      if (err) *err = "npy header bad descr";
      return false;
    }
    out.descr = header.substr(d1 + 1, d2 - d1 - 1);
  } else {
    out.descr = header.substr(q1 + 1, q2 - q1 - 1);
  }
  // fortran_order
  size_t fo = header.find("fortran_order");
  if (fo != std::string::npos) {
    size_t fcolon = header.find(':', fo);
    size_t t = header.find("True", fcolon);
    size_t f = header.find("False", fcolon);
    out.fortran = (t != std::string::npos && (f == std::string::npos || t < f));
  } else {
    out.fortran = false;
  }
  if (!detail::parse_shape(header, out.shape, err)) return false;
  size_t data_off = header_off + header_len;
  if (data_off > buf.size()) {
    if (err) *err = "npy data offset past EOF";
    return false;
  }
  out.data.assign(buf.begin() + static_cast<std::ptrdiff_t>(data_off), buf.end());
  if (out.fortran && out.shape.size() > 1) {
    // Golden fixtures contain Fortran-order arrays (e.g. positions.npy from
    // np.save(arr.T) on a non-contiguous view). Convert to logical C-order.
    size_t elem = dtype_size(out.descr);
    size_t n = out.numel();
    if (elem == 0 || out.data.size() != n * elem) {
      if (err) *err = "unsupported fortran npy dtype/size in " + path;
      return false;
    }
    std::vector<size_t> stride_f(out.shape.size(), 1);
    for (size_t d = 1; d < out.shape.size(); ++d)
      stride_f[d] = stride_f[d - 1] * static_cast<size_t>(out.shape[d - 1]);
    std::vector<uint8_t> cdata(n * elem);
    std::vector<size_t> idx(out.shape.size(), 0);
    for (size_t i = 0; i < n; ++i) {
      size_t src = 0;
      for (size_t d = 0; d < out.shape.size(); ++d) src += idx[d] * stride_f[d];
      std::memcpy(cdata.data() + i * elem, out.data.data() + src * elem, elem);
      for (size_t d = out.shape.size(); d-- > 0;) {
        if (++idx[d] < static_cast<size_t>(out.shape[d])) break;
        idx[d] = 0;
      }
    }
    out.data.swap(cdata);
  }
  return true;
}

inline bool load_f32(const std::string& path, Array<float>& out, std::string* err) {
  Raw raw;
  if (!load_raw(path, raw, err)) return false;
  if (raw.descr != "<f4" && raw.descr != "=f4" && raw.descr != "f4") {
    if (err) *err = "expected float32 (<f4) in " + path + ", got " + raw.descr;
    return false;
  }
  if (raw.data.size() != raw.numel() * 4) {
    if (err) *err = "npy size mismatch in " + path;
    return false;
  }
  out.shape = raw.shape;
  out.data.resize(raw.numel());
  if (!out.data.empty()) std::memcpy(out.data.data(), raw.data.data(), raw.data.size());
  return true;
}

inline bool load_i32(const std::string& path, Array<int32_t>& out, std::string* err) {
  Raw raw;
  if (!load_raw(path, raw, err)) return false;
  if (raw.descr != "<i4" && raw.descr != "=i4" && raw.descr != "i4") {
    if (err) *err = "expected int32 (<i4) in " + path + ", got " + raw.descr;
    return false;
  }
  if (raw.data.size() != raw.numel() * 4) {
    if (err) *err = "npy size mismatch in " + path;
    return false;
  }
  out.shape = raw.shape;
  out.data.resize(raw.numel());
  if (!out.data.empty()) std::memcpy(out.data.data(), raw.data.data(), raw.data.size());
  return true;
}

inline bool load_u8(const std::string& path, Array<uint8_t>& out, std::string* err) {
  Raw raw;
  if (!load_raw(path, raw, err)) return false;
  if (raw.descr != "|u1" && raw.descr != "<u1" && raw.descr != "=u1" && raw.descr != "u1" &&
      raw.descr != "|b1" && raw.descr != "b1") {
    if (err) *err = "expected uint8 (|u1) in " + path + ", got " + raw.descr;
    return false;
  }
  if (raw.data.size() != raw.numel()) {
    if (err) *err = "npy size mismatch in " + path;
    return false;
  }
  out.shape = raw.shape;
  out.data = raw.data;
  return true;
}

inline std::string shape_string(const std::vector<int64_t>& shape) {
  std::string s = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    s += std::to_string(shape[i]);
    if (i + 1 < shape.size()) s += ", ";
    else if (shape.size() == 1) s += ",";
  }
  s += ")";
  return s;
}

inline bool write_raw(const std::string& path, const std::string& descr,
                      const std::vector<int64_t>& shape, const uint8_t* data,
                      size_t nbytes, std::string* err) {
  std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " +
                       shape_string(shape) + ", }";
  // Pad header with spaces then newline so total preamble is 64-byte aligned (numpy style).
  size_t preamble = 10 + header.size() + 1;
  size_t pad = (64 - (preamble % 64)) % 64;
  header.append(pad, ' ');
  header.push_back('\n');
  if (header.size() > 65535) {
    if (err) *err = "npy header too long for v1";
    return false;
  }
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    if (err) *err = "cannot write " + path;
    return false;
  }
  uint8_t magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  uint16_t hl = static_cast<uint16_t>(header.size());
  std::memcpy(magic + 8, &hl, 2);
  f.write(reinterpret_cast<const char*>(magic), 10);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  if (nbytes) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
  if (!f) {
    if (err) *err = "write failed " + path;
    return false;
  }
  return true;
}

inline bool write_f32(const std::string& path, const std::vector<float>& data,
                      const std::vector<int64_t>& shape, std::string* err) {
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  if (n != data.size()) {
    if (err) *err = "write_f32 shape/data mismatch";
    return false;
  }
  return write_raw(path, "<f4", shape, reinterpret_cast<const uint8_t*>(data.data()),
                   data.size() * sizeof(float), err);
}

}  // namespace npy
}  // namespace dexter
