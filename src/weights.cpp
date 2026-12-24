#include "dexter/weights.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dexter {

Weights::~Weights() {
  if (map_ && map_ != MAP_FAILED) munmap(map_, size_);
  map_ = nullptr;
  size_ = 0;
}

bool Weights::load(const std::string& path, std::string* err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = "cannot open weights: " + path;
    return false;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    if (err) *err = "cannot stat weights: " + path;
    return false;
  }
  size_ = static_cast<size_t>(st.st_size);
  map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    if (err) *err = "mmap failed: " + path;
    return false;
  }
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  if (std::memcmp(base, "DXT1WGT\0", 8) != 0) {
    if (err) *err = "bad weights magic";
    return false;
  }
  size_t pos = 8;
  auto rd32 = [&](uint32_t& v) -> bool {
    if (pos + 4 > size_) return false;
    std::memcpy(&v, base + pos, 4);
    pos += 4;
    return true;
  };
  auto rd64 = [&](uint64_t& v) -> bool {
    if (pos + 8 > size_) return false;
    std::memcpy(&v, base + pos, 8);
    pos += 8;
    return true;
  };
  uint32_t version = 0, n = 0;
  if (!rd32(version) || !rd32(n) || version != 1) {
    if (err) *err = "bad weights version";
    return false;
  }
  tensors_.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t name_len = 0;
    if (!rd32(name_len) || pos + name_len > size_) {
      if (err) *err = "truncated weights header";
      return false;
    }
    std::string name(reinterpret_cast<const char*>(base + pos), name_len);
    pos += name_len;
    uint32_t ndim = 0;
    if (!rd32(ndim) || ndim > 8) {
      if (err) *err = "bad weights ndim";
      return false;
    }
    Tensor t;
    t.shape.resize(ndim);
    for (uint32_t d = 0; d < ndim; ++d) {
      if (!rd64(t.shape[d])) return false;
    }
    uint32_t dtype = 0;
    uint64_t off = 0, nbytes = 0;
    if (!rd32(dtype) || !rd64(off) || !rd64(nbytes)) {
      if (err) *err = "truncated weights entry";
      return false;
    }
    if (off + nbytes > size_) {
      if (err) *err = "weights entry out of range: " + name;
      return false;
    }
    t.is_fp32 = (dtype == 0);
    t.data = base + off;
    tensors_.emplace(std::move(name), std::move(t));
  }
  return true;
}

const Tensor* Weights::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

}  // namespace dexter
