#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dexter {

struct Tensor {
  const void* data = nullptr;  // points into mmap
  bool is_fp32 = false;
  std::vector<uint64_t> shape;
  const float* f32() const { return static_cast<const float*>(data); }
  const uint16_t* f16() const { return static_cast<const uint16_t*>(data); }
};

// Reads the mmap-ready weights.bin produced by scripts/convert_dexter.py.
// Layout: "DXT1WGT\0" | u32 version | u32 n | entries:
//   u32 name_len, name bytes, u32 ndim, u64 dims[ndim], u32 dtype(0=f32,1=f16), u64 offset, u64 nbytes
// Offsets are from the start of the file (already 64-byte aligned).
class Weights {
 public:
  Weights() = default;
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  bool load(const std::string& path, std::string* err);
  // Drops the file mapping and tensor table. Call once all weights have been
  // copied into Metal buffers / CPU-owned storage so mapped pages leave RSS.
  void unload();
  const Tensor* find(const std::string& name) const;
  const std::unordered_map<std::string, Tensor>& all() const { return tensors_; }

 private:
  void* map_ = nullptr;
  size_t size_ = 0;
  std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace dexter
