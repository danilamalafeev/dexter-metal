// Track 3: native Metal 4.1 Qwen3.5-0.8B prefill backbone + FP32 action/status heads.
#include "dexter/text_engine.h"


#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "text_backbone_metal.inc"

namespace dexter {
namespace {

constexpr int kHidden = 1024;
constexpr int kLayers = 24;
constexpr int kGdnHeads = 16;
constexpr int kGdnDim = 128;
constexpr int kGdnQkv = 6144;
constexpr int kMlp = 3584;
constexpr int kAttnHeads = 8;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 256;
constexpr int kRotaryDim = 64;
constexpr int kStateRows = 60;

// Self-contained mmap loader for weights.bin. Note: the on-disk header stores
// per-tensor offsets relative to the 64-byte-aligned data section; this loader
// adds data_start (align64(header_end)), matching scripts/convert_dexter.py and
// manifest.json.
struct WTensor {
  const void* data = nullptr;
  bool is_fp32 = false;
  std::vector<uint64_t> shape;
  const float* f32() const { return static_cast<const float*>(data); }
  const uint16_t* f16() const { return static_cast<const uint16_t*>(data); }
};

struct OwnWeights {
  void* map = nullptr;
  int fd = -1;
  size_t size = 0;
  std::unordered_map<std::string, WTensor> tensors;
  ~OwnWeights() { unload(); }
  void unload() {
    if (map) munmap(map, size);
    map = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
    size = 0;
    tensors.clear();
  }
  // Drops page-aligned interior pages of a copied tensor from the mapping so
  // the source file pages do not accumulate in RSS while staging. The pages
  // are replaced via MAP_FIXED with a fresh mapping of the same file range:
  // resident pages are released immediately while the address range stays
  // mapped as a whole, so unload() can munmap() it without leaving holes that
  // later allocations could reuse. Pages shared with neighboring tensors are
  // left mapped and dropped by unload().
  void drop_pages(const void* data, size_t nbytes) {
    if (!map || fd < 0 || !data || nbytes == 0) return;
    static const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t base = reinterpret_cast<uintptr_t>(map);
    const uintptr_t a = reinterpret_cast<uintptr_t>(data);
    const uintptr_t b = a + nbytes;
    if (a < base || b > base + size) return;
    const uintptr_t pmask = ~(static_cast<uintptr_t>(pg) - 1);
    const uintptr_t start = (a + pg - 1) & pmask;
    const uintptr_t end = b & pmask;
    if (end <= start) return;
    ::mmap(reinterpret_cast<void*>(start), end - start, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd,
           static_cast<off_t>(start - base));
  }
  bool load(const std::string& path, std::string* err);
  void close() {
    if (map) {
      munmap(map, size);
      map = nullptr;
    }
    size = 0;
    tensors.clear();
  }
  const WTensor* find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }
};

bool OwnWeights::load(const std::string& path, std::string* err) {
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
  size = static_cast<size_t>(st.st_size);
  this->fd = fd;
  map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    map = nullptr;
    if (err) *err = "mmap failed: " + path;
    return false;
  }
  const uint8_t* base = static_cast<const uint8_t*>(map);
  if (std::memcmp(base, "DXT1WGT\0", 8) != 0) {
    if (err) *err = "bad weights magic";
    return false;
  }
  size_t pos = 8;
  auto rd32 = [&](uint32_t& v) -> bool {
    if (pos + 4 > size) return false;
    std::memcpy(&v, base + pos, 4);
    pos += 4;
    return true;
  };
  auto rd64 = [&](uint64_t& v) -> bool {
    if (pos + 8 > size) return false;
    std::memcpy(&v, base + pos, 8);
    pos += 8;
    return true;
  };
  uint32_t version = 0, n = 0;
  if (!rd32(version) || !rd32(n) || version != 1) {
    if (err) *err = "bad weights version";
    return false;
  }
  tensors.reserve(n);
  std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>> pending;
  pending.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t name_len = 0;
    if (!rd32(name_len) || pos + name_len > size) {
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
    WTensor t;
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
    t.is_fp32 = (dtype == 0);
    if (off + nbytes > size) {
      if (err) *err = "weights entry out of range: " + name;
      return false;
    }
    pending.push_back({name, {off, nbytes}});
    tensors.emplace(std::move(name), std::move(t));
  }
  const size_t data_start = (pos + 63) & ~size_t(63);
  for (const auto& pr : pending) {
    const uint64_t off = pr.second.first, nbytes = pr.second.second;
    if (data_start + off + nbytes > size) {
      if (err) *err = "weights entry out of range: " + pr.first;
      return false;
    }
    tensors[pr.first].data = base + data_start + off;
  }
  return true;
}


// ---------------------------------------------------------------------------
// W8A8 INT8 sidecar (written by scripts/convert_int8_lang.py):
//   magic 8 "DXI8LANG", u32 version=1, u32 n_tensors, u32 quant_mode=1,
//   u32 reserved; per tensor: name, shape [N,K], int8 data offset/nbytes,
//   fp32 per-output-channel scale offset/nbytes, scale_dtype=0.
// Mapped read-only at init; the tensors are copied into Metal buffers and the
// mapping is dropped once loading finishes.
// ---------------------------------------------------------------------------
struct I8Tensor {
  const int8_t* q = nullptr;
  const float* scale = nullptr;
  int64_t N = 0;
  int64_t K = 0;
};

struct OwnI8Weights {
  void* map = nullptr;
  size_t size = 0;
  int rotation_b = 0;  // 0=unrotated, 128/256=block FWHT applied offline
  std::unordered_map<std::string, I8Tensor> tensors;
  ~OwnI8Weights() { reset(); }
  void reset() {
    if (map) {
      munmap(map, size);
      map = nullptr;
    }
    size = 0;
    tensors.clear();
  }
  bool load(const std::string& path, std::string* err);
  const I8Tensor* find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }
};

bool OwnI8Weights::load(const std::string& path, std::string* err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = "cannot open int8 sidecar: " + path;
    return false;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 24) {
    ::close(fd);
    if (err) *err = "cannot stat int8 sidecar: " + path;
    return false;
  }
  size = static_cast<size_t>(st.st_size);
  map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map == MAP_FAILED) {
    map = nullptr;
    if (err) *err = "mmap failed: " + path;
    return false;
  }
  const uint8_t* base = static_cast<const uint8_t*>(map);
  if (std::memcmp(base, "DXI8LANG", 8) != 0) {
    if (err) *err = "bad int8 sidecar magic";
    return false;
  }
  size_t pos = 8;
  auto rd32 = [&](uint32_t& v) -> bool {
    if (pos + 4 > size) return false;
    std::memcpy(&v, base + pos, 4);
    pos += 4;
    return true;
  };
  auto rd64 = [&](uint64_t& v) -> bool {
    if (pos + 8 > size) return false;
    std::memcpy(&v, base + pos, 8);
    pos += 8;
    return true;
  };
  uint32_t version = 0, n = 0, quant_mode = 0, reserved = 0;
  if (!rd32(version) || !rd32(n) || !rd32(quant_mode) || !rd32(reserved) || version != 1) {
    if (err) *err = "bad int8 sidecar header";
    return false;
  }
  int rot = 0;
  if (quant_mode == 1) rot = 0;
  else if (quant_mode == 3) rot = 256;
  else {
    if (err) *err = "unsupported int8 sidecar quant_mode";
    return false;
  }
  rotation_b = rot;
  tensors.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t name_len = 0;
    if (!rd32(name_len) || pos + name_len > size) {
      if (err) *err = "truncated int8 sidecar header";
      return false;
    }
    std::string name(reinterpret_cast<const char*>(base + pos), name_len);
    pos += name_len;
    uint32_t ndim = 0;
    if (!rd32(ndim) || ndim != 2) {
      if (err) *err = "bad int8 sidecar ndim for " + name;
      return false;
    }
    uint64_t d0 = 0, d1 = 0;
    uint64_t doff = 0, dnbytes = 0, soff = 0, snbytes = 0;
    uint32_t scale_dtype = 0, sreserved = 0;
    if (!rd64(d0) || !rd64(d1) || !rd64(doff) || !rd64(dnbytes) || !rd64(soff) ||
        !rd64(snbytes) || !rd32(scale_dtype) || !rd32(sreserved)) {
      if (err) *err = "truncated int8 sidecar entry for " + name;
      return false;
    }
    if (scale_dtype != 0) {
      if (err) *err = "unsupported int8 scale dtype for " + name;
      return false;
    }
    if (doff + dnbytes > size || soff + snbytes > size) {
      if (err) *err = "int8 sidecar entry out of range: " + name;
      return false;
    }
    if (dnbytes != d0 * d1 || snbytes != d0 * 4) {
      if (err) *err = "int8 sidecar size mismatch: " + name;
      return false;
    }
    I8Tensor t;
    t.q = reinterpret_cast<const int8_t*>(base + doff);
    t.scale = reinterpret_cast<const float*>(base + soff);
    t.N = static_cast<int64_t>(d0);
    t.K = static_cast<int64_t>(d1);
    tensors.emplace(std::move(name), t);
  }
  return true;
}

bool is_full_attention(int i) {
  return (i % 4) == 3;
}

// Per-layer/per-op FP16 fallback selection (same semantics as the converter's
// --skip patterns): comma-separated tokens among
//   all | <op> | layerN | layerN.<op> | gdn | linear_attn | full_attn | attn | mlp
struct SkipSpec {
  std::vector<std::string> pats;

  static SkipSpec parse(const char* spec) {
    SkipSpec s;
    if (!spec) return s;
    std::string str(spec);
    size_t i = 0;
    while (true) {
      size_t comma = str.find(',', i);
      std::string tok = str.substr(i, comma == std::string::npos ? std::string::npos : comma - i);
      size_t a = 0, b = tok.size();
      while (a < b && std::isspace(static_cast<unsigned char>(tok[a]))) ++a;
      while (b > a && std::isspace(static_cast<unsigned char>(tok[b - 1]))) --b;
      tok = tok.substr(a, b - a);
      std::transform(tok.begin(), tok.end(), tok.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (!tok.empty()) s.pats.push_back(tok);
      if (comma == std::string::npos) break;
      i = comma + 1;
    }
    return s;
  }

  bool should_skip(int layer, const char* op) const {
    const bool full = is_full_attention(layer);
    const std::string opstr(op);
    auto is_op = [&](std::initializer_list<const char*> list) {
      for (const char* x : list)
        if (opstr == x) return true;
      return false;
    };
    for (const auto& p : pats) {
      if (p == "none" || p == "0") continue;
      if (p == "all" || p == opstr) return true;
      if (p == "gdn" || p == "linear_attn") {
        if (!full && is_op({"in_proj_qkv", "in_proj_z", "out_proj"})) return true;
        continue;
      }
      if (p == "full_attn" || p == "attn") {
        if (full && is_op({"q_proj", "k_proj", "v_proj", "o_proj"})) return true;
        continue;
      }
      if (p == "mlp") {
        if (is_op({"gate_proj", "up_proj", "down_proj"})) return true;
        continue;
      }
      if (p.rfind("layer", 0) == 0) {
        std::string body = p.substr(5);
        std::string lnum_s = body, lop;
        auto dot = body.find('.');
        if (dot != std::string::npos) {
          lnum_s = body.substr(0, dot);
          lop = body.substr(dot + 1);
        }
        if (lnum_s.empty()) continue;
        char* endp = nullptr;
        long lv = std::strtol(lnum_s.c_str(), &endp, 10);
        if (*endp != '\0') continue;
        if (lv != layer) continue;
        if (lop.empty() || lop == opstr) return true;
      }
    }
    return false;
  }
};

inline uint16_t f32_to_f16_bits(float v) {
  __fp16 h = static_cast<__fp16>(v);
  uint16_t u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}
inline float f16_bits_to_f32(uint16_t u) {
  __fp16 h;
  std::memcpy(&h, &u, sizeof(h));
  return static_cast<float>(h);
}

std::string layername(int i, const char* suffix) {
  return "model.vlm_with_expert.vlm.model.language_model.layers." + std::to_string(i) + "." + suffix;
}

std::string g_error_localized(NSError* e) {
  if (!e) return {};
  std::string s = e.localizedDescription ? e.localizedDescription.UTF8String : "unknown Metal error";
  if (e.localizedFailureReason) {
    s += ": ";
    s += e.localizedFailureReason.UTF8String;
  }
  return s;
}

size_t tensor_bytes(const WTensor* t) {
  size_t elems = 1;
  for (auto d : t->shape) elems *= static_cast<size_t>(d);
  return elems * (t->is_fp32 ? 4u : 2u);
}

id<MTLBuffer> make_buffer(id<MTLDevice> dev, const void* data, size_t bytes) {
  if (bytes == 0) bytes = 16;
  if (!data) {
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  }
  return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

id<MTLBuffer> weight_buffer(OwnWeights& w, id<MTLDevice> dev, const WTensor* t, const char* name,
                           std::string* err) {
  if (!t) {
    if (err) *err = std::string("missing tensor: ") + name;
    return nil;
  }
  if (t->is_fp32) {
    if (err) *err = std::string("expected fp16 tensor: ") + name;
    return nil;
  }
  id<MTLBuffer> b = make_buffer(dev, t->data, tensor_bytes(t));
  if (b) w.drop_pages(t->data, tensor_bytes(t));
  return b;
}

// W8A8 int8 weight buffer (int8 [N,K] row-major + fp32 per-output-row scale).
struct I8Weight {
  id<MTLBuffer> q = nil;
  id<MTLBuffer> scale = nil;
  bool enabled = false;
};

// Per-layer weight buffers.
struct LayerWeights {
  bool full_attn = false;
  id<MTLBuffer> in_norm = nil;
  id<MTLBuffer> post_norm = nil;
  id<MTLBuffer> gate_w = nil, up_w = nil, down_w = nil;
  I8Weight i8_gate_w, i8_up_w, i8_down_w;
  // GDN
  id<MTLBuffer> in_qkv_w = nil, in_z_w = nil, in_b_w = nil, in_a_w = nil;
  I8Weight i8_in_qkv_w, i8_in_z_w, i8_out_w;
  id<MTLBuffer> out_w = nil, conv_w = nil, gdn_norm = nil, A_log = nil, dt_bias = nil;
  // FullAttention
  id<MTLBuffer> q_w = nil, k_w = nil, v_w = nil, o_w = nil, q_norm = nil, k_norm = nil;
  I8Weight i8_q_w, i8_k_w, i8_v_w, i8_o_w;
};

struct Scratch {
  int cap = 0;
  id<MTLBuffer> x = nil, h_norm = nil, mixed = nil, conv_qk = nil, conv_v = nil;
  id<MTLBuffer> qf = nil, kf = nil, beta = nil, decay = nil, gdn_y = nil, z = nil, gated = nil;
  id<MTLBuffer> attn_out = nil;
  id<MTLBuffer> qg = nil, kproj = nil, vproj = nil, qn = nil, kn = nil, gate_sig = nil, attn_o = nil;
  id<MTLBuffer> gate_buf = nil, up_buf = nil, mlp_out = nil, hidden_f32 = nil;
  // W8A8 int8 activation quantization buffers (fused producer outputs).
  id<MTLBuffer> h_norm_q = nil, gated_q = nil, swiglu_q = nil;
  id<MTLBuffer> x_scale_norm = nil, x_scale_gated = nil, x_scale_swiglu = nil;
  id<MTLBuffer> qk_scale = nil;
  // Optional diagnostics (DEXTER_DEBUG_LAYERS=1).
  id<MTLBuffer> dbg_x = nil, dbg_stats = nil, dbg_act = nil;
};

// Layout of the optional per-layer diagnostics: 4 activation slots per layer
// (pre-attn norm, gated attn output, post-attn norm, swiglu output) plus one
// residual-stream snapshot per layer.
constexpr int kDbgSlots = 4;
constexpr const char* kDbgSlotNames[kDbgSlots] = {"pre_norm", "gated", "post_norm", "swiglu"};
constexpr int kDbgSlotDims[kDbgSlots] = {1024, 2048, 1024, 3584};

struct HeadWeights {
  const float* head_tokens = nullptr;  // [4,1024] f32 (for heads API)
  const float* query_w = nullptr;      // [256,2048]
  const float* query_b = nullptr;      // [256]
  const float* key_w = nullptr;        // [256,1026]
  const float* key_b = nullptr;        // [256]
  const float* prompt_w = nullptr;     // [256,1024]
  const float* prompt_b = nullptr;     // [256]
  const float* status_w = nullptr;     // [3,2048]
  const float* status_b = nullptr;     // [3]
  const float* step_w = nullptr;       // [7,2048]
  const float* step_b = nullptr;       // [7]
  std::vector<std::vector<float>> head_storage;  // heap copies (mmap dropped after init)
  std::vector<uint16_t> head_tokens_f16;  // [4,1024] fp16 copy for backbone gather
  // Owned fp32 copies so the weights.bin mmap can be unmapped after init
  // (drops ~1 GB of resident file-backed weight pages from RSS).
  std::vector<float> own_head_tokens, own_query_w, own_query_b, own_key_w, own_key_b;
  std::vector<float> own_prompt_w, own_prompt_b, own_status_w, own_status_b, own_step_w, own_step_b;
};

struct Impl {
  OwnWeights weights;
  OwnI8Weights i8w;
  bool int8_enabled = false;
  int gdn_gates_variant = 1;
  int int8_rotation_b = 0;
  SkipSpec skip;
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;

  id<MTLComputePipelineState> pso_gemm64 = nil;
  id<MTLComputePipelineState> pso_gemm128 = nil;
  id<MTLComputePipelineState> pso_gemm_i8 = nil;
  id<MTLComputePipelineState> pso_rmsnorm_q = nil;
  id<MTLComputePipelineState> pso_gated_norm_q = nil;
  id<MTLComputePipelineState> pso_gate_mul_q = nil;
  id<MTLComputePipelineState> pso_swiglu_q = nil;
  id<MTLComputePipelineState> pso_flash_mpp = nil;
  id<MTLComputePipelineState> pso_conv_v2 = nil;
  id<MTLComputePipelineState> pso_conv_l2 = nil;
  id<MTLComputePipelineState> pso_l2_scale = nil;
  id<MTLComputePipelineState> pso_rmsnorm_add_q = nil;
  id<MTLComputePipelineState> pso_embed = nil;
  id<MTLComputePipelineState> pso_rmsnorm = nil;
  id<MTLComputePipelineState> pso_final_norm = nil;
  id<MTLComputePipelineState> pso_conv = nil;
  id<MTLComputePipelineState> pso_gates = nil;
  id<MTLComputePipelineState> pso_gates4 = nil;
  id<MTLComputePipelineState> pso_l2 = nil;
  id<MTLComputePipelineState> pso_delta = nil;
  id<MTLComputePipelineState> pso_delta_fast = nil;
  id<MTLComputePipelineState> pso_delta_fast_h = nil;
  id<MTLComputePipelineState> pso_gated_norm = nil;
  id<MTLComputePipelineState> pso_attn_prep = nil;
  id<MTLComputePipelineState> pso_gate_sig = nil;
  id<MTLComputePipelineState> pso_flash = nil;
  id<MTLComputePipelineState> pso_gate_mul = nil;
  id<MTLComputePipelineState> pso_add = nil;
  id<MTLComputePipelineState> pso_swiglu = nil;
  id<MTLComputePipelineState> pso_dbg_copy = nil;
  id<MTLComputePipelineState> pso_dbg_stats = nil;
  id<MTLComputePipelineState> pso_fwht_q = nil;
  id<MTLComputePipelineState> pso_rmsnorm_add_fwht_q = nil;
  id<MTLComputePipelineState> pso_swiglu_fwht_q = nil;
  id<MTLComputePipelineState> pso_gated_norm_fwht_q = nil;
  id<MTLComputePipelineState> pso_attn_gate_sig_mul = nil;
  id<MTLComputePipelineState> pso_attn_gate_fwht_q = nil;

  // Diagnostics (env DEXTER_DEBUG_LAYERS=1): dumps residual per layer and
  // prints activation outlier stats; no effect on the default path.
  bool debug_layers = false;
  std::string debug_x_path;
  std::string debug_act_path;
  int debug_act_layer = -1;
  std::string debug_act_dump_path;

  struct CachedBuf {
    id<MTLBuffer> b = nil;
    size_t cap = 0;
  };
  CachedBuf in_token_ids, in_segment, in_index, in_proj_state, in_frame, in_fovea, in_cos, in_sin;
  // MRoPE table cache (positions -> cos/sin): repeated position layouts skip
  // transcendental recomputation and the cos/sin device upload entirely.
  std::vector<int32_t> rope_pos_cache;
  int rope_T_cache = 0;
  // Persistent FP32 head workspaces: reuse capacities across steps instead of
  // allocating/freeing ~12 MB of large vectors every step (page-fault churn).
  struct HeadScratch {
    std::vector<float> status_vec, action_vec, action_normed, query;
    std::vector<int> img_tokens;
    std::vector<float> img_normed, key_in, key_out, prompt_normed, pq, queries, scores, heat;
    std::vector<int> is_crop, nearby, mask, cand;
  } head_scratch;

  LayerWeights layers[kLayers];
  HeadWeights heads;
  id<MTLBuffer> embed_tokens = nil;
  id<MTLBuffer> state_proj_w = nil, state_proj_b = nil;
  id<MTLBuffer> head_tokens_f16_buf = nil;
  id<MTLBuffer> final_norm_w = nil;
  Scratch scratch;

  bool use_bm128 = true;
  bool init(const std::string& weights_path, std::string* err);
  bool ensure_scratch(int cap, std::string* err);
  id<MTLComputePipelineState> make_pso(const char* name, std::string* err);
  bool run_backbone_impl(const TextInputs& in, std::vector<float>* hidden, StepResult* res_out,
                         std::string* err, id<MTLCommandBuffer> ext_cb = nil,
                         void* embed_pso_override = nullptr,
                         const void* frame_tokens_dev = nullptr, int frame_tokens_dev_n = 0,
                         const void* fovea_tokens_dev = nullptr, int fovea_tokens_dev_n = 0);
  bool run_embed_impl(const TextInputs& in, std::vector<float>& embeds, std::string* err);
  bool run_heads_impl(const TextInputs& in, const float* hidden, StepResult& res, std::string* err);

  // encoding helpers
  void enc_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C,
                int M, int N, int K);
  void enc_i8_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A_q, id<MTLBuffer> W_q,
                   id<MTLBuffer> w_scale, id<MTLBuffer> x_scale, id<MTLBuffer> C, int M, int N, int K);
  void enc_gemm_auto(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A_f16, id<MTLBuffer> A_q,
                     id<MTLBuffer> x_scale, id<MTLBuffer> W_f16, const I8Weight& i8, id<MTLBuffer> C,
                     int M, int N, int K);
  void enc_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> w, id<MTLBuffer> out,
                   int rows, int dim, int in_stride, int out_stride, int in_off, int out_off, float eps,
                   bool final_f32);
  void enc_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> out, int n);
  void enc_swiglu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> g, id<MTLBuffer> u, id<MTLBuffer> out, int T,
                  int D);
};

static std::unordered_map<const TextEngine*, Impl*> g_impls;

id<MTLComputePipelineState> Impl::make_pso(const char* name, std::string* err) {
  NSError* e = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) {
    if (err) *err = std::string("missing shader function: ") + name + " (" + g_error_localized(e) + ")";
    return nil;
  }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
  if (!pso) {
    if (err) *err = std::string("pipeline creation failed for ") + name + ": " + g_error_localized(e);
    return nil;
  }
  return pso;
}

bool Impl::init(const std::string& weights_path, std::string* err) {
  if (!weights.load(weights_path, err)) return false;

  dev = MTLCreateSystemDefaultDevice();
  if (!dev) {
    if (err) *err = "no Metal device";
    return false;
  }
  queue = [dev newCommandQueue];
  if (!queue) {
    if (err) *err = "failed to create Metal command queue";
    return false;
  }

  NSError* e = nil;
  NSString* src = [[NSString alloc] initWithBytes:kTextBackboneMetal
                                           length:kTextBackboneMetalLen
                                         encoding:NSUTF8StringEncoding];
  if (!src) {
    if (err) *err = "shader source is not valid UTF-8";
    return false;
  }
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.languageVersion = MTLLanguageVersion4_1;
  opts.fastMathEnabled = NO;
  lib = [dev newLibraryWithSource:src options:opts error:&e];
  if (!lib) {
    if (err) *err = "shader compile failed: " + g_error_localized(e);
    return false;
  }

  if (!(pso_gemm64 = make_pso("gemm_f16_bm64", err))) return false;
  if (!(pso_gemm128 = make_pso("gemm_f16_bm128", err))) return false;
  if (!(pso_gemm_i8 = make_pso("gemm_w8a8_bm32", err))) return false;
  if (!(pso_rmsnorm_q = make_pso("rmsnorm_centred_f16_q", err))) return false;
  if (!(pso_gated_norm_q = make_pso("gated_norm_q", err))) return false;
  if (!(pso_gate_mul_q = make_pso("attn_gate_mul_q", err))) return false;
  if (!(pso_swiglu_q = make_pso("swiglu_f16_q", err))) return false;
  if (!(pso_flash_mpp = make_pso("attn_flash_mpp", err))) return false;
  if (!(pso_conv_v2 = make_pso("gdn_conv_silu_v2", err))) return false;
  if (!(pso_conv_l2 = make_pso("gdn_conv_silu_l2", err))) return false;
  if (!(pso_l2_scale = make_pso("gdn_qk_l2_scale", err))) return false;
  if (!(pso_rmsnorm_add_q = make_pso("rmsnorm_centred_f16_add_q", err))) return false;
  if (!(pso_embed = make_pso("embed_gather", err))) return false;
  if (!(pso_rmsnorm = make_pso("rmsnorm_centred_f16", err))) return false;
  if (!(pso_final_norm = make_pso("final_norm_centred_f32", err))) return false;
  if (!(pso_conv = make_pso("gdn_conv_silu", err))) return false;
  if (!(pso_gates = make_pso("gdn_gates", err))) return false;
  if (!(pso_gates4 = make_pso("gdn_gates4", err))) return false;
  if (!(pso_l2 = make_pso("gdn_qk_l2", err))) return false;
  if (!(pso_delta = make_pso("gdn_delta", err))) return false;
  if (!(pso_delta_fast = make_pso("gdn_delta_fast", err))) return false;
  if (!(pso_delta_fast_h = make_pso("gdn_delta_fast_h", err))) return false;
  if (!(pso_gated_norm = make_pso("gated_norm", err))) return false;
  if (!(pso_attn_prep = make_pso("attn_prep", err))) return false;
  if (!(pso_gate_sig = make_pso("attn_gate_sig", err))) return false;
  if (!(pso_flash = make_pso("attn_flash_gqa", err))) return false;
  if (!(pso_gate_mul = make_pso("attn_gate_mul", err))) return false;
  if (!(pso_add = make_pso("add_f16", err))) return false;
  if (!(pso_swiglu = make_pso("swiglu_f16", err))) return false;
  if (!(pso_dbg_copy = make_pso("debug_copy_f16", err))) return false;
  if (!(pso_dbg_stats = make_pso("debug_row_stats", err))) return false;
  if (!(pso_fwht_q = make_pso("fwht_quant_256", err))) return false;
  if (!(pso_rmsnorm_add_fwht_q = make_pso("rmsnorm_centred_add_fwht_q_1024", err))) return false;
  if (!(pso_swiglu_fwht_q = make_pso("swiglu_fwht_q_3584", err))) return false;
  if (!(pso_gated_norm_fwht_q = make_pso("gated_norm_fwht_q", err))) return false;
  if (!(pso_attn_gate_sig_mul = make_pso("attn_gate_sig_mul", err))) return false;
  if (!(pso_attn_gate_fwht_q = make_pso("attn_gate_fwht_q", err))) return false;
  {
    const char* d = std::getenv("DEXTER_DEBUG_LAYERS");
    if (d && *d) {
      std::string v(d);
      std::transform(v.begin(), v.end(), v.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      debug_layers = !(v.empty() || v == "0" || v == "false" || v == "off" || v == "no");
    }
    if (const char* p = std::getenv("DEXTER_DEBUG_LAYERS_OUT")) debug_x_path = p;
    if (const char* p = std::getenv("DEXTER_DEBUG_ACT_OUT")) debug_act_path = p;
    if (const char* p = std::getenv("DEXTER_DEBUG_ACT_LAYER")) debug_act_layer = std::atoi(p);
    if (const char* p = std::getenv("DEXTER_DEBUG_ACT_DUMP")) debug_act_dump_path = p;
  }

  { const char* v = std::getenv("DEXTER_GDN_GATES_VARIANT"); if (v && *v) gdn_gates_variant = std::atoi(v); }
  // W8A8/HYBRID INT8 sidecar configuration:
  //   DEXTER_FP16=1         force the FP16 path (overrides everything below)
  //   DEXTER_LANG_INT8=0|1  explicit override; default is auto-enable when a
  //                         rotated (quant_mode 3, FWHT B=256) sidecar is present
  //   DEXTER_LANG_INT8_PATH (default: <weights_bin_dir>/weights_i8_lang.bin)
  //   DEXTER_LANG_INT8_SKIP (alias DEXTER_LANG_INT8_KEEP_FP16): comma list of
  //                         FP16 keep-list tokens (all|<op>|layerN|layerN.<op>|
  //                         gdn|attn|mlp). Default for the FWHT parity scheme:
  //                         "gdn,k_proj,v_proj,o_proj" (INT8 = 24 MLP pairs +
  //                         FullAttn q_proj; GDN, k/v/o and everything else
  //                         FP16); legacy unrotated sidecars default to
  //                         "layer0.in_proj_z".
  auto env_truthy = [](const char* s) {
    if (!s) return false;
    std::string v(s);
    std::transform(v.begin(), v.end(), v.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return !(v.empty() || v == "0" || v == "false" || v == "off" || v == "no");
  };
  const bool force_fp16 = env_truthy(std::getenv("DEXTER_FP16"));
  const char* e_int8 = std::getenv("DEXTER_LANG_INT8");
  const bool explicit_int8 = (e_int8 && *e_int8);
  bool want_int8 = explicit_int8 ? env_truthy(e_int8) : true;
  if (force_fp16) want_int8 = false;
  std::string sidecar_path;
  if (const char* p = std::getenv("DEXTER_LANG_INT8_PATH")) sidecar_path = p;
  if (sidecar_path.empty()) {
    const size_t slash = weights_path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? std::string(".") : weights_path.substr(0, slash);
    sidecar_path = dir + "/weights_i8_lang.bin";
  }
  int8_enabled = false;
  int8_rotation_b = 0;
  if (want_int8) {
    struct stat sst {};
    const bool exists = (::stat(sidecar_path.c_str(), &sst) == 0 && S_ISREG(sst.st_mode));
    if (exists) {
      std::string ierr;
      if (i8w.load(sidecar_path, &ierr)) {
        if (!explicit_int8 && i8w.rotation_b == 0) {
          // Auto-enable only the FWHT parity-clean sidecar; legacy unrotated
          // sidecars stay opt-in (DEXTER_LANG_INT8=1).
          i8w.reset();
        } else {
          int8_enabled = true;
          int8_rotation_b = i8w.rotation_b;
        }
      } else {
        std::fprintf(stderr, "[text] int8 sidecar load failed (%s): %s; using FP16\n",
                     sidecar_path.c_str(), ierr.c_str());
      }
    } else if (explicit_int8 && want_int8) {
      std::fprintf(stderr, "[text] DEXTER_LANG_INT8=1 but sidecar missing at %s; using FP16\n",
                   sidecar_path.c_str());
    }
  }
  const char* e_skip = std::getenv("DEXTER_LANG_INT8_SKIP");
  if (!e_skip || !*e_skip) e_skip = std::getenv("DEXTER_LANG_INT8_KEEP_FP16");
  // FWHT parity scheme: hybrid default runs the 24 MLP pairs (gate/up/down),
  // FullAttn q_proj and GDN in_proj_qkv/in_proj_z/out_proj in rotated INT8,
  // except GDN layer 1 in_proj_qkv/in_proj_z/out_proj, layer 2 in_proj_qkv/in_proj_z and FullAttn k/v/o which stay FP16
  // (parity-safe subset verified on all 19 golden fixtures + WS replay; adding
  // FullAttn k/v/o or any other GDN layer flips drag_slider_f001).
  // Legacy unrotated sidecars keep the old parity-verified default
  // (layer0.in_proj_z FP16).
  if (!e_skip || !*e_skip)
    e_skip = (int8_rotation_b > 0)
                 ? "k_proj,v_proj,o_proj,layer1.in_proj_qkv,layer1.in_proj_z,layer1.out_proj,layer2.in_proj_qkv,layer2.in_proj_z"
                 : "layer0.in_proj_z";
  skip = SkipSpec::parse(e_skip);

  // Backbone top-level tensors.
  const std::string lm = "model.vlm_with_expert.vlm.model.language_model.";
  embed_tokens = weight_buffer(weights, dev, weights.find(lm + "embed_tokens.weight"),
                               (lm + "embed_tokens.weight").c_str(), err);
  if (!embed_tokens) return false;
  state_proj_w = weight_buffer(weights, dev, weights.find("model.state_proj.weight"),
                               "model.state_proj.weight", err);
  if (!state_proj_w) return false;
  state_proj_b = weight_buffer(weights, dev, weights.find("model.state_proj.bias"),
                               "model.state_proj.bias", err);
  if (!state_proj_b) return false;
  {
    const WTensor* t = weights.find(lm + "norm.weight");
    if (!t || !t->is_fp32) {
      if (err) *err = "missing/fp32 language_model.norm.weight";
      return false;
    }
    final_norm_w = make_buffer(dev, t->data, tensor_bytes(t));
    if (final_norm_w) weights.drop_pages(t->data, tensor_bytes(t));
  }

  // Heads tensors (CPU fp32): copy out of the weights mmap into heap storage so
  // the mapping can be released once all Metal weight buffers are uploaded.
  {
    heads.head_storage.reserve(12);
    auto getf = [&](const char* n) -> const float* {
      const WTensor* t = weights.find(n);
      if (!t || !t->is_fp32) {
        if (err) *err = std::string("missing fp32 head tensor: ") + n;
        return nullptr;
      }
      size_t elems = 1;
      for (uint64_t d : t->shape) elems *= static_cast<size_t>(d);
      heads.head_storage.emplace_back(t->f32(), t->f32() + elems);
      return heads.head_storage.back().data();
    };
    if (!(heads.head_tokens = getf("model.head_tokens.weight"))) return false;
    if (!(heads.query_w = getf("model.pointer_head.query.weight"))) return false;
    if (!(heads.query_b = getf("model.pointer_head.query.bias"))) return false;
    if (!(heads.key_w = getf("model.pointer_head.key.weight"))) return false;
    if (!(heads.key_b = getf("model.pointer_head.key.bias"))) return false;
    if (!(heads.prompt_w = getf("model.pointer_head.prompt_query.weight"))) return false;
    if (!(heads.prompt_b = getf("model.pointer_head.prompt_query.bias"))) return false;
    if (!(heads.status_w = getf("model.task_status_head.projection.weight"))) return false;
    if (!(heads.status_b = getf("model.task_status_head.projection.bias"))) return false;
    if (!(heads.step_w = getf("model.step_expert.projection.weight"))) return false;
    if (!(heads.step_b = getf("model.step_expert.projection.bias"))) return false;
    auto stash = [](const float*& p, size_t n, std::vector<float>& dst) {
      dst.assign(p, p + n);
      p = dst.data();
    };
    stash(heads.head_tokens, 4 * 1024, heads.own_head_tokens);
    stash(heads.query_w, 256 * 2048, heads.own_query_w);
    stash(heads.query_b, 256, heads.own_query_b);
    stash(heads.key_w, 256 * 1026, heads.own_key_w);
    stash(heads.key_b, 256, heads.own_key_b);
    stash(heads.prompt_w, 256 * 1024, heads.own_prompt_w);
    stash(heads.prompt_b, 256, heads.own_prompt_b);
    stash(heads.status_w, 3 * 2048, heads.own_status_w);
    stash(heads.status_b, 3, heads.own_status_b);
    stash(heads.step_w, 7 * 2048, heads.own_step_w);
    stash(heads.step_b, 7, heads.own_step_b);
    heads.head_tokens_f16.resize(4 * 1024);
    for (int i = 0; i < 4 * 1024; ++i) heads.head_tokens_f16[i] = f32_to_f16_bits(heads.head_tokens[i]);
    head_tokens_f16_buf = make_buffer(dev, heads.head_tokens_f16.data(), heads.head_tokens_f16.size() * 2);
  }

  // Layers.
  for (int i = 0; i < kLayers; ++i) {
    LayerWeights& L = layers[i];
    L.full_attn = is_full_attention(i);
    auto buf = [&](const char* suffix, bool expect_fp32) -> id<MTLBuffer> {
      std::string name = layername(i, suffix);
      const WTensor* t = weights.find(name);
      if (!t) {
        if (err) *err = "missing tensor: " + name;
        return nil;
      }
      if (t->is_fp32 != expect_fp32) {
        if (err) *err = "unexpected dtype for " + name;
        return nil;
      }
      id<MTLBuffer> b = make_buffer(dev, t->data, tensor_bytes(t));
      if (b) weights.drop_pages(t->data, tensor_bytes(t));
      return b;
    };
    // Big linears: load int8 from the sidecar when enabled and not skipped,
    // otherwise upload the fp16 weight (FP16 fallback path).
    bool load_ok = true;
    auto gemm_w = [&](const char* suffix, const char* op, I8Weight& i8) -> id<MTLBuffer> {
      std::string name = layername(i, suffix);
      const WTensor* t = weights.find(name);
      if (!t) {
        if (err) *err = "missing tensor: " + name;
        load_ok = false;
        return nil;
      }
      if (t->is_fp32) {
        if (err) *err = "expected fp16 tensor: " + name;
        load_ok = false;
        return nil;
      }
      if (int8_enabled && !skip.should_skip(i, op)) {
        const I8Tensor* it = i8w.find(name);
        if (it) {
          if (t->shape.size() != 2 || static_cast<int64_t>(t->shape[0]) != it->N ||
              static_cast<int64_t>(t->shape[1]) != it->K) {
            if (err) *err = "int8 sidecar shape mismatch: " + name;
            load_ok = false;
            return nil;
          }
          i8.q = make_buffer(dev, it->q, static_cast<size_t>(it->N * it->K));
          i8.scale = make_buffer(dev, it->scale, static_cast<size_t>(it->N * 4));
          if (!i8.q || !i8.scale) {
            if (err) *err = "failed to upload int8 weight: " + name;
            load_ok = false;
            return nil;
          }
          i8.enabled = true;
          return nil;
        }
        // Not in sidecar: fall back to fp16 for this tensor.
      }
      id<MTLBuffer> b = weight_buffer(weights, dev, t, name.c_str(), err);
      if (!b) load_ok = false;
      return b;
    };
    if (!(L.in_norm = buf("input_layernorm.weight", true))) return false;
    if (!(L.post_norm = buf("post_attention_layernorm.weight", true))) return false;
    L.gate_w = gemm_w("mlp.gate_proj.weight", "gate_proj", L.i8_gate_w);
    L.up_w = gemm_w("mlp.up_proj.weight", "up_proj", L.i8_up_w);
    L.down_w = gemm_w("mlp.down_proj.weight", "down_proj", L.i8_down_w);
    if (!load_ok) return false;
    if (L.full_attn) {
      L.q_w = gemm_w("self_attn.q_proj.weight", "q_proj", L.i8_q_w);
      L.k_w = gemm_w("self_attn.k_proj.weight", "k_proj", L.i8_k_w);
      L.v_w = gemm_w("self_attn.v_proj.weight", "v_proj", L.i8_v_w);
      L.o_w = gemm_w("self_attn.o_proj.weight", "o_proj", L.i8_o_w);
      if (!load_ok) return false;
      if (!(L.q_norm = buf("self_attn.q_norm.weight", true))) return false;
      if (!(L.k_norm = buf("self_attn.k_norm.weight", true))) return false;
    } else {
      L.in_qkv_w = gemm_w("linear_attn.in_proj_qkv.weight", "in_proj_qkv", L.i8_in_qkv_w);
      L.in_z_w = gemm_w("linear_attn.in_proj_z.weight", "in_proj_z", L.i8_in_z_w);
      L.out_w = gemm_w("linear_attn.out_proj.weight", "out_proj", L.i8_out_w);
      if (!load_ok) return false;
      if (!(L.in_b_w = buf("linear_attn.in_proj_b.weight", false))) return false;
      if (!(L.in_a_w = buf("linear_attn.in_proj_a.weight", false))) return false;
      if (!(L.conv_w = buf("linear_attn.conv1d.weight", false))) return false;
      if (!(L.gdn_norm = buf("linear_attn.norm.weight", true))) return false;
      if (!(L.A_log = buf("linear_attn.A_log", true))) return false;
      if (!(L.dt_bias = buf("linear_attn.dt_bias", true))) return false;
    }
  }
  // All fp16 and int8 tensors have been copied into Metal buffers / head heap
  // storage; release the weights.bin and sidecar mmaps so their pages do not
  // linger in RSS (Phase 2.5 RSS fix).
  weights.unload();
  i8w.reset();
  // Every backbone weight is now in a Metal buffer and the fp32 heads have
  // been copied to owned vectors, so drop the weights.bin mapping entirely;
  // this releases its resident file-backed pages (embed_tokens + FP16 keep
  // list ~1 GB in the hybrid path) from RSS.
  weights.close();
  return true;
}

bool Impl::ensure_scratch(int cap, std::string* err) {
  if (scratch.cap >= cap) return true;
  auto mk = [&](size_t bytes, const char* name) -> id<MTLBuffer> {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b && err) *err = std::string("scratch allocation failed: ") + name;
    return b;
  };
  Scratch s;
  s.cap = cap;
  const size_t C = static_cast<size_t>(cap);
  bool ok = true;
  auto chk = [&](id<MTLBuffer> b) { if (!b) ok = false; };
  chk(s.x = mk(C * kHidden * 2, "x"));
  chk(s.h_norm = mk(C * kHidden * 2, "h_norm"));
  chk(s.mixed = mk(C * kGdnQkv * 2, "mixed"));
  chk(s.conv_qk = mk(C * 4096 * 2, "conv_qk"));
  chk(s.conv_v = mk(C * 2048 * 2, "conv_v"));
  chk(s.qf = mk(C * 2048 * 4, "qf"));
  chk(s.kf = mk(C * 2048 * 4, "kf"));
  chk(s.beta = mk(C * 16 * 4, "beta"));
  chk(s.decay = mk(C * 16 * 4, "decay"));
  chk(s.gdn_y = mk(C * 2048 * 4, "gdn_y"));
  chk(s.z = mk(C * 2048 * 2, "z"));
  chk(s.gated = mk(C * 2048 * 2, "gated"));
  chk(s.attn_out = mk(C * kHidden * 2, "attn_out"));
  chk(s.qg = mk(C * 4096 * 2, "qg"));
  chk(s.kproj = mk(C * 512 * 2, "kproj"));
  chk(s.vproj = mk(C * 512 * 2, "vproj"));
  chk(s.qn = mk(C * 2048 * 2, "qn"));
  chk(s.kn = mk(C * 512 * 2, "kn"));
  chk(s.gate_sig = mk(C * 2048 * 2, "gate_sig"));
  chk(s.attn_o = mk(C * 2048 * 2, "attn_o"));
  chk(s.gate_buf = mk(C * kMlp * 2, "gate_buf"));
  chk(s.up_buf = mk(C * kMlp * 2, "up_buf"));
  chk(s.mlp_out = mk(C * kHidden * 2, "mlp_out"));
  chk(s.hidden_f32 = mk(C * kHidden * 4, "hidden_f32"));
  chk(s.h_norm_q = mk(C * kHidden, "h_norm_q"));
  chk(s.gated_q = mk(C * 2048, "gated_q"));
  chk(s.swiglu_q = mk(C * kMlp, "swiglu_q"));
  chk(s.x_scale_norm = mk(C * 4, "x_scale_norm"));
  chk(s.x_scale_gated = mk(C * 4, "x_scale_gated"));
  chk(s.x_scale_swiglu = mk(C * 4, "x_scale_swiglu"));
  chk(s.qk_scale = mk(C * 16 * 2 * 4, "qk_scale"));
  if (debug_layers) {
    auto mkd = [&](size_t bytes, const char* name) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!b && err) *err = std::string("debug scratch allocation failed: ") + name;
      return b;
    };
    chk(s.dbg_x = mkd(C * kLayers * kHidden * 2, "dbg_x"));
    chk(s.dbg_stats = mkd(C * kLayers * kDbgSlots * 2 * 4, "dbg_stats"));
    if (debug_act_layer >= 0 && debug_act_layer < kLayers) {
      size_t elems = 0;
      for (int sl = 0; sl < kDbgSlots; ++sl) elems += static_cast<size_t>(kDbgSlotDims[sl]);
      chk(s.dbg_act = mkd(C * elems * 2, "dbg_act"));
    }
  }
  if (!ok) {
    if (err) *err = "failed to allocate Metal scratch buffers";
    return false;
  }
  scratch = s;
  return true;
}

void Impl::enc_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C,
                    int M, int N, int K) {
  struct GemmParams {
    int M, N, K;
  } gp{M, N, K};
  (void)use_bm128;
  const int BM = 64, BN = 128;
  [enc setComputePipelineState:pso_gemm64];
  [enc setBuffer:A offset:0 atIndex:0];
  [enc setBuffer:B offset:0 atIndex:1];
  [enc setBuffer:C offset:0 atIndex:2];
  [enc setBytes:&gp length:sizeof(gp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + BN - 1) / BN, (M + BM - 1) / BM, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Impl::enc_i8_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A_q, id<MTLBuffer> W_q,
                       id<MTLBuffer> w_scale, id<MTLBuffer> x_scale, id<MTLBuffer> C, int M, int N,
                       int K) {
  struct I8GemmParams {
    int M, N, K;
  } gp{M, N, K};
  // BM=32/BN=128 tile (halves per-thread accumulator registers vs 64x128,
  // ~1.1 ms faster language backbone at bit-identical int32 results).
  const int BM = 32, BN = 128;
  [enc setComputePipelineState:pso_gemm_i8];
  [enc setBuffer:A_q offset:0 atIndex:0];
  [enc setBuffer:W_q offset:0 atIndex:1];
  [enc setBuffer:w_scale offset:0 atIndex:2];
  [enc setBuffer:x_scale offset:0 atIndex:3];
  [enc setBuffer:C offset:0 atIndex:4];
  [enc setBytes:&gp length:sizeof(gp) atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake((N + BN - 1) / BN, (M + BM - 1) / BM, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Impl::enc_gemm_auto(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A_f16, id<MTLBuffer> A_q,
                         id<MTLBuffer> x_scale, id<MTLBuffer> W_f16, const I8Weight& i8,
                         id<MTLBuffer> C, int M, int N, int K) {
  if (i8.enabled) {
    enc_i8_gemm(enc, A_q, i8.q, i8.scale, x_scale, C, M, N, K);
  } else {
    enc_gemm(enc, A_f16, W_f16, C, M, N, K);
  }
}

void Impl::enc_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> w, id<MTLBuffer> out,
                       int rows, int dim, int in_stride, int out_stride, int in_off, int out_off, float eps,
                       bool final_f32) {
  struct NormParams {
    int rows, dim, in_stride, out_stride, in_offset, out_offset;
    float eps;
    int pad0;
  } np{rows, dim, in_stride, out_stride, in_off, out_off, eps, 0};
  [enc setComputePipelineState:final_f32 ? pso_final_norm : pso_rmsnorm];
  [enc setBuffer:in offset:0 atIndex:0];
  [enc setBuffer:w offset:0 atIndex:1];
  [enc setBuffer:out offset:0 atIndex:2];
  [enc setBytes:&np length:sizeof(np) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((rows + 0) / 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Impl::enc_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> out, int n) {
  struct ElemParams {
    int n;
  } ep{n};
  [enc setComputePipelineState:pso_add];
  [enc setBuffer:a offset:0 atIndex:0];
  [enc setBuffer:b offset:0 atIndex:1];
  [enc setBuffer:out offset:0 atIndex:2];
  [enc setBytes:&ep length:sizeof(ep) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Impl::enc_swiglu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> g, id<MTLBuffer> u, id<MTLBuffer> out,
                      int T, int D) {
  struct SwiGLUParams {
    int T, D;
  } sp{T, D};
  [enc setComputePipelineState:pso_swiglu];
  [enc setBuffer:g offset:0 atIndex:0];
  [enc setBuffer:u offset:0 atIndex:1];
  [enc setBuffer:out offset:0 atIndex:2];
  [enc setBytes:&sp length:sizeof(sp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((D + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Upload helper for per-run input arrays.
struct RunInputs {
  int T = 0, cap = 0;
  int frame_tokens = 0, fovea_tokens = 0;
  id<MTLBuffer> token_ids = nil, segment = nil, index = nil, projection_state = nil;
  id<MTLBuffer> frame_tokens_b = nil, fovea_tokens_b = nil;
  id<MTLBuffer> cos_tab = nil, sin_tab = nil;
};

static id<MTLBuffer> cached_upload(id<MTLDevice> dev, Impl::CachedBuf& cb, const void* data,
                                   size_t bytes) {
  if (bytes < 16) bytes = 16;
  if (!cb.b || cb.cap < bytes) {
    cb.b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    cb.cap = bytes;
  }
  if (!cb.b) return nil;
  if (data && bytes > 0) std::memcpy(cb.b.contents, data, bytes);
  return cb.b;
}

bool prepare_inputs(Impl* I, const TextInputs& in, RunInputs& r, std::string* err,
                    const void* frame_tokens_dev = nullptr, int frame_tokens_dev_n = 0,
                    const void* fovea_tokens_dev = nullptr, int fovea_tokens_dev_n = 0) {
  const int T = in.seq_len;
  const bool use_frame_dev =
      frame_tokens_dev != nullptr && in.frame_tokens > 0 && frame_tokens_dev_n == in.frame_tokens;
  const bool use_fovea_dev =
      fovea_tokens_dev != nullptr && in.fovea_tokens > 0 && fovea_tokens_dev_n == in.fovea_tokens;
  if (T <= 0 || !in.segment || !in.index || !in.positions || !in.projection_state ||
      (!use_frame_dev && !in.vit_frame_tokens) || (!use_fovea_dev && !in.vit_fovea_tokens)) {
    if (err) *err = "invalid TextInputs (null pointer or seq_len<=0)";
    return false;
  }
  r.T = T;
  r.cap = (T + 127) & ~127;
  r.frame_tokens = in.frame_tokens;
  r.fovea_tokens = in.fovea_tokens;

  int max_text_idx = -1;
  for (int t = 0; t < T; ++t) {
    if (in.segment[t] == 0) max_text_idx = std::max(max_text_idx, in.index[t]);
  }
  const int text_count = max_text_idx + 1;
  if (max_text_idx >= 0) {
    if (!in.token_ids) {
      if (err) *err = "token_ids is null but TEXT tokens exist";
      return false;
    }
    r.token_ids = cached_upload(I->dev, I->in_token_ids, in.token_ids,
                                static_cast<size_t>(text_count) * sizeof(int32_t));
  } else {
    int dummy = 0;
    r.token_ids = cached_upload(I->dev, I->in_token_ids, &dummy, sizeof(int32_t));
  }
  r.segment = cached_upload(I->dev, I->in_segment, in.segment,
                            static_cast<size_t>(T) * sizeof(int32_t));
  r.index = cached_upload(I->dev, I->in_index, in.index,
                          static_cast<size_t>(T) * sizeof(int32_t));
  r.projection_state = cached_upload(I->dev, I->in_proj_state, in.projection_state,
                                     static_cast<size_t>(kStateRows * 5) * sizeof(float));

  const size_t frame_n = static_cast<size_t>(std::max(r.frame_tokens, 1)) * kHidden;
  const size_t fovea_n = static_cast<size_t>(std::max(r.fovea_tokens, 1)) * kHidden;
  if (use_frame_dev) {
    r.frame_tokens_b = (__bridge id<MTLBuffer>)frame_tokens_dev;
  } else {
    r.frame_tokens_b = cached_upload(I->dev, I->in_frame, in.vit_frame_tokens,
                                     frame_n * sizeof(float));
  }
  if (use_fovea_dev) {
    r.fovea_tokens_b = (__bridge id<MTLBuffer>)fovea_tokens_dev;
  } else {
    r.fovea_tokens_b = cached_upload(I->dev, I->in_fovea, in.vit_fovea_tokens,
                                     fovea_n * sizeof(float));
  }

  // MRoPE tables (fp16, [T,32]) per spec §2.5. Positions are deterministic
  // given the sequence layout, so identical consecutive layouts reuse the
  // cached table/device buffer without trig or upload.
  const size_t pos_elems = static_cast<size_t>(T) * 3;
  const bool rope_cached =
      I->rope_T_cache == T && I->rope_pos_cache.size() == pos_elems &&
      I->in_cos.b != nil && I->in_sin.b != nil &&
      std::memcmp(I->rope_pos_cache.data(), in.positions,
                  pos_elems * sizeof(int32_t)) == 0;
  if (rope_cached) {
    r.cos_tab = I->in_cos.b;
    r.sin_tab = I->in_sin.b;
    return true;
  }
  std::vector<uint16_t> cos_h(static_cast<size_t>(T) * 32), sin_h(static_cast<size_t>(T) * 32);
  float inv[32];
  for (int i = 0; i < 32; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(kRotaryDim);
    inv[i] = 1.0f / std::pow(1e7f, exponent);
  }
  int max_pos = 0, min_pos = 0;
  for (int t = 0; t < T; ++t) {
    const int32_t* pos = in.positions + static_cast<size_t>(t) * 3;
    for (int a = 0; a < 3; ++a) {
      if (pos[a] > max_pos) max_pos = pos[a];
      if (pos[a] < min_pos) min_pos = pos[a];
    }
  }
  if (min_pos >= 0 && max_pos <= 8192) {
    // Positions are small integers repeated across tokens; compute sin/cos
    // once per distinct position value instead of 2*T*32 transcendental calls.
    const size_t np = static_cast<size_t>(max_pos) + 1;
    std::vector<uint8_t> used(np, 0);
    for (int t = 0; t < T; ++t) {
      const int32_t* pos = in.positions + static_cast<size_t>(t) * 3;
      used[pos[0]] = 1;
      used[pos[1]] = 1;
      used[pos[2]] = 1;
    }
    std::vector<uint16_t> cosp(np * 32), sinp(np * 32);
    for (int p = 0; p <= max_pos; ++p) {
      if (!used[p]) continue;
      for (int j = 0; j < 32; ++j) {
        const float f = static_cast<float>(p) * inv[j];
        cosp[static_cast<size_t>(p) * 32 + j] = f32_to_f16_bits(std::cos(f));
        sinp[static_cast<size_t>(p) * 32 + j] = f32_to_f16_bits(std::sin(f));
      }
    }
    for (int t = 0; t < T; ++t) {
      const int32_t* pos = in.positions + static_cast<size_t>(t) * 3;
      for (int j = 0; j < 32; ++j) {
        int axis = 0;
        if (j < 33 && (j % 3) == 1) axis = 1;
        else if (j < 30 && (j % 3) == 2) axis = 2;
        const int p = pos[axis];
        cos_h[static_cast<size_t>(t) * 32 + j] = cosp[static_cast<size_t>(p) * 32 + j];
        sin_h[static_cast<size_t>(t) * 32 + j] = sinp[static_cast<size_t>(p) * 32 + j];
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      const int32_t* pos = in.positions + static_cast<size_t>(t) * 3;
      for (int j = 0; j < 32; ++j) {
        int axis = 0;
        // MROPE_OFFSETS=(1,2); row1 span [1,33) step 3; row2 span [2,30) step 3.
        if (j < 33 && (j % 3) == 1) axis = 1;
        else if (j < 30 && (j % 3) == 2) axis = 2;
        const float f = static_cast<float>(pos[axis]) * inv[j];
        cos_h[static_cast<size_t>(t) * 32 + j] = f32_to_f16_bits(std::cos(f));
        sin_h[static_cast<size_t>(t) * 32 + j] = f32_to_f16_bits(std::sin(f));
      }
    }
  }
  r.cos_tab = cached_upload(I->dev, I->in_cos, cos_h.data(), cos_h.size() * 2);
  r.sin_tab = cached_upload(I->dev, I->in_sin, sin_h.data(), sin_h.size() * 2);
  if (r.cos_tab && r.sin_tab) {
    I->rope_pos_cache.assign(in.positions, in.positions + pos_elems);
    I->rope_T_cache = T;
  }
  return true;
}

void encode_embed(Impl* I, id<MTLComputeCommandEncoder> enc, const RunInputs& r, id<MTLBuffer> out,
                  id<MTLComputePipelineState> embed_pso = nil) {
  struct EmbedParams {
    int T, frame_tokens, fovea_tokens;
  } ep{r.T, r.frame_tokens, r.fovea_tokens};
  [enc setComputePipelineState:embed_pso ? embed_pso : I->pso_embed];
  [enc setBuffer:r.token_ids offset:0 atIndex:0];
  [enc setBuffer:r.segment offset:0 atIndex:1];
  [enc setBuffer:r.index offset:0 atIndex:2];
  [enc setBuffer:r.projection_state offset:0 atIndex:3];
  [enc setBuffer:r.frame_tokens_b offset:0 atIndex:4];
  [enc setBuffer:r.fovea_tokens_b offset:0 atIndex:5];
  [enc setBuffer:I->embed_tokens offset:0 atIndex:6];
  [enc setBuffer:I->state_proj_w offset:0 atIndex:7];
  [enc setBuffer:I->state_proj_b offset:0 atIndex:8];
  [enc setBuffer:I->head_tokens_f16_buf offset:0 atIndex:9];
  [enc setBuffer:out offset:0 atIndex:10];
  [enc setBytes:&ep length:sizeof(ep) atIndex:11];
  [enc dispatchThreadgroups:MTLSizeMake(4, r.T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool Impl::run_embed_impl(const TextInputs& in, std::vector<float>& embeds, std::string* err) {
  RunInputs r;
  if (!prepare_inputs(this, in, r, err)) return false;
  if (!ensure_scratch(r.cap, err)) return false;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  encode_embed(this, enc, r, scratch.x);
  [enc endEncoding];
  // Convert x (half) to float on CPU after completion.
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    if (err) *err = "embed command buffer failed: " + g_error_localized(cb.error);
    return false;
  }
  const uint16_t* xh = static_cast<const uint16_t*>(scratch.x.contents);
  embeds.resize(static_cast<size_t>(r.T) * kHidden);
  for (size_t i = 0; i < embeds.size(); ++i) embeds[i] = f16_bits_to_f32(xh[i]);
  return true;
}

bool Impl::run_backbone_impl(const TextInputs& in, std::vector<float>* hidden, StepResult* res_out,
                             std::string* err, id<MTLCommandBuffer> ext_cb,
                             void* embed_pso_override, const void* frame_tokens_dev,
                             int frame_tokens_dev_n, const void* fovea_tokens_dev,
                             int fovea_tokens_dev_n) {
  RunInputs r;
  if (!prepare_inputs(this, in, r, err, frame_tokens_dev, frame_tokens_dev_n, fovea_tokens_dev,
                      fovea_tokens_dev_n))
    return false;
  const int T = r.T;
  // Pre-size scratch for long task prompts so the first session call after the
  // warmup probe never reallocates ~130 MB mid-session.
  const int scratch_cap = r.cap < 1280 ? 1280 : r.cap;
  if (!ensure_scratch(scratch_cap, err)) return false;
  Scratch& s = scratch;

  id<MTLCommandBuffer> cb = ext_cb ? ext_cb : [queue commandBuffer];
  if (!cb) {
    if (err) *err = "failed to create command buffer";
    return false;
  }
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  id<MTLComputePipelineState> embed_pso =
      embed_pso_override ? (__bridge id<MTLComputePipelineState>)embed_pso_override : nil;
  encode_embed(this, enc, r, s.x, embed_pso);

  // Fused centred RMSNorm + W8A8 int8 activation quant (dim 1024).
  auto enc_rmsnorm_q = [&](id<MTLBuffer> inb, id<MTLBuffer> wb, id<MTLBuffer> outb,
                           id<MTLBuffer> outq, id<MTLBuffer> xs, int rows, int write_fp16) {
    struct NormParams {
      int rows, dim, in_stride, out_stride, in_offset, out_offset;
      float eps;
      int pad0;
    } np{rows, kHidden, kHidden, kHidden, 0, 0, 1e-6f, write_fp16};
    [enc setComputePipelineState:pso_rmsnorm_q];
    [enc setBuffer:inb offset:0 atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:outb offset:0 atIndex:2];
    [enc setBuffer:outq offset:0 atIndex:3];
    [enc setBuffer:xs offset:0 atIndex:4];
    [enc setBytes:&np length:sizeof(np) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  auto enc_rmsnorm_add_q = [&](int rows, id<MTLBuffer> resid, id<MTLBuffer> wb, int write_fp16) {
    struct NormParams {
      int rows, dim, in_stride, out_stride, in_offset, out_offset;
      float eps;
      int pad0;
    } np{rows, kHidden, kHidden, kHidden, 0, 0, 1e-6f, write_fp16};
    [enc setComputePipelineState:pso_rmsnorm_add_q];
    [enc setBuffer:s.x offset:0 atIndex:0];
    [enc setBuffer:resid offset:0 atIndex:1];
    [enc setBuffer:wb offset:0 atIndex:2];
    [enc setBuffer:s.h_norm offset:0 atIndex:3];
    [enc setBuffer:s.h_norm_q offset:0 atIndex:4];
    [enc setBuffer:s.x_scale_norm offset:0 atIndex:5];
    [enc setBytes:&np length:sizeof(np) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  auto enc_rmsnorm_add_fwht_q = [&](int rows, id<MTLBuffer> resid, id<MTLBuffer> wb) {
    struct NormParams {
      int rows, dim, in_stride, out_stride, in_offset, out_offset;
      float eps;
      int pad0;
    } np{rows, kHidden, kHidden, kHidden, 0, 0, 1e-6f, 1};
    [enc setComputePipelineState:pso_rmsnorm_add_fwht_q];
    [enc setBuffer:s.x offset:0 atIndex:0];
    [enc setBuffer:resid offset:0 atIndex:1];
    [enc setBuffer:wb offset:0 atIndex:2];
    [enc setBuffer:s.h_norm_q offset:0 atIndex:3];
    [enc setBuffer:s.x_scale_norm offset:0 atIndex:4];
    [enc setBytes:&np length:sizeof(np) atIndex:5];
    [enc setBuffer:s.h_norm offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  auto enc_dbg_stats = [&](int layer, int slot, id<MTLBuffer> src, int dim) {
    if (!debug_layers) return;
    struct DebugStatsParams { int rows; int dim; } sp{T, dim};
    const size_t off = (static_cast<size_t>(layer * kDbgSlots + slot) * static_cast<size_t>(T) * 2u) *
                       sizeof(float);
    [enc setComputePipelineState:pso_dbg_stats];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:s.dbg_stats offset:off atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  auto enc_dbg_act = [&](int layer, int slot, id<MTLBuffer> src) {
    if (!debug_layers || debug_act_layer != layer || !s.dbg_act) return;
    size_t elem_off = 0;
    for (int sl = 0; sl < slot; ++sl) elem_off += static_cast<size_t>(kDbgSlotDims[sl]);
    struct DebugCopyParams { long n; long dst_offset; long src_offset; } cp{
        static_cast<long>(T) * kDbgSlotDims[slot],
        static_cast<long>(elem_off) * T, 0};
    [enc setComputePipelineState:pso_dbg_copy];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:s.dbg_act offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cp.n + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  auto enc_dbg_copy_x = [&](int layer) {
    if (!debug_layers) return;
    struct DebugCopyParams { long n; long dst_offset; long src_offset; } cp{
        static_cast<long>(T) * kHidden, static_cast<long>(layer) * T * kHidden, 0};
    [enc setComputePipelineState:pso_dbg_copy];
    [enc setBuffer:s.x offset:0 atIndex:0];
    [enc setBuffer:s.dbg_x offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cp.n + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  auto enc_fwht_q = [&](id<MTLBuffer> src, id<MTLBuffer> qdst, id<MTLBuffer> sc, int K) {
    struct FwhtQuantParams { int rows; int K; } fp{T, K};
    [enc setComputePipelineState:pso_fwht_q];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:qdst offset:0 atIndex:1];
    [enc setBuffer:sc offset:0 atIndex:2];
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  bool layer_need_in_q[kLayers];
  for (int i = 0; i < kLayers; ++i) {
    const LayerWeights& L = layers[i];
    layer_need_in_q[i] = L.full_attn ? (L.i8_q_w.enabled || L.i8_k_w.enabled || L.i8_v_w.enabled)
                                     : (L.i8_in_qkv_w.enabled || L.i8_in_z_w.enabled);
  }
  for (int i = 0; i < kLayers; ++i) {
    const LayerWeights& L = layers[i];
    if (!L.full_attn) {
      // GatedDeltaNet layer
      const bool need_in_q = L.i8_in_qkv_w.enabled || L.i8_in_z_w.enabled;
      const bool fused_in_fwht =
          int8_rotation_b == 256 && need_in_q && int8_enabled && i > 0 && !debug_layers;
      if (fused_in_fwht) {
        enc_rmsnorm_add_fwht_q(T, s.mlp_out, L.in_norm);
      } else {
        if (need_in_q) {
          if (int8_enabled && i > 0 && !debug_layers)
            enc_rmsnorm_add_q(T, s.mlp_out, L.in_norm, 1);
          else if (int8_rotation_b == 256 && !debug_layers)
            enc_rmsnorm(enc, s.x, L.in_norm, s.h_norm, T, kHidden, kHidden, kHidden, 0, 0,
                        1e-6f, false);
          else
            enc_rmsnorm_q(s.x, L.in_norm, s.h_norm, s.h_norm_q, s.x_scale_norm, T, 1);
        } else
          enc_rmsnorm(enc, s.x, L.in_norm, s.h_norm, T, kHidden, kHidden, kHidden, 0, 0, 1e-6f, false);
        enc_dbg_stats(i, 0, s.h_norm, kHidden);
        enc_dbg_act(i, 0, s.h_norm);
        if (int8_rotation_b == 256 && need_in_q)
          enc_fwht_q(s.h_norm, s.h_norm_q, s.x_scale_norm, kHidden);
      }
      enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.in_qkv_w, L.i8_in_qkv_w, s.mixed, T,
                    kGdnQkv, kHidden);
      enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.in_z_w, L.i8_in_z_w, s.z, T, 2048,
                    kHidden);
      {
        struct GdnGateParams { int T; } gp{T};
        [enc setComputePipelineState:(gdn_gates_variant == 1) ? pso_gates4 : pso_gates];
        [enc setBuffer:s.h_norm offset:0 atIndex:0];
        [enc setBuffer:L.in_b_w offset:0 atIndex:1];
        [enc setBuffer:L.in_a_w offset:0 atIndex:2];
        [enc setBuffer:L.A_log offset:0 atIndex:3];
        [enc setBuffer:L.dt_bias offset:0 atIndex:4];
        [enc setBuffer:s.beta offset:0 atIndex:5];
        [enc setBuffer:s.decay offset:0 atIndex:6];
        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
        if (gdn_gates_variant == 1)
          [enc dispatchThreadgroups:MTLSizeMake((T + 3) / 4, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else
          [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      {
        struct ConvParams { int T, C; } cp{T, kGdnQkv};
        if (int8_enabled) {
          [enc setComputePipelineState:pso_conv_l2];
          [enc setBuffer:s.mixed offset:0 atIndex:0];
          [enc setBuffer:L.conv_w offset:0 atIndex:1];
          [enc setBuffer:s.conv_qk offset:0 atIndex:2];
          [enc setBuffer:s.conv_v offset:0 atIndex:3];
          [enc setBytes:&cp length:sizeof(cp) atIndex:4];
          [enc setBuffer:s.qk_scale offset:0 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(48, (T + 15) / 16, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_conv];
          [enc setBuffer:s.mixed offset:0 atIndex:0];
          [enc setBuffer:L.conv_w offset:0 atIndex:1];
          [enc setBuffer:s.conv_qk offset:0 atIndex:2];
          [enc setBuffer:s.conv_v offset:0 atIndex:3];
          [enc setBytes:&cp length:sizeof(cp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(kGdnQkv / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          struct L2Params { int T; } lp{T};
          [enc setComputePipelineState:pso_l2];
          [enc setBuffer:s.conv_qk offset:0 atIndex:0];
          [enc setBuffer:s.qf offset:0 atIndex:1];
          [enc setBuffer:s.kf offset:0 atIndex:2];
          [enc setBytes:&lp length:sizeof(lp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(T, 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }
      const bool fused_gated_fwht =
          int8_rotation_b == 256 && L.i8_out_w.enabled && !debug_layers;
      {
        struct GdnDeltaParams { int T; } dp{T};
        if (int8_enabled) {
          [enc setComputePipelineState:(fused_gated_fwht ? pso_delta_fast_h : pso_delta_fast)];
          [enc setBuffer:s.conv_qk offset:0 atIndex:0];
          [enc setBuffer:s.qk_scale offset:0 atIndex:1];
          [enc setBuffer:s.conv_v offset:0 atIndex:2];
          [enc setBuffer:s.decay offset:0 atIndex:3];
          [enc setBuffer:s.beta offset:0 atIndex:4];
          [enc setBuffer:s.gdn_y offset:0 atIndex:5];
          [enc setBytes:&dp length:sizeof(dp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_delta];
          [enc setBuffer:s.qf offset:0 atIndex:0];
          [enc setBuffer:s.kf offset:0 atIndex:1];
          [enc setBuffer:s.conv_v offset:0 atIndex:2];
          [enc setBuffer:s.decay offset:0 atIndex:3];
          [enc setBuffer:s.beta offset:0 atIndex:4];
          [enc setBuffer:s.gdn_y offset:0 atIndex:5];
          [enc setBytes:&dp length:sizeof(dp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1, 32, 16) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }
      {
        struct GdnDeltaParams { int T; } gp{T};
        if (fused_gated_fwht) {
          struct GatedNormParams { int T; int write_out; } gnp{T, 0};
          [enc setComputePipelineState:pso_gated_norm_fwht_q];
          [enc setBuffer:s.gdn_y offset:0 atIndex:0];
          [enc setBuffer:s.z offset:0 atIndex:1];
          [enc setBuffer:L.gdn_norm offset:0 atIndex:2];
          [enc setBuffer:s.gated_q offset:0 atIndex:3];
          [enc setBuffer:s.x_scale_gated offset:0 atIndex:4];
          [enc setBytes:&gnp length:sizeof(gnp) atIndex:5];
          [enc setBuffer:s.gated offset:0 atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (L.i8_out_w.enabled) {
          struct GatedNormParams { int T; int write_out; } gnp{
              T, (debug_layers || int8_rotation_b == 256) ? 1 : 0};
          [enc setComputePipelineState:pso_gated_norm_q];
          [enc setBuffer:s.gdn_y offset:0 atIndex:0];
          [enc setBuffer:s.z offset:0 atIndex:1];
          [enc setBuffer:L.gdn_norm offset:0 atIndex:2];
          [enc setBuffer:s.gated offset:0 atIndex:3];
          [enc setBuffer:s.gated_q offset:0 atIndex:4];
          [enc setBuffer:s.x_scale_gated offset:0 atIndex:5];
          [enc setBytes:&gnp length:sizeof(gnp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_gated_norm];
          [enc setBuffer:s.gdn_y offset:0 atIndex:0];
          [enc setBuffer:s.z offset:0 atIndex:1];
          [enc setBuffer:L.gdn_norm offset:0 atIndex:2];
          [enc setBuffer:s.gated offset:0 atIndex:3];
          [enc setBytes:&gp length:sizeof(gp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(T, 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }
      enc_dbg_stats(i, 1, s.gated, 2048);
      enc_dbg_act(i, 1, s.gated);
      if (!fused_gated_fwht && int8_rotation_b == 256 && L.i8_out_w.enabled)
        enc_fwht_q(s.gated, s.gated_q, s.x_scale_gated, 2048);
      enc_gemm_auto(enc, s.gated, s.gated_q, s.x_scale_gated, L.out_w, L.i8_out_w, s.attn_out, T,
                    kHidden, 2048);
    } else {
      // FullAttention layer
      const bool need_in_q = L.i8_q_w.enabled || L.i8_k_w.enabled || L.i8_v_w.enabled;
      const int wf = (L.i8_q_w.enabled && L.i8_k_w.enabled && L.i8_v_w.enabled && !debug_layers &&
                      int8_rotation_b == 0)
                         ? 0
                         : 1;
      const bool fused_in_fwht =
          int8_rotation_b == 256 && need_in_q && int8_enabled && i > 0 && !debug_layers;
      if (fused_in_fwht) {
        enc_rmsnorm_add_fwht_q(T, s.mlp_out, L.in_norm);
      } else {
        if (need_in_q) {
          if (int8_enabled && i > 0 && !debug_layers)
            enc_rmsnorm_add_q(T, s.mlp_out, L.in_norm, wf);
          else if (int8_rotation_b == 256 && !debug_layers)
            enc_rmsnorm(enc, s.x, L.in_norm, s.h_norm, T, kHidden, kHidden, kHidden, 0, 0,
                        1e-6f, false);
          else
            enc_rmsnorm_q(s.x, L.in_norm, s.h_norm, s.h_norm_q, s.x_scale_norm, T, wf);
        } else
          enc_rmsnorm(enc, s.x, L.in_norm, s.h_norm, T, kHidden, kHidden, kHidden, 0, 0, 1e-6f, false);
        enc_dbg_stats(i, 0, s.h_norm, kHidden);
        enc_dbg_act(i, 0, s.h_norm);
        if (int8_rotation_b == 256 && need_in_q)
          enc_fwht_q(s.h_norm, s.h_norm_q, s.x_scale_norm, kHidden);
      }
      enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.q_w, L.i8_q_w, s.qg, T, 4096,
                    kHidden);
      enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.k_w, L.i8_k_w, s.kproj, T, 512,
                    kHidden);
      enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.v_w, L.i8_v_w, s.vproj, T, 512,
                    kHidden);
      {
        struct AttnPrepParams { int T; } ap{T};
        [enc setComputePipelineState:pso_attn_prep];
        [enc setBuffer:s.qg offset:0 atIndex:0];
        [enc setBuffer:s.kproj offset:0 atIndex:1];
        [enc setBuffer:L.q_norm offset:0 atIndex:2];
        [enc setBuffer:L.k_norm offset:0 atIndex:3];
        [enc setBuffer:r.cos_tab offset:0 atIndex:4];
        [enc setBuffer:r.sin_tab offset:0 atIndex:5];
        [enc setBuffer:s.qn offset:0 atIndex:6];
        [enc setBuffer:s.kn offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 10, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      const bool use_flash_gate = int8_enabled && !L.i8_o_w.enabled;
      const bool attn_fuse_gate_fwht =
          int8_rotation_b == 256 && L.i8_o_w.enabled && !debug_layers;
      const bool attn_fuse_gate_sig = !L.i8_o_w.enabled && !use_flash_gate;
      if (!use_flash_gate && !attn_fuse_gate_fwht && !attn_fuse_gate_sig) {
        struct GateParams { int T; } gp{T};
        [enc setComputePipelineState:pso_gate_sig];
        [enc setBuffer:s.qg offset:0 atIndex:0];
        [enc setBuffer:s.gate_sig offset:0 atIndex:1];
        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      {
        struct FlashParams { int T; float scale; int apply_gate; } fp{
            T, 1.0f / 16.0f, use_flash_gate ? 1 : 0};
        if (int8_enabled) {
          [enc setComputePipelineState:pso_flash_mpp];
          [enc setBuffer:s.qn offset:0 atIndex:0];
          [enc setBuffer:s.kn offset:0 atIndex:1];
          [enc setBuffer:s.vproj offset:0 atIndex:2];
          [enc setBuffer:(use_flash_gate ? s.gated : s.attn_o) offset:0 atIndex:3];
          [enc setBytes:&fp length:sizeof(fp) atIndex:4];
          [enc setBuffer:s.qg offset:0 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((T + 31) / 32, kAttnHeads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_flash];
          [enc setBuffer:s.qn offset:0 atIndex:0];
          [enc setBuffer:s.kn offset:0 atIndex:1];
          [enc setBuffer:s.vproj offset:0 atIndex:2];
          [enc setBuffer:s.attn_o offset:0 atIndex:3];
          [enc setBytes:&fp length:sizeof(fp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((T + 3) / 4, kAttnHeads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      }
      if (!use_flash_gate) {
        struct GateParams { int T; } gp{T};
        if (attn_fuse_gate_fwht) {
          [enc setComputePipelineState:pso_attn_gate_fwht_q];
          [enc setBuffer:s.qg offset:0 atIndex:0];
          [enc setBuffer:s.attn_o offset:0 atIndex:1];
          [enc setBuffer:s.gated_q offset:0 atIndex:2];
          [enc setBuffer:s.x_scale_gated offset:0 atIndex:3];
          [enc setBytes:&gp length:sizeof(gp) atIndex:4];
          [enc setBuffer:s.gated offset:0 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (attn_fuse_gate_sig) {
          [enc setComputePipelineState:pso_attn_gate_sig_mul];
          [enc setBuffer:s.qg offset:0 atIndex:0];
          [enc setBuffer:s.attn_o offset:0 atIndex:1];
          [enc setBuffer:s.gated offset:0 atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (L.i8_o_w.enabled) {
          struct GateMulParams { int T; int write_out; } gmp{
              T, (debug_layers || int8_rotation_b == 256) ? 1 : 0};
          [enc setComputePipelineState:pso_gate_mul_q];
          [enc setBuffer:s.attn_o offset:0 atIndex:0];
          [enc setBuffer:s.gate_sig offset:0 atIndex:1];
          [enc setBuffer:s.gated offset:0 atIndex:2];
          [enc setBuffer:s.gated_q offset:0 atIndex:3];
          [enc setBuffer:s.x_scale_gated offset:0 atIndex:4];
          [enc setBytes:&gmp length:sizeof(gmp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_gate_mul];
          [enc setBuffer:s.attn_o offset:0 atIndex:0];
          [enc setBuffer:s.gate_sig offset:0 atIndex:1];
          [enc setBuffer:s.gated offset:0 atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      enc_dbg_stats(i, 1, s.gated, 2048);
      enc_dbg_act(i, 1, s.gated);
      if (!use_flash_gate && !attn_fuse_gate_fwht && int8_rotation_b == 256 &&
          L.i8_o_w.enabled)
        enc_fwht_q(s.gated, s.gated_q, s.x_scale_gated, 2048);
      enc_gemm_auto(enc, s.gated, s.gated_q, s.x_scale_gated, L.o_w, L.i8_o_w, s.attn_out, T,
                    kHidden, 2048);
    }

    // post attention norm + MLP (residual add fused into the int8 norm)
    const bool need_post_q = L.i8_gate_w.enabled || L.i8_up_w.enabled;
    const bool fused_post_fwht = int8_rotation_b == 256 && !debug_layers && need_post_q &&
                                 L.i8_gate_w.enabled && L.i8_up_w.enabled;
    if (fused_post_fwht) {
      struct NormParams {
        int rows, dim, in_stride, out_stride, in_offset, out_offset;
        float eps;
        int pad0;
      } np{T, kHidden, kHidden, kHidden, 0, 0, 1e-6f, 0};
      [enc setComputePipelineState:pso_rmsnorm_add_fwht_q];
      [enc setBuffer:s.x offset:0 atIndex:0];
      [enc setBuffer:s.attn_out offset:0 atIndex:1];
      [enc setBuffer:L.post_norm offset:0 atIndex:2];
      [enc setBuffer:s.h_norm_q offset:0 atIndex:3];
      [enc setBuffer:s.x_scale_norm offset:0 atIndex:4];
      [enc setBytes:&np length:sizeof(np) atIndex:5];
      [enc setBuffer:s.h_norm offset:0 atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      if (int8_enabled && need_post_q) {
        enc_rmsnorm_add_q(
            T, s.attn_out, L.post_norm,
            (L.i8_gate_w.enabled && L.i8_up_w.enabled && !debug_layers && int8_rotation_b == 0)
                ? 0
                : 1);
      } else {
        enc_add(enc, s.x, s.attn_out, s.x, T * kHidden);
        enc_rmsnorm(enc, s.x, L.post_norm, s.h_norm, T, kHidden, kHidden, kHidden, 0, 0, 1e-6f,
                    false);
      }
      enc_dbg_stats(i, 2, s.h_norm, kHidden);
      enc_dbg_act(i, 2, s.h_norm);
      if (int8_rotation_b == 256 && need_post_q)
        enc_fwht_q(s.h_norm, s.h_norm_q, s.x_scale_norm, kHidden);
    }
    enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.gate_w, L.i8_gate_w, s.gate_buf, T,
                  kMlp, kHidden);
    enc_gemm_auto(enc, s.h_norm, s.h_norm_q, s.x_scale_norm, L.up_w, L.i8_up_w, s.up_buf, T, kMlp,
                  kHidden);
    const bool fused_swiglu_fwht =
        int8_rotation_b == 256 && !debug_layers && L.i8_down_w.enabled;
    if (fused_swiglu_fwht) {
      struct SwiGLUFwhtParams { int T; } fp{T};
      [enc setComputePipelineState:pso_swiglu_fwht_q];
      [enc setBuffer:s.gate_buf offset:0 atIndex:0];
      [enc setBuffer:s.up_buf offset:0 atIndex:1];
      [enc setBuffer:s.swiglu_q offset:0 atIndex:2];
      [enc setBuffer:s.x_scale_swiglu offset:0 atIndex:3];
      [enc setBytes:&fp length:sizeof(fp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      if (L.i8_down_w.enabled) {
        struct SwiGLUQParams { int T, D, write_out; } sp{
            T, kMlp, (debug_layers || int8_rotation_b == 256) ? 1 : 0};
        [enc setComputePipelineState:pso_swiglu_q];
        [enc setBuffer:s.gate_buf offset:0 atIndex:0];
        [enc setBuffer:s.up_buf offset:0 atIndex:1];
        [enc setBuffer:s.gate_buf offset:0 atIndex:2];
        [enc setBuffer:s.swiglu_q offset:0 atIndex:3];
        [enc setBuffer:s.x_scale_swiglu offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        enc_swiglu(enc, s.gate_buf, s.up_buf, s.gate_buf, T, kMlp);
      }
      enc_dbg_stats(i, 3, s.gate_buf, kMlp);
      enc_dbg_act(i, 3, s.gate_buf);
      if (int8_rotation_b == 256 && L.i8_down_w.enabled)
        enc_fwht_q(s.gate_buf, s.swiglu_q, s.x_scale_swiglu, kMlp);
    }
    enc_gemm_auto(enc, s.gate_buf, s.swiglu_q, s.x_scale_swiglu, L.down_w, L.i8_down_w, s.mlp_out,
                  T, kHidden, kMlp);
    // residual: x += mlp_out (deferred into next layer's input norm when int8)
    const bool defer_mlp_add =
        int8_enabled && (i + 1 < kLayers) && layer_need_in_q[i + 1] && !debug_layers;
    if (!defer_mlp_add) enc_add(enc, s.x, s.mlp_out, s.x, T * kHidden);
    enc_dbg_copy_x(i);
  }

  enc_rmsnorm(enc, s.x, final_norm_w, s.hidden_f32, T, kHidden, kHidden, kHidden, 0, 0, 1e-6f, true);
  [enc endEncoding];
  // External command buffer mode (single-CB pipeline): caller commits/waits
  // and then calls run_heads_after_backbone on hidden_f32.
  if (ext_cb) return true;
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    if (err) *err = "backbone command buffer failed: " + g_error_localized(cb.error);
    return false;
  }
  const float* out = static_cast<const float*>(s.hidden_f32.contents);
  if (hidden) hidden->assign(out, out + static_cast<size_t>(T) * kHidden);
  if (res_out && !run_heads_impl(in, out, *res_out, err)) return false;

  if (debug_layers) {
    const std::string xpath =
        debug_x_path.empty() ? std::string("/tmp/dexter_debug_x.bin") : debug_x_path;
    FILE* xf = std::fopen(xpath.c_str(), "wb");
    if (xf) {
      std::fwrite(s.dbg_x.contents, 1,
                  static_cast<size_t>(T) * kHidden * 2u * static_cast<size_t>(kLayers), xf);
      std::fclose(xf);
    } else {
      std::fprintf(stderr, "[text] debug: cannot write %s\n", xpath.c_str());
    }
    FILE* af = nullptr;
    if (!debug_act_path.empty()) af = std::fopen(debug_act_path.c_str(), "w");
    if (af) std::fprintf(af, "layer,slot,rows,dim,max_ratio,mean_ratio,p95_ratio,max_abs,mean_rms\n");
    const float* st = static_cast<const float*>(s.dbg_stats.contents);
    for (int l = 0; l < kLayers; ++l) {
      for (int sl = 0; sl < kDbgSlots; ++sl) {
        const float* sp = st + (static_cast<size_t>(l * kDbgSlots + sl) * static_cast<size_t>(T) * 2u);
        const int dim = kDbgSlotDims[sl];
        std::vector<double> ratios;
        ratios.reserve(T);
        double max_ratio = 0.0, mean_ratio = 0.0, max_abs = 0.0, mean_rms = 0.0;
        for (int row = 0; row < T; ++row) {
          const double mx = sp[static_cast<size_t>(row) * 2u];
          const double rms = sp[static_cast<size_t>(row) * 2u + 1u];
          const double r = rms > 1e-12 ? mx / rms : 0.0;
          ratios.push_back(r);
          max_ratio = std::max(max_ratio, r);
          mean_ratio += r;
          max_abs = std::max(max_abs, mx);
          mean_rms += rms;
        }
        mean_ratio /= T;
        mean_rms /= T;
        std::sort(ratios.begin(), ratios.end());
        const double p95 = ratios.empty()
                               ? 0.0
                               : ratios[std::min(ratios.size() - 1,
                                                 static_cast<size_t>(0.95 * ratios.size()))];
        std::printf(
            "DBGACT layer=%d slot=%s dim=%d rows=%d max_ratio=%.3f mean_ratio=%.3f "
            "p95_ratio=%.3f max_abs=%.4f mean_rms=%.4f\n",
            l, kDbgSlotNames[sl], dim, T, max_ratio, mean_ratio, p95, max_abs, mean_rms);
        if (af) {
          std::fprintf(af, "%d,%s,%d,%d,%.4f,%.4f,%.4f,%.5f,%.5f\n", l, kDbgSlotNames[sl], T, dim,
                       max_ratio, mean_ratio, p95, max_abs, mean_rms);
        }
      }
    }
    if (af) std::fclose(af);
    if (s.dbg_act && debug_act_layer >= 0 && debug_act_layer < kLayers) {
      size_t elems = 0;
      for (int sl = 0; sl < kDbgSlots; ++sl) elems += static_cast<size_t>(kDbgSlotDims[sl]);
      const std::string apath = debug_act_dump_path.empty()
                                    ? std::string("/tmp/dexter_debug_act.bin")
                                    : debug_act_dump_path;
      FILE* df = std::fopen(apath.c_str(), "wb");
      if (df) {
        std::fwrite(s.dbg_act.contents, 1, static_cast<size_t>(T) * elems * 2u, df);
        std::fclose(df);
      } else {
        std::fprintf(stderr, "[text] debug: cannot write %s\n", apath.c_str());
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// FP32 heads (CPU, Accelerate sgemm for projections).
// ---------------------------------------------------------------------------
void layernorm_row(const float* x, int n, float eps, float* out) {
  // Vectorized vDSP path (the 921 image-token rows dominated CPU heads time:
  // ~1.0 ms -> ~0.1 ms; parity verified on all golden fixtures).
  float sum = 0.0f;
  vDSP_sve(x, 1, &sum, static_cast<vDSP_Length>(n));
  const float negmean = -sum / static_cast<float>(n);
  vDSP_vsadd(x, 1, &negmean, out, 1, static_cast<vDSP_Length>(n));
  float ss = 0.0f;
  vDSP_svesq(out, 1, &ss, static_cast<vDSP_Length>(n));
  const float inv =
      1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  vDSP_vsmul(out, 1, &inv, out, 1, static_cast<vDSP_Length>(n));
}

inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

bool Impl::run_heads_impl(const TextInputs& in, const float* hidden, StepResult& res, std::string* err) {
  const int T = in.seq_len;
  const int P = in.prompt_len;
  if (T < 4 || !hidden || !in.image_positions || !in.image_sizes || !in.segment) {
    if (err) *err = "run_heads: invalid inputs";
    return false;
  }
  if (P <= 0 || P > T) {
    if (err) *err = "run_heads: invalid prompt_len";
    return false;
  }

  const bool dbg_heads = std::getenv("DEXTER_DEBUG_HEADS") != nullptr;
  auto now = []() { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  auto th0 = now();
  auto& hs = head_scratch;
  // status_vec = concat(H[T-4], H[T-3]); action_vec = concat(H[T-2], H[T-1])
  hs.status_vec.resize(2048);
  hs.action_vec.resize(2048);
  std::vector<float>& status_vec = hs.status_vec;
  std::vector<float>& action_vec = hs.action_vec;
  std::memcpy(status_vec.data(), hidden + static_cast<size_t>(T - 4) * 1024, 1024 * sizeof(float));
  std::memcpy(status_vec.data() + 1024, hidden + static_cast<size_t>(T - 3) * 1024, 1024 * sizeof(float));
  std::memcpy(action_vec.data(), hidden + static_cast<size_t>(T - 2) * 1024, 1024 * sizeof(float));
  std::memcpy(action_vec.data() + 1024, hidden + static_cast<size_t>(T - 1) * 1024, 1024 * sizeof(float));

  // Task status logits.
  for (int j = 0; j < 3; ++j) {
    double acc = 0.0;
    const float* w = heads.status_w + static_cast<size_t>(j) * 2048;
    for (int k = 0; k < 2048; ++k) acc += static_cast<double>(w[k]) * status_vec[k];
    res.status_logits[j] = static_cast<float>(acc) + heads.status_b[j];
  }
  {
    float mx = res.status_logits[0];
    for (int j = 1; j < 3; ++j) mx = std::max(mx, res.status_logits[j]);
    float sum = 0.0f;
    for (int j = 0; j < 3; ++j) {
      res.status_probs[j] = std::exp(res.status_logits[j] - mx);
      sum += res.status_probs[j];
    }
    for (int j = 0; j < 3; ++j) res.status_probs[j] /= sum;
  }

  // Step expert logits.
  for (int j = 0; j < 7; ++j) {
    double acc = 0.0;
    const float* w = heads.step_w + static_cast<size_t>(j) * 2048;
    for (int k = 0; k < 2048; ++k) acc += static_cast<double>(w[k]) * action_vec[k];
    const float v = static_cast<float>(acc) + heads.step_b[j];
    res.gesture_logits[j] = v;
  }
  const bool left_held = (2.0f * in.newest_state_raw[2] - 1.0f) > 0.0f;
  float masked[7];
  for (int j = 0; j < 7; ++j) masked[j] = res.gesture_logits[j];
  if (left_held) {
    masked[4] = -INFINITY;
    masked[5] = -INFINITY;
    masked[6] = -INFINITY;
  }
  int gesture = 0;
  for (int j = 1; j < 7; ++j) {
    if (masked[j] > masked[gesture]) gesture = j;
  }
  res.gesture = gesture;
  const auto th1 = now();

  // Pointer head.
  hs.action_normed.resize(2048);
  std::vector<float>& action_normed = hs.action_normed;
  layernorm_row(action_vec.data(), 2048, 1e-5f, action_normed.data());
  hs.query.resize(256);
  std::vector<float>& query = hs.query;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, 256, 2048, 1.0f, action_normed.data(), 2048,
              heads.query_w, 2048, 0.0f, query.data(), 256);
  for (int j = 0; j < 256; ++j) query[j] += heads.query_b[j];
  const auto th2 = now();

  // Image tokens: image_mask = all(image_sizes > 0).
  std::vector<int>& img_tokens = hs.img_tokens;
  img_tokens.clear();
  img_tokens.reserve(T);
  for (int t = 0; t < T; ++t) {
    if (in.image_sizes[2 * t] > 0.0f && in.image_sizes[2 * t + 1] > 0.0f) img_tokens.push_back(t);
  }
  const int N = static_cast<int>(img_tokens.size());
  if (N == 0) {
    if (err) *err = "pointer head: no image tokens";
    return false;
  }
  hs.img_normed.resize(static_cast<size_t>(N) * 1024);
  std::vector<float>& img_normed = hs.img_normed;
  for (int k = 0; k < N; ++k) {
    layernorm_row(hidden + static_cast<size_t>(img_tokens[k]) * 1024, 1024, 1e-5f,
                  img_normed.data() + static_cast<size_t>(k) * 1024);
  }
  const auto th3 = now();
  hs.key_in.resize(static_cast<size_t>(N) * 1026);
  std::vector<float>& key_in = hs.key_in;
  for (int k = 0; k < N; ++k) {
    float* row = key_in.data() + static_cast<size_t>(k) * 1026;
    std::memcpy(row, img_normed.data() + static_cast<size_t>(k) * 1024, 1024 * sizeof(float));
    const int t = img_tokens[k];
    row[1024] = in.image_positions[2 * t];
    row[1025] = in.image_positions[2 * t + 1];
  }
  const auto th4 = now();
  hs.key_out.resize(static_cast<size_t>(N) * 256);
  std::vector<float>& key_out = hs.key_out;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, 256, 1026, 1.0f, key_in.data(), 1026, heads.key_w, 1026,
              0.0f, key_out.data(), 256);
  for (int k = 0; k < N; ++k) {
    float* row = key_out.data() + static_cast<size_t>(k) * 256;
    for (int j = 0; j < 256; ++j) row[j] += heads.key_b[j];
  }
  const auto th5 = now();
  hs.prompt_normed.resize(static_cast<size_t>(P) * 1024);
  std::vector<float>& prompt_normed = hs.prompt_normed;
  for (int t = 0; t < P; ++t) {
    layernorm_row(hidden + static_cast<size_t>(t) * 1024, 1024, 1e-5f,
                  prompt_normed.data() + static_cast<size_t>(t) * 1024);
  }
  hs.pq.resize(static_cast<size_t>(P) * 256);
  std::vector<float>& pq = hs.pq;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, 256, 1024, 1.0f, prompt_normed.data(), 1024,
              heads.prompt_w, 1024, 0.0f, pq.data(), 256);
  for (int t = 0; t < P; ++t) {
    float* row = pq.data() + static_cast<size_t>(t) * 256;
    for (int j = 0; j < 256; ++j) row[j] += heads.prompt_b[j];
  }
  const int Q = P + 1;
  const auto th6 = now();
  hs.queries.resize(static_cast<size_t>(Q) * 256);
  std::vector<float>& queries = hs.queries;
  std::memcpy(queries.data(), query.data(), 256 * sizeof(float));
  std::memcpy(queries.data() + 256, pq.data(), static_cast<size_t>(P) * 256 * sizeof(float));
  hs.scores.resize(static_cast<size_t>(Q) * N);
  std::vector<float>& scores = hs.scores;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Q, N, 256, 1.0f, queries.data(), 256, key_out.data(), 256,
              0.0f, scores.data(), N);
  const float score_scale = 1.0f / std::sqrt(256.0f);
  for (size_t i = 0; i < scores.size(); ++i) scores[i] *= score_scale;

  const auto th7 = now();
  // heatmap = logsumexp over queries dim.
  hs.heat.resize(N);
  std::vector<float>& heat = hs.heat;
  for (int k = 0; k < N; ++k) {
    float mx = -INFINITY;
    for (int q = 0; q < Q; ++q) mx = std::max(mx, scores[static_cast<size_t>(q) * N + k]);
    double sum = 0.0;
    for (int q = 0; q < Q; ++q) sum += std::exp(scores[static_cast<size_t>(q) * N + k] - mx);
    heat[k] = mx + static_cast<float>(std::log(sum));
  }

  const auto th8 = now();
  // Global-first pointer decode.
  hs.is_crop.resize(N);
  std::vector<int>& is_crop = hs.is_crop;
  for (int k = 0; k < N; ++k) is_crop[k] = (in.segment[img_tokens[k]] == 2) ? 1 : 0;

  int best_full = -1;
  for (int k = 0; k < N; ++k) {
    if (is_crop[k]) continue;
    if (best_full < 0 || heat[k] > heat[best_full]) best_full = k;
  }
  if (best_full < 0) {
    if (err) *err = "pointer head: no full-frame tokens";
    return false;
  }
  auto pos_of = [&](int k, float& px, float& py) {
    const int t = img_tokens[k];
    px = in.image_positions[2 * t];
    py = in.image_positions[2 * t + 1];
  };
  auto size_of = [&](int k, float& sx, float& sy) {
    const int t = img_tokens[k];
    sx = in.image_sizes[2 * t];
    sy = in.image_sizes[2 * t + 1];
  };
  float cx, cy, sx, sy;
  pos_of(best_full, cx, cy);
  size_of(best_full, sx, sy);

  // locate_inside_crop over crop tokens
  float low_x = INFINITY, low_y = INFINITY, high_x = -INFINITY, high_y = -INFINITY;
  bool has_crop = false;
  for (int k = 0; k < N; ++k) {
    if (!is_crop[k]) continue;
    has_crop = true;
    float px, py, kx, ky;
    pos_of(k, px, py);
    size_of(k, kx, ky);
    low_x = std::min(low_x, px - kx * 0.5f);
    high_x = std::max(high_x, px + kx * 0.5f);
    low_y = std::min(low_y, py - ky * 0.5f);
    high_y = std::max(high_y, py + ky * 0.5f);
  }
  const bool covered = has_crop && (cx >= low_x) && (cx < high_x) && (cy >= low_y) && (cy < high_y);
  hs.nearby.assign(N, 0);
  std::vector<int>& nearby = hs.nearby;
  bool nearby_any = false;
  for (int k = 0; k < N; ++k) {
    if (!is_crop[k]) continue;
    float px, py;
    pos_of(k, px, py);
    const bool nb = std::fabs(px - cx) <= 1.5f * sx && std::fabs(py - cy) <= 1.5f * sy;
    nearby[k] = nb ? 1 : 0;
    nearby_any = nearby_any || nb;
  }
  hs.mask.assign(N, 0);
  std::vector<int>& mask = hs.mask;
  if (covered && nearby_any) {
    for (int k = 0; k < N; ++k) mask[k] = nearby[k];
  } else {
    for (int k = 0; k < N; ++k) mask[k] = is_crop[k] ? 0 : 1;
  }

  int best = -1;
  for (int k = 0; k < N; ++k) {
    if (!mask[k]) continue;
    if (best < 0 || heat[k] > heat[best]) best = k;
  }
  float bx, by, bsx, bsy;
  pos_of(best, bx, by);
  size_of(best, bsx, bsy);
  hs.cand.assign(N, 0);
  std::vector<int>& cand = hs.cand;
  int first_cand = -1;
  for (int k = 0; k < N; ++k) {
    if (!mask[k]) continue;
    float px, py, kx, ky;
    pos_of(k, px, py);
    size_of(k, kx, ky);
    const bool near = std::fabs(px - bx) <= 1.5f * bsx && std::fabs(py - by) <= 1.5f * bsy;
    const bool same_scale = (kx == bsx) && (ky == bsy);
    if (near && same_scale) {
      cand[k] = 1;
      if (first_cand < 0) first_cand = k;
    }
  }
  if (first_cand < 0) {
    if (err) *err = "pointer head: empty candidate set";
    return false;
  }
  float hmax = -INFINITY;
  for (int k = 0; k < N; ++k) {
    if (cand[k]) hmax = std::max(hmax, heat[k]);
  }
  double wsum = 0.0, wx = 0.0, wy = 0.0;
  for (int k = 0; k < N; ++k) {
    if (!cand[k]) continue;
    const double w = std::exp(static_cast<double>(heat[k] - hmax));
    float px, py;
    pos_of(k, px, py);
    wsum += w;
    wx += w * px;
    wy += w * py;
  }
  const float out_x = static_cast<float>(wx / wsum);
  const float out_y = static_cast<float>(wy / wsum);
  res.pointer_xy[0] = clamp01(out_x);
  res.pointer_xy[1] = clamp01(out_y);

  // Decode actions (decode_predicted_step_rows + StepExpert.decode, mean/std 0.5).
  const float px = res.pointer_xy[0];
  const float py = res.pointer_xy[1];
  const bool left_free = (gesture == 4 || gesture == 5 || gesture == 6);
  for (int row = 0; row < 4; ++row) {
    float left = 0.0f, right = 0.0f, scroll = 0.0f;
    const bool l = (gesture == 1) || (row == 0 && (gesture != 0 || left_held)) ||
                   (gesture == 3 && row == 2);
    if (l && !left_free) left = 1.0f;
    if (gesture == 4 && row == 0) right = 1.0f;
    if (row == 0) {
      if (gesture == 5) scroll = 1.0f;
      else if (gesture == 6) scroll = -1.0f;
    }
    res.actions[row][0] = px;
    res.actions[row][1] = py;
    res.actions[row][2] = left;
    res.actions[row][3] = right;
    res.actions[row][4] = scroll;
  }
  res.step_status = 0;
  if (dbg_heads) {
    const auto th9 = now();
    std::fprintf(stderr,
                 "HEADS gesture=%.3f query=%.3f norm_img=%.3f keyin=%.3f keygemm=%.3f "
                 "prompt=%.3f scores=%.3f heat=%.3f decode=%.3f total=%.3f\n",
                 ms(th0, th1), ms(th1, th2), ms(th2, th3), ms(th3, th4), ms(th4, th5),
                 ms(th5, th6), ms(th6, th7), ms(th7, th8), ms(th8, th9), ms(th0, th9));
  }
  return true;
}

}  // namespace

struct TextEngine::Impl {
  ::dexter::Impl inner;
};

TextEngine::TextEngine() : impl_(new Impl()) {
  g_impls[this] = &impl_->inner;
}
TextEngine::~TextEngine() {
  g_impls.erase(this);
  delete impl_;
  impl_ = nullptr;
}

bool TextEngine::init(const std::string& weights_bin_path, std::string* err) {
  return impl_->inner.init(weights_bin_path, err);
}

bool TextEngine::run_backbone(const TextInputs& in, std::vector<float>& hidden, std::string* err) {
  return impl_->inner.run_backbone_impl(in, &hidden, nullptr, err);
}

bool TextEngine::run_heads(const TextInputs& in, const float* hidden, StepResult& res, std::string* err) {
  return impl_->inner.run_heads_impl(in, hidden, res, err);
}

bool TextEngine::run(const TextInputs& in, StepResult& res, std::string* err) {
  // Run heads directly from the shared hidden_f32 scratch buffer (avoids a
  // 4.6 MB GPU->CPU copy per step; run_heads_impl only needs the last 4 rows
  // plus the image/prompt rows).
  return impl_->inner.run_backbone_impl(in, nullptr, &res, err);
}

bool TextEngine::encode_backbone_into(void* cb, const TextInputs& in,
                                      const void* frame_tokens_dev, int frame_tokens_n,
                                      const void* fovea_tokens_dev, int fovea_tokens_n,
                                      void* embed_pso, std::string* err) {
  if (!impl_ || !cb) {
    if (err) *err = "TextEngine::encode_backbone_into: engine not initialized or null cb";
    return false;
  }
  id<MTLCommandBuffer> cmd_buffer = (__bridge id<MTLCommandBuffer>)cb;
  return impl_->inner.run_backbone_impl(in, nullptr, nullptr, err, cmd_buffer, embed_pso,
                                        frame_tokens_dev, frame_tokens_n, fovea_tokens_dev,
                                        fovea_tokens_n);
}

bool TextEngine::run_heads_after_backbone(const TextInputs& in, StepResult& res,
                                          std::string* err) {
  if (!impl_ || !impl_->inner.scratch.hidden_f32) {
    if (err) *err = "TextEngine::run_heads_after_backbone: no backbone scratch";
    return false;
  }
  const int need_cap = (in.seq_len + 127) & ~127;
  if (impl_->inner.scratch.cap < need_cap) {
    if (err) *err = "TextEngine::run_heads_after_backbone: backbone scratch too small";
    return false;
  }
  const float* hidden =
      static_cast<const float*>(impl_->inner.scratch.hidden_f32.contents);
  return impl_->inner.run_heads_impl(in, hidden, res, err);
}

// Test-only helper: run only the input embedding gather (for comparing embeds.npy).
bool debug_embeds(TextEngine* engine, const TextInputs& in, std::vector<float>& embeds, std::string* err) {
  auto it = g_impls.find(engine);
  if (it == g_impls.end()) {
    if (err) *err = "debug_embeds: unknown engine";
    return false;
  }
  return it->second->run_embed_impl(in, embeds, err);
}

}  // namespace dexter
