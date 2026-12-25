#include "dexter/vision_engine.h"
#include "dexter/weights.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace dexter {

namespace {

static inline uint16_t f32_to_f16_bits(float f) {
  _Float16 h = (_Float16)f;
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

static inline float f16_bits_to_f32(uint16_t u) {
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return (float)h;
}

struct GemmParams {
  uint32_t M, N, K, M_pad, flags, pos_split, pad1, pad2;
};
struct LnParams {
  uint32_t M, pad0;
  float eps;
  uint32_t pad1;
};
struct ElemParams {
  uint32_t total, pad0, pad1, pad2;
};
struct QuantParams {
  uint32_t M, K, pad0, pad1;
};
struct RopeParams {
  uint32_t N, N_pad, pad0, pad1;
};
struct AttnParams {
  uint32_t N, N_pad;
  float scale_log2e;
  uint32_t tiles0;
  uint32_t N2, N2_pad;
  uint32_t pad0, pad1;
};
struct RopePairParams {
  uint32_t N1, Np1, N2, Np2;
};

constexpr uint32_t kFlagBias = 1u;
constexpr uint32_t kFlagGeluTanh = 2u;
constexpr uint32_t kFlagGeluErf = 4u;
constexpr uint32_t kFlagPos = 8u;

constexpr int kMaxNP = 3840;  // max concatenated padded patch/attention rows
constexpr int kMaxMP = 1024;  // max padded merged token count
constexpr int kAttnBQ = 64;   // must match VIT_ATTN_BQ in vision_ops.metal
constexpr int kHidden = 768;
constexpr int kHeads = 12;
constexpr int kHeadDim = 64;
constexpr int kQkvDim = 2304;
constexpr int kMlpHidden = 3072;
constexpr int kOutHidden = 1024;
constexpr float kLnEps = 1e-6f;

// INT8 op mask bits (per block / global).
constexpr uint32_t kI8Qkv = 1u;
constexpr uint32_t kI8Proj = 2u;
constexpr uint32_t kI8Fc1 = 4u;
constexpr uint32_t kI8Fc2 = 8u;
constexpr uint32_t kI8AllBlockOps = kI8Qkv | kI8Proj | kI8Fc1 | kI8Fc2;

struct I8W {
  id<MTLBuffer> w = nil;      // int8 [N, K] row-major
  id<MTLBuffer> scale = nil;  // float [N] per-output-row scale
  bool valid() const { return w != nil && scale != nil; }
};

struct BlockW {
  id<MTLBuffer> ln1_w, ln1_b;
  id<MTLBuffer> qkv_w, qkv_b;
  id<MTLBuffer> proj_w, proj_b;
  id<MTLBuffer> ln2_w, ln2_b;
  id<MTLBuffer> fc1_w, fc1_b;
  id<MTLBuffer> fc2_w, fc2_b;
  I8W qkv_i8, proj_i8, fc1_i8, fc2_i8;
};

// Parsed sidecar "DXT1I8V\0" file (see scripts/convert_int8_vision.py).
struct I8Sidecar {
  struct Entry {
    uint64_t n = 0, k = 0;
    const uint8_t* q = nullptr;  // int8 [N, K]
    const float* scale = nullptr;  // f32 [N]
  };
  std::vector<uint8_t> file;
  int fwht_block = 0;  // 0 = legacy so unrotated; 128/256 = offline block FWHT
  std::unordered_map<std::string, Entry> tensors;

  bool load(const std::string& path, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      if (err) *err = "cannot open INT8 vision sidecar: " + path;
      return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    in.seekg(0, std::ios::beg);
    if (sz < 16) {
      if (err) *err = "truncated INT8 vision sidecar: " + path;
      return false;
    }
    file.resize(size_t(sz));
    if (!in.read(reinterpret_cast<char*>(file.data()), sz)) {
      if (err) *err = "failed reading INT8 vision sidecar: " + path;
      return false;
    }
    const uint8_t* base = file.data();
    const size_t size = file.size();
    auto rd32 = [&](size_t& pos, uint32_t* v) -> bool {
      if (pos + 4 > size) return false;
      std::memcpy(v, base + pos, 4);
      pos += 4;
      return true;
    };
    auto rd64 = [&](size_t& pos, uint64_t* v) -> bool {
      if (pos + 8 > size) return false;
      std::memcpy(v, base + pos, 8);
      pos += 8;
      return true;
    };
    if (std::memcmp(base, "DXT1I8V\0", 8) != 0) {
      if (err) *err = "bad INT8 vision sidecar magic";
      return false;
    }
    size_t pos = 8;
    uint32_t version = 0, ntensors = 0;
    if (!rd32(pos, &version) || !rd32(pos, &ntensors) ||
        (version != 1 && version != 2)) {
      if (err) *err = "bad INT8 vision sidecar version";
      return false;
    }
    if (version == 2) {
      uint32_t block = 0, reserved = 0;
      if (!rd32(pos, &block) || !rd32(pos, &reserved) ||
          !(block == 0 || block == 256)) {
        if (err) *err = "bad INT8 vision sidecar FWHT header";
        return false;
      }
      fwht_block = static_cast<int>(block);
    } else {
      fwht_block = 0;
    }
    struct Pending {
      std::string name;
      uint64_t n, k, q_off, q_nbytes, s_off, s_nbytes;
    };
    std::vector<Pending> pending;
    pending.reserve(ntensors);
    for (uint32_t i = 0; i < ntensors; ++i) {
      uint32_t name_len = 0;
      if (!rd32(pos, &name_len) || pos + name_len > size) {
        if (err) *err = "truncated INT8 sidecar header";
        return false;
      }
      Pending pe;
      pe.name.assign(reinterpret_cast<const char*>(base + pos), name_len);
      pos += name_len;
      uint32_t ndim = 0;
      if (!rd32(pos, &ndim) || ndim != 2 || pos + 16 > size) {
        if (err) *err = "bad INT8 sidecar tensor entry: " + pe.name;
        return false;
      }
      if (!rd64(pos, &pe.n) || !rd64(pos, &pe.k)) {
        if (err) *err = "truncated INT8 sidecar dims";
        return false;
      }
      if (!rd64(pos, &pe.q_off) || !rd64(pos, &pe.q_nbytes) || !rd64(pos, &pe.s_off) ||
          !rd64(pos, &pe.s_nbytes)) {
        if (err) *err = "truncated INT8 sidecar offsets";
        return false;
      }
      pending.push_back(std::move(pe));
    }
    const size_t data_start = (pos + 63) & ~size_t(63);
    for (const Pending& pe : pending) {
      if (pe.q_nbytes < pe.n * pe.k || pe.s_nbytes < pe.n * 4 ||
          data_start + pe.q_off > size || data_start + pe.q_off + pe.n * pe.k > size ||
          data_start + pe.s_off > size || data_start + pe.s_off + pe.n * 4 > size) {
        if (err) *err = "INT8 sidecar entry out of range: " + pe.name;
        return false;
      }
      Entry e;
      e.n = pe.n;
      e.k = pe.k;
      e.q = base + data_start + pe.q_off;
      e.scale = reinterpret_cast<const float*>(base + data_start + pe.s_off);
      tensors.emplace(pe.name, e);
    }
    return true;
  }

  const Entry* find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }
};

struct GridTables {
  id<MTLBuffer> pos = nil;   // [N, 768] half
  id<MTLBuffer> cos = nil;   // [N, 64] float
  id<MTLBuffer> sin = nil;   // [N, 64] float
  uint32_t n = 0;
};

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

bool load_shader_source(std::string* out, std::string* err) {
  std::vector<std::string> cands;
  if (const char* env = std::getenv("DEXTER_VISION_METAL")) cands.emplace_back(env);
  std::string file = __FILE__;
  size_t slash = file.find_last_of('/');
  if (slash != std::string::npos) {
    cands.push_back(file.substr(0, slash) + "/../shaders/vision_ops.metal");
  }
  cands.push_back("shaders/vision_ops.metal");
  cands.push_back("../shaders/vision_ops.metal");
  for (const auto& c : cands) {
    std::string s = read_file(c);
    if (!s.empty()) {
      *out = std::move(s);
      return true;
    }
  }
  if (err) *err = "cannot locate shaders/vision_ops.metal";
  return false;
}

// Software-compatible float32 helpers mirroring torch.linspace(float32).
std::vector<float> linspace_f32(float start, float end, int n) {
  std::vector<float> out(n);
  if (n <= 1) {
    if (n == 1) out[0] = start;
    return out;
  }
  double step = (double(end) - double(start)) / double(n - 1);
  for (int i = 0; i < n; ++i) {
    if (i == 0) out[i] = start;
    else if (i == n - 1) out[i] = end;
    else out[i] = float(double(start) + double(i) * step);
  }
  return out;
}

}  // namespace

struct VisionEngine::Impl {
  Weights weights_;
  uint64_t data_start_ = 0;  // header size padded to 64; header offsets are relative to it
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;

  id<MTLComputePipelineState> ps_gemm = nil;
  id<MTLComputePipelineState> ps_ln = nil;
  id<MTLComputePipelineState> ps_ln_pack4 = nil;
  id<MTLComputePipelineState> ps_residual = nil;
  id<MTLComputePipelineState> ps_rope = nil;
  id<MTLComputePipelineState> ps_rope_pair = nil;
  id<MTLComputePipelineState> ps_rope_pair2 = nil;
  id<MTLComputePipelineState> ps_attn = nil;
  id<MTLComputePipelineState> ps_gemm_i8_bias = nil;
  id<MTLComputePipelineState> ps_gemm_i8_pos = nil;
  id<MTLComputePipelineState> ps_gemm_i8_tanh = nil;
  id<MTLComputePipelineState> ps_gemm_i8_erf = nil;
  id<MTLComputePipelineState> ps_gemm_i8_res = nil;
  id<MTLComputePipelineState> ps_gemm_i8_qkv_direct = nil;
  id<MTLComputePipelineState> ps_quant_i8 = nil;
  id<MTLComputePipelineState> ps_fwht_q = nil;
  id<MTLComputePipelineState> ps_ln_fwht = nil;
  id<MTLComputePipelineState> ps_ln_res_fwht = nil;
  id<MTLComputePipelineState> ps_ln_i8 = nil;
  id<MTLComputePipelineState> ps_ln_i8_res = nil;
  id<MTLComputePipelineState> ps_ln_pack4_i8 = nil;
  id<MTLComputePipelineState> ps_ln_pack4_i8_res = nil;
  id<MTLComputePipelineState> ps_dbg_copy = nil;
  id<MTLComputePipelineState> ps_dbg_stats = nil;

  // Optional diagnostics (DEXTER_DEBUG_BLOCKS=1).
  bool debug_blocks_ = false;
  std::string debug_out_path_;
  std::string debug_act_path_;
  id<MTLBuffer> dbg_x_buf = nil;
  id<MTLBuffer> dbg_stats_buf = nil;

  // INT8 configuration (env/sidecar). Defaults to FP16 when disabled/missing.
  bool i8_enabled_ = false;
  bool i8_fwht_ = false;
  bool i8_patch_ = false;
  bool i8_merger_ = false;
  uint32_t block_mask_[12] = {};
  I8Sidecar i8_sidecar_;
  std::vector<uint16_t> pos_embed_;  // CPU copy of pos_embed [2304, 768] fp16

  BlockW blocks[12];
  id<MTLBuffer> patch_w = nil, patch_b = nil;
  I8W patch_i8;
  id<MTLBuffer> merger_norm_w = nil, merger_norm_b = nil;
  id<MTLBuffer> merger_fc1_w = nil, merger_fc1_b = nil;
  id<MTLBuffer> merger_fc2_w = nil, merger_fc2_b = nil;
  I8W merger_fc1_i8, merger_fc2_i8;

  // Activation buffers (shared storage).
  id<MTLBuffer> patches_buf = nil;   // [kMaxNP, 1536]
  id<MTLBuffer> patches_buf2 = nil;  // slot 1 (fovea) for single-CB pipeline
  id<MTLBuffer> x_buf = nil;         // [kMaxNP, 768]
  id<MTLBuffer> nrm_buf = nil;       // [kMaxNP, 768]
  id<MTLBuffer> qkv_buf = nil;       // [kMaxNP, 2304]
  id<MTLBuffer> q_buf = nil;         // [12, kMaxNP, 64]
  id<MTLBuffer> k_buf = nil;         // [12, kMaxNP, 64]
  id<MTLBuffer> v_buf = nil;         // [12, kMaxNP, 64]
  id<MTLBuffer> attn_buf = nil;      // [kMaxNP, 768]
  id<MTLBuffer> proj_buf = nil;      // [kMaxNP, 768]
  id<MTLBuffer> mlp_h_buf = nil;     // [kMaxNP, 3072]
  id<MTLBuffer> mlp_out_buf = nil;   // [kMaxNP, 768]
  id<MTLBuffer> merger_in_buf = nil; // [kMaxMP, 3072]
  id<MTLBuffer> merger_h_buf = nil;  // [kMaxMP, 3072]
  id<MTLBuffer> tokens_buf = nil;    // [kMaxMP, 1024]
  id<MTLBuffer> tokens_buf2 = nil;   // slot 1 output for single-CB pipeline

  // INT8 activation buffers + per-row f32 scales.
  id<MTLBuffer> patches_i8_buf = nil;    // [kMaxNP, 1536]
  id<MTLBuffer> patches_scale_buf = nil; // [kMaxNP]
  id<MTLBuffer> nrm_i8_buf = nil;        // [kMaxNP, 768]
  id<MTLBuffer> nrm_scale_buf = nil;     // [kMaxNP]
  id<MTLBuffer> attn_i8_buf = nil;       // [kMaxNP, 768]
  id<MTLBuffer> attn_scale_buf = nil;    // [kMaxNP]
  id<MTLBuffer> mlp_h_i8_buf = nil;      // [kMaxNP, 3072]
  id<MTLBuffer> mlp_h_scale_buf = nil;   // [kMaxNP]
  id<MTLBuffer> merger_in_i8_buf = nil;  // [kMaxMP, 3072]
  id<MTLBuffer> merger_in_scale_buf = nil; // [kMaxMP]
  id<MTLBuffer> merger_h_i8_buf = nil;   // [kMaxMP, 3072]
  id<MTLBuffer> merger_h_scale_buf = nil; // [kMaxMP]

  std::unordered_map<int, GridTables> grid_cache;

  const Tensor* require_tensor(const std::string& name, std::string* err) const {
    const Tensor* t = weights_.find(name);
    if (!t) {
      if (err) *err = "missing weight tensor: " + name;
      return nullptr;
    }
    if (t->is_fp32) {
      if (err) *err = "unexpected fp32 vision tensor: " + name;
      return nullptr;
    }
    return t;
  }

  // Weights::load already adds data_start (the 64-byte-aligned end of the
  // header table); tensor->data points directly at the tensor bytes.
  const uint8_t* tensor_bytes(const Tensor* t) const {
    return static_cast<const uint8_t*>(t->data);
  }

  // Legacy helper kept for reference (unused): computes data_start from header.
  bool parse_data_start(const std::string& path, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      if (err) *err = "cannot open weights header: " + path;
      return false;
    }
    char magic[16];
    if (!in.read(magic, 16)) {
      if (err) *err = "truncated weights header";
      return false;
    }
    uint32_t version = 0, n = 0;
    std::memcpy(&version, magic + 8, 4);
    std::memcpy(&n, magic + 12, 4);
    if (std::memcmp(magic, "DXT1WGT\0", 8) != 0 || version != 1) {
      if (err) *err = "bad weights header";
      return false;
    }
    uint64_t pos = 16;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t name_len = 0, ndim = 0;
      if (!in.read(reinterpret_cast<char*>(&name_len), 4)) {
        if (err) *err = "truncated weights header";
        return false;
      }
      pos += 4 + name_len;
      in.seekg(name_len, std::ios::cur);
      if (!in.read(reinterpret_cast<char*>(&ndim), 4)) {
        if (err) *err = "truncated weights header";
        return false;
      }
      uint64_t skip = uint64_t(ndim) * 8 + 4 + 8 + 8;
      pos += 4 + skip;
      in.seekg(skip, std::ios::cur);
    }
    data_start_ = (pos + 63) / 64 * 64;
    return true;
  }

  id<MTLBuffer> make_weight_buffer(const std::string& name, std::string* err) {
    const Tensor* t = require_tensor(name, err);
    if (!t) return nil;
    uint64_t nbytes = 1;
    for (uint64_t d : t->shape) nbytes *= d;
    nbytes *= 2;  // fp16
    id<MTLBuffer> b = [device newBufferWithBytes:tensor_bytes(t)
                                         length:(NSUInteger)nbytes
                                        options:MTLResourceStorageModeShared];
    if (!b && err) *err = "Metal buffer allocation failed for " + name;
    return b;
  }

  bool make_i8_weight_buffer(const std::string& name, I8W* out, std::string* err) {
    const I8Sidecar::Entry* e = i8_sidecar_.find(name);
    if (!e) {
      if (err) *err = "missing INT8 weight tensor: " + name;
      return false;
    }
    const size_t qbytes = size_t(e->n) * size_t(e->k);
    const size_t sbytes = size_t(e->n) * sizeof(float);
    id<MTLBuffer> wb = [device newBufferWithBytes:e->q
                                           length:(NSUInteger)qbytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [device newBufferWithBytes:e->scale
                                           length:(NSUInteger)sbytes
                                          options:MTLResourceStorageModeShared];
    if (!wb || !sb) {
      if (err) *err = "Metal INT8 buffer allocation failed for " + name;
      return false;
    }
    out->w = wb;
    out->scale = sb;
    return true;
  }

  id<MTLBuffer> make_shared(size_t bytes) {
    return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  }

  // GPU-only intermediate buffers live in private storage (faster GPU
  // allocation/caching than shared system memory).
  id<MTLBuffer> make_private(size_t bytes) {
    return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  }

  static std::string dir_of(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
  }

  static std::string trim_str(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
  }

  void configure_int8(const std::string& weights_bin_path) {
    std::string path;
    if (const char* p = std::getenv("DEXTER_VISION_INT8_PATH")) {
      if (p[0] != '\0') path = p;
    }
    if (path.empty()) path = dir_of(weights_bin_path) + "/weights_i8_vision.bin";

    struct stat st {};
    const bool exists = ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);

    auto truthy = [&](const char* s) {
      if (!s) return false;
      std::string v = trim_str(s);
      std::transform(v.begin(), v.end(), v.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return !(v.empty() || v == "0" || v == "false" || v == "off" || v == "no");
    };
    const bool force_fp16 = truthy(std::getenv("DEXTER_FP16"));
    const char* e = std::getenv("DEXTER_VISION_INT8");
    const std::string ev = e ? trim_str(e) : std::string();
    const bool explicit_int8 = !ev.empty();
    bool enable = explicit_int8 ? truthy(e) : true;
    if (force_fp16) enable = false;
    if (enable && !exists) {
      if (explicit_int8)
        std::fprintf(stderr,
                     "[vision] INT8 vision requested but sidecar not found (%s); using FP16 path\n",
                     path.c_str());
      enable = false;
    }
    if (enable) {
      std::string serr;
      if (!i8_sidecar_.load(path, &serr)) {
        std::fprintf(stderr, "[vision] INT8 vision sidecar invalid (%s); using FP16 path\n",
                     serr.c_str());
        enable = false;
        i8_sidecar_ = I8Sidecar();
      } else if (!explicit_int8 && i8_sidecar_.fwht_block != 256) {
        // Auto-enable only the parity-clean FWHT (v2, B=256) sidecar.
        enable = false;
        i8_sidecar_ = I8Sidecar();
      } else if (i8_sidecar_.fwht_block != 0 && i8_sidecar_.fwht_block != 256) {
        std::fprintf(stderr, "[vision] unsupported FWHT block %d in %s; using FP16 path\n",
                     i8_sidecar_.fwht_block, path.c_str());
        enable = false;
        i8_sidecar_ = I8Sidecar();
      }
    }
    i8_enabled_ = enable;
    i8_fwht_ = enable && (i8_sidecar_.fwht_block == 256);
    if (!enable) {
      i8_patch_ = false;
      i8_merger_ = false;
      for (int i = 0; i < 12; ++i) block_mask_[i] = 0;
      return;
    }
    // FWHT parity scheme default: all 12 blocks (qkv/proj/fc1/fc2, incl block-0
    // fc2) plus the merger in rotated INT8, with patch_embed kept FP16 (raw
    // pixel int8 quantization costs too much drift; enable with
    // DEXTER_VISION_INT8_PATCH=1). DEXTER_VISION_INT8_MERGER=0 disables the
    // merger INT8 path. Legacy unrotated sidecars keep the old keep-list
    // (patch/merger/block0 fc2 FP16).
    // Opt-out selection: DEXTER_VISION_INT8_SKIP=...
    // Tokens: patch, merger, first, last, block0..block11, blockN_{qkv,proj,
    // fc1,fc2}, qkv, proj, fc1, fc2, blocks, all.
    i8_patch_ = false;
    if (const char* ep = std::getenv("DEXTER_VISION_INT8_PATCH")) i8_patch_ = truthy(ep);
    i8_merger_ = i8_fwht_;
    if (const char* em = std::getenv("DEXTER_VISION_INT8_MERGER")) i8_merger_ = truthy(em);
    for (int i = 0; i < 12; ++i) block_mask_[i] = kI8AllBlockOps;
    if (!i8_fwht_) block_mask_[0] &= ~kI8Fc2;
    if (truthy(std::getenv("DEXTER_VISION_INT8_FULL"))) {
      for (int i = 0; i < 12; ++i) block_mask_[i] = kI8AllBlockOps;
    }
    if (const char* skip = std::getenv("DEXTER_VISION_INT8_SKIP")) {
      std::stringstream ss(skip);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        tok = trim_str(tok);
        if (tok.empty()) continue;
        if (tok == "patch") i8_patch_ = false;
        else if (tok == "merger") i8_merger_ = false;
        else if (tok == "first") block_mask_[0] = 0;
        else if (tok == "last") block_mask_[11] = 0;
        else if (tok.size() > 5 && tok.rfind("block", 0) == 0) {
          const size_t us = tok.find('_', 5);
          const std::string idxs =
              us == std::string::npos ? tok.substr(5) : tok.substr(5, us - 5);
          const int bi = std::atoi(idxs.c_str());
          if (bi < 0 || bi >= 12) {
            std::fprintf(stderr, "[vision] bad block index in skip token: %s\n", tok.c_str());
          } else if (us == std::string::npos) {
            block_mask_[bi] = 0;
          } else {
            const std::string op = tok.substr(us + 1);
            if (op == "qkv") block_mask_[bi] &= ~kI8Qkv;
            else if (op == "proj") block_mask_[bi] &= ~kI8Proj;
            else if (op == "fc1") block_mask_[bi] &= ~kI8Fc1;
            else if (op == "fc2") block_mask_[bi] &= ~kI8Fc2;
            else std::fprintf(stderr, "[vision] unknown block op in skip token: %s\n",
                              tok.c_str());
          }
        }
        else if (tok == "qkv") { for (int i = 0; i < 12; ++i) block_mask_[i] &= ~kI8Qkv; }
        else if (tok == "proj") { for (int i = 0; i < 12; ++i) block_mask_[i] &= ~kI8Proj; }
        else if (tok == "fc1") { for (int i = 0; i < 12; ++i) block_mask_[i] &= ~kI8Fc1; }
        else if (tok == "fc2") { for (int i = 0; i < 12; ++i) block_mask_[i] &= ~kI8Fc2; }
        else if (tok == "blocks") { for (int i = 0; i < 12; ++i) block_mask_[i] = 0; }
        else if (tok == "all") {
          i8_patch_ = false;
          i8_merger_ = false;
          for (int i = 0; i < 12; ++i) block_mask_[i] = 0;
        } else {
          std::fprintf(stderr, "[vision] unknown DEXTER_VISION_INT8_SKIP token: %s\n",
                       tok.c_str());
        }
      }
    }
    if (!i8_patch_ && !i8_merger_) {
      bool any = false;
      for (int i = 0; i < 12; ++i) any = any || block_mask_[i] != 0;
      if (!any) i8_enabled_ = false;
    }
  }

  bool build_grid_tables(int gh, int gw, GridTables* out, std::string* err) {
    if (gh % 2 != 0 || gw % 2 != 0) {
      if (err) *err = "patch grid must be even";
      return false;
    }
    const int N = gh * gw;
    const int side = 48;
    if (pos_embed_.size() < size_t(side * side) * kHidden) {
      if (err) *err = "missing pos_embed weight copy";
      return false;
    }
    const uint16_t* pos_w = pos_embed_.data();
    std::vector<float> rows = linspace_f32(0.0f, float(side - 1), gh);
    std::vector<float> cols = linspace_f32(0.0f, float(side - 1), gw);

    std::vector<float> rowf = rows;
    std::vector<float> colf = cols;
    std::vector<int> ri(gh), ci(gw), ric(gh), cic(gw);
    std::vector<float> dhv(gh), dwv(gw);
    for (int r = 0; r < gh; ++r) {
      int rf = (int)std::floor(rowf[r]);
      if (rf < 0) rf = 0;
      if (rf > side - 1) rf = side - 1;
      ri[r] = rf;
      ric[r] = std::min(rf + 1, side - 1);
      dhv[r] = rowf[r] - float(rf);
    }
    for (int c = 0; c < gw; ++c) {
      int cf = (int)std::floor(colf[c]);
      if (cf < 0) cf = 0;
      if (cf > side - 1) cf = side - 1;
      ci[c] = cf;
      cic[c] = std::min(cf + 1, side - 1);
      dwv[c] = colf[c] - float(cf);
    }

    std::vector<uint16_t> pos_out(size_t(N) * kHidden);
    std::vector<float> cos_out(size_t(N) * 64);
    std::vector<float> sin_out(size_t(N) * 64);

    // RoPE inverse frequencies (16 freqs, rotary_dim=32, theta=1e4).
    float inv[16];
    for (int k = 0; k < 16; ++k) {
      double exponent = double(2 * k) / 32.0;
      inv[k] = float(1.0 / std::pow(10000.0, exponent));
    }
    const int max_grid = std::max(gh, gw);
    std::vector<float> rope_table(size_t(max_grid) * 16);
    for (int a = 0; a < max_grid; ++a) {
      for (int k = 0; k < 16; ++k) rope_table[size_t(a) * 16 + k] = float(a) * inv[k];
    }

    const int gh2 = gh / 2, gw2 = gw / 2;
    int p = 0;
    for (int br = 0; br < gh2; ++br) {
      for (int bc = 0; bc < gw2; ++bc) {
        for (int ir = 0; ir < 2; ++ir) {
          for (int ic = 0; ic < 2; ++ic, ++p) {
            const int r = br * 2 + ir;
            const int c = bc * 2 + ic;
            const int i00 = ri[r] * side + ci[c];
            const int i01 = ri[r] * side + cic[c];
            const int i10 = ric[r] * side + ci[c];
            const int i11 = ric[r] * side + cic[c];
            const float dh = dhv[r], dw = dwv[c];
            // MLX: (fp16 table * fp16 weights).sum(axis=0) accumulates sequentially in fp16.
            const float w00 = f16_bits_to_f32(f32_to_f16_bits((1.0f - dh) * (1.0f - dw)));
            const float w01 = f16_bits_to_f32(f32_to_f16_bits((1.0f - dh) * dw));
            const float w10 = f16_bits_to_f32(f32_to_f16_bits(dh * (1.0f - dw)));
            const float w11 = f16_bits_to_f32(f32_to_f16_bits(dh * dw));
            const uint16_t* t00 = pos_w + size_t(i00) * kHidden;
            const uint16_t* t01 = pos_w + size_t(i01) * kHidden;
            const uint16_t* t10 = pos_w + size_t(i10) * kHidden;
            const uint16_t* t11 = pos_w + size_t(i11) * kHidden;
            uint16_t* dst = pos_out.data() + size_t(p) * kHidden;
            for (int k = 0; k < kHidden; ++k) {
              uint16_t p00 = f32_to_f16_bits(f16_bits_to_f32(t00[k]) * w00);
              uint16_t p01 = f32_to_f16_bits(f16_bits_to_f32(t01[k]) * w01);
              uint16_t p10 = f32_to_f16_bits(f16_bits_to_f32(t10[k]) * w10);
              uint16_t p11 = f32_to_f16_bits(f16_bits_to_f32(t11[k]) * w11);
              uint16_t s01 = f32_to_f16_bits(f16_bits_to_f32(p00) + f16_bits_to_f32(p01));
              uint16_t s012 = f32_to_f16_bits(f16_bits_to_f32(s01) + f16_bits_to_f32(p10));
              dst[k] = f32_to_f16_bits(f16_bits_to_f32(s012) + f16_bits_to_f32(p11));
            }
            // RoPE cos/sin in exact patch (merged) order.
            float emb[64];
            for (int k = 0; k < 16; ++k) {
              emb[k] = rope_table[size_t(r) * 16 + k];
              emb[16 + k] = rope_table[size_t(c) * 16 + k];
              emb[32 + k] = emb[k];
              emb[48 + k] = emb[16 + k];
            }
            float* cd = cos_out.data() + size_t(p) * 64;
            float* sd = sin_out.data() + size_t(p) * 64;
            for (int k = 0; k < 64; ++k) {
              cd[k] = std::cos(emb[k]);
              sd[k] = std::sin(emb[k]);
            }
          }
        }
      }
    }

    GridTables g;
    g.n = uint32_t(N);
    g.pos = [device newBufferWithBytes:pos_out.data()
                                length:pos_out.size() * sizeof(uint16_t)
                               options:MTLResourceStorageModeShared];
    g.cos = [device newBufferWithBytes:cos_out.data()
                                length:cos_out.size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
    g.sin = [device newBufferWithBytes:sin_out.data()
                                length:sin_out.size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
    if (!g.pos || !g.cos || !g.sin) {
      if (err) *err = "grid table buffer allocation failed";
      return false;
    }
    grid_cache.emplace(gh * 10000 + gw, std::move(g));
    *out = grid_cache.at(gh * 10000 + gw);
    return true;
  }

  id<MTLComputePipelineState> create_pipeline(id<MTLLibrary> lib, NSString* name,
                                              std::string* err) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
      if (err) *err = std::string("missing Metal function: ") + [name UTF8String];
      return nil;
    }
    NSError* e = nil;
    id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&e];
    if (!ps) {
      if (err) *err = std::string("pipeline create failed (") + [name UTF8String] + "): " +
                      (e ? [[e localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    return ps;
  }

  bool init(const std::string& weights_bin_path, std::string* err) {
    if (!weights_.load(weights_bin_path, err)) return false;
    if (!parse_data_start(weights_bin_path, err)) return false;
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
      if (err) *err = "MTLCreateSystemDefaultDevice returned nil";
      return false;
    }
    queue = [device newCommandQueue];
    if (!queue) {
      if (err) *err = "failed to create Metal command queue";
      return false;
    }

    configure_int8(weights_bin_path);
    {
      auto truthy = [&](const char* s) {
        if (!s) return false;
        std::string v = trim_str(s);
        std::transform(v.begin(), v.end(), v.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return !(v.empty() || v == "0" || v == "false" || v == "off" || v == "no");
      };
      debug_blocks_ = truthy(std::getenv("DEXTER_DEBUG_BLOCKS"));

      if (const char* p = std::getenv("DEXTER_DEBUG_BLOCKS_OUT")) debug_out_path_ = p;
      if (const char* p = std::getenv("DEXTER_DEBUG_BLOCKS_ACT")) debug_act_path_ = p;
    }

    std::string src;
    if (!load_shader_source(&src, err)) return false;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_1;
    if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
    NSError* cerr = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                               options:opts
                                                 error:&cerr];
    if (!lib) {
      if (err) *err = std::string("Metal shader compile failed: ") +
                      (cerr ? [[cerr localizedDescription] UTF8String] : "unknown");
      return false;
    }
    if (!(ps_gemm = create_pipeline(lib, @"gemm_f16", err))) return false;
    if (!(ps_ln = create_pipeline(lib, @"layernorm_f16", err))) return false;
    if (!(ps_ln_pack4 = create_pipeline(lib, @"layernorm_pack4_f16", err))) return false;
    if (!(ps_residual = create_pipeline(lib, @"residual_add_f16", err))) return false;
    if (!(ps_rope = create_pipeline(lib, @"rope_layout_f16", err))) return false;
    if (!(ps_rope_pair = create_pipeline(lib, @"rope_layout_pair_f16", err))) return false;
    if (!(ps_rope_pair2 = create_pipeline(lib, @"rope_layout_pair2_f16", err))) return false;
    if (!(ps_attn = create_pipeline(lib, @"vit_attn_f16", err))) return false;
    if (i8_enabled_) {
      if (!(ps_gemm_i8_bias = create_pipeline(lib, @"gemm_i8_bias", err))) return false;
      if (!(ps_gemm_i8_pos = create_pipeline(lib, @"gemm_i8_bias_pos", err))) return false;
      if (!(ps_gemm_i8_tanh = create_pipeline(lib, @"gemm_i8_gelu_tanh", err))) return false;
      if (!(ps_gemm_i8_erf = create_pipeline(lib, @"gemm_i8_gelu_erf", err))) return false;
      if (!(ps_gemm_i8_res = create_pipeline(lib, @"gemm_i8_bias_res", err))) return false;
      if (!(ps_gemm_i8_qkv_direct = create_pipeline(lib, @"gemm_i8_qkv_rope_direct", err)))
        return false;
      if (!(ps_quant_i8 = create_pipeline(lib, @"quantize_row_i8", err))) return false;
      if (i8_fwht_) {
        if (!(ps_fwht_q = create_pipeline(lib, @"fwht_quant_256", err))) return false;
        if (!(ps_ln_fwht = create_pipeline(lib, @"layernorm_fwht_q_f16", err))) return false;
        if (!(ps_ln_res_fwht = create_pipeline(lib, @"layernorm_res_fwht_q_f16", err)))
          return false;
      }
      if (!(ps_ln_i8 = create_pipeline(lib, @"layernorm_i8_f16", err))) return false;
      if (!(ps_ln_i8_res = create_pipeline(lib, @"layernorm_i8_res_f16", err))) return false;
      if (!(ps_ln_pack4_i8 = create_pipeline(lib, @"layernorm_pack4_i8_f16", err))) return false;
      if (!(ps_ln_pack4_i8_res = create_pipeline(lib, @"layernorm_pack4_i8_res_f16", err)))
        return false;
    }
    if (debug_blocks_) {
      if (!(ps_dbg_copy = create_pipeline(lib, @"vision_debug_copy_f16", err))) return false;
      if (!(ps_dbg_stats = create_pipeline(lib, @"vision_row_stats", err))) return false;
    }


    const std::string base = "model.vlm_with_expert.vlm.model.visual.";
    for (int i = 0; i < 12; ++i) {
      const std::string p = base + "blocks." + std::to_string(i) + ".";
      BlockW& b = blocks[i];
      if (!(b.ln1_w = make_weight_buffer(p + "norm1.weight", err))) return false;
      if (!(b.ln1_b = make_weight_buffer(p + "norm1.bias", err))) return false;
      if ((block_mask_[i] & kI8Qkv) && i8_enabled_) {
        if (!make_i8_weight_buffer(p + "attn.qkv.weight", &b.qkv_i8, err)) return false;
      } else if (!(b.qkv_w = make_weight_buffer(p + "attn.qkv.weight", err))) return false;
      if (!(b.qkv_b = make_weight_buffer(p + "attn.qkv.bias", err))) return false;
      if ((block_mask_[i] & kI8Proj) && i8_enabled_) {
        if (!make_i8_weight_buffer(p + "attn.proj.weight", &b.proj_i8, err)) return false;
      } else if (!(b.proj_w = make_weight_buffer(p + "attn.proj.weight", err))) return false;
      if (!(b.proj_b = make_weight_buffer(p + "attn.proj.bias", err))) return false;
      if (!(b.ln2_w = make_weight_buffer(p + "norm2.weight", err))) return false;
      if (!(b.ln2_b = make_weight_buffer(p + "norm2.bias", err))) return false;
      if ((block_mask_[i] & kI8Fc1) && i8_enabled_) {
        if (!make_i8_weight_buffer(p + "mlp.linear_fc1.weight", &b.fc1_i8, err)) return false;
      } else if (!(b.fc1_w = make_weight_buffer(p + "mlp.linear_fc1.weight", err))) return false;
      if (!(b.fc1_b = make_weight_buffer(p + "mlp.linear_fc1.bias", err))) return false;
      if ((block_mask_[i] & kI8Fc2) && i8_enabled_) {
        if (!make_i8_weight_buffer(p + "mlp.linear_fc2.weight", &b.fc2_i8, err)) return false;
      } else if (!(b.fc2_w = make_weight_buffer(p + "mlp.linear_fc2.weight", err))) return false;
      if (!(b.fc2_b = make_weight_buffer(p + "mlp.linear_fc2.bias", err))) return false;
    }
    if (i8_enabled_ && i8_patch_) {
      if (!make_i8_weight_buffer(base + "patch_embed.proj.weight", &patch_i8, err)) return false;
    } else if (!(patch_w = make_weight_buffer(base + "patch_embed.proj.weight", err))) return false;
    if (!(patch_b = make_weight_buffer(base + "patch_embed.proj.bias", err))) return false;
    if (!(merger_norm_w = make_weight_buffer(base + "merger.norm.weight", err))) return false;
    if (!(merger_norm_b = make_weight_buffer(base + "merger.norm.bias", err))) return false;
    if (i8_enabled_ && i8_merger_) {
      if (!make_i8_weight_buffer(base + "merger.linear_fc1.weight", &merger_fc1_i8, err))
        return false;
      if (!make_i8_weight_buffer(base + "merger.linear_fc2.weight", &merger_fc2_i8, err))
        return false;
    } else {
      if (!(merger_fc1_w = make_weight_buffer(base + "merger.linear_fc1.weight", err)))
        return false;
      if (!(merger_fc2_w = make_weight_buffer(base + "merger.linear_fc2.weight", err)))
        return false;
    }
    if (!(merger_fc1_b = make_weight_buffer(base + "merger.linear_fc1.bias", err))) return false;
    if (!(merger_fc2_b = make_weight_buffer(base + "merger.linear_fc2.bias", err))) return false;

    // Keep only the tiny pos_embed table needed lazily by build_grid_tables();
    // all other vision weights now live in Metal buffers. Drop both the
    // weights.bin mapping and the optional INT8 sidecar file copy so their
    // pages do not stay resident (Phase 2.5 RSS fix).
    {
      const Tensor* pos_t = require_tensor(
          "model.vlm_with_expert.vlm.model.visual.pos_embed.weight", err);
      if (!pos_t) return false;
      size_t n = 1;
      for (uint64_t d : pos_t->shape) n *= static_cast<size_t>(d);
      pos_embed_.resize(n);
      std::memcpy(pos_embed_.data(), tensor_bytes(pos_t), n * sizeof(uint16_t));
    }
    weights_.unload();
    i8_sidecar_ = I8Sidecar();

    bool all_qkv_i8 = i8_enabled_;
    bool all_res_i8 = i8_enabled_ && i8_fwht_;
    bool all_ln_fwht = i8_enabled_ && i8_fwht_ && !debug_blocks_;
    for (int i = 0; i < 12; ++i) {
      const bool qkv = (block_mask_[i] & kI8Qkv) != 0u;
      const bool fc1 = (block_mask_[i] & kI8Fc1) != 0u;
      all_qkv_i8 = all_qkv_i8 && qkv;
      all_ln_fwht = all_ln_fwht && qkv && fc1;
      all_res_i8 = all_res_i8 && ((block_mask_[i] & (kI8Proj | kI8Fc1 | kI8Fc2)) ==
                                  (kI8Proj | kI8Fc1 | kI8Fc2));
    }
    const bool fused_qkv_avail = all_qkv_i8 && !debug_blocks_;
    const bool fused_res_avail = all_res_i8 && !debug_blocks_;
    const bool need_nrm_buf = !all_ln_fwht;

    patches_buf = make_shared(size_t(kMaxNP) * 1536 * 2);  // CPU memcpy input
    x_buf = make_private(size_t(kMaxNP) * kHidden * 2);
    if (need_nrm_buf) nrm_buf = make_private(size_t(kMaxNP) * kHidden * 2);
    if (!fused_qkv_avail) qkv_buf = make_private(size_t(kMaxNP) * kQkvDim * 2);
    q_buf = make_private(size_t(kHeads) * kMaxNP * kHeadDim * 2);
    k_buf = make_private(size_t(kHeads) * kMaxNP * kHeadDim * 2);
    v_buf = make_private(size_t(kHeads) * kMaxNP * kHeadDim * 2);
    attn_buf = make_private(size_t(kMaxNP) * kHidden * 2);
    if (!fused_res_avail) {
      proj_buf = make_private(size_t(kMaxNP) * kHidden * 2);
      mlp_out_buf = make_private(size_t(kMaxNP) * kHidden * 2);
    }
    mlp_h_buf = make_private(size_t(kMaxNP) * kMlpHidden * 2);
    merger_in_buf = make_private(size_t(kMaxMP) * kMlpHidden * 2);
    merger_h_buf = make_private(size_t(kMaxMP) * kMlpHidden * 2);
    tokens_buf = make_shared(size_t(kMaxMP) * kOutHidden * 2);  // CPU output read
    patches_buf2 = make_shared(size_t(kMaxNP) * 1536 * 2);
    tokens_buf2 = make_shared(size_t(kMaxMP) * kOutHidden * 2);
    if (!patches_buf || !x_buf || (need_nrm_buf && !nrm_buf) ||
        (!fused_qkv_avail && !qkv_buf) || !q_buf || !k_buf || !v_buf ||
        !attn_buf || (!fused_res_avail && (!proj_buf || !mlp_out_buf)) ||
        !mlp_h_buf || !merger_in_buf || !merger_h_buf || !tokens_buf ||
        !patches_buf2 || !tokens_buf2) {
      if (err) *err = "activation buffer allocation failed";
      return false;
    }
    // Zero head-major Q/K/V once so padded rows stay finite (attention masks
    // padded keys; fused QKV+RoPE epilogue writes only actual token rows).
    {
      id<MTLCommandBuffer> zcb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [zcb blitCommandEncoder];
      [blit fillBuffer:q_buf range:NSMakeRange(0, q_buf.length) value:0];
      [blit fillBuffer:k_buf range:NSMakeRange(0, k_buf.length) value:0];
      [blit fillBuffer:v_buf range:NSMakeRange(0, v_buf.length) value:0];
      [blit endEncoding];
      [zcb commit];
      [zcb waitUntilCompleted];
    }
    if (i8_enabled_) {
      if (i8_patch_) {
        patches_i8_buf = make_private(size_t(kMaxNP) * 1536);
        patches_scale_buf = make_private(size_t(kMaxNP) * sizeof(float));
      }
      nrm_i8_buf = make_private(size_t(kMaxNP) * kHidden);
      nrm_scale_buf = make_private(size_t(kMaxNP) * sizeof(float));
      attn_i8_buf = make_private(size_t(kMaxNP) * kHidden);
      attn_scale_buf = make_private(size_t(kMaxNP) * sizeof(float));
      mlp_h_i8_buf = make_private(size_t(kMaxNP) * kMlpHidden);
      mlp_h_scale_buf = make_private(size_t(kMaxNP) * sizeof(float));
      merger_in_i8_buf = make_private(size_t(kMaxMP) * kMlpHidden);
      merger_in_scale_buf = make_private(size_t(kMaxMP) * sizeof(float));
      merger_h_i8_buf = make_private(size_t(kMaxMP) * kMlpHidden);
      merger_h_scale_buf = make_private(size_t(kMaxMP) * sizeof(float));
      if ((i8_patch_ && (!patches_i8_buf || !patches_scale_buf)) || !nrm_i8_buf ||
          !nrm_scale_buf || !attn_i8_buf || !attn_scale_buf || !mlp_h_i8_buf ||
          !mlp_h_scale_buf || !merger_in_i8_buf || !merger_in_scale_buf ||
          !merger_h_i8_buf || !merger_h_scale_buf) {
        if (err) *err = "INT8 activation buffer allocation failed";
        return false;
      }
    }
    if (debug_blocks_) {
      dbg_x_buf = make_shared(size_t(12) * kMaxNP * kHidden * 2);
      dbg_stats_buf = make_shared(size_t(12) * 4 * kMaxNP * 2 * sizeof(float));
      if (!dbg_x_buf || !dbg_stats_buf) {
        if (err) *err = "debug activation buffer allocation failed";
        return false;
      }
    }
    return true;
  }

  struct SegInfo {
    const uint16_t* patches = nullptr;
    int gh = 0, gw = 0;
    int N = 0, Np = 0, M = 0;
    GridTables gt;
  };

  bool get_grid(int gh, int gw, GridTables* out, std::string* err) {
    const int key = gh * 10000 + gw;
    auto it = grid_cache.find(key);
    if (it == grid_cache.end()) {
      GridTables g;
      if (!build_grid_tables(gh, gw, &g, err)) return false;
      it = grid_cache.find(key);
    }
    *out = it->second;
    return true;
  }

  int last_pair_frame_tokens_ = 0;
  int last_pair_fovea_tokens_ = 0;

  bool encode_impl(int nseg, SegInfo* segs, std::vector<float>** outs, std::string* err,
                   id<MTLCommandBuffer> ext_cb = nil, int slot = 0, bool wait = true,
                   bool pair_copy_fovea = false) {
    int row_base[2] = {0, 0};
    int mrow_base[2] = {0, 0};
    int Ntot = 0, Nptot = 0, Mtot = 0;
    for (int i = 0; i < nseg; ++i) {
      SegInfo& sg = segs[i];
      if (sg.gh <= 0 || sg.gw <= 0 || (sg.gh & 1) || (sg.gw & 1)) {
        if (err) *err = "invalid patch grid";
        return false;
      }
      sg.N = sg.gh * sg.gw;
      sg.Np = (sg.N + 127) / 128 * 128;
      sg.M = sg.N / 4;
      row_base[i] = Ntot;
      mrow_base[i] = Mtot;
      Ntot += sg.N;
      Nptot += sg.Np;
      Mtot += sg.M;
      if (!get_grid(sg.gh, sg.gw, &sg.gt, err)) return false;
    }
    const int Mp = (Mtot + 127) / 128 * 128;
    if (Ntot > kMaxNP || Nptot > kMaxNP || Mtot > kMaxMP || Mp > kMaxMP) {
      if (err) *err = "patch count exceeds preallocated buffers";
      return false;
    }
    id<MTLBuffer> patches_slot =
        (pair_copy_fovea || slot == 0 || !patches_buf2) ? patches_buf : patches_buf2;
    id<MTLBuffer> tokens_slot =
        (pair_copy_fovea || slot == 0 || !tokens_buf2) ? tokens_buf : tokens_buf2;

    for (int i = 0; i < nseg; ++i) {
      std::memcpy(static_cast<uint8_t*>(patches_slot.contents) +
                      size_t(row_base[i]) * 1536 * sizeof(uint16_t),
                  segs[i].patches, size_t(segs[i].N) * 1536 * sizeof(uint16_t));
    }
    const GridTables* g0 = &segs[0].gt;
    const GridTables* g1 = &segs[nseg > 1 ? 1 : 0].gt;

    id<MTLCommandBuffer> cb = ext_cb ? ext_cb : [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    auto bind_gemm = [&](id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> bias,
                         id<MTLBuffer> pos, id<MTLBuffer> pos2, uint32_t pos_split,
                         id<MTLBuffer> C, uint32_t m, uint32_t n, uint32_t k, uint32_t flags) {
      GemmParams p{};
      p.M = m;
      p.N = n;
      p.K = k;
      p.M_pad = (m + 63u) / 64u * 64u;
      p.flags = flags;
      p.pos_split = pos_split;
      [enc setComputePipelineState:ps_gemm];
      [enc setBuffer:A offset:0 atIndex:0];
      [enc setBuffer:B offset:0 atIndex:1];
      [enc setBuffer:bias ? bias : A offset:0 atIndex:2];
      [enc setBuffer:pos ? pos : A offset:0 atIndex:3];
      [enc setBuffer:C offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc setBuffer:pos2 ? pos2 : (pos ? pos : A) offset:0 atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, (m + 63u) / 64u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto bind_ln = [&](bool pack4, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b,
                       id<MTLBuffer> y, uint32_t m) {
      LnParams p{};
      p.M = m;
      p.eps = kLnEps;
      [enc setComputePipelineState:pack4 ? ps_ln_pack4 : ps_ln];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:w offset:0 atIndex:1];
      [enc setBuffer:b offset:0 atIndex:2];
      [enc setBuffer:y offset:0 atIndex:3];
      [enc setBytes:&p length:sizeof(p) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    auto bind_residual = [&](id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> y, uint32_t m) {
      ElemParams p{};
      p.total = m * kHidden;
      [enc setComputePipelineState:ps_residual];
      [enc setBuffer:a offset:0 atIndex:0];
      [enc setBuffer:b offset:0 atIndex:1];
      [enc setBuffer:y offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((p.total + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    auto bind_quant = [&](id<MTLBuffer> x, id<MTLBuffer> xq, id<MTLBuffer> scale, uint32_t m,
                          uint32_t k) {
      if (i8_fwht_) {
        struct FwhtQuantParams { int rows; int K; } fp{int(m), int(k)};
        [enc setComputePipelineState:ps_fwht_q];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:xq offset:0 atIndex:1];
        [enc setBuffer:scale offset:0 atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
      }
      QuantParams p{m, k, 0, 0};
      [enc setComputePipelineState:ps_quant_i8];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:xq offset:0 atIndex:1];
      [enc setBuffer:scale offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    // Fused LayerNorm (+residual) + FWHT + INT8 quant (K=768, no fp16 y copy).
    auto bind_ln_fwht = [&](id<MTLBuffer> xb, id<MTLBuffer> wb, id<MTLBuffer> bb,
                            id<MTLBuffer> yq, id<MTLBuffer> yscale, uint32_t m) {
      LnParams p{};
      p.M = m;
      p.eps = kLnEps;
      [enc setComputePipelineState:ps_ln_fwht];
      [enc setBuffer:xb offset:0 atIndex:0];
      [enc setBuffer:wb offset:0 atIndex:1];
      [enc setBuffer:bb offset:0 atIndex:2];
      [enc setBuffer:yq offset:0 atIndex:3];
      [enc setBuffer:yscale offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
    };
    auto bind_ln_res_fwht = [&](id<MTLBuffer> xb, id<MTLBuffer> rb, id<MTLBuffer> wb,
                                id<MTLBuffer> bb, id<MTLBuffer> yq, id<MTLBuffer> yscale,
                                uint32_t m) {
      LnParams p{};
      p.M = m;
      p.eps = kLnEps;
      [enc setComputePipelineState:ps_ln_res_fwht];
      [enc setBuffer:xb offset:0 atIndex:0];
      [enc setBuffer:rb offset:0 atIndex:1];
      [enc setBuffer:wb offset:0 atIndex:2];
      [enc setBuffer:bb offset:0 atIndex:3];
      [enc setBuffer:yq offset:0 atIndex:4];
      [enc setBuffer:yscale offset:0 atIndex:5];
      [enc setBytes:&p length:sizeof(p) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    // LN(+residual) fused-quant kernels only emit fp16 y when pad0 bit0 is 0;
    // in FWHT mode (legacy/debug path) the separate FWHT+quant kernel needs it.
    auto bind_fwht_from = [&](id<MTLBuffer> x, id<MTLBuffer> xq, id<MTLBuffer> scale,
                              uint32_t m, uint32_t k) {
      struct FwhtQuantParams { int rows; int K; } fp{int(m), int(k)};
      [enc setComputePipelineState:ps_fwht_q];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:xq offset:0 atIndex:1];
      [enc setBuffer:scale offset:0 atIndex:2];
      [enc setBytes:&fp length:sizeof(fp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto bind_gemm_i8 = [&](id<MTLBuffer> aq, const I8W& w, id<MTLBuffer> xscale,
                            id<MTLBuffer> bias, id<MTLBuffer> pos, id<MTLBuffer> pos2,
                            uint32_t pos_split, id<MTLBuffer> c, uint32_t m, uint32_t n,
                            uint32_t k, uint32_t flags) {
      GemmParams p{};
      p.M = m;
      p.N = n;
      p.K = k;
      p.M_pad = (m + 63u) / 64u * 64u;
      p.flags = flags;
      p.pos_split = pos_split;
      id<MTLComputePipelineState> ps = ps_gemm_i8_bias;
      if ((flags & kFlagGeluTanh) != 0u) ps = ps_gemm_i8_tanh;
      else if ((flags & kFlagGeluErf) != 0u) ps = ps_gemm_i8_erf;
      else if ((flags & kFlagPos) != 0u) ps = ps_gemm_i8_pos;
      [enc setComputePipelineState:ps];
      [enc setBuffer:aq offset:0 atIndex:0];
      [enc setBuffer:w.w offset:0 atIndex:1];
      [enc setBuffer:w.scale offset:0 atIndex:2];
      [enc setBuffer:xscale offset:0 atIndex:3];
      [enc setBuffer:bias ? bias : aq offset:0 atIndex:4];
      [enc setBuffer:pos ? pos : aq offset:0 atIndex:5];
      [enc setBuffer:c offset:0 atIndex:6];
      [enc setBytes:&p length:sizeof(p) atIndex:7];
      [enc setBuffer:pos2 ? pos2 : (pos ? pos : aq) offset:0 atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, (m + 63u) / 64u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto bind_gemm_i8_res = [&](id<MTLBuffer> aq, const I8W& w, id<MTLBuffer> xscale,
                                id<MTLBuffer> bias, id<MTLBuffer> x, uint32_t m, uint32_t n,
                                uint32_t k) {
      GemmParams p{};
      p.M = m;
      p.N = n;
      p.K = k;
      p.M_pad = (m + 63u) / 64u * 64u;
      p.flags = kFlagBias;
      [enc setComputePipelineState:ps_gemm_i8_res];
      [enc setBuffer:aq offset:0 atIndex:0];
      [enc setBuffer:w.w offset:0 atIndex:1];
      [enc setBuffer:w.scale offset:0 atIndex:2];
      [enc setBuffer:xscale offset:0 atIndex:3];
      [enc setBuffer:bias offset:0 atIndex:4];
      [enc setBuffer:x offset:0 atIndex:5];
      [enc setBytes:&p length:sizeof(p) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, (m + 63u) / 64u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto bind_gemm_i8_qkv_rope = [&](id<MTLBuffer> aq, const I8W& w, id<MTLBuffer> xscale,
                                     id<MTLBuffer> bias, uint32_t m, uint32_t n, uint32_t k,
                                     uint32_t pos_split, uint32_t np1, uint32_t np2) {
      GemmParams p{};
      p.M = m;
      p.N = n;
      p.K = k;
      p.M_pad = (m + 63u) / 64u * 64u;
      p.flags = kFlagBias;
      p.pos_split = pos_split;
      p.pad1 = np1;
      p.pad2 = np2;
      [enc setComputePipelineState:ps_gemm_i8_qkv_direct];
      [enc setBuffer:aq offset:0 atIndex:0];
      [enc setBuffer:w.w offset:0 atIndex:1];
      [enc setBuffer:w.scale offset:0 atIndex:2];
      [enc setBuffer:xscale offset:0 atIndex:3];
      [enc setBuffer:bias offset:0 atIndex:4];
      [enc setBuffer:q_buf offset:0 atIndex:5];
      [enc setBuffer:k_buf offset:0 atIndex:6];
      [enc setBuffer:v_buf offset:0 atIndex:7];
      [enc setBuffer:g0->cos offset:0 atIndex:8];
      [enc setBuffer:g0->sin offset:0 atIndex:9];
      [enc setBuffer:g1->cos offset:0 atIndex:10];
      [enc setBuffer:g1->sin offset:0 atIndex:11];
      [enc setBytes:&p length:sizeof(p) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake((n + 127u) / 128u, (m + 63u) / 64u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto bind_ln_i8 = [&](id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b,
                          id<MTLBuffer> y, id<MTLBuffer> yq, id<MTLBuffer> yscale, uint32_t m) {
      LnParams p{};
      p.M = m;
      p.eps = kLnEps;
      p.pad0 = (i8_fwht_ || debug_blocks_) ? 0u : 1u;  // FWHT/debug need fp16 y
      [enc setComputePipelineState:ps_ln_i8];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:w offset:0 atIndex:1];
      [enc setBuffer:b offset:0 atIndex:2];
      [enc setBuffer:y offset:0 atIndex:3];
      [enc setBuffer:yq offset:0 atIndex:4];
      [enc setBuffer:yscale offset:0 atIndex:5];
      [enc setBytes:&p length:sizeof(p) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      if (i8_fwht_) bind_fwht_from(y, yq, yscale, m, 768u);
    };

    // LayerNorm + residual add + INT8 quant (consumes x_buf + residual buffer;
    // writes updated x_buf in place, fp16 normalized y, int8 quant yq + scale).
    auto bind_ln_i8_res = [&](id<MTLBuffer> x, id<MTLBuffer> r, id<MTLBuffer> w,
                              id<MTLBuffer> b, id<MTLBuffer> y, id<MTLBuffer> yq,
                              id<MTLBuffer> yscale, uint32_t m) {
      LnParams p{};
      p.M = m;
      p.eps = kLnEps;
      p.pad0 = (i8_fwht_ || debug_blocks_) ? 0u : 1u;
      [enc setComputePipelineState:ps_ln_i8_res];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:r offset:0 atIndex:1];
      [enc setBuffer:w offset:0 atIndex:2];
      [enc setBuffer:b offset:0 atIndex:3];
      [enc setBuffer:y offset:0 atIndex:4];
      [enc setBuffer:yq offset:0 atIndex:5];
      [enc setBuffer:yscale offset:0 atIndex:6];
      [enc setBytes:&p length:sizeof(p) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      if (i8_fwht_) bind_fwht_from(y, yq, yscale, m, 768u);
    };

    // Merger LayerNorm pack4 fused with per-merged-row INT8 quantization.
    // p.M is the number of merged rows (N/4); each threadgroup reads 4 patch rows.
    auto bind_ln_pack4_i8 = [&](id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b,
                                id<MTLBuffer> y, id<MTLBuffer> yq, id<MTLBuffer> yscale,
                                uint32_t merged_rows, id<MTLBuffer> res = nil) {
      LnParams p{};
      p.M = merged_rows;
      p.eps = kLnEps;
      p.pad0 = i8_fwht_ ? 0u : 1u;
      if (res) {
        [enc setComputePipelineState:ps_ln_pack4_i8_res];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:res offset:0 atIndex:1];
        [enc setBuffer:w offset:0 atIndex:2];
        [enc setBuffer:b offset:0 atIndex:3];
        [enc setBuffer:y offset:0 atIndex:4];
        [enc setBuffer:yq offset:0 atIndex:5];
        [enc setBuffer:yscale offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
      } else {
        [enc setComputePipelineState:ps_ln_pack4_i8];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:b offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBuffer:yq offset:0 atIndex:4];
        [enc setBuffer:yscale offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
      }
      [enc dispatchThreadgroups:MTLSizeMake(merged_rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      if (i8_fwht_) bind_fwht_from(y, yq, yscale, merged_rows, 3072u);
    };

    auto dbg_stats = [&](int bi, int slot, id<MTLBuffer> srcb, int dim, uint32_t rows) {
      if (!debug_blocks_) return;
      struct VisionDebugStatsParams { int rows; int dim; } p{int(rows), dim};
      const size_t off =
          (static_cast<size_t>(bi * 4 + slot) * static_cast<size_t>(Ntot) * 2u) * sizeof(float);
      [enc setComputePipelineState:ps_dbg_stats];
      [enc setBuffer:srcb offset:0 atIndex:0];
      [enc setBuffer:dbg_stats_buf offset:off atIndex:1];
      [enc setBytes:&p length:sizeof(p) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
    auto dbg_copy_x = [&](int bi, uint32_t rows) {
      if (!debug_blocks_) return;
      struct DebugCopyParams { long n; long dst_offset; long src_offset; } cp{
          static_cast<long>(rows) * kHidden,
          static_cast<long>(bi) * static_cast<long>(rows) * kHidden, 0};
      [enc setComputePipelineState:ps_dbg_copy];
      [enc setBuffer:x_buf offset:0 atIndex:0];
      [enc setBuffer:dbg_x_buf offset:0 atIndex:1];
      [enc setBytes:&cp length:sizeof(cp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((cp.n + 255) / 256, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    const uint32_t N = uint32_t(Ntot);
    const uint32_t M = uint32_t(Mtot);
    // 1) patch_embed: [Ntot,1536] * [768,1536]^T + bias + per-segment pos embed.
    if (i8_enabled_ && i8_patch_) {
      bind_quant(patches_slot, patches_i8_buf, patches_scale_buf, N, 1536);
      bind_gemm_i8(patches_i8_buf, patch_i8, patches_scale_buf, patch_b, g0->pos, g1->pos,
                   uint32_t(segs[0].N), x_buf, N, kHidden, 1536, kFlagBias | kFlagPos);
    } else {
      bind_gemm(patches_slot, patch_w, patch_b, g0->pos, g1->pos, uint32_t(segs[0].N), x_buf,
                N, kHidden, 1536, kFlagBias | kFlagPos);
    }
    const float scale_log2e = 0.125f * 1.4426950408889634f;  // scale=1/8
    bool pending_mlp_res = false;
    const uint32_t tile_off[2] = {0u, uint32_t((segs[0].N + kAttnBQ - 1) / kAttnBQ)};
    const uint32_t tiles1 = nseg > 1 ? uint32_t((segs[1].N + kAttnBQ - 1) / kAttnBQ) : 0u;
    for (int bi = 0; bi < 12; ++bi) {
      const BlockW& bw = blocks[bi];
      const uint32_t mask = i8_enabled_ ? block_mask_[bi] : 0u;
      const bool qkv_i8 = (mask & kI8Qkv) != 0u;
      const bool proj_i8 = (mask & kI8Proj) != 0u;
      const bool fc1_i8 = (mask & kI8Fc1) != 0u;
      const bool fc2_i8 = (mask & kI8Fc2) != 0u;
      const bool fuse_res = i8_enabled_ && i8_fwht_ && !debug_blocks_ && proj_i8 && fc1_i8 &&
                            fc2_i8;

      // norm1 -> nrm (+ symmetric INT8 quant when qkv is INT8). When the
      // previous block left a pending MLP residual, fold x += mlp_out into
      // this LayerNorm kernel (saves a residual pass over x_buf).
      const bool fuse_qkv_rope = qkv_i8 && !debug_blocks_;
      if (qkv_i8) {
        if (i8_fwht_ && !debug_blocks_) {
          if (pending_mlp_res) {
            bind_ln_res_fwht(x_buf, mlp_out_buf, bw.ln1_w, bw.ln1_b, nrm_i8_buf,
                             nrm_scale_buf, N);
            pending_mlp_res = false;
          } else {
            bind_ln_fwht(x_buf, bw.ln1_w, bw.ln1_b, nrm_i8_buf, nrm_scale_buf, N);
          }
        } else if (pending_mlp_res) {
          bind_ln_i8_res(x_buf, mlp_out_buf, bw.ln1_w, bw.ln1_b, nrm_buf, nrm_i8_buf,
                         nrm_scale_buf, N);
          pending_mlp_res = false;
        } else {
          bind_ln_i8(x_buf, bw.ln1_w, bw.ln1_b, nrm_buf, nrm_i8_buf, nrm_scale_buf, N);
        }
        if (fuse_qkv_rope) {
          bind_gemm_i8_qkv_rope(nrm_i8_buf, bw.qkv_i8, nrm_scale_buf, bw.qkv_b, N, kQkvDim,
                                kHidden, uint32_t(segs[0].N), uint32_t(segs[0].Np),
                                nseg > 1 ? uint32_t(segs[1].Np) : 0u);
        } else {
          bind_gemm_i8(nrm_i8_buf, bw.qkv_i8, nrm_scale_buf, bw.qkv_b, nil, nil, N, qkv_buf,
                       N, kQkvDim, kHidden, kFlagBias);
        }
      } else {
        if (pending_mlp_res) {
          bind_residual(x_buf, mlp_out_buf, x_buf, N);
          pending_mlp_res = false;
        }
        bind_ln(false, x_buf, bw.ln1_w, bw.ln1_b, nrm_buf, N);
        bind_gemm(nrm_buf, bw.qkv_w, bw.qkv_b, nil, nil, N, qkv_buf, N, kQkvDim, kHidden,
                  kFlagBias);
      }
      dbg_stats(bi, 0, nrm_buf, kHidden, N);
      // RoPE + head layout -> Q, K, V (paired d/d+32 two-segment kernel).
      if (!fuse_qkv_rope) {
        RopePairParams p{};
        p.N1 = uint32_t(segs[0].N);
        p.Np1 = uint32_t(segs[0].Np);
        p.N2 = nseg > 1 ? uint32_t(segs[1].N) : 0u;
        p.Np2 = nseg > 1 ? uint32_t(segs[1].Np) : 0u;
        const uint32_t total = uint32_t(kHeads * (p.Np1 + p.Np2) * (kHeadDim / 2));
        [enc setComputePipelineState:ps_rope_pair2];
        [enc setBuffer:qkv_buf offset:0 atIndex:0];
        [enc setBuffer:g0->cos offset:0 atIndex:1];
        [enc setBuffer:g0->sin offset:0 atIndex:2];
        [enc setBuffer:g1->cos offset:0 atIndex:3];
        [enc setBuffer:g1->sin offset:0 atIndex:4];
        [enc setBuffer:q_buf offset:0 atIndex:5];
        [enc setBuffer:k_buf offset:0 atIndex:6];
        [enc setBuffer:v_buf offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      // fused FlashAttention -> attn_buf (FP16/mixed precision unchanged)
      {
        AttnParams p{};
        p.N = uint32_t(segs[0].N);
        p.N_pad = uint32_t(segs[0].Np);
        p.scale_log2e = scale_log2e;
        p.tiles0 = tile_off[1];
        p.N2 = nseg > 1 ? uint32_t(segs[1].N) : 0u;
        p.N2_pad = nseg > 1 ? uint32_t(segs[1].Np) : 0u;
        [enc setComputePipelineState:ps_attn];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:k_buf offset:0 atIndex:1];
        [enc setBuffer:v_buf offset:0 atIndex:2];
        [enc setBuffer:attn_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.tiles0 + tiles1, kHeads, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      dbg_stats(bi, 1, attn_buf, kHidden, N);
      // attn proj GEMM -> proj_buf (quantize attention output first if INT8)
      if (proj_i8) {
        bind_quant(attn_buf, attn_i8_buf, attn_scale_buf, N, kHidden);
        if (fuse_res) {
          bind_gemm_i8_res(attn_i8_buf, bw.proj_i8, attn_scale_buf, bw.proj_b, x_buf, N,
                           kHidden, kHidden);
        } else {
          bind_gemm_i8(attn_i8_buf, bw.proj_i8, attn_scale_buf, bw.proj_b, nil, nil, N, proj_buf,
                       N, kHidden, kHidden, kFlagBias);
        }
      } else {
        bind_gemm(attn_buf, bw.proj_w, bw.proj_b, nil, nil, N, proj_buf, N, kHidden, kHidden,
                  kFlagBias);
      }
      // norm2 fused with residual x += proj (+ INT8 quant when fc1 is INT8)
      if (fc1_i8) {
        if (fuse_res) {
          bind_ln_fwht(x_buf, bw.ln2_w, bw.ln2_b, nrm_i8_buf, nrm_scale_buf, N);
        } else if (i8_fwht_ && !debug_blocks_) {
          bind_ln_res_fwht(x_buf, proj_buf, bw.ln2_w, bw.ln2_b, nrm_i8_buf, nrm_scale_buf, N);
        } else {
          bind_ln_i8_res(x_buf, proj_buf, bw.ln2_w, bw.ln2_b, nrm_buf, nrm_i8_buf,
                         nrm_scale_buf, N);
        }
        bind_gemm_i8(nrm_i8_buf, bw.fc1_i8, nrm_scale_buf, bw.fc1_b, nil, nil, N, mlp_h_buf,
                     N, kMlpHidden, kHidden, kFlagBias | kFlagGeluTanh);
      } else {
        bind_residual(x_buf, proj_buf, x_buf, N);
        bind_ln(false, x_buf, bw.ln2_w, bw.ln2_b, nrm_buf, N);
        bind_gemm(nrm_buf, bw.fc1_w, bw.fc1_b, nil, nil, N, mlp_h_buf, N, kMlpHidden, kHidden,
                  kFlagBias | kFlagGeluTanh);
      }
      dbg_stats(bi, 2, nrm_buf, kHidden, N);
      dbg_stats(bi, 3, mlp_h_buf, kMlpHidden, N);
      // mlp fc2 -> mlp_out_buf (GELU(tanh) output quantized row-wise when fc2 is INT8)
      if (fc2_i8) {
        bind_quant(mlp_h_buf, mlp_h_i8_buf, mlp_h_scale_buf, N, kMlpHidden);
        if (fuse_res) {
          bind_gemm_i8_res(mlp_h_i8_buf, bw.fc2_i8, mlp_h_scale_buf, bw.fc2_b, x_buf, N,
                           kHidden, kMlpHidden);
        } else {
          bind_gemm_i8(mlp_h_i8_buf, bw.fc2_i8, mlp_h_scale_buf, bw.fc2_b, nil, nil, N,
                       mlp_out_buf, N, kHidden, kMlpHidden, kFlagBias);
        }
      } else {
        bind_gemm(mlp_h_buf, bw.fc2_w, bw.fc2_b, nil, nil, N, mlp_out_buf, N, kHidden,
                  kMlpHidden, kFlagBias);
      }
      // residual x += mlp_out is deferred and fused into the next LayerNorm
      if (debug_blocks_) {
        bind_residual(x_buf, mlp_out_buf, x_buf, N);
        pending_mlp_res = false;
        dbg_copy_x(bi, N);
      } else if (fuse_res) {
        pending_mlp_res = false;
      } else {
        pending_mlp_res = true;
      }
    }

    // merger: LayerNorm(768) -> pack4 [M,3072] -> fc1(3072->3072)+erf GELU -> fc2(3072->1024)
    if (i8_enabled_ && i8_merger_) {
      bind_ln_pack4_i8(x_buf, merger_norm_w, merger_norm_b, merger_in_buf, merger_in_i8_buf,
                       merger_in_scale_buf, M, pending_mlp_res ? mlp_out_buf : nil);
      pending_mlp_res = false;
      bind_gemm_i8(merger_in_i8_buf, merger_fc1_i8, merger_in_scale_buf, merger_fc1_b, nil, nil,
                   M, merger_h_buf, M, kMlpHidden, kMlpHidden, kFlagBias | kFlagGeluErf);
      bind_quant(merger_h_buf, merger_h_i8_buf, merger_h_scale_buf, M, kMlpHidden);
      bind_gemm_i8(merger_h_i8_buf, merger_fc2_i8, merger_h_scale_buf, merger_fc2_b, nil, nil,
                   M, tokens_slot, M, kOutHidden, kMlpHidden, kFlagBias);
    } else {
      if (pending_mlp_res) {
        bind_residual(x_buf, mlp_out_buf, x_buf, N);
        pending_mlp_res = false;
      }
      bind_ln(true, x_buf, merger_norm_w, merger_norm_b, merger_in_buf, N);
      bind_gemm(merger_in_buf, merger_fc1_w, merger_fc1_b, nil, nil, N, merger_h_buf, M,
                kMlpHidden, kMlpHidden, kFlagBias | kFlagGeluErf);
      bind_gemm(merger_h_buf, merger_fc2_w, merger_fc2_b, nil, nil, N, tokens_slot, M,
                kOutHidden, kMlpHidden, kFlagBias);
    }

    [enc endEncoding];
    if (pair_copy_fovea) {
      if (nseg < 2 || !ext_cb) {
        if (err) *err = "encode_pair_into internal: requires ext_cb and 2 segments";
        return false;
      }
      const size_t row_bytes = size_t(kOutHidden) * sizeof(uint16_t);
      const size_t fovea_bytes = size_t(segs[1].M) * row_bytes;
      const size_t src_off = size_t(mrow_base[1]) * row_bytes;
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:tokens_buf
              sourceOffset:src_off
                  toBuffer:tokens_buf2
         destinationOffset:0
                      size:fovea_bytes];
      [blit endEncoding];
    }
    if (!wait || ext_cb) return true;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      NSError* e = cb.error;
      if (err) *err = std::string("Metal command buffer failed: ") +
                      (e ? [[e localizedDescription] UTF8String] : "unknown");
      return false;
    }

    if (outs) {
      const _Float16* tok = static_cast<const _Float16*>(tokens_slot.contents);
      for (int i = 0; i < nseg; ++i) {
        if (!outs[i]) continue;
        const int Mi = segs[i].M;
        std::vector<float>& out = *outs[i];
        out.resize(size_t(Mi) * kOutHidden);
        const _Float16* src = tok + size_t(mrow_base[i]) * kOutHidden;
        float* dst = out.data();
        const size_t nout = out.size();
        for (size_t k = 0; k < nout; ++k) dst[k] = static_cast<float>(src[k]);
      }
    }

    if (debug_blocks_) {
      const int slot_dims[4] = {kHidden, kHidden, kHidden, kMlpHidden};
      const char* slot_names[4] = {"pre_norm", "attn_out", "post_norm", "mlp_h"};
      const float* st = static_cast<const float*>(dbg_stats_buf.contents);
      FILE* af = nullptr;
      if (!debug_act_path_.empty()) af = std::fopen(debug_act_path_.c_str(), "w");
      if (af) std::fprintf(af, "layer,slot,rows,dim,max_ratio,mean_ratio,p95_ratio,max_abs,mean_rms\n");
      for (int bi = 0; bi < 12; ++bi) {
        for (int sl = 0; sl < 4; ++sl) {
          const float* sp = st + (static_cast<size_t>(bi * 4 + sl) * static_cast<size_t>(Ntot) * 2u);
          std::vector<double> ratios;
          ratios.reserve(Ntot);
          double max_ratio = 0.0, mean_ratio = 0.0, max_abs = 0.0, mean_rms = 0.0;
          for (int row = 0; row < Ntot; ++row) {
            const double mx = sp[static_cast<size_t>(row) * 2u];
            const double rms = sp[static_cast<size_t>(row) * 2u + 1u];
            const double r = rms > 1e-12 ? mx / rms : 0.0;
            ratios.push_back(r);
            max_ratio = std::max(max_ratio, r);
            mean_ratio += r;
            max_abs = std::max(max_abs, mx);
            mean_rms += rms;
          }
          mean_ratio /= Ntot;
          mean_rms /= Ntot;
          std::sort(ratios.begin(), ratios.end());
          const double p95 = ratios[std::min(ratios.size() - 1,
                                             static_cast<size_t>(0.95 * ratios.size()))];
          std::printf(
              "VDBG block=%d slot=%s dim=%d rows=%d max_ratio=%.3f mean_ratio=%.3f "
              "p95_ratio=%.3f max_abs=%.4f mean_rms=%.4f\n",
              bi, slot_names[sl], slot_dims[sl], Ntot, max_ratio, mean_ratio, p95, max_abs,
              mean_rms);
          if (af) {
            std::fprintf(af, "%d,%s,%d,%d,%.4f,%.4f,%.4f,%.5f,%.5f\n", bi, slot_names[sl], Ntot,
                         slot_dims[sl], max_ratio, mean_ratio, p95, max_abs, mean_rms);
          }
        }
      }
      if (af) std::fclose(af);
      const std::string xpath =
          debug_out_path_.empty() ? std::string("/tmp/dexter_vit_debug_x.bin") : debug_out_path_;
      FILE* xf = std::fopen(xpath.c_str(), "wb");
      if (xf) {
        std::fwrite(dbg_x_buf.contents, 1,
                    static_cast<size_t>(12) * static_cast<size_t>(Ntot) * kHidden * 2u, xf);
        std::fclose(xf);
      } else {
        std::fprintf(stderr, "[vision] debug: cannot write %s\n", xpath.c_str());
      }
    }
    return true;
  }

  bool encode(const uint16_t* patches, int gh, int gw, std::vector<float>& out,
              std::string* err) {
    SegInfo seg;
    seg.patches = patches;
    seg.gh = gh;
    seg.gw = gw;
    std::vector<float>* outs[1] = {&out};
    return encode_impl(1, &seg, outs, err);
  }

  bool encode_pair(const uint16_t* p1, int gh1, int gw1, const uint16_t* p2, int gh2, int gw2,
                   std::vector<float>& out1, std::vector<float>& out2, std::string* err) {
    if (debug_blocks_) {
      if (!encode(p1, gh1, gw1, out1, err)) return false;
      return encode(p2, gh2, gw2, out2, err);
    }
    SegInfo segs[2];
    segs[0].patches = p1;
    segs[0].gh = gh1;
    segs[0].gw = gw1;
    segs[1].patches = p2;
    segs[1].gh = gh2;
    segs[1].gw = gw2;
    std::vector<float>* outs[2] = {&out1, &out2};
    const int n1 = gh1 > 0 && gw1 > 0 ? gh1 * gw1 : 0;
    const int n2 = gh2 > 0 && gw2 > 0 ? gh2 * gw2 : 0;
    const int np1 = (n1 + 127) / 128 * 128;
    const int np2 = (n2 + 127) / 128 * 128;
    if (n1 <= 0 || n2 <= 0 || (gh1 & 1) || (gw1 & 1) || (gh2 & 1) || (gw2 & 1) ||
        n1 + n2 > kMaxNP || np1 + np2 > kMaxNP || (n1 + n2) / 4 > kMaxMP) {
      // Fall back to two sequential encodes when the combined pair does not fit.
      if (!encode(p1, gh1, gw1, out1, err)) return false;
      return encode(p2, gh2, gw2, out2, err);
    }
    return encode_impl(2, segs, outs, err);
  }
};

VisionEngine::VisionEngine() = default;

VisionEngine::~VisionEngine() { delete impl_; }

bool VisionEngine::init(const std::string& weights_bin_path, std::string* err) {
  if (impl_) {
    delete impl_;
    impl_ = nullptr;
  }
  impl_ = new Impl();
  if (!impl_->init(weights_bin_path, err)) {
    delete impl_;
    impl_ = nullptr;
    return false;
  }
  return true;
}

bool VisionEngine::encode(const uint16_t* patches, int gh, int gw, std::vector<float>& out,
                          std::string* err) {
  if (!impl_) {
    if (err) *err = "VisionEngine not initialized";
    return false;
  }
  return impl_->encode(patches, gh, gw, out, err);
}

bool VisionEngine::encode_pair(const uint16_t* patches1, int gh1, int gw1,
                               const uint16_t* patches2, int gh2, int gw2,
                               std::vector<float>& out1, std::vector<float>& out2,
                               std::string* err) {
  if (!impl_) {
    if (err) *err = "VisionEngine not initialized";
    return false;
  }
  return impl_->encode_pair(patches1, gh1, gw1, patches2, gh2, gw2, out1, out2, err);
}

bool VisionEngine::encode_into(void* cb, int slot, const uint16_t* patches, int gh, int gw,
                               std::string* err) {
  if (!impl_) {
    if (err) *err = "VisionEngine not initialized";
    return false;
  }
  if (!cb) {
    if (err) *err = "VisionEngine::encode_into: null command buffer";
    return false;
  }
  if (slot < 0 || slot > 1) {
    if (err) *err = "VisionEngine::encode_into: bad slot";
    return false;
  }
  id<MTLCommandBuffer> cmd_buffer = (__bridge id<MTLCommandBuffer>)cb;
  Impl::SegInfo seg;
  seg.patches = patches;
  seg.gh = gh;
  seg.gw = gw;
  return impl_->encode_impl(1, &seg, nullptr, err, cmd_buffer, slot, false);
}

const void* VisionEngine::tokens_buffer(int slot) const {
  if (!impl_ || !impl_->tokens_buf) return nullptr;
  id<MTLBuffer> b = (slot != 0 && impl_->tokens_buf2) ? impl_->tokens_buf2 : impl_->tokens_buf;
  return (__bridge const void*)b;
}

bool VisionEngine::encode_pair_into(void* cb, const uint16_t* p1, int gh1, int gw1,
                                    const uint16_t* p2, int gh2, int gw2, std::string* err) {
  if (!impl_) {
    if (err) *err = "VisionEngine not initialized";
    return false;
  }
  if (!cb) {
    if (err) *err = "VisionEngine::encode_pair_into: null command buffer";
    return false;
  }
  if (impl_->debug_blocks_) {
    if (err) *err = "VisionEngine::encode_pair_into: incompatible with DEXTER_DEBUG_BLOCKS";
    return false;
  }
  const int n1 = gh1 > 0 && gw1 > 0 ? gh1 * gw1 : 0;
  const int n2 = gh2 > 0 && gw2 > 0 ? gh2 * gw2 : 0;
  const int np1 = (n1 + 127) / 128 * 128;
  const int np2 = (n2 + 127) / 128 * 128;
  const int m1 = n1 / 4;
  const int m2 = n2 / 4;
  const int mp = ((m1 + m2) + 127) / 128 * 128;
  if (n1 <= 0 || n2 <= 0 || (gh1 & 1) || (gw1 & 1) || (gh2 & 1) || (gw2 & 1) ||
      n1 + n2 > kMaxNP || np1 + np2 > kMaxNP || m1 + m2 > kMaxMP || mp > kMaxMP) {
    if (err) *err = "VisionEngine::encode_pair_into: patch grid out of range";
    return false;
  }
  Impl::SegInfo segs[2];
  segs[0].patches = p1;
  segs[0].gh = gh1;
  segs[0].gw = gw1;
  segs[1].patches = p2;
  segs[1].gh = gh2;
  segs[1].gw = gw2;
  impl_->last_pair_frame_tokens_ = m1;
  impl_->last_pair_fovea_tokens_ = m2;
  id<MTLCommandBuffer> cmd_buffer = (__bridge id<MTLCommandBuffer>)cb;
  return impl_->encode_impl(2, segs, nullptr, err, cmd_buffer, 0, false, true);
}

const void* VisionEngine::pair_tokens_buffer() const { return tokens_buffer(0); }
const void* VisionEngine::pair_fovea_tokens_buffer() const { return tokens_buffer(1); }
int VisionEngine::pair_frame_tokens() const {
  return impl_ ? impl_->last_pair_frame_tokens_ : 0;
}
int VisionEngine::pair_fovea_tokens() const {
  return impl_ ? impl_->last_pair_fovea_tokens_ : 0;
}

}  // namespace dexter
