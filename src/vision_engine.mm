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
  uint32_t M, N, K, M_pad, flags, pad0, pad1, pad2;
};
struct LnParams {
  uint32_t M, pad0;
  float eps;
  uint32_t pad1;
};
struct ElemParams {
  uint32_t total, pad0, pad1, pad2;
};
struct RopeParams {
  uint32_t N, N_pad, pad0, pad1;
};
struct AttnParams {
  uint32_t N, N_pad;
  float scale_log2e;
  uint32_t pad0;
};

constexpr uint32_t kFlagBias = 1u;
constexpr uint32_t kFlagGeluTanh = 2u;
constexpr uint32_t kFlagGeluErf = 4u;
constexpr uint32_t kFlagPos = 8u;

constexpr int kMaxNP = 2048;  // max padded patch count
constexpr int kMaxMP = 512;   // max padded merged token count
constexpr int kHidden = 768;
constexpr int kHeads = 12;
constexpr int kHeadDim = 64;
constexpr int kQkvDim = 2304;
constexpr int kMlpHidden = 3072;
constexpr int kOutHidden = 1024;
constexpr float kLnEps = 1e-6f;

struct BlockW {
  id<MTLBuffer> ln1_w, ln1_b;
  id<MTLBuffer> qkv_w, qkv_b;
  id<MTLBuffer> proj_w, proj_b;
  id<MTLBuffer> ln2_w, ln2_b;
  id<MTLBuffer> fc1_w, fc1_b;
  id<MTLBuffer> fc2_w, fc2_b;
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
  id<MTLComputePipelineState> ps_attn = nil;

  BlockW blocks[12];
  id<MTLBuffer> patch_w = nil, patch_b = nil;
  id<MTLBuffer> merger_norm_w = nil, merger_norm_b = nil;
  id<MTLBuffer> merger_fc1_w = nil, merger_fc1_b = nil;
  id<MTLBuffer> merger_fc2_w = nil, merger_fc2_b = nil;

  // Activation buffers (shared storage).
  id<MTLBuffer> patches_buf = nil;   // [kMaxNP, 1536]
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

  id<MTLBuffer> make_shared(size_t bytes) {
    return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  }

  bool build_grid_tables(int gh, int gw, GridTables* out, std::string* err) {
    if (gh % 2 != 0 || gw % 2 != 0) {
      if (err) *err = "patch grid must be even";
      return false;
    }
    const int N = gh * gw;
    const Tensor* pos_t = require_tensor(
        "model.vlm_with_expert.vlm.model.visual.pos_embed.weight", err);
    if (!pos_t) return false;
    const uint16_t* pos_w = reinterpret_cast<const uint16_t*>(tensor_bytes(pos_t));

    const int side = 48;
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
    if (!(ps_attn = create_pipeline(lib, @"vit_attn_f16", err))) return false;

    const std::string base = "model.vlm_with_expert.vlm.model.visual.";
    for (int i = 0; i < 12; ++i) {
      const std::string p = base + "blocks." + std::to_string(i) + ".";
      BlockW& b = blocks[i];
      if (!(b.ln1_w = make_weight_buffer(p + "norm1.weight", err))) return false;
      if (!(b.ln1_b = make_weight_buffer(p + "norm1.bias", err))) return false;
      if (!(b.qkv_w = make_weight_buffer(p + "attn.qkv.weight", err))) return false;
      if (!(b.qkv_b = make_weight_buffer(p + "attn.qkv.bias", err))) return false;
      if (!(b.proj_w = make_weight_buffer(p + "attn.proj.weight", err))) return false;
      if (!(b.proj_b = make_weight_buffer(p + "attn.proj.bias", err))) return false;
      if (!(b.ln2_w = make_weight_buffer(p + "norm2.weight", err))) return false;
      if (!(b.ln2_b = make_weight_buffer(p + "norm2.bias", err))) return false;
      if (!(b.fc1_w = make_weight_buffer(p + "mlp.linear_fc1.weight", err))) return false;
      if (!(b.fc1_b = make_weight_buffer(p + "mlp.linear_fc1.bias", err))) return false;
      if (!(b.fc2_w = make_weight_buffer(p + "mlp.linear_fc2.weight", err))) return false;
      if (!(b.fc2_b = make_weight_buffer(p + "mlp.linear_fc2.bias", err))) return false;
    }
    if (!(patch_w = make_weight_buffer(base + "patch_embed.proj.weight", err))) return false;
    if (!(patch_b = make_weight_buffer(base + "patch_embed.proj.bias", err))) return false;
    if (!(merger_norm_w = make_weight_buffer(base + "merger.norm.weight", err))) return false;
    if (!(merger_norm_b = make_weight_buffer(base + "merger.norm.bias", err))) return false;
    if (!(merger_fc1_w = make_weight_buffer(base + "merger.linear_fc1.weight", err))) return false;
    if (!(merger_fc1_b = make_weight_buffer(base + "merger.linear_fc1.bias", err))) return false;
    if (!(merger_fc2_w = make_weight_buffer(base + "merger.linear_fc2.weight", err))) return false;
    if (!(merger_fc2_b = make_weight_buffer(base + "merger.linear_fc2.bias", err))) return false;

    patches_buf = make_shared(size_t(kMaxNP) * 1536 * 2);
    x_buf = make_shared(size_t(kMaxNP) * kHidden * 2);
    nrm_buf = make_shared(size_t(kMaxNP) * kHidden * 2);
    qkv_buf = make_shared(size_t(kMaxNP) * kQkvDim * 2);
    q_buf = make_shared(size_t(kHeads) * kMaxNP * kHeadDim * 2);
    k_buf = make_shared(size_t(kHeads) * kMaxNP * kHeadDim * 2);
    v_buf = make_shared(size_t(kHeads) * kMaxNP * kHeadDim * 2);
    attn_buf = make_shared(size_t(kMaxNP) * kHidden * 2);
    proj_buf = make_shared(size_t(kMaxNP) * kHidden * 2);
    mlp_h_buf = make_shared(size_t(kMaxNP) * kMlpHidden * 2);
    mlp_out_buf = make_shared(size_t(kMaxNP) * kHidden * 2);
    merger_in_buf = make_shared(size_t(kMaxMP) * kMlpHidden * 2);
    merger_h_buf = make_shared(size_t(kMaxMP) * kMlpHidden * 2);
    tokens_buf = make_shared(size_t(kMaxMP) * kOutHidden * 2);
    if (!patches_buf || !x_buf || !nrm_buf || !qkv_buf || !q_buf || !k_buf || !v_buf ||
        !attn_buf || !proj_buf || !mlp_h_buf || !mlp_out_buf || !merger_in_buf ||
        !merger_h_buf || !tokens_buf) {
      if (err) *err = "activation buffer allocation failed";
      return false;
    }
    return true;
  }

  bool encode(const uint16_t* patches, int gh, int gw, std::vector<float>& out,
              std::string* err) {
    if (gh <= 0 || gw <= 0 || (gh & 1) || (gw & 1)) {
      if (err) *err = "invalid patch grid";
      return false;
    }
    const int N = gh * gw;
    const int Np = (N + 127) / 128 * 128;
    const int M = N / 4;
    const int Mp = (M + 127) / 128 * 128;
    if (Np > kMaxNP || Mp > kMaxMP) {
      if (err) *err = "patch count exceeds preallocated buffers";
      return false;
    }

    const int key = gh * 10000 + gw;
    auto it = grid_cache.find(key);
    if (it == grid_cache.end()) {
      GridTables g;
      if (!build_grid_tables(gh, gw, &g, err)) return false;
      it = grid_cache.find(key);
    }
    const GridTables& gt = it->second;

    std::memcpy(patches_buf.contents, patches, size_t(N) * 1536 * sizeof(uint16_t));

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    auto bind_gemm = [&](id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> bias,
                         id<MTLBuffer> pos, id<MTLBuffer> C, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t flags) {
      GemmParams p{};
      p.M = m;
      p.N = n;
      p.K = k;
      p.M_pad = (m + 63u) / 64u * 64u;
      p.flags = flags;
      [enc setComputePipelineState:ps_gemm];
      [enc setBuffer:A offset:0 atIndex:0];
      [enc setBuffer:B offset:0 atIndex:1];
      [enc setBuffer:bias ? bias : A offset:0 atIndex:2];
      [enc setBuffer:pos ? pos : A offset:0 atIndex:3];
      [enc setBuffer:C offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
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

    // 1) patch_embed: [N,1536] * [768,1536]^T + bias + interpolated pos embed.
    bind_gemm(patches_buf, patch_w, patch_b, gt.pos, x_buf, uint32_t(N), kHidden, 1536,
              kFlagBias | kFlagPos);

    const float scale_log2e = 0.125f * 1.4426950408889634f;  // scale=1/8
    for (int bi = 0; bi < 12; ++bi) {
      const BlockW& bw = blocks[bi];
      // norm1 -> nrm
      bind_ln(false, x_buf, bw.ln1_w, bw.ln1_b, nrm_buf, uint32_t(N));
      // qkv GEMM
      bind_gemm(nrm_buf, bw.qkv_w, bw.qkv_b, nil, qkv_buf, uint32_t(N), kQkvDim, kHidden,
                kFlagBias);
      // RoPE + head layout -> Q, K, V
      {
        RopeParams p{};
        p.N = uint32_t(N);
        p.N_pad = uint32_t(Np);
        const uint32_t total = uint32_t(kHeads * Np * kHeadDim);
        [enc setComputePipelineState:ps_rope];
        [enc setBuffer:qkv_buf offset:0 atIndex:0];
        [enc setBuffer:gt.cos offset:0 atIndex:1];
        [enc setBuffer:gt.sin offset:0 atIndex:2];
        [enc setBuffer:q_buf offset:0 atIndex:3];
        [enc setBuffer:k_buf offset:0 atIndex:4];
        [enc setBuffer:v_buf offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      // fused FlashAttention -> attn_buf
      {
        AttnParams p{};
        p.N = uint32_t(N);
        p.N_pad = uint32_t(Np);
        p.scale_log2e = scale_log2e;
        [enc setComputePipelineState:ps_attn];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:k_buf offset:0 atIndex:1];
        [enc setBuffer:v_buf offset:0 atIndex:2];
        [enc setBuffer:attn_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, kHeads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      // attn proj GEMM -> proj_buf
      bind_gemm(attn_buf, bw.proj_w, bw.proj_b, nil, proj_buf, uint32_t(N), kHidden, kHidden,
                kFlagBias);
      // attn proj GEMM -> proj_buf
      bind_gemm(attn_buf, bw.proj_w, bw.proj_b, nil, proj_buf, uint32_t(N), kHidden, kHidden,
                kFlagBias);
      // residual x += proj
      bind_residual(x_buf, proj_buf, x_buf, uint32_t(N));
      // norm2 -> nrm
      bind_ln(false, x_buf, bw.ln2_w, bw.ln2_b, nrm_buf, uint32_t(N));
      // mlp fc1 + tanh GELU -> mlp_h_buf
      bind_gemm(nrm_buf, bw.fc1_w, bw.fc1_b, nil, mlp_h_buf, uint32_t(N), kMlpHidden, kHidden,
                kFlagBias | kFlagGeluTanh);
      // mlp fc2 -> mlp_out_buf
      bind_gemm(mlp_h_buf, bw.fc2_w, bw.fc2_b, nil, mlp_out_buf, uint32_t(N), kHidden,
                kMlpHidden, kFlagBias);
      // residual x += mlp_out
      bind_residual(x_buf, mlp_out_buf, x_buf, uint32_t(N));
    }

    // merger: LayerNorm(768) -> pack4 [M,3072] -> fc1(3072->3072)+erf GELU -> fc2(3072->1024)
    bind_ln(true, x_buf, merger_norm_w, merger_norm_b, merger_in_buf, uint32_t(N));
    bind_gemm(merger_in_buf, merger_fc1_w, merger_fc1_b, nil, merger_h_buf, uint32_t(M),
              kMlpHidden, kMlpHidden, kFlagBias | kFlagGeluErf);
    bind_gemm(merger_h_buf, merger_fc2_w, merger_fc2_b, nil, tokens_buf, uint32_t(M),
              kOutHidden, kMlpHidden, kFlagBias);

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      NSError* e = cb.error;
      if (err) *err = std::string("Metal command buffer failed: ") +
                      (e ? [[e localizedDescription] UTF8String] : "unknown");
      return false;
    }

    out.resize(size_t(M) * kOutHidden);
    const uint16_t* tok = static_cast<const uint16_t*>(tokens_buf.contents);
    for (size_t i = 0; i < out.size(); ++i) out[i] = f16_bits_to_f32(tok[i]);
    return true;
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

}  // namespace dexter
