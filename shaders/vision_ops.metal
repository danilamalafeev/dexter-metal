// Native Metal 4.1 MPP kernels for the Dexter-1-0.8B Qwen3.5 ViT vision tower.
// Runtime-compiled via MTLDevice newLibraryWithSource (MTLLanguageVersion4_1).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// Shared parameter structs
// ---------------------------------------------------------------------------
struct GemmParams {
    uint M;      // actual output rows
    uint N;      // output cols (multiple of 64)
    uint K;      // inner dim (multiple of 128)
    uint M_pad;  // A/C rows allocated (M rounded up to 128)
    uint flags;  // bit0 bias, bit1 gelu_tanh, bit2 gelu_erf, bit3 add pos table
    uint pos_split; // rows < pos_split use pos, rows >= use pos2
    uint pad1;
    uint pad2;
};

#define GEMM_FLAG_BIAS      1u
#define GEMM_FLAG_GELU_TANH 2u
#define GEMM_FLAG_GELU_ERF  4u
#define GEMM_FLAG_POS       8u

// ---------------------------------------------------------------------------
// Activation helpers (match MLX fp16 elementwise semantics bit-for-bit)
// ---------------------------------------------------------------------------
static inline half vit_hmul(half a, half b) { return half(float(a) * float(b)); }
static inline half vit_hadd(half a, half b) { return half(float(a) + float(b)); }

// MLX nn.gelu_approx on fp16:
//   t = clip(x,-10,10); u = 1 + tanh(sqrt(2/pi)*(t + 0.044715*t^3)); return (0.5*x)*u
static inline half vit_gelu_tanh_half(half xh) {
    half t = half(metal::clamp(float(xh), -10.0f, 10.0f));
    half t2 = vit_hmul(t, t);
    half t3 = vit_hmul(t2, t);
    half k = half(0.7978845608028654f);
    half c = half(0.044715f);
    half inner = vit_hadd(t, vit_hmul(c, t3));
    half z = vit_hmul(k, inner);
    // MLX tanh kernel uses metal::precise::tanh on the input dtype.
    half th = metal::precise::tanh(z);
    half u = vit_hadd(half(1.0f), th);
    return vit_hmul(vit_hmul(half(0.5f), xh), u);
}

// Fast float tanh-GELU for the INT8 path (same formula/semantics; avoids
// per-op fp16 round-trips and the slow precise half tanh).
static inline half vit_gelu_tanh_fast_half(half xh) {
    float xf = float(xh);
    float t = metal::clamp(xf, -10.0f, 10.0f);
    float z = 0.7978845608028654f * (t + 0.044715f * t * t * t);
    float u = 1.0f + metal::tanh(z);
    return half(0.5f * xf * u);
}

// MLX erf approximation (erf.h + expm1f.h, max error <1 ulp)
static inline float vit_mlx_expm1f_scaled_unchecked(float a, float b) {
    float f, j, r, s, t, u, v, x, y;
    int i;
    j = metal::fma(1.442695f, a, 12582912.f);
    j = j - 12582912.0f;
    i = (int)j;
    f = metal::fma(j, -6.93145752e-1f, a);
    f = metal::fma(j, -1.42860677e-6f, f);
    s = f * f;
    if (a == 0.0f) s = a;
    r = 1.97350979e-4f;
    r = metal::fma(r, f, 1.39309070e-3f);
    r = metal::fma(r, f, 8.33343994e-3f);
    r = metal::fma(r, f, 4.16668020e-2f);
    r = metal::fma(r, f, 1.66666716e-1f);
    r = metal::fma(r, f, 4.99999970e-1f);
    u = (j == 1) ? (f + 0.5f) : f;
    v = metal::fma(r, s, u);
    s = 0.5f * b;
    t = ldexp(s, i);
    y = t - s;
    x = (t - y) - s;
    r = metal::fma(v, t, x) + y;
    r = r + r;
    if (j == 0) r = v;
    if (j == 1) r = v + v;
    return r;
}

static inline float vit_mlx_expm1f(float a) {
    float r = vit_mlx_expm1f_scaled_unchecked(a, 1.0f);
    if (metal::abs(a - 1.0f) > 88.0f) {
        r = pow(2.0f, a);
        r = metal::fma(r, r, -1.0f);
    }
    return r;
}

static inline float vit_mlx_erf(float a) {
    float r, s, t, u;
    t = metal::abs(a);
    s = a * a;
    if (t > 0.927734375f) {
        r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
        u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = metal::fma(r, s, u);
        r = metal::fma(r, t, -1.06777877e-1f);
        r = metal::fma(r, t, -6.34846687e-1f);
        r = metal::fma(r, t, -1.28717512e-1f);
        r = metal::fma(r, t, -t);
        r = -vit_mlx_expm1f(r);
        r = metal::copysign(r, a);
    } else {
        r = -5.96761703e-4f;
        r = metal::fma(r, s, 4.99119423e-3f);
        r = metal::fma(r, s, -2.67681349e-2f);
        r = metal::fma(r, s, 1.12819925e-1f);
        r = metal::fma(r, s, -3.76125336e-1f);
        r = metal::fma(r, s, 1.28379166e-1f);
        r = metal::fma(r, a, a);
    }
    return r;
}

// MLX nn.gelu on fp16: x * (1 + erf(x * half(1/sqrt(2)))) / 2 in fp16 ops
static inline half vit_gelu_erf_half(half xh) {
    half inv_sqrt2 = half(0.70710678118654752440f);
    half arg = vit_hmul(xh, inv_sqrt2);
    half erfh = half(vit_mlx_erf(float(arg)));
    half t = vit_hadd(half(1.0f), erfh);
    half p = vit_hmul(xh, t);
    return vit_hmul(p, half(0.5f));
}

// ---------------------------------------------------------------------------
// 1. General FP16 MPP GEMM: C[M,N] = A[M,K] * B[N,K]^T (+ bias / activation / pos)
//    A: [M_pad, K] row-major half, B: [N, K] row-major half, C: [M_pad, N] half.
//    BM=128, BN=64, BK=128, execution_simdgroups<4> (128 threads).
//    Grid = (N/64, ceil(M/128), 1).
// ---------------------------------------------------------------------------
kernel void gemm_f16(
    device const half* A    [[buffer(0)]],
    device const half* B    [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device const half* pos  [[buffer(3)]],
    device half*       C    [[buffer(4)]],
    constant GemmParams& p  [[buffer(5)]],
    device const half* pos2 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 256;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(A),
        dextents<int32_t, 2>(int(p.K), int(p.M_pad)));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(B),
        dextents<int32_t, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint K = p.K;
    for (uint k = 0u; k < K; k += uint(BK)) {
        auto mA = tA.slice(int(k), m0);
        auto mB = tB.slice(int(k), n0);
        op.run(mA, mB, acc);
    }

    const uint flags = p.flags;
    const bool has_bias = (flags & GEMM_FLAG_BIAS) != 0u;
    const bool gelu_tanh = (flags & GEMM_FLAG_GELU_TANH) != 0u;
    const bool gelu_erf = (flags & GEMM_FLAG_GELU_ERF) != 0u;
    const bool add_pos = (flags & GEMM_FLAG_POS) != 0u;

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(n0) + uint(idx[0]);
            const uint m = uint(m0) + uint(idx[1]);
            if (m < p.M && n < p.N) {
                float v = acc[i];
                if (has_bias) v += float(bias[n]);
                half hv = half(v);
                if (add_pos) {
                    const bool first = (m < p.pos_split);
                    device const half* ptab = first ? pos : pos2;
                    const ulong prow = first ? ulong(m) : (ulong(m) - ulong(p.pos_split));
                    half ph = ptab[prow * ulong(p.N) + ulong(n)];
                    hv = vit_hadd(hv, ph);
                }
                if (gelu_tanh) hv = vit_gelu_tanh_half(hv);
                else if (gelu_erf) hv = vit_gelu_erf_half(hv);
                C[ulong(m) * ulong(p.N) + ulong(n)] = hv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. LayerNorm over hidden=768 (eps=1e-6). 256 threads / row, 3 elems each.
//    PACK4=0: y[row, col] (stride 768)
//    PACK4=1: writes LN(row) into the contiguous merged layout [rows/4, 3072]
//             at (row/4)*3072 + (row%4)*768 + col.
// ---------------------------------------------------------------------------
struct LnParams {
    uint M;    // number of patch rows
    uint pad0;
    float eps;
    uint pad1;
};

static inline void ln_reduce256(threadgroup float* sh, uint tid, uint lane, uint sg, float v) {
    v = simd_sum(v);
    if (lane == 0u) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
        sh[8] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool PACK4>
static inline void layernorm_impl(
    device const half* x,
    device const half* w,
    device const half* b,
    device half* y,
    constant LnParams& p,
    threadgroup float* sh,
    uint row,
    uint tid,
    uint lane,
    uint sg
) {
    if (row >= p.M) return;
    const uint K = 768u;
    const ulong base = ulong(row) * ulong(K);
    float v0 = float(x[base + tid]);
    float v1 = float(x[base + tid + 256u]);
    float v2 = float(x[base + tid + 512u]);

    ln_reduce256(sh, tid, lane, sg, v0 + v1 + v2);
    const float mean = sh[8] * (1.0f / float(K));

    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;
    ln_reduce256(sh, tid, lane, sg, d0 * d0 + d1 * d1 + d2 * d2);
    const float var = sh[8] * (1.0f / float(K));
    const float inv = rsqrt(var + p.eps);

    ulong out_base;
    if (PACK4) {
        out_base = ulong(row >> 2) * 3072ul + ulong(row & 3u) * 768ul;
    } else {
        out_base = base;
    }
    const uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
    const half n0 = half(d0 * inv);
    const half n1 = half(d1 * inv);
    const half n2 = half(d2 * inv);
    y[out_base + i0] = half(float(n0) * float(w[i0]) + float(b[i0]));
    y[out_base + i1] = half(float(n1) * float(w[i1]) + float(b[i1]));
    y[out_base + i2] = half(float(n2) * float(w[i2]) + float(b[i2]));
}

kernel void layernorm_f16(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* b [[buffer(2)]],
    device half*       y [[buffer(3)]],
    constant LnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sh[9];
    layernorm_impl<false>(x, w, b, y, p, sh, row, tid, lane, sg);
}

kernel void layernorm_pack4_f16(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* b [[buffer(2)]],
    device half*       y [[buffer(3)]],
    constant LnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sh[9];
    layernorm_impl<true>(x, w, b, y, p, sh, row, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// 3. Residual add: y = half(float(a) + float(b)), total = rows*768 elements.
// ---------------------------------------------------------------------------
struct ElemParams {
    uint total;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void residual_add_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half*       y [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total) return;
    y[gid] = half(float(a[gid]) + float(b[gid]));
}

// ---------------------------------------------------------------------------
// 4. QKV -> RoPE(Q,K) + head-major Q/K/V layout.
//    qkv: [N_pad, 2304] = [N, 3, 12, 64] (q offset 0, k 768, v 1536)
//    cos/sin: [N, 64] float32 (emb = concat(rotary, rotary))
//    Q,K,V: [12, N_pad, 64] head-major token-major; padded tokens zeroed.
// ---------------------------------------------------------------------------
struct RopeParams {
    uint N;
    uint N_pad;
    uint pad0;
    uint pad1;
};

kernel void rope_layout_f16(
    device const half*  qkv [[buffer(0)]],
    device const float* cos [[buffer(1)]],
    device const float* sin [[buffer(2)]],
    device half*        Q   [[buffer(3)]],
    device half*        K   [[buffer(4)]],
    device half*        V   [[buffer(5)]],
    constant RopeParams& p  [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = 12u * p.N_pad * 64u;
    if (gid >= total) return;
    const uint d = gid & 63u;
    const uint token_head = gid >> 6;
    const uint n = token_head % p.N_pad;
    const uint h = token_head / p.N_pad;
    if (n >= p.N) {
        Q[gid] = 0.0h;
        K[gid] = 0.0h;
        V[gid] = 0.0h;
        return;
    }
    const ulong qkv_off = ulong(n) * 2304ul + ulong(h) * 64ul;
    const uint dr = (d < 32u) ? (d + 32u) : (d - 32u);
    const float sgn = (d < 32u) ? -1.0f : 1.0f;
    const float c = cos[ulong(n) * 64ul + ulong(d)];
    const float s = sin[ulong(n) * 64ul + ulong(d)];

    const float qd = float(qkv[qkv_off + d]);
    const float qr = float(qkv[qkv_off + dr]);
    const float kd = float(qkv[qkv_off + 768ul + d]);
    const float kr = float(qkv[qkv_off + 768ul + dr]);

    Q[gid] = half(qd * c + sgn * qr * s);
    K[gid] = half(kd * c + sgn * kr * s);
    V[gid] = qkv[qkv_off + 1536ul + d];
}

// ---------------------------------------------------------------------------
// 4b. Paired RoPE + head layout: processes d and d+32 together (since
//     cos/sin repeat with period 32) to halve qkv/cos/sin loads.
// ---------------------------------------------------------------------------
kernel void rope_layout_pair_f16(
    device const half*  qkv [[buffer(0)]],
    device const float* cos [[buffer(1)]],
    device const float* sin [[buffer(2)]],
    device half*        Q   [[buffer(3)]],
    device half*        K   [[buffer(4)]],
    device half*        V   [[buffer(5)]],
    constant RopeParams& p  [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = 12u * p.N_pad * 32u;
    if (gid >= total) return;
    const uint d = gid & 31u;
    const uint token_head = gid >> 5;
    const uint n = token_head % p.N_pad;
    const uint h = token_head / p.N_pad;
    const ulong base = ulong(token_head) * 64ul;
    const uint dr = d + 32u;
    if (n >= p.N) {
        Q[base + d] = 0.0h;
        Q[base + dr] = 0.0h;
        K[base + d] = 0.0h;
        K[base + dr] = 0.0h;
        V[base + d] = 0.0h;
        V[base + dr] = 0.0h;
        return;
    }
    const ulong qkv_off = ulong(n) * 2304ul + ulong(h) * 64ul;
    const float c = cos[ulong(n) * 64ul + ulong(d)];
    const float s = sin[ulong(n) * 64ul + ulong(d)];

    const float q0 = float(qkv[qkv_off + d]);
    const float q1 = float(qkv[qkv_off + dr]);
    const float k0 = float(qkv[qkv_off + 768ul + d]);
    const float k1 = float(qkv[qkv_off + 768ul + dr]);

    Q[base + d] = half(q0 * c - q1 * s);
    Q[base + dr] = half(q1 * c + q0 * s);
    K[base + d] = half(k0 * c - k1 * s);
    K[base + dr] = half(k1 * c + k0 * s);
    V[base + d] = qkv[qkv_off + 1536ul + d];
    V[base + dr] = qkv[qkv_off + 1536ul + dr];
}

// ---------------------------------------------------------------------------
// 4c. Two-segment paired RoPE + head layout (batched frame+fovea).
//     qkv rows are concatenated [N1+N2, 2304]; Q/K/V layout is
//     [12, Np1+Np2, 64] head-major with per-segment padding zeroed.
//     cos/sin[0] for segment 0, cos2/sin2 for segment 1.
// ---------------------------------------------------------------------------
struct RopePairParams {
    uint N1;
    uint Np1;
    uint N2;
    uint Np2;
};

kernel void rope_layout_pair2_f16(
    device const half*  qkv [[buffer(0)]],
    device const float* cos1 [[buffer(1)]],
    device const float* sin1 [[buffer(2)]],
    device const float* cos2 [[buffer(3)]],
    device const float* sin2 [[buffer(4)]],
    device half*        Q   [[buffer(5)]],
    device half*        K   [[buffer(6)]],
    device half*        V   [[buffer(7)]],
    constant RopePairParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total_rows = p.Np1 + p.Np2;
    const uint total = 12u * total_rows * 32u;
    if (gid >= total) return;
    const uint d = gid & 31u;
    const uint token_head = gid >> 5;
    const uint row = token_head % total_rows;
    const uint h = token_head / total_rows;
    const uint dr = d + 32u;
    const ulong base = ulong(token_head) * 64ul;
    uint N, nl;
    uint grow;
    device const float* cptr;
    device const float* sptr;
    if (row < p.Np1) {
        N = p.N1; nl = row; grow = row;
        cptr = cos1; sptr = sin1;
    } else {
        N = p.N2; nl = row - p.Np1; grow = p.N1 + nl;
        cptr = cos2; sptr = sin2;
    }
    if (nl >= N) {
        Q[base + d] = 0.0h;
        Q[base + dr] = 0.0h;
        K[base + d] = 0.0h;
        K[base + dr] = 0.0h;
        V[base + d] = 0.0h;
        V[base + dr] = 0.0h;
        return;
    }
    const ulong qkv_off = ulong(grow) * 2304ul + ulong(h) * 64ul;
    const float c = cptr[ulong(nl) * 64ul + ulong(d)];
    const float s = sptr[ulong(nl) * 64ul + ulong(d)];
    const float q0 = float(qkv[qkv_off + d]);
    const float q1 = float(qkv[qkv_off + dr]);
    const float k0 = float(qkv[qkv_off + 768ul + d]);
    const float k1 = float(qkv[qkv_off + 768ul + dr]);
    Q[base + d] = half(q0 * c - q1 * s);
    Q[base + dr] = half(q1 * c + q0 * s);
    K[base + d] = half(k0 * c - k1 * s);
    K[base + dr] = half(k1 * c + k0 * s);
    V[base + d] = qkv[qkv_off + 1536ul + d];
    V[base + dr] = qkv[qkv_off + 1536ul + dr];
}

// ---------------------------------------------------------------------------
// 5. Fused non-causal ViT FlashAttention (12 heads, hd=64) via MPP tiles.
//    Q,K,V: [12, N_pad, 64] half head-major, token-major contiguous.
//    O: [N_pad, 768] half row-major token-major (head concatenated).
//    BQ=32 query rows / TG, BK=128 keys / tile, 4 simdgroups (128 threads).
//    Grid = (ceil(N/32), 12, 1).
// ---------------------------------------------------------------------------
struct AttnParams {
    uint N;        // segment 0 actual token count
    uint N_pad;    // segment 0 padded token count
    float scale_log2e;
    uint tiles0;   // ceil(N / VIT_ATTN_BQ)
    uint N2;       // segment 1 actual token count (0 = single segment)
    uint N2_pad;   // segment 1 padded token count
    uint pad0;
    uint pad1;
};

#define VIT_ATTN_BQ 64
#define VIT_ATTN_BK 128
#define VIT_ATTN_STRIDE 136
#define VIT_ATTN_SG 8

kernel void vit_attn_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half*       O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BQ = VIT_ATTN_BQ;
    constexpr int BK = VIT_ATTN_BK;
    constexpr int STRIDE = VIT_ATTN_STRIDE;
    constexpr int VEC4 = 8;
    const uint h = tgid.y;
    uint qti = tgid.x;
    uint N = p.N, Np = p.N_pad, nbase = 0u, row_off = 0u;
    if (qti >= p.tiles0) {
        qti -= p.tiles0;
        N = p.N2;
        Np = p.N2_pad;
        nbase = p.N;
        row_off = p.N_pad;
        if (N == 0u) return;
    }
    const uint m0 = qti * uint(BQ);
    if (h >= 12u || m0 >= N) return;
    const uint jn = min(uint(BQ), N - m0);
    const float scale_log2e = p.scale_log2e;

    threadgroup half  p_tg[BQ * STRIDE];   // softmax P staged for PV matmul
    threadgroup float wmax[VIT_ATTN_SG * BQ];        // per-warp row max / sum scratch
    threadgroup float alpha_tg[BQ];
    threadgroup float invl_tg[BQ];

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, 64, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<VIT_ATTN_SG>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, 64, BK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<VIT_ATTN_SG>> op_pv;

    const ulong head_off = ulong(h) * ulong(p.N_pad + p.N2_pad) * 64ul;
    const ulong q_off = head_off + ulong(row_off + m0) * 64ul;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(Q) + q_off,
        dextents<int32_t, 2>(64, BQ),
        metal::array<int32_t, 2>{1, 64});
    auto tK0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(K) + head_off + ulong(row_off) * 64ul,
        dextents<int32_t, 2>(64, BK),
        metal::array<int32_t, 2>{1, 64});
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        p_tg, dextents<int32_t, 2>(BK, BQ),
        metal::array<int32_t, 2>{1, STRIDE});

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK0), float>();

    // Precompute the cooperative-tensor element map once per thread (stable
    // across key tiles): each thread holds 32 scores as 8 contiguous 4-col
    // groups belonging to 4 local rows (slots k=0..3).
    uint16_t scol[32];
    uint16_t rows[4];
    uint16_t p_off[8];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 32; ++i) {
        auto idx = s_acc.get_multidimensional_index(i);
        scol[i] = uint16_t(idx[0]);
    }
    auto ridx0 = s_acc.get_multidimensional_index(uint16_t(0));
    auto ridx1 = s_acc.get_multidimensional_index(uint16_t(4));
    auto ridx2 = s_acc.get_multidimensional_index(uint16_t(16));
    auto ridx3 = s_acc.get_multidimensional_index(uint16_t(20));
    rows[0] = uint16_t(ridx0[1]);
    rows[1] = uint16_t(ridx1[1]);
    rows[2] = uint16_t(ridx2[1]);
    rows[3] = uint16_t(ridx3[1]);
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
        const int slot = (g >= 4 ? 2 : 0) + (g & 1);
        p_off[g] = uint16_t(uint(rows[slot]) * uint(STRIDE) + uint(scol[4 * g]));
    }
    uint16_t o_row[16];
    uint16_t o_col[16];
    const uint16_t ocap = o_acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 16; ++i) {
        if (i < ocap) {
            auto idx = o_acc.get_multidimensional_index(i);
            o_row[i] = uint16_t(idx[1]);
            o_col[i] = uint16_t(idx[0]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0f;
    }

    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const bool row_writer = ((lane & 9u) == 0u);
    // Warps 0..(SG/2-1) hold rows with bit4==0; the next SG/2 warps hold
    // rows with bit4==1 (BQ=64, hd=64, SG=8 layout). The warp-group leader is
    // warp 0 or warp (SG/2).
    constexpr uint HALF_SG = uint(VIT_ATTN_SG / 2);

    float m_run[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_tiles = Np / uint(BK);
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        const uint tb = ti * uint(BK);
        auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(K) + head_off + ulong(row_off + tb) * 64ul,
            dextents<int32_t, 2>(64, BK),
            metal::array<int32_t, 2>{1, 64});
        op_qk.run(tQ, tK, s_acc);

        const bool full_keys = (tb + uint(BK) <= N);
        const bool full_rows = (m0 + uint(BQ) <= N);
        float sc[32];
        float lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (full_keys && full_rows) {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const int slot = (g >= 4 ? 2 : 0) + (g & 1);
                #pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    const int i = 4 * g + q;
                    const float sv = float(s_acc[i]) * scale_log2e;
                    sc[i] = sv;
                    lmax[slot] = max(lmax[slot], sv);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const int slot = (g >= 4 ? 2 : 0) + (g & 1);
                const bool rv = (rows[slot] < jn);
                #pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    const int i = 4 * g + q;
                    const float v = float(s_acc[i]) * scale_log2e;
                    const bool valid = rv && (full_keys || (tb + uint(scol[i])) < N);
                    const float sv = valid ? v : -INFINITY;
                    sc[i] = sv;
                    lmax[slot] = max(lmax[slot], sv);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            lmax[k] = max(lmax[k], simd_shuffle_xor(lmax[k], ushort(1)));
            lmax[k] = max(lmax[k], simd_shuffle_xor(lmax[k], ushort(8)));
        }
        if (row_writer) {
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) wmax[warp * uint(BQ) + uint(rows[k])] = lmax[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[4];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint r = rows[k];
            const uint wb = ((r & 16u) != 0u) ? HALF_SG : 0u;
            const float tm = max(max(wmax[wb * uint(BQ) + r],
                                     wmax[(wb + 1u) * uint(BQ) + r]),
                                 max(wmax[(wb + 2u) * uint(BQ) + r],
                                     wmax[(wb + 3u) * uint(BQ) + r]));
            const float new_m = max(m_run[k], tm);
            const bool any_valid = (new_m > -INFINITY);
            alpha[k] = (any_valid && m_run[k] > -INFINITY) ? exp2(m_run[k] - new_m) : 0.0f;
            m_run[k] = new_m;
        }
        if (row_writer) {
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint leader = ((rows[k] & 16u) != 0u) ? HALF_SG : 0u;
                if (warp == leader) alpha_tg[rows[k]] = alpha[k];
            }
        }
        float lsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (full_keys && full_rows) {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const int slot = (g >= 4 ? 2 : 0) + (g & 1);
                const float nm = m_run[slot];
                float pv[4];
                #pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    const float pj = exp2(sc[4 * g + q] - nm);
                    pv[q] = pj;
                    lsum[slot] += pj;
                }
                *reinterpret_cast<threadgroup half4*>(&p_tg[p_off[g]]) =
                    half4(half(pv[0]), half(pv[1]), half(pv[2]), half(pv[3]));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const int slot = (g >= 4 ? 2 : 0) + (g & 1);
                const float nm = m_run[slot];
                float pv[4];
                #pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    const float sv = sc[4 * g + q];
                    const float pj = (sv > -INFINITY) ? exp2(sv - nm) : 0.0f;
                    pv[q] = pj;
                    lsum[slot] += pj;
                }
                *reinterpret_cast<threadgroup half4*>(&p_tg[p_off[g]]) =
                    half4(half(pv[0]), half(pv[1]), half(pv[2]), half(pv[3]));
            }
        }
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) l_run[k] = l_run[k] * alpha[k] + lsum[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ocap; ++i) {
            if (o_acc.is_valid_element(i)) o_acc[i] *= alpha_tg[o_row[i]];
        }
        auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(V) + head_off + ulong(row_off + tb) * 64ul,
            dextents<int32_t, 2>(64, BK),
            metal::array<int32_t, 2>{1, 64});
        op_pv.run(tP, tV, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final row-sum normalization: reduce per-lane partial l_run across the
    // 4 lanes per row within each warp, then across the 4 warps.
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        l_run[k] += simd_shuffle_xor(l_run[k], ushort(1));
        l_run[k] += simd_shuffle_xor(l_run[k], ushort(8));
    }
    if (row_writer) {
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) wmax[warp * uint(BQ) + uint(rows[k])] = l_run[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_writer) {
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint r = rows[k];
            const uint leader = ((r & 16u) != 0u) ? HALF_SG : 0u;
            if (warp == leader) {
                const uint wb = leader;
                const float tot = wmax[wb * uint(BQ) + r] + wmax[(wb + 1u) * uint(BQ) + r] +
                                  wmax[(wb + 2u) * uint(BQ) + r] +
                                  wmax[(wb + 3u) * uint(BQ) + r];
                invl_tg[r] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ocap; ++i) {
        if (o_acc.is_valid_element(i)) {
            const uint d = o_col[i];
            const uint r = o_row[i];
            if (r < jn) {
                const uint m = nbase + m0 + r;
                O[ulong(m) * 768ul + ulong(d) + ulong(h) * 64ul] = half(o_acc[i] * invl_tg[r]);
            }
        }
    }
}

// ===========================================================================
// INT8 W8A8 path (Phase 2) — per-output-row weights + per-row dynamic
// activation quantization. All activation values are first materialized as
// half (matching the FP16 path), then quantized symmetrically to [-127, 127]:
//   scale = max|row| / 127   (float32),  q = clamp(rint(x / scale), -127,127)
// ===========================================================================
struct QuantParams {
    uint M;  // rows
    uint K;  // row length (multiple of 256)
    uint pad0;
    uint pad1;
};

static inline void max_reduce256(threadgroup float* sh, uint tid, uint lane, uint sg, float v) {
    v = simd_max(v);
    if (lane == 0u) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = sh[0];
        #pragma clang loop unroll(full)
        for (uint i = 1u; i < 8u; ++i) s = max(s, sh[i]);
        sh[8] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline int8_t vit_quant_i8(float v, float inv_scale) {
    float q = clamp(rint(v * inv_scale), -127.0f, 127.0f);
    return int8_t(int(q));
}

// ---------------------------------------------------------------------------
// 6. Standalone per-row symmetric INT8 quantization:
//    X half [M,K] -> Xq int8 [M,K] + x_scale float [M]. Grid=(M,1,1), TG=256.
// ---------------------------------------------------------------------------
kernel void quantize_row_i8(
    device const half*   X      [[buffer(0)]],
    device int8_t*       Xq     [[buffer(1)]],
    device float*        xscale [[buffer(2)]],
    constant QuantParams& p     [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float sh[9];
    const uint K = p.K;
    device const half* xr = X + ulong(row) * ulong(K);
    device int8_t* qr = Xq + ulong(row) * ulong(K);
    float lmax = 0.0f;
    const uint nvec = K >> 2;  // K is a multiple of 256 in all vision layers
    device const half4* x4 = reinterpret_cast<device const half4*>(xr);
    for (uint i = tid; i < nvec; i += 256u) {
        const half4 h = x4[i];
        const float a0 = fabs(float(h.x)), a1 = fabs(float(h.y));
        const float a2 = fabs(float(h.z)), a3 = fabs(float(h.w));
        lmax = max(lmax, max(max(a0, a1), max(a2, a3)));
    }
    max_reduce256(sh, tid, lane, sg, lmax);
    const float s = sh[8] * (1.0f / 127.0f);
    if (tid == 0u) xscale[row] = s;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    device char4* q4 = reinterpret_cast<device char4*>(qr);
    for (uint i = tid; i < nvec; i += 256u) {
        const half4 h = x4[i];
        char4 q;
        q.x = vit_quant_i8(float(h.x), inv);
        q.y = vit_quant_i8(float(h.y), inv);
        q.z = vit_quant_i8(float(h.z), inv);
        q.w = vit_quant_i8(float(h.w), inv);
        q4[i] = q;
    }
}

// ---------------------------------------------------------------------------
// 7. LayerNorm(768) fused with per-row INT8 quant + scale.
//    Outputs both y (half, stride 768) and Xq (int8, stride 768) + xscale[row].
//    Grid=(M,1,1), TG=256.
// ---------------------------------------------------------------------------
kernel void layernorm_i8_f16(
    device const half*   x      [[buffer(0)]],
    device const half*   w      [[buffer(1)]],
    device const half*   b      [[buffer(2)]],
    device half*         y      [[buffer(3)]],
    device int8_t*       yq     [[buffer(4)]],
    device float*        yscale [[buffer(5)]],
    constant LnParams&   p      [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float sh[9];
    const uint K = 768u;
    const ulong base = ulong(row) * ulong(K);
    float v0 = float(x[base + tid]);
    float v1 = float(x[base + tid + 256u]);
    float v2 = float(x[base + tid + 512u]);

    ln_reduce256(sh, tid, lane, sg, v0 + v1 + v2);
    const float mean = sh[8] * (1.0f / float(K));
    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;
    ln_reduce256(sh, tid, lane, sg, d0 * d0 + d1 * d1 + d2 * d2);
    const float var = sh[8] * (1.0f / float(K));
    const float invr = rsqrt(var + p.eps);

    const uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
    const half n0 = half(d0 * invr);
    const half n1 = half(d1 * invr);
    const half n2 = half(d2 * invr);
    const half h0 = half(float(n0) * float(w[i0]) + float(b[i0]));
    const half h1 = half(float(n1) * float(w[i1]) + float(b[i1]));
    const half h2 = half(float(n2) * float(w[i2]) + float(b[i2]));
    if ((p.pad0 & 1u) == 0u) {
        y[base + i0] = h0;
        y[base + i1] = h1;
        y[base + i2] = h2;
    }

    float lmax = max(fabs(float(h0)), max(fabs(float(h1)), fabs(float(h2))));
    max_reduce256(sh, tid, lane, sg, lmax);
    const float s = sh[8] * (1.0f / 127.0f);
    if (tid == 0u) yscale[row] = s;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    yq[base + i0] = vit_quant_i8(float(h0), inv);
    yq[base + i1] = vit_quant_i8(float(h1), inv);
    yq[base + i2] = vit_quant_i8(float(h2), inv);
}

// ---------------------------------------------------------------------------
// 8. Merger LayerNorm pack4 fused with per-merged-row INT8 quant.
//    Grid=(M_merged,1,1), TG=256. Each TG normalizes 4 patch rows (4*768 =
//    3072 values), writes the contiguous fp16 packed row AND one int8 row
//    quantized with a single scale over all 3072 values.
//    p.M = number of merged rows (= N_patches / 4).
// ---------------------------------------------------------------------------
kernel void layernorm_pack4_i8_f16(
    device const half*   x      [[buffer(0)]],
    device const half*   w      [[buffer(1)]],
    device const half*   b      [[buffer(2)]],
    device half*         y      [[buffer(3)]],
    device int8_t*       yq     [[buffer(4)]],
    device float*        yscale [[buffer(5)]],
    constant LnParams&   p      [[buffer(6)]],
    uint mrow [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (mrow >= p.M) return;
    threadgroup float sh[9];
    const uint K = 768u;
    const uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
    const ulong out_base = ulong(mrow) * 3072ul;
    half vals[12];
    float lmax = 0.0f;

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = mrow * 4u + r;
        const ulong base = ulong(row) * ulong(K);
        float v0 = float(x[base + i0]);
        float v1 = float(x[base + i1]);
        float v2 = float(x[base + i2]);
        ln_reduce256(sh, tid, lane, sg, v0 + v1 + v2);
        const float mean = sh[8] * (1.0f / float(K));
        float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;
        ln_reduce256(sh, tid, lane, sg, d0 * d0 + d1 * d1 + d2 * d2);
        const float var = sh[8] * (1.0f / float(K));
        const float invr = rsqrt(var + p.eps);
        const half n0 = half(d0 * invr);
        const half n1 = half(d1 * invr);
        const half n2 = half(d2 * invr);
        const half h0 = half(float(n0) * float(w[i0]) + float(b[i0]));
        const half h1 = half(float(n1) * float(w[i1]) + float(b[i1]));
        const half h2 = half(float(n2) * float(w[i2]) + float(b[i2]));
        const ulong rb = out_base + ulong(r) * 768ul;
        if ((p.pad0 & 1u) == 0u) {
            y[rb + i0] = h0;
            y[rb + i1] = h1;
            y[rb + i2] = h2;
        }
        vals[r * 3u + 0u] = h0;
        vals[r * 3u + 1u] = h1;
        vals[r * 3u + 2u] = h2;
        lmax = max(lmax, max(fabs(float(h0)), max(fabs(float(h1)), fabs(float(h2)))));
    }

    max_reduce256(sh, tid, lane, sg, lmax);
    const float s = sh[8] * (1.0f / 127.0f);
    if (tid == 0u) yscale[mrow] = s;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const ulong rb = out_base + ulong(r) * 768ul;
        yq[rb + i0] = vit_quant_i8(float(vals[r * 3u + 0u]), inv);
        yq[rb + i1] = vit_quant_i8(float(vals[r * 3u + 1u]), inv);
        yq[rb + i2] = vit_quant_i8(float(vals[r * 3u + 2u]), inv);
    }
}

// ---------------------------------------------------------------------------
// 8b. LayerNorm(768) fused with residual add (x = half(x + r)) and INT8
//     quant. Uploads the residual x_buf in place so the following LN (and
//     future residuals) see the exact residual_add_f16 value.
//     Buffers: 0 x(inout half), 1 r(half), 2 w, 3 b, 4 y(fp16), 5 yq(int8),
//              6 yscale(f32), 7 LnParams. Grid=(M,1,1), TG=256.
// ---------------------------------------------------------------------------
kernel void layernorm_i8_res_f16(
    device half*         x      [[buffer(0)]],
    device const half*   r      [[buffer(1)]],
    device const half*   w      [[buffer(2)]],
    device const half*   b      [[buffer(3)]],
    device half*         y      [[buffer(4)]],
    device int8_t*       yq     [[buffer(5)]],
    device float*        yscale [[buffer(6)]],
    constant LnParams&   p      [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float sh[9];
    const uint K = 768u;
    const ulong base = ulong(row) * ulong(K);
    const uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
    const half s0 = half(float(x[base + i0]) + float(r[base + i0]));
    const half s1 = half(float(x[base + i1]) + float(r[base + i1]));
    const half s2 = half(float(x[base + i2]) + float(r[base + i2]));
    x[base + i0] = s0;
    x[base + i1] = s1;
    x[base + i2] = s2;
    float v0 = float(s0), v1 = float(s1), v2 = float(s2);

    ln_reduce256(sh, tid, lane, sg, v0 + v1 + v2);
    const float mean = sh[8] * (1.0f / float(K));
    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;
    ln_reduce256(sh, tid, lane, sg, d0 * d0 + d1 * d1 + d2 * d2);
    const float var = sh[8] * (1.0f / float(K));
    const float invr = rsqrt(var + p.eps);

    const half n0 = half(d0 * invr);
    const half n1 = half(d1 * invr);
    const half n2 = half(d2 * invr);
    const half h0 = half(float(n0) * float(w[i0]) + float(b[i0]));
    const half h1 = half(float(n1) * float(w[i1]) + float(b[i1]));
    const half h2 = half(float(n2) * float(w[i2]) + float(b[i2]));
    if ((p.pad0 & 1u) == 0u) {
        y[base + i0] = h0;
        y[base + i1] = h1;
        y[base + i2] = h2;
    }

    float lmax = max(fabs(float(h0)), max(fabs(float(h1)), fabs(float(h2))));
    max_reduce256(sh, tid, lane, sg, lmax);
    const float s = sh[8] * (1.0f / 127.0f);
    if (tid == 0u) yscale[row] = s;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    yq[base + i0] = vit_quant_i8(float(h0), inv);
    yq[base + i1] = vit_quant_i8(float(h1), inv);
    yq[base + i2] = vit_quant_i8(float(h2), inv);
}

// ---------------------------------------------------------------------------
// 8c. Merger LayerNorm pack4 fused with residual add and per-merged-row INT8
//     quant. Buffers: 0 x, 1 r, 2 w, 3 b, 4 y(fp16), 5 yq(int8),
//     6 yscale(f32), 7 LnParams (p.M = merged rows). Grid=(M,1,1), TG=256.
// ---------------------------------------------------------------------------
kernel void layernorm_pack4_i8_res_f16(
    device const half*   x      [[buffer(0)]],
    device const half*   r      [[buffer(1)]],
    device const half*   w      [[buffer(2)]],
    device const half*   b      [[buffer(3)]],
    device half*         y      [[buffer(4)]],
    device int8_t*       yq     [[buffer(5)]],
    device float*        yscale [[buffer(6)]],
    constant LnParams&   p      [[buffer(7)]],
    uint mrow [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (mrow >= p.M) return;
    threadgroup float sh[9];
    const uint K = 768u;
    const uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
    const ulong out_base = ulong(mrow) * 3072ul;
    half vals[12];
    float lmax = 0.0f;

    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint row = mrow * 4u + rr;
        const ulong base = ulong(row) * ulong(K);
        const half s0 = half(float(x[base + i0]) + float(r[base + i0]));
        const half s1 = half(float(x[base + i1]) + float(r[base + i1]));
        const half s2 = half(float(x[base + i2]) + float(r[base + i2]));
        float v0 = float(s0), v1 = float(s1), v2 = float(s2);
        ln_reduce256(sh, tid, lane, sg, v0 + v1 + v2);
        const float mean = sh[8] * (1.0f / float(K));
        float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;
        ln_reduce256(sh, tid, lane, sg, d0 * d0 + d1 * d1 + d2 * d2);
        const float var = sh[8] * (1.0f / float(K));
        const float invr = rsqrt(var + p.eps);
        const half n0 = half(d0 * invr);
        const half n1 = half(d1 * invr);
        const half n2 = half(d2 * invr);
        const half h0 = half(float(n0) * float(w[i0]) + float(b[i0]));
        const half h1 = half(float(n1) * float(w[i1]) + float(b[i1]));
        const half h2 = half(float(n2) * float(w[i2]) + float(b[i2]));
        const ulong rb = out_base + ulong(rr) * 768ul;
        if ((p.pad0 & 1u) == 0u) {
            y[rb + i0] = h0;
            y[rb + i1] = h1;
            y[rb + i2] = h2;
        }
        vals[rr * 3u + 0u] = h0;
        vals[rr * 3u + 1u] = h1;
        vals[rr * 3u + 2u] = h2;
        lmax = max(lmax, max(fabs(float(h0)), max(fabs(float(h1)), fabs(float(h2)))));
    }

    max_reduce256(sh, tid, lane, sg, lmax);
    const float s = sh[8] * (1.0f / 127.0f);
    if (tid == 0u) yscale[mrow] = s;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const ulong rb = out_base + ulong(rr) * 768ul;
        yq[rb + i0] = vit_quant_i8(float(vals[rr * 3u + 0u]), inv);
        yq[rb + i1] = vit_quant_i8(float(vals[rr * 3u + 1u]), inv);
        yq[rb + i2] = vit_quant_i8(float(vals[rr * 3u + 2u]), inv);
    }
}

// ---------------------------------------------------------------------------
// 9. INT8 W8A8 MPP GEMM: C[M,N] = A_q[M,K] * B_q[N,K]^T with epilogue
//    (dequant acc * x_scale[m] * w_scale[n] -> half, + bias, + pos, GELU).
//    A_q: [M_pad,K] int8 row-major; B_q: [N,K] int8 row-major; scales f32.
//    BM=64, BN=128, BK=dynamic_extent, execution_simdgroups<4> (128 threads).
//    Grid=((N+127)/128, ceil(M/64), 1). Epilogue variants are compile-time
//    specialized (removes per-element flag branches from the hot loop).
// ---------------------------------------------------------------------------
template <uint FLAGS>
static inline void gemm_i8_impl(
    device const int8_t* Aq,
    device const int8_t* Bq,
    device const float* wscale,
    device const float* xscale,
    device const half* bias,
    device const half* pos,
    device half* C,
    constant GemmParams& p,
    device const half* pos2,
    uint2 tgid
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Aq),
        dextents<int32_t, 2>(int(p.K), int(p.M_pad)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Bq),
        dextents<int32_t, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(mA0, mB0, acc);

    // Cooperative tensor epilogue + vectorized store (coalesced tile store).
    // Rows M..M_pad-1 are within the allocated C/scale buffers and are never
    // consumed (all consumers iterate only m < M).
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(int(p.N), int(p.M_pad)));
    auto mY = tY.slice(n0, m0);
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(n0) + uint(idx[0]);
            const uint m = uint(m0) + uint(idx[1]);
            float v = float(acc[i]) * xscale[m] * wscale[n];
            if (FLAGS & GEMM_FLAG_BIAS) v += float(bias[n]);
            half hv = half(v);
            if (FLAGS & GEMM_FLAG_POS) {
                if (m < p.M) {
                    const bool first = (m < p.pos_split);
                    device const half* ptab = first ? pos : pos2;
                    const ulong prow = first ? ulong(m) : (ulong(m) - ulong(p.pos_split));
                    half ph = ptab[prow * ulong(p.N) + ulong(n)];
                    hv = vit_hadd(hv, ph);
                }
            }
            if (FLAGS & GEMM_FLAG_GELU_TANH) hv = vit_gelu_tanh_fast_half(hv);
            else if (FLAGS & GEMM_FLAG_GELU_ERF) hv = vit_gelu_erf_half(hv);
            out_h[i] = hv;
        }
    }
    out_h.store(mY);
}

#define DEFINE_GEMM_I8(NAME, FLAGS) \
kernel void NAME( \
    device const int8_t* Aq     [[buffer(0)]], \
    device const int8_t* Bq     [[buffer(1)]], \
    device const float*  wscale [[buffer(2)]], \
    device const float*  xscale [[buffer(3)]], \
    device const half*   bias   [[buffer(4)]], \
    device const half*   pos    [[buffer(5)]], \
    device half*         C      [[buffer(6)]], \
    constant GemmParams& p      [[buffer(7)]], \
    device const half*   pos2   [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]] \
) { \
    gemm_i8_impl<FLAGS>(Aq, Bq, wscale, xscale, bias, pos, C, p, pos2, tgid); \
}

DEFINE_GEMM_I8(gemm_i8_bias, GEMM_FLAG_BIAS)
DEFINE_GEMM_I8(gemm_i8_bias_pos, GEMM_FLAG_BIAS | GEMM_FLAG_POS)
DEFINE_GEMM_I8(gemm_i8_gelu_tanh, GEMM_FLAG_BIAS | GEMM_FLAG_GELU_TANH)
DEFINE_GEMM_I8(gemm_i8_gelu_erf, GEMM_FLAG_BIAS | GEMM_FLAG_GELU_ERF)

// ---------------------------------------------------------------------------
// 9b2. Direct-register variant of fused QKV GEMM + RoPE (BM=64, BN=128,
//      execution_simdgroups<4>). In this cooperative-tensor layout each
//      thread holds 4-col groups (g, g^2) that are the two rotary halves
//      (d, d+32) of the same head/row, so no threadgroup staging is needed.
// ---------------------------------------------------------------------------
kernel void gemm_i8_qkv_rope_direct(
    device const int8_t* Aq     [[buffer(0)]],
    device const int8_t* Bq     [[buffer(1)]],
    device const float*  wscale [[buffer(2)]],
    device const float*  xscale [[buffer(3)]],
    device const half*   bias   [[buffer(4)]],
    device half*         Q      [[buffer(5)]],
    device half*         K      [[buffer(6)]],
    device half*         V      [[buffer(7)]],
    device const float*  cos1   [[buffer(8)]],
    device const float*  sin1   [[buffer(9)]],
    device const float*  cos2   [[buffer(10)]],
    device const float*  sin2   [[buffer(11)]],
    constant GemmParams& p      [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Aq),
        dextents<int32_t, 2>(int(p.K), int(p.M_pad)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Bq),
        dextents<int32_t, 2>(int(p.K), int(p.N)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(mA, mB, acc);

    const uint region = uint(n0) / 768u;
    const uint head_base = (uint(n0) % 768u) / 64u;
    const uint head_stride = p.pad1 + p.pad2;
    // 8 lower-half groups per thread: g in {0,1,4,5,8,9,12,13}; pair = g^2.
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 16u; ++g) {
        if ((g & 2u) != 0u) continue;
        auto idx0 = acc.get_multidimensional_index(uint16_t(4u * g));
        const uint row = uint(idx0[1]);
        const uint col = uint(idx0[0]);
        const uint m = uint(m0) + row;
        if (m >= p.M) continue;
        const uint gp = g ^ 2u;
        const bool seg1 = (m >= p.pos_split);
        const uint local = seg1 ? (m - p.pos_split) : m;
        const uint hm = seg1 ? (p.pad1 + local) : local;
        const uint head = head_base + ((col >= 64u) ? 1u : 0u);
        const uint d = (col >= 64u) ? (col - 64u) : col;  // 0..31 (lower half)
        const ulong obase = (ulong(head) * ulong(head_stride) + ulong(hm)) * 64ul;
        if (region == 2u) {
            half h0[4], h1[4];
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint n0c = uint(n0) + col + q;
                const uint n1c = n0c + 32u;
                const uint i0 = 4u * g + q;
                const uint i1 = 4u * gp + q;
                float v0 = float(acc[i0]) * xscale[m] * wscale[n0c];
                v0 += float(bias[n0c]);
                float v1 = float(acc[i1]) * xscale[m] * wscale[n1c];
                v1 += float(bias[n1c]);
                h0[q] = half(v0);
                h1[q] = half(v1);
            }
            *reinterpret_cast<device half4*>(V + obase + d) =
                half4(h0[0], h0[1], h0[2], h0[3]);
            *reinterpret_cast<device half4*>(V + obase + d + 32u) =
                half4(h1[0], h1[1], h1[2], h1[3]);
        } else {
            device const float* cptr = seg1 ? cos2 : cos1;
            device const float* sptr = seg1 ? sin2 : sin1;
            const ulong cs = ulong(local) * 64ul + ulong(d);
            const float4 c4 = *reinterpret_cast<device const float4*>(cptr + cs);
            const float4 s4 = *reinterpret_cast<device const float4*>(sptr + cs);
            const float cv[4] = {c4.x, c4.y, c4.z, c4.w};
            const float sv[4] = {s4.x, s4.y, s4.z, s4.w};
            half o0[4], o1[4];
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint n0c = uint(n0) + col + q;
                const uint n1c = n0c + 32u;
                const uint i0 = 4u * g + q;
                const uint i1 = 4u * gp + q;
                float v0 = float(acc[i0]) * xscale[m] * wscale[n0c];
                v0 += float(bias[n0c]);
                float v1 = float(acc[i1]) * xscale[m] * wscale[n1c];
                v1 += float(bias[n1c]);
                const float hv0 = float(half(v0));
                const float hv1 = float(half(v1));
                o0[q] = half(hv0 * cv[q] - hv1 * sv[q]);
                o1[q] = half(hv1 * cv[q] + hv0 * sv[q]);
            }
            device half* O = (region == 0u) ? Q : K;
            *reinterpret_cast<device half4*>(O + obase + d) =
                half4(o0[0], o0[1], o0[2], o0[3]);
            *reinterpret_cast<device half4*>(O + obase + d + 32u) =
                half4(o1[0], o1[1], o1[2], o1[3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 9c. INT8 GEMM with fused residual add (x += half(acc*wscale*xscale + bias)).
//     Used for attn.proj (x_buf += proj) and mlp.fc2 (x_buf += fc2) so the
//     following LayerNorm reads x_buf directly (eliminates proj_buf/mlp_out
//     writes + residual reads and the separate LN residual-add traffic).
//     X is [M, N] half in/out with row stride N.
// ---------------------------------------------------------------------------
kernel void gemm_i8_bias_res(
    device const int8_t* Aq     [[buffer(0)]],
    device const int8_t* Bq     [[buffer(1)]],
    device const float*  wscale [[buffer(2)]],
    device const float*  xscale [[buffer(3)]],
    device const half*   bias   [[buffer(4)]],
    device half*         X      [[buffer(5)]],
    constant GemmParams& p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Aq),
        dextents<int32_t, 2>(int(p.K), int(p.M_pad)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Bq),
        dextents<int32_t, 2>(int(p.K), int(p.N)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(mA, mB, acc);
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>(int(p.N), int(p.M_pad)));
    auto mX = tX.slice(n0, m0);
    auto xh = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    xh.load(mX);
    const uint16_t cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(n0) + uint(idx[0]);
            const uint m = uint(m0) + uint(idx[1]);
            float v = float(acc[i]) * xscale[m] * wscale[n];
            v += float(bias[n]);
            const half hv = half(v);
            xh[i] = half(float(xh[i]) + float(hv));
        }
    }
    xh.store(mX);
}

// ---------------------------------------------------------------------------
// Fused block-wise FWHT (B=256) + per-token symmetric INT8 quantization.
// X: half [rows, K] (K multiple of 256, K <= 4096); Xq: int8 [rows, K];
// xscale: f32 [rows]. One 128-thread threadgroup (4 warps) per row; each warp
// owns every 4th 256-element block in registers (8 elements per lane), does a
// local 8-point butterfly then a 5-stage lane XOR butterfly equivalent to the
// orthonormal 256-point Walsh-Hadamard transform (scale 1/16 exact), reduces
// the row absmax and writes int8. Matches the offline converter rotation
// (scripts/convert_int8_lang.py --fwht-block 256).
// ---------------------------------------------------------------------------
struct FwhtQuantParams {
    int rows;
    int K;
};

static inline void fwht8_local(float v[8]) {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    const float a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    const float b4 = a4 + a5, b5 = a4 - a5, b6 = a6 + a7, b7 = a6 - a7;
    const float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
    const float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
    v[0] = c0 + c4;
    v[4] = c0 - c4;
    v[1] = c1 + c5;
    v[5] = c1 - c5;
    v[2] = c2 + c6;
    v[6] = c2 - c6;
    v[3] = c3 + c7;
    v[7] = c3 - c7;
}

kernel void fwht_quant_256(
    device const half* X [[buffer(0)]],
    device int8_t* Xq [[buffer(1)]],
    device float* xscale [[buffer(2)]],
    constant FwhtQuantParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]
) {
    if (int(row) >= p.rows) return;
    const int K = p.K;
    const int nblocks = K >> 8;
    threadgroup float sh[4];
    float v[4][8];
    float amax = 0.0f;
    device const half* xr = X + (size_t)row * (size_t)K;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int b = int(warp) + 4 * s;
        if (b < nblocks) {
            const size_t base = (size_t)b * 256u + (size_t)lane * 8u;
            float t[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) t[j] = float(xr[base + (size_t)j]);
            fwht8_local(t);
            #pragma unroll
            for (int stage = 0; stage < 5; ++stage) {
                const int mask = 1 << stage;
                const bool hi = (int(lane) & mask) != 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = t[j];
                    const float o = simd_shuffle_xor(a, ushort(mask));
                    t[j] = hi ? (o - a) : (a + o);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] *= 0.0625f;  // 1/sqrt(256)
                v[s][j] = t[j];
                amax = max(amax, fabs(t[j]));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[s][j] = 0.0f;
        }
    }
    amax = simd_max(amax);
    if (lane == 0u) sh[warp] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    const float scale = gmax * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) xscale[row] = scale;
    device int8_t* qr = Xq + (size_t)row * (size_t)K;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int b = int(warp) + 4 * s;
        if (b < nblocks) {
            const size_t base = (size_t)b * 256u + (size_t)lane * 8u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qr[base + (size_t)j] =
                    int8_t(int(clamp(rint(v[s][j] * inv), -127.0f, 127.0f)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Optional diagnostics (DEXTER_DEBUG_BLOCKS=1): per-row activation max/RMS
// stats and per-block residual stream snapshot copies for the 12 ViT blocks.
// ---------------------------------------------------------------------------
struct DebugCopyParams {
    long n;
    long dst_offset;
    long src_offset;
};

kernel void vision_debug_copy_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DebugCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (long(gid) >= p.n) return;
    dst[p.dst_offset + long(gid)] = src[p.src_offset + long(gid)];
}

struct VisionDebugStatsParams {
    int rows;
    int dim;
};

kernel void vision_row_stats(
    device const half* src [[buffer(0)]],
    device float* stats [[buffer(1)]],
    constant VisionDebugStatsParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (int(row) >= p.rows) return;
    threadgroup float sh[16];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float amax = 0.0f;
    float ss = 0.0f;
    device const half* xr = src + (size_t)row * (size_t)p.dim;
    for (int d = int(tid); d < p.dim; d += 256) {
        const float x = float(xr[d]);
        amax = max(amax, fabs(x));
        ss += x * x;
    }
    amax = simd_max(amax);
    ss = simd_sum(ss);
    if (lane == 0u) {
        sh[sg] = amax;
        sh[8 + sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f, s = 0.0f;
        for (int i = 0; i < 8; ++i) {
            m = max(m, sh[i]);
            s += sh[8 + i];
        }
        stats[(size_t)row * 2u + 0u] = m;
        stats[(size_t)row * 2u + 1u] = sqrt(s / float(p.dim));
    }
}

// ---------------------------------------------------------------------------
// Fused LayerNorm(768) (+ optional residual add) + block FWHT (B=256) +
// per-row INT8 quant for the rotated W8A8 vision path. 256 threads = one
// element per 256-block index per thread (K=768 = 3 blocks); FWHT butterflies
// run in ascending bit order (bits0..7), matching fwht_quant_256, and skip the
// intermediate fp16 nrm_buf write/read.
// ---------------------------------------------------------------------------
static inline void vit_fwht256_3blocks(
    threadgroup float* shv, threadgroup float* sh, float yv[3], int tid, int lane, int sg,
    device int8_t* yq, device float* yscale, int row, uint base
) {
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int mask = 1 << stage;
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const float a = yv[b];
            const float o = simd_shuffle_xor(a, ushort(mask));
            yv[b] = hi ? (o - a) : (a + o);
        }
    }
    #pragma unroll
    for (int b = 0; b < 3; ++b) shv[tid * 3 + b] = yv[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int stage = 0; stage < 3; ++stage) {
        const int mask = 32 << stage;
        const int tidp = tid ^ mask;
        const bool hi = (tid & mask) != 0;
        float nv[3];
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const float a = shv[tid * 3 + b];
            const float o = shv[tidp * 3 + b];
            nv[b] = hi ? (o - a) : (a + o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int b = 0; b < 3; ++b) shv[tid * 3 + b] = nv[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float amax = 0.0f;
    #pragma unroll
    for (int b = 0; b < 3; ++b) {
        yv[b] = shv[tid * 3 + b] * 0.0625f;
        amax = max(amax, fabs(yv[b]));
    }
    max_reduce256(sh, uint(tid), uint(lane), uint(sg), amax);
    const float scale = sh[8] * (1.0f / 127.0f);
    if (tid == 0) yscale[row] = scale;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    #pragma unroll
    for (int b = 0; b < 3; ++b) {
        yq[base + uint(tid) + uint(256 * b)] = vit_quant_i8(yv[b], inv);
    }
}

static inline void vit_fwht8_local(float v[8]) {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    const float a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    const float b4 = a4 + a5, b5 = a4 - a5, b6 = a6 + a7, b7 = a6 - a7;
    const float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
    const float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
    v[0] = c0 + c4; v[4] = c0 - c4;
    v[1] = c1 + c5; v[5] = c1 - c5;
    v[2] = c2 + c6; v[6] = c2 - c6;
    v[3] = c3 + c7; v[7] = c3 - c7;
}

// 96-thread (3 warps) per-row LN+FWHT(B=256)+INT8 quant. Warp b owns the
// 256-element block b; each lane holds 8 contiguous elements (three FP32
// scalar reductions + one simd_sum/simd_max per warp, 3 barriers total).
kernel void layernorm_fwht_q_f16(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* b [[buffer(2)]],
    device int8_t* yq [[buffer(3)]],
    device float* yscale [[buffer(4)]],
    constant LnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float sh[4];
    threadgroup float shv[4];
    threadgroup float shm[4];
    const uint K = 768u;
    const ulong base = ulong(row) * ulong(K);
    const uint idx0 = warp * 256u + lane * 8u;
    half hv[8];
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float xf = float(x[base + idx0 + uint(j)]);
        v[j] = xf;
    }
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) s += v[j];
    s = simd_sum(s);
    if (lane == 0u) sh[warp] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (sh[0] + sh[1] + sh[2]) * (1.0f / float(K));
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float d = v[j] - mean;
        ss += d * d;
    }
    ss = simd_sum(ss);
    if (lane == 0u) shv[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = (shv[0] + shv[1] + shv[2]) * (1.0f / float(K));
    const float invr = rsqrt(var + p.eps);
    float yv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint i = idx0 + uint(j);
        const half n = half((v[j] - mean) * invr);
        const half h = half(float(n) * float(w[i]) + float(b[i]));
        hv[j] = h;
        yv[j] = float(h);
    }
    vit_fwht8_local(yv);
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int mask = 1 << stage;
        const bool hi = (int(lane) & mask) != 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = yv[j];
            const float o = simd_shuffle_xor(a, ushort(mask));
            yv[j] = hi ? (o - a) : (a + o);
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yv[j] *= 0.0625f;
        amax = max(amax, fabs(yv[j]));
    }
    amax = simd_max(amax);
    if (lane == 0u) shm[warp] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = max(shm[0], max(shm[1], shm[2]));
    const float scale = gmax * (1.0f / 127.0f);
    if (tid == 0u) yscale[row] = scale;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yq[base + idx0 + uint(j)] = vit_quant_i8(yv[j], inv);
    }
}

kernel void layernorm_res_fwht_q_f16(
    device half* x [[buffer(0)]],
    device const half* r [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device const half* b [[buffer(3)]],
    device int8_t* yq [[buffer(4)]],
    device float* yscale [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float sh[9];
    threadgroup float shv[256 * 3];
    const uint K = 768u;
    const ulong base = ulong(row) * ulong(K);
    const half s0 = half(float(x[base + tid]) + float(r[base + tid]));
    const half s1 = half(float(x[base + tid + 256u]) + float(r[base + tid + 256u]));
    const half s2 = half(float(x[base + tid + 512u]) + float(r[base + tid + 512u]));
    x[base + tid] = s0;
    x[base + tid + 256u] = s1;
    x[base + tid + 512u] = s2;
    float v0 = float(s0), v1 = float(s1), v2 = float(s2);
    ln_reduce256(sh, tid, lane, sg, v0 + v1 + v2);
    const float mean = sh[8] * (1.0f / float(K));
    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;
    ln_reduce256(sh, tid, lane, sg, d0 * d0 + d1 * d1 + d2 * d2);
    const float var = sh[8] * (1.0f / float(K));
    const float invr = rsqrt(var + p.eps);
    const half n0 = half(d0 * invr), n1 = half(d1 * invr), n2 = half(d2 * invr);
    const half h0 = half(float(n0) * float(w[tid]) + float(b[tid]));
    const half h1 = half(float(n1) * float(w[tid + 256u]) + float(b[tid + 256u]));
    const half h2 = half(float(n2) * float(w[tid + 512u]) + float(b[tid + 512u]));
    float yv[3] = {float(h0), float(h1), float(h2)};
    vit_fwht256_3blocks(shv, sh, yv, int(tid), int(lane), int(sg), yq, yscale, int(row), uint(base));
}
