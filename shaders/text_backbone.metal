// Qwen3.5-0.8B text decoder (Track 3) — Metal 4.1 / MPP kernels.
// Runtime-compiled via MTLDevice newLibraryWithSource (MTLLanguageVersion4_1).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// General FP16 GEMM via MetalPerformancePrimitives matmul2d:
//   C[M,N] = A[M,K] * B[N,K]^T  (A row-major, B row-major, all half, fp32 acc)
// K must be a multiple of BK; N padded extents handled by MPP bounds checks.
// M is the real row count; host allocates A/C padded to BM so global accesses
// past M stay in bounds.
// ---------------------------------------------------------------------------
struct GemmParams {
    int M;
    int N;
    int K;
};

template <int BM, int BN, int BK>
inline void gemm_f16_impl(
    device half* A, device half* B, device half* C,
    constant GemmParams& p, uint2 tgid
) {
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(p.N, p.M));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mC = tC.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (int k = 0; k < p.K; k += BK) {
        auto mA = tA.slice(k, m0);
        auto mB = tB.slice(k, n0);
        op.run(mA, mB, acc);
    }

    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mC);
}

kernel void gemm_f16_bm64(
    device half* A [[buffer(0)]], device half* B [[buffer(1)]],
    device half* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    // Tuned on M5 Pro: BM64/BN128/BK256 beats BM128/BN64/BK128 by ~8-10%
    // on all language-linear shapes (N in {512..6144}, K in {1024,2048,3584}).
    gemm_f16_impl<64, 128, 256>(A, B, C, p, tgid);
}

kernel void gemm_f16_bm128(
    device half* A [[buffer(0)]], device half* B [[buffer(1)]],
    device half* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    gemm_f16_impl<128, 128, 256>(A, B, C, p, tgid);
}

// ---------------------------------------------------------------------------
// W8A8 INT8 GEMM via MetalPerformancePrimitives matmul2d:
//   C[M,N] = A_q[M,K] * B_q[N,K]^T (int8 x int8 -> int32 exact),
//   epilogue C = half(acc * x_scale[row] * w_scale[col]).
// BM=32, BN=128, BK=dynamic_extent. K must be a multiple of 128 and N a
// multiple of 128 (true for all backbone linears). M may be arbitrary; buffers
// are padded to >=32 rows and MPP bounds-checks against the real M extent.
struct I8GemmParams {
    int M;
    int N;
    int K;
};

kernel void gemm_w8a8_bm32(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device const float* x_scale [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant I8GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const int m0 = int(tgid.y) * 32;
    const int n0 = int(tgid.x) * 128;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>(p.K, p.N));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    op.run(mA, mB, acc);
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    device const float* sw = w_scale + n0;
    device const float* sx = x_scale + m0;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(float(acc[i]) * float(sx[idx[1]]) * float(sw[idx[0]]));
        }
    }
    out_h.store(mY);
}

// ---------------------------------------------------------------------------
// Input embedding gather (+ state projection Linear(5->1024)).
// ---------------------------------------------------------------------------
struct EmbedParams {
    int T;
    int frame_tokens;
    int fovea_tokens;
};

kernel void embed_gather(
    device const int* token_ids [[buffer(0)]],
    device const int* segment [[buffer(1)]],
    device const int* index [[buffer(2)]],
    device const float* projection_state [[buffer(3)]],
    device const float* frame_tokens [[buffer(4)]],
    device const float* fovea_tokens [[buffer(5)]],
    device const half* embed_tokens [[buffer(6)]],
    device const half* state_proj_w [[buffer(7)]],
    device const half* state_proj_b [[buffer(8)]],
    device const half* head_tokens [[buffer(9)]],
    device half* out [[buffer(10)]],
    constant EmbedParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= p.T) return;
    const int d = int(tgid.x) * 256 + int(tid);
    const int seg = segment[t];
    const int idx = index[t];
    half v = half(0.0h);
    if (seg == 0) {
        const int tok = token_ids[idx];
        v = embed_tokens[(size_t)tok * 1024u + (size_t)d];
    } else if (seg == 1) {
        float acc = 0.0f;
        for (int j = 0; j < 5; ++j) {
            const half xh = half(projection_state[(size_t)idx * 5u + (size_t)j]);
            const half wh = state_proj_w[(size_t)d * 5u + (size_t)j];
            acc += float(xh) * float(wh);
        }
        v = half(acc + float(state_proj_b[d]));
    } else if (seg == 2) {
        v = half(fovea_tokens[(size_t)idx * 1024u + (size_t)d]);
    } else if (seg == 4) {
        v = head_tokens[(size_t)idx * 1024u + (size_t)d];
    } else if (seg == 5) {
        v = half(frame_tokens[(size_t)idx * 1024u + (size_t)d]);
    }
    out[(size_t)t * 1024u + (size_t)d] = v;
}

// ---------------------------------------------------------------------------
// Centred RMSNorm: y = half(rms_norm(x_f32, 1 + w_f32, eps)).
// One 128-thread threadgroup per row.
// ---------------------------------------------------------------------------
struct NormParams {
    int rows;
    int dim;
    int in_stride;
    int out_stride;
    int in_offset;
    int out_offset;
    float eps;
    int pad0;
};

kernel void rmsnorm_centred_f16(
    device const half* in [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= uint(p.rows)) return;
    threadgroup float sh[4];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float ss = 0.0f;
    device const half* xrow = in + p.in_offset + (size_t)row * (size_t)p.in_stride;
    for (int d = int(tid); d < p.dim; d += 128) {
        const float x = float(xrow[d]);
        ss += x * x;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(sh[0] / float(p.dim) + p.eps);
    device half* yrow = out + p.out_offset + (size_t)row * (size_t)p.out_stride;
    for (int d = int(tid); d < p.dim; d += 128) {
        const float x = float(xrow[d]);
        const float y = x * r * (1.0f + w[d]);
        yrow[d] = half(y);
    }
}

// Fused centred RMSNorm + per-token W8A8 INT8 activation quantization.
// Specialized for dim == 1024 (all backbone layer norms). Writes the fp16
// normalized tensor (bit-identical to rmsnorm_centred_f16), its int8 quantized
// copy [rows,1024] row-major, and fp32 per-row symmetric scales (absmax/127).
kernel void rmsnorm_centred_f16_q(
    device const half* in [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    device int8_t* out_q [[buffer(3)]],
    device float* x_scale [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= uint(p.rows) || p.dim != 1024) return;
    threadgroup float sh[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float ss = 0.0f;
    device const half* xrow = in + p.in_offset + (size_t)row * (size_t)p.in_stride;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        const float x = float(xrow[d]);
        ss += x * x;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(sh[0] / float(p.dim) + p.eps);
    device half* yrow = out + p.out_offset + (size_t)row * (size_t)p.out_stride;
    device int8_t* qrow = out_q + (size_t)row * 1024u;
    float yv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        const float x = float(xrow[d]);
        const half yh = half(x * r * (1.0f + w[d]));
        if (p.pad0 != 0) yrow[d] = yh;
        yv[i] = float(yh);
        amax = max(amax, fabs(yv[i]));
    }
    amax = simd_max(amax);
    if (lane == 0u) sh[4 + sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 4; ++i) m = max(m, sh[4 + i]);
        sh[4] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh[4] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[row] = scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        qrow[d] = int8_t(int(clamp(rint(yv[i] * inv), -127.0f, 127.0f)));
    }
}

// Fused residual add + centred RMSNorm + per-token int8 quantization.
// xrow[d] = half(float(xrow[d]) + float(residrow[d])) (identical to add_f16),
// then the same RMSNorm/quant math as rmsnorm_centred_f16_q on the updated x.
// Dim 1024, 128 threads per row; p.pad0 != 0 writes fp16 normalized output.
kernel void rmsnorm_centred_f16_add_q(
    device half* in [[buffer(0)]],
    device const half* resid [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device half* out [[buffer(3)]],
    device int8_t* out_q [[buffer(4)]],
    device float* x_scale [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= uint(p.rows) || p.dim != 1024) return;
    threadgroup float sh[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    device half* xrow = in + p.in_offset + (size_t)row * (size_t)p.in_stride;
    device const half* rrow = resid + p.in_offset + (size_t)row * (size_t)p.in_stride;
    float xv[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        const half xn = half(float(xrow[d]) + float(rrow[d]));
        xrow[d] = xn;
        xv[i] = float(xn);
        ss += xv[i] * xv[i];
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(sh[0] / float(p.dim) + p.eps);
    device half* yrow = out + p.out_offset + (size_t)row * (size_t)p.out_stride;
    device int8_t* qrow = out_q + (size_t)row * 1024u;
    float yv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        const half yh = half(xv[i] * r * (1.0f + w[d]));
        if (p.pad0 != 0) yrow[d] = yh;
        yv[i] = float(yh);
        amax = max(amax, fabs(yv[i]));
    }
    amax = simd_max(amax);
    if (lane == 0u) sh[4 + sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 4; ++i) m = max(m, sh[4 + i]);
        sh[4] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh[4] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[row] = scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        qrow[d] = int8_t(int(clamp(rint(yv[i] * inv), -127.0f, 127.0f)));
    }
}

// Final norm: centred RMSNorm cast fp16 then converted to float32 output.
kernel void final_norm_centred_f32(
    device const half* in [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= uint(p.rows)) return;
    threadgroup float sh[4];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float ss = 0.0f;
    device const half* xrow = in + p.in_offset + (size_t)row * (size_t)p.in_stride;
    for (int d = int(tid); d < p.dim; d += 128) {
        const float x = float(xrow[d]);
        ss += x * x;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(sh[0] / float(p.dim) + p.eps);
    device float* yrow = out + p.out_offset + (size_t)row * (size_t)p.out_stride;
    for (int d = int(tid); d < p.dim; d += 128) {
        const float x = float(xrow[d]);
        const half yh = half(x * r * (1.0f + w[d]));
        yrow[d] = float(yh);
    }
}

// ---------------------------------------------------------------------------
// GatedDeltaNet kernels
// ---------------------------------------------------------------------------
struct ConvParams {
    int T;
    int C;
};

// Causal depthwise conv1d (k=4, left pad 3) + SiLU, fp16 in/out (conv acc fp32,
// conv result rounded to fp16 then SiLU in fp16 like MLX).
// Channels 0..4095 (q|k) write to out_qk [T,4096]; channels 4096..6143 (v)
// write to out_v [T,2048].
kernel void gdn_conv_silu(
    device const half* mixed [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* out_qk [[buffer(2)]],
    device half* out_v [[buffer(3)]],
    constant ConvParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    const int c = int(tgid.x) * 256 + int(tid);
    if (t >= p.T || c >= p.C) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ti = t - 3 + k;
        if (ti >= 0) {
            acc += float(w[(size_t)c * 4u + (size_t)k]) *
                   float(mixed[(size_t)ti * (size_t)p.C + (size_t)c]);
        }
    }
    const float ch = float(half(acc));
    const half y = half(ch / (1.0f + exp(-ch)));
    if (c < 4096) {
        out_qk[(size_t)t * 4096u + (size_t)c] = y;
    } else {
        out_v[(size_t)t * 2048u + (size_t)(c - 4096)] = y;
    }
}

// Optimized causal conv1d + SiLU used by the W8A8 int8 path: each thread
// processes 16 consecutive tokens for one channel, keeping the 4-tap window in
// registers (weights loaded once; mixed read ~1.2x instead of 4x per token).
kernel void gdn_conv_silu_v2(
    device const half* mixed [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* out_qk [[buffer(2)]],
    device half* out_v [[buffer(3)]],
    constant ConvParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const int c = int(tgid.x) * 256 + int(tid);
    if (c >= p.C) return;
    const int t0 = int(tgid.y) * 16;
    const float w0 = float(w[(size_t)c * 4u + 0u]);
    const float w1 = float(w[(size_t)c * 4u + 1u]);
    const float w2 = float(w[(size_t)c * 4u + 2u]);
    const float w3 = float(w[(size_t)c * 4u + 3u]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    if (t0 >= 3) a0 = float(mixed[(size_t)(t0 - 3) * (size_t)p.C + (size_t)c]);
    if (t0 >= 2) a1 = float(mixed[(size_t)(t0 - 2) * (size_t)p.C + (size_t)c]);
    if (t0 >= 1) a2 = float(mixed[(size_t)(t0 - 1) * (size_t)p.C + (size_t)c]);
    const bool is_qk = c < 4096;
    device half* out = is_qk ? out_qk : out_v;
    const int co = is_qk ? c : c - 4096;
    const int ostride = is_qk ? 4096 : 2048;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int t = t0 + i;
        if (t >= p.T) break;
        const float a3 = float(mixed[(size_t)t * (size_t)p.C + (size_t)c]);
        const float acc = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
        const float ch = float(half(acc));
        const half y = half(ch / (1.0f + fast::exp(-ch)));
        out[(size_t)t * (size_t)ostride + (size_t)co] = y;
        a0 = a1;
        a1 = a2;
        a2 = a3;
    }
}

// Fused causal conv1d + SiLU + L2 norm scales for the int8 path.
// Grid (48, ceil(T/16)), one 32-lane warp per threadgroup; warps 0..15 handle
// q heads, 16..31 k heads, 32..47 v heads (128 channels each, 4 dims/lane).
// Bit-exact with gdn_conv_silu_v2 outputs and gdn_qk_l2_scale norms.
kernel void gdn_conv_silu_l2(
    device const half* mixed [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* out_qk [[buffer(2)]],
    device half* out_v [[buffer(3)]],
    device float* qk_scale [[buffer(5)]],
    constant ConvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const int tx = int(tgid.x);
    const bool is_v = tx >= 32;
    const bool is_q = tx < 16;
    const int h = is_v ? (tx - 32) : (is_q ? tx : (tx - 16));
    const int base = is_q ? (h * 128) : (is_v ? (4096 + h * 128) : (2048 + h * 128));
    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = base + int(lane) + 32 * i;
        w0[i] = float(w[(size_t)c * 4u + 0u]);
        w1[i] = float(w[(size_t)c * 4u + 1u]);
        w2[i] = float(w[(size_t)c * 4u + 2u]);
        w3[i] = float(w[(size_t)c * 4u + 3u]);
    }
    const int t0 = int(tgid.y) * 16;
    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0};
    if (t0 >= 3) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = base + int(lane) + 32 * i;
            a0[i] = float(mixed[(size_t)(t0 - 3) * (size_t)p.C + (size_t)c]);
        }
    }
    if (t0 >= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = base + int(lane) + 32 * i;
            a1[i] = float(mixed[(size_t)(t0 - 2) * (size_t)p.C + (size_t)c]);
        }
    }
    if (t0 >= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = base + int(lane) + 32 * i;
            a2[i] = float(mixed[(size_t)(t0 - 1) * (size_t)p.C + (size_t)c]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int t = t0 + j;
        if (t >= p.T) break;
        float yf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = base + int(lane) + 32 * i;
            const float a3 = float(mixed[(size_t)t * (size_t)p.C + (size_t)c]);
            const float acc = w0[i] * a0[i] + w1[i] * a1[i] + w2[i] * a2[i] + w3[i] * a3;
            const float ch = float(half(acc));
            const half y = half(ch / (1.0f + fast::exp(-ch)));
            if (is_v) {
                out_v[(size_t)t * 2048u + (size_t)(h * 128 + int(lane) + 32 * i)] = y;
            } else {
                out_qk[(size_t)t * 4096u + (size_t)c] = y;
            }
            yf[i] = float(y);
            a0[i] = a1[i];
            a1[i] = a2[i];
            a2[i] = a3;
        }
        if (!is_v) {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) ss += yf[i] * yf[i];
            ss = simd_sum(ss);
            if (lane == 0u) {
                const float inv = rsqrt(ss + 1e-6f);
                qk_scale[((size_t)t * 16u + (size_t)h) * 2u + (is_q ? 0u : 1u)] = inv;
            }
        }
    }
}

struct GdnGateParams {
    int T;
};

// in_proj_b (16) -> sigmoid(fp32(half)) = beta; in_proj_a (16) -> decay.
// One 32-thread threadgroup per token; lane n<16 does b, n>=16 does a.
kernel void gdn_gates(
    device const half* x [[buffer(0)]],
    device const half* w_b [[buffer(1)]],
    device const half* w_a [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* beta [[buffer(5)]],
    device float* decay [[buffer(6)]],
    constant GdnGateParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint n [[thread_index_in_threadgroup]]
) {
    if (int(t) >= p.T) return;
    device const half* xrow = x + (size_t)t * 1024u;
    const bool is_b = (n < 16u);
    const uint o = is_b ? n : (n - 16u);
    device const half* wr = (is_b ? w_b : w_a) + (size_t)o * 1024u;
    float acc = 0.0f;
    for (int k = 0; k < 1024; ++k) {
        acc += float(xrow[k]) * float(wr[k]);
    }
    const float h = float(half(acc));
    if (is_b) {
        beta[(size_t)t * 16u + (size_t)o] = 1.0f / (1.0f + exp(-h));
    } else {
        const float a = h + dt_bias[o];
        const float sp = a > 20.0f ? a : log(1.0f + exp(a));
        const float log_decay = -exp(A_log[o]) * sp;
        decay[(size_t)t * 16u + (size_t)o] = exp(log_decay);
    }
}

// 4-token-per-warp GDN gates: reuses each weight load across 4 tokens while
// keeping the exact per-token k-ascending accumulation order and output math
// of gdn_gates (bit-exact). Grid ceil(T/4), 32 threads.
kernel void gdn_gates4(
    device const half* x [[buffer(0)]],
    device const half* w_b [[buffer(1)]],
    device const half* w_a [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* beta [[buffer(5)]],
    device float* decay [[buffer(6)]],
    constant GdnGateParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint n [[thread_index_in_threadgroup]]
) {
    const int t0 = int(tg) * 4;
    if (t0 >= p.T) return;
    const bool is_b = (n < 16u);
    const uint o = is_b ? n : (n - 16u);
    device const half* wr = (is_b ? w_b : w_a) + (size_t)o * 1024u;
    const int t1 = min(t0 + 1, p.T - 1);
    const int t2 = min(t0 + 2, p.T - 1);
    const int t3 = min(t0 + 3, p.T - 1);
    device const half* x0 = x + (size_t)t0 * 1024u;
    device const half* x1 = x + (size_t)t1 * 1024u;
    device const half* x2 = x + (size_t)t2 * 1024u;
    device const half* x3 = x + (size_t)t3 * 1024u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 1024; k += 4) {
        const half4 w4 = *reinterpret_cast<device const half4*>(wr + k);
        const half4 p0 = *reinterpret_cast<device const half4*>(x0 + k);
        const half4 p1 = *reinterpret_cast<device const half4*>(x1 + k);
        const half4 p2 = *reinterpret_cast<device const half4*>(x2 + k);
        const half4 p3 = *reinterpret_cast<device const half4*>(x3 + k);
        const float w0v = float(w4.x);
        const float w1v = float(w4.y);
        const float w2v = float(w4.z);
        const float w3v = float(w4.w);
        a0 += float(p0.x) * w0v; a1 += float(p1.x) * w0v;
        a2 += float(p2.x) * w0v; a3 += float(p3.x) * w0v;
        a0 += float(p0.y) * w1v; a1 += float(p1.y) * w1v;
        a2 += float(p2.y) * w1v; a3 += float(p3.y) * w1v;
        a0 += float(p0.z) * w2v; a1 += float(p1.z) * w2v;
        a2 += float(p2.z) * w2v; a3 += float(p3.z) * w2v;
        a0 += float(p0.w) * w3v; a1 += float(p1.w) * w3v;
        a2 += float(p2.w) * w3v; a3 += float(p3.w) * w3v;
    }
    float av[4] = {a0, a1, a2, a3};
    for (int u = 0; u < 4; ++u) {
        const int tt = t0 + u;
        if (tt >= p.T) break;
        const float h = float(half(av[u]));
        if (is_b) {
            beta[(size_t)tt * 16u + (size_t)o] = 1.0f / (1.0f + exp(-h));
        } else {
            const float a = h + dt_bias[o];
            const float sp = a > 20.0f ? a : log(1.0f + exp(a));
            const float log_decay = -exp(A_log[o]) * sp;
            decay[(size_t)tt * 16u + (size_t)o] = exp(log_decay);
        }
    }
}

struct L2Params {
    int T;
};

// L2-normalize q (and multiply by 1/sqrt(128)) and k over 128 dims, fp32.
// grid (T, 32): y<16 -> q head y, y>=16 -> k head y-16.
kernel void gdn_qk_l2(
    device const half* conv_qk [[buffer(0)]],
    device float* qf [[buffer(1)]],
    device float* kf [[buffer(2)]],
    constant L2Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.x);
    const int y = int(tgid.y);
    if (t >= p.T) return;
    const bool is_q = y < 16;
    const int h = is_q ? y : (y - 16);
    const int base = (is_q ? h * 128 : 2048 + h * 128);
    device const half* src = conv_qk + (size_t)t * 4096u + (size_t)base;
    float s[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + 32 * i;
        s[i] = float(src[d]);
        ss += s[i] * s[i];
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss + 1e-6f);
    device float* dst = (is_q ? qf : kf) + ((size_t)t * 16u + (size_t)h) * 128u;
    if (is_q) {
        const float scale = 0.088388347648318442f;  // 1/sqrt(128)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            dst[d] = (s[i] * inv) * scale;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            dst[d] = s[i] * inv;
        }
    }
}

// L2 normalization scales only (for the W8A8 int8 path): the delta kernel reads
// conv_qk half directly and applies these per-(token,head) inverse norms, saving
// the fp32 qf/kf write/read traffic of gdn_qk_l2.
kernel void gdn_qk_l2_scale(
    device const half* conv_qk [[buffer(0)]],
    device float* qk_scale [[buffer(1)]],
    constant L2Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.x);
    const int y = int(tgid.y);
    if (t >= p.T) return;
    const bool is_q = y < 16;
    const int h = is_q ? y : (y - 16);
    const int base = is_q ? (h * 128) : (2048 + h * 128);
    device const half* src = conv_qk + (size_t)t * 4096u + (size_t)base;
    float s[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + 32 * i;
        s[i] = float(src[d]);
        ss += s[i] * s[i];
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss + 1e-6f);
    if (lane == 0u) {
        qk_scale[((size_t)t * 16u + (size_t)h) * 2u + (is_q ? 0u : 1u)] = inv;
    }
}

struct GdnDeltaParams {
    int T;
};

// MLX gated_delta_rule recurrence (zero initial state), batch=1, Hk=Hv=16,
// Dk=Dv=128. Each 32-lane warp owns 4 value rows (dv) to share k/q loads and
// expose 4 independent simd_sum chains per time step.
// grid (1, 32, 16) threadgroups, 32 threads each -> dv0 = tgid.y * 4.
kernel void gdn_delta(
    device const float* qf [[buffer(0)]],
    device const float* kf [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const float* decay [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant GdnDeltaParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const int lane = int(gid.x);    // 0..31
    const int dv0 = int(gid.y) * 4; // 0..124
    const int hv = int(gid.z);      // 0..15
    float state[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int i = 0; i < 4; ++i) state[r][i] = 0.0f;

    for (int t = 0; t < p.T; ++t) {
        const size_t base = ((size_t)t * 16u + (size_t)hv) * 128u;
        const float gate = decay[(size_t)t * 16u + (size_t)hv];
        const float beta_t = beta[(size_t)t * 16u + (size_t)hv];
        float k[4], q[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = 4 * lane + i;
            k[i] = kf[base + (size_t)d];
            q[i] = qf[base + (size_t)d];
        }
        float outv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float memory = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                state[r][i] *= gate;
                memory += state[r][i] * k[i];
            }
            memory = simd_sum(memory);
            const float delta = (float(v[base + (size_t)(dv0 + r)]) - memory) * beta_t;
            float out = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                state[r][i] += k[i] * delta;
                out += state[r][i] * q[i];
            }
            outv[r] = simd_sum(out);
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) y[base + (size_t)(dv0 + r)] = outv[r];
        }
    }
}

// Fast GDN recurrence for the W8A8 int8 path: 64 threads (2 warps = 16 value
// rows) per threadgroup, grid (8,16); 4 lanes per value row (32 dk state/lane),
// k/q staged in double-buffered shared memory and prefetched one token ahead
// together with decay/beta/v to hide global latency. Reads conv_qk half + L2
// scales directly (no fp32 qf/kf buffers).
kernel void gdn_delta_fast(
    device const half* conv_qk [[buffer(0)]],
    device const float* qk_scale [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const float* decay [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant GdnDeltaParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_k[2][128];
    threadgroup float sh_q[2][128];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint row_in_warp = lane >> 2;
    const uint sub = lane & 3u;
    const int hv = int(tgid.y);
    const int dv = int(tgid.x) * 16 + int(warp) * 8 + int(row_in_warp);
    const int doff = int(sub) * 32;
    const int qch = hv * 128;
    const int kch = 2048 + hv * 128;
    float4 state[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) state[i] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 64u) {
        const float invq = qk_scale[(size_t)hv * 2u + 0u];
        const float invk = qk_scale[(size_t)hv * 2u + 1u];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = int(tid) + u * 64;
            const float qh = float(conv_qk[(size_t)qch + (size_t)idx]);
            const float kh = float(conv_qk[(size_t)kch + (size_t)idx]);
            sh_q[0][idx] = (qh * invq) * 0.088388347648318442f;
            sh_k[0][idx] = kh * invk;
        }
    }
    float gate = decay[(size_t)hv];
    float beta_t = beta[(size_t)hv];
    float vcur = float(v[(size_t)hv * 128u + (size_t)dv]);
    for (int t = 0; t < p.T; ++t) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t base = ((size_t)t * 16u + (size_t)hv) * 128u;
        const bool has_next = (t + 1 < p.T);
        float ngate = gate, nbeta = beta_t, nv = vcur;
        float qh0 = 0.0f, kh0 = 0.0f, qh1 = 0.0f, kh1 = 0.0f, invq = 0.0f, invk = 0.0f;
        if (has_next) {
            ngate = decay[((size_t)t + 1u) * 16u + (size_t)hv];
            nbeta = beta[((size_t)t + 1u) * 16u + (size_t)hv];
            nv = float(v[base + 16u * 128u + (size_t)dv]);
            if (tid < 64u) {
                const size_t off = ((size_t)t + 1u) * 4096u;
                qh0 = float(conv_qk[off + (size_t)qch + (size_t)tid]);
                kh0 = float(conv_qk[off + (size_t)kch + (size_t)tid]);
                qh1 = float(conv_qk[off + (size_t)qch + (size_t)tid + 64u]);
                kh1 = float(conv_qk[off + (size_t)kch + (size_t)tid + 64u]);
                invq = qk_scale[((size_t)t + 1u) * 32u + (size_t)hv * 2u + 0u];
                invk = qk_scale[((size_t)t + 1u) * 32u + (size_t)hv * 2u + 1u];
            }
        }
        const int slot = t & 1;
        threadgroup const float4* kp4 =
            reinterpret_cast<threadgroup const float4*>(&sh_k[slot][doff]);
        threadgroup const float4* qp4 =
            reinterpret_cast<threadgroup const float4*>(&sh_q[slot][doff]);
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 kv = kp4[j];
            float4 s = state[j] * gate;
            state[j] = s;
            m0 += s.x * kv.x;
            m1 += s.y * kv.y;
            m2 += s.z * kv.z;
            m3 += s.w * kv.w;
        }
        float mem = (m0 + m1) + (m2 + m3);
        mem += simd_shuffle_xor(mem, ushort(1));
        mem += simd_shuffle_xor(mem, ushort(2));
        const float delta = (vcur - mem) * beta_t;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            const float4 kv = kp4[j];
            const float4 qv = qp4[j];
            float4 s = state[j] + kv * delta;
            state[j] = s;
            o0 += s.x * qv.x;
            o1 += s.y * qv.y;
            o2 += s.z * qv.z;
            o3 += s.w * qv.w;
        }
        float out = (o0 + o1) + (o2 + o3);
        out += simd_shuffle_xor(out, ushort(1));
        out += simd_shuffle_xor(out, ushort(2));
        if (sub == 0u) y[base + (size_t)dv] = out;
        if (tid < 64u && has_next) {
            const int nslot = (t + 1) & 1;
            sh_q[nslot][tid] = (qh0 * invq) * 0.088388347648318442f;
            sh_k[nslot][tid] = kh0 * invk;
            sh_q[nslot][tid + 64u] = (qh1 * invq) * 0.088388347648318442f;
            sh_k[nslot][tid + 64u] = kh1 * invk;
        }
        gate = ngate;
        beta_t = nbeta;
        vcur = nv;
    }
}

kernel void gdn_delta_fast_h(
    device const half* conv_qk [[buffer(0)]],
    device const float* qk_scale [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const float* decay [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant GdnDeltaParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_k[2][128];
    threadgroup float sh_q[2][128];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint row_in_warp = lane >> 2;
    const uint sub = lane & 3u;
    const int hv = int(tgid.y);
    const int dv = int(tgid.x) * 16 + int(warp) * 8 + int(row_in_warp);
    const int doff = int(sub) * 32;
    const int qch = hv * 128;
    const int kch = 2048 + hv * 128;
    float4 state[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) state[i] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 64u) {
        const float invq = qk_scale[(size_t)hv * 2u + 0u];
        const float invk = qk_scale[(size_t)hv * 2u + 1u];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = int(tid) + u * 64;
            const float qh = float(conv_qk[(size_t)qch + (size_t)idx]);
            const float kh = float(conv_qk[(size_t)kch + (size_t)idx]);
            sh_q[0][idx] = (qh * invq) * 0.088388347648318442f;
            sh_k[0][idx] = kh * invk;
        }
    }
    float gate = decay[(size_t)hv];
    float beta_t = beta[(size_t)hv];
    float vcur = float(v[(size_t)hv * 128u + (size_t)dv]);
    for (int t = 0; t < p.T; ++t) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t base = ((size_t)t * 16u + (size_t)hv) * 128u;
        const bool has_next = (t + 1 < p.T);
        float ngate = gate, nbeta = beta_t, nv = vcur;
        float qh0 = 0.0f, kh0 = 0.0f, qh1 = 0.0f, kh1 = 0.0f, invq = 0.0f, invk = 0.0f;
        if (has_next) {
            ngate = decay[((size_t)t + 1u) * 16u + (size_t)hv];
            nbeta = beta[((size_t)t + 1u) * 16u + (size_t)hv];
            nv = float(v[base + 16u * 128u + (size_t)dv]);
            if (tid < 64u) {
                const size_t off = ((size_t)t + 1u) * 4096u;
                qh0 = float(conv_qk[off + (size_t)qch + (size_t)tid]);
                kh0 = float(conv_qk[off + (size_t)kch + (size_t)tid]);
                qh1 = float(conv_qk[off + (size_t)qch + (size_t)tid + 64u]);
                kh1 = float(conv_qk[off + (size_t)kch + (size_t)tid + 64u]);
                invq = qk_scale[((size_t)t + 1u) * 32u + (size_t)hv * 2u + 0u];
                invk = qk_scale[((size_t)t + 1u) * 32u + (size_t)hv * 2u + 1u];
            }
        }
        const int slot = t & 1;
        threadgroup const float4* kp4 =
            reinterpret_cast<threadgroup const float4*>(&sh_k[slot][doff]);
        threadgroup const float4* qp4 =
            reinterpret_cast<threadgroup const float4*>(&sh_q[slot][doff]);
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 kv = kp4[j];
            float4 s = state[j] * gate;
            state[j] = s;
            m0 += s.x * kv.x;
            m1 += s.y * kv.y;
            m2 += s.z * kv.z;
            m3 += s.w * kv.w;
        }
        float mem = (m0 + m1) + (m2 + m3);
        mem += simd_shuffle_xor(mem, ushort(1));
        mem += simd_shuffle_xor(mem, ushort(2));
        const float delta = (vcur - mem) * beta_t;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            const float4 kv = kp4[j];
            const float4 qv = qp4[j];
            float4 s = state[j] + kv * delta;
            state[j] = s;
            o0 += s.x * qv.x;
            o1 += s.y * qv.y;
            o2 += s.z * qv.z;
            o3 += s.w * qv.w;
        }
        float out = (o0 + o1) + (o2 + o3);
        out += simd_shuffle_xor(out, ushort(1));
        out += simd_shuffle_xor(out, ushort(2));
        if (sub == 0u) y[base + (size_t)dv] = half(out);
        if (tid < 64u && has_next) {
            const int nslot = (t + 1) & 1;
            sh_q[nslot][tid] = (qh0 * invq) * 0.088388347648318442f;
            sh_k[nslot][tid] = kh0 * invk;
            sh_q[nslot][tid + 64u] = (qh1 * invq) * 0.088388347648318442f;
            sh_k[nslot][tid + 64u] = kh1 * invk;
        }
        gate = ngate;
        beta_t = nbeta;
        vcur = nv;
    }
}

// GatedNorm: out = half( norm_w * half(rms_norm_none(half(y), 128)) * silu(fp32(z)) )
// grid (T, 16), 32 lanes per (t, head); dim 128.
kernel void gated_norm(
    device const float* y [[buffer(0)]],
    device const half* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant GdnDeltaParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.x);
    const int h = int(tgid.y);
    if (t >= p.T) return;
    const size_t base = ((size_t)t * 16u + (size_t)h) * 128u;
    float x[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + 32 * i;
        x[i] = float(half(y[base + (size_t)d]));
        ss += x[i] * x[i];
    }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / 128.0f + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + 32 * i;
        const half normed = half(x[i] * r);
        const float scaled = norm_w[d] * float(normed);
        const float zh = float(z[base + (size_t)d]);
        const float silu = zh / (1.0f + exp(-zh));
        out[base + (size_t)d] = half(scaled * silu);
    }
}

struct GatedNormParams {
    int T;
    int write_out;
};

kernel void gated_norm_q(
    device const float* y [[buffer(0)]],
    device const half* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device half* out [[buffer(3)]],
    device int8_t* out_q [[buffer(4)]],
    device float* x_scale [[buffer(5)]],
    constant GatedNormParams& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (int(t) >= p.T) return;
    // 128 threads = 4 warps; warp sg handles 4 heads (sg*4 .. sg*4+3).
    float vals[16];
    float amax = 0.0f;
    for (int hh = 0; hh < 4; ++hh) {
        const int h = int(sg) * 4 + hh;
        const size_t base = ((size_t)t * 16u + (size_t)h) * 128u;
        float x[4];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            x[i] = float(half(y[base + (size_t)d]));
            ss += x[i] * x[i];
        }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / 128.0f + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            const half normed = half(x[i] * r);
            const float scaled = norm_w[d] * float(normed);
            const float zh = float(z[base + (size_t)d]);
            const float silu = zh / (1.0f + fast::exp(-zh));
            const half yh = half(scaled * silu);
            if (p.write_out != 0) out[base + (size_t)d] = yh;
            vals[hh * 4 + i] = float(yh);
            amax = max(amax, fabs(vals[hh * 4 + i]));
        }
    }
    amax = simd_max(amax);
    threadgroup float sh[4];
    if (lane == 0u) sh[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 4; ++i) m = max(m, sh[i]);
        sh[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh[0] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[t] = scale;
    for (int hh = 0; hh < 4; ++hh) {
        const int h = int(sg) * 4 + hh;
        device int8_t* qbase = out_q + (size_t)t * 2048u + (size_t)h * 128u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            qbase[d] = int8_t(int(clamp(rint(vals[hh * 4 + i] * inv), -127.0f, 127.0f)));
        }
    }
}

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

// Fused gated-norm + FWHT(B=256) + per-token int8 quant (replaces
// gated_norm_q + fwht_quant_256 on the hybrid path). Bit-identical to running
// gated_norm_q (fp16 out) followed by fwht_quant_256 on that fp16 tensor.
// One 128-thread threadgroup per token; 2048 half staged in shared memory.
// ---------------------------------------------------------------------------
kernel void gated_norm_fwht_q(
    device const half* y [[buffer(0)]],
    device const half* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device int8_t* out_q [[buffer(3)]],
    device float* x_scale [[buffer(4)]],
    constant GatedNormParams& p [[buffer(5)]],
    device half* out [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (int(t) >= p.T) return;
    threadgroup half shRow[2048];
    threadgroup float shm[4];
    for (int hh = 0; hh < 4; ++hh) {
        const int h = int(sg) * 4 + hh;
        const int lbase = h * 128;
        const int gbase = int(t) * 2048 + lbase;
        float x[4];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            x[i] = float(y[gbase + d]);
            ss += x[i] * x[i];
        }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / 128.0f + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = int(lane) + 32 * i;
            const half normed = half(x[i] * r);
            const float scaled = norm_w[d] * float(normed);
            const float zh = float(z[gbase + d]);
            const float silu = zh / (1.0f + fast::exp(-zh));
            const half yh = half(scaled * silu);
            if (p.write_out != 0) out[gbase + d] = yh;
            shRow[lbase + d] = yh;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // FWHT B=256 + quant matching fwht_quant_256 (K=2048 -> 8 blocks).
    const uint warp = tid >> 5;
    float v[2][8];
    float amax = 0.0f;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int b = int(warp) + 4 * s;
        const int base = b * 256 + int(lane) * 8;
        float tt[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) tt[j] = float(shRow[base + j]);
        fwht8_local(tt);
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            const int mask = 1 << stage;
            const bool hi = (int(lane) & mask) != 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = tt[j];
                const float o = simd_shuffle_xor(a, ushort(mask));
                tt[j] = hi ? (o - a) : (a + o);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            tt[j] *= 0.0625f;
            v[s][j] = tt[j];
            amax = max(amax, fabs(tt[j]));
        }
    }
    amax = simd_max(amax);
    if (lane == 0u) shm[warp] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = max(max(shm[0], shm[1]), max(shm[2], shm[3]));
    const float scale = gmax * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[t] = scale;
    device int8_t* qr = out_q + (size_t)t * 2048u;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int b = int(warp) + 4 * s;
        const int base = b * 256 + int(lane) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qr[base + j] = int8_t(int(clamp(rint(v[s][j] * inv), -127.0f, 127.0f)));
        }
    }
}

struct GateParams {
    int T;
};

// Fused attn output gate: computes sigmoid gate from qg's gate half and
// multiplies attn in one pass (replaces attn_gate_sig + attn_gate_mul).
kernel void attn_gate_sig_mul(
    device const half* qg [[buffer(0)]],
    device const half* attn [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant GateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.y);
    if (t >= p.T) return;
    const int j = int(tgid.x) * 256 + int(tid);
    const int h = j >> 8;
    const int v = j & 255;
    const float g = float(qg[(size_t)t * 4096u + (size_t)h * 512u + 256u + (size_t)v]);
    const half gate = half(1.0f / (1.0f + exp(-g)));
    const size_t idx = (size_t)t * 2048u + (size_t)j;
    out[idx] = half(float(attn[idx]) * float(gate));
}

// Fused attn gate + FWHT(B=256) + int8 quant (for INT8 o_proj), bit-identical
// to gate_sig + gate_mul_q(fp16 out) + fwht_quant_256. Grid (T), 128 threads.
kernel void attn_gate_fwht_q(
    device const half* qg [[buffer(0)]],
    device const half* attn [[buffer(1)]],
    device int8_t* out_q [[buffer(2)]],
    device float* x_scale [[buffer(3)]],
    constant GateParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (int(t) >= p.T) return;
    threadgroup half shRow[2048];
    threadgroup float shm[4];
    const uint warp = tid >> 5;
    const size_t base = (size_t)t * 2048u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int j = int(tid) + 128 * i;
        const int h = j >> 8;
        const int v = j & 255;
        const float g = float(qg[(size_t)t * 4096u + (size_t)h * 512u + 256u + (size_t)v]);
        const half gate = half(1.0f / (1.0f + exp(-g)));
        const half yh = half(float(attn[base + (size_t)j]) * float(gate));
        shRow[j] = yh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v[2][8];
    float amax = 0.0f;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int b = int(warp) + 4 * s;
        const int bbase = b * 256 + int(lane) * 8;
        float tt[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) tt[j] = float(shRow[bbase + j]);
        fwht8_local(tt);
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            const int mask = 1 << stage;
            const bool hi = (int(lane) & mask) != 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = tt[j];
                const float o = simd_shuffle_xor(a, ushort(mask));
                tt[j] = hi ? (o - a) : (a + o);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            tt[j] *= 0.0625f;
            v[s][j] = tt[j];
            amax = max(amax, fabs(tt[j]));
        }
    }
    amax = simd_max(amax);
    if (lane == 0u) shm[warp] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = max(max(shm[0], shm[1]), max(shm[2], shm[3]));
    const float scale = gmax * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[t] = scale;
    device int8_t* qr = out_q + base;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int b = int(warp) + 4 * s;
        const int bbase = b * 256 + int(lane) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qr[bbase + j] = int8_t(int(clamp(rint(v[s][j] * inv), -127.0f, 127.0f)));
        }
    }
}

// ---------------------------------------------------------------------------
// FullAttention kernels
// ---------------------------------------------------------------------------
struct AttnPrepParams {
    int T;
};

// q/k centred RMSNorm (256 dims) + partial MRoPE (first 64 dims, fp16 math).
// grid (T, 10): y 0..7 -> q heads, 8..9 -> kv heads. 32 lanes per row.
kernel void attn_prep(
    device const half* qg [[buffer(0)]],
    device const half* kproj [[buffer(1)]],
    device const float* qnw [[buffer(2)]],
    device const float* knw [[buffer(3)]],
    device const half* cos_tab [[buffer(4)]],
    device const half* sin_tab [[buffer(5)]],
    device half* qout [[buffer(6)]],
    device half* kout [[buffer(7)]],
    constant AttnPrepParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint t = tgid.x;
    const uint head = tgid.y;
    if (int(t) >= p.T) return;
    const bool is_q = head < 8u;
    const uint h = is_q ? head : (head - 8u);
    device const half* src = is_q
        ? (qg + (size_t)t * 4096u + (size_t)h * 512u)
        : (kproj + (size_t)t * 512u + (size_t)h * 256u);
    device const float* w = is_q ? qnw : knw;

    float x[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(lane) + 32 * i;
        x[i] = float(src[d]);
        ss += x[i] * x[i];
    }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / 256.0f + 1e-6f);
    half nh[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(lane) + 32 * i;
        nh[i] = half(x[i] * r * (1.0f + w[d]));
    }
    // rotate first 64 dims (pairs lane, lane+32)
    const float c = float(cos_tab[(size_t)t * 32u + (size_t)lane]);
    const float s = float(sin_tab[(size_t)t * 32u + (size_t)lane]);
    const half a = nh[0];
    const half b = nh[1];
    const half p0 = half(float(a) * c);
    const half p1 = half(float(b) * s);
    const half o0 = half(float(p0) - float(p1));
    const half p2 = half(float(b) * c);
    const half p3 = half(float(a) * s);
    const half o1 = half(float(p2) + float(p3));

    if (is_q) {
        device half* dst = qout + ((size_t)t * 8u + (size_t)h) * 256u;
        dst[lane] = o0;
        dst[lane + 32u] = o1;
        #pragma unroll
        for (int i = 2; i < 8; ++i) dst[lane + 32u * uint(i)] = nh[i];
    } else {
        device half* dst = kout + ((size_t)t * 2u + (size_t)h) * 256u;
        dst[lane] = o0;
        dst[lane + 32u] = o1;
        #pragma unroll
        for (int i = 2; i < 8; ++i) dst[lane + 32u * uint(i)] = nh[i];
    }
}


// gate_sig = half(sigmoid(gate)) for the output gate [T, 2048].
kernel void attn_gate_sig(
    device const half* qg [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant GateParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.y);
    if (t >= p.T) return;
    const int j = int(tgid.x) * 256 + int(tid);
    const int h = j >> 8;
    const int v = j & 255;
    const float g = float(qg[(size_t)t * 4096u + (size_t)h * 512u + 256u + (size_t)v]);
    out[(size_t)t * 2048u + (size_t)j] = half(1.0f / (1.0f + exp(-g)));
}

struct FlashParams {
    int T;
    float scale;
    int apply_gate;
};

// Causal GQA flash attention: 8 q heads, 2 kv heads, hd=256, fp16 in/out.
// One 128-thread threadgroup = 4 simdgroups = 4 query tokens; each 32-lane
// simdgroup computes the full 256-dim output (8 contiguous dims per lane),
// streaming keys sequentially with online softmax in fp32.
kernel void attn_flash_gqa(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant FlashParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const int qi = int(tgid.x) * 4 + int(sg);
    if (qi >= p.T) return;
    const int qh = int(tgid.y);
    const int kvh = qh >> 2;
    const uint off = lane * 8u;

    device const half* qptr = q + ((size_t)qi * 8u + (size_t)qh) * 256u + off;
    float qf[8];
    {
        const half4 a = *reinterpret_cast<device const half4*>(qptr);
        const half4 b = *reinterpret_cast<device const half4*>(qptr + 4);
        qf[0] = float(a.x); qf[1] = float(a.y); qf[2] = float(a.z); qf[3] = float(a.w);
        qf[4] = float(b.x); qf[5] = float(b.y); qf[6] = float(b.z); qf[7] = float(b.w);
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;

    for (int j = 0; j <= qi; ++j) {
        device const half* kptr = k + ((size_t)j * 2u + (size_t)kvh) * 256u + off;
        float dot = 0.0f;
        {
            const half4 a = *reinterpret_cast<device const half4*>(kptr);
            const half4 b = *reinterpret_cast<device const half4*>(kptr + 4);
            dot = qf[0] * float(a.x) + qf[1] * float(a.y) + qf[2] * float(a.z) + qf[3] * float(a.w)
                + qf[4] * float(b.x) + qf[5] * float(b.y) + qf[6] * float(b.z) + qf[7] * float(b.w);
        }
        const float score = simd_sum(dot) * p.scale;
        float pw;
        if (score > m) {
            const float alpha = exp(m - score);
            l = l * alpha + 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] *= alpha;
            m = score;
            pw = 1.0f;
        } else {
            pw = exp(score - m);
            l += pw;
        }
        device const half* vptr = v + ((size_t)j * 2u + (size_t)kvh) * 256u + off;
        const half4 va = *reinterpret_cast<device const half4*>(vptr);
        const half4 vb = *reinterpret_cast<device const half4*>(vptr + 4);
        acc[0] += pw * float(va.x); acc[1] += pw * float(va.y);
        acc[2] += pw * float(va.z); acc[3] += pw * float(va.w);
        acc[4] += pw * float(vb.x); acc[5] += pw * float(vb.y);
        acc[6] += pw * float(vb.z); acc[7] += pw * float(vb.w);
    }
    const float inv = 1.0f / l;
    device half* optr = out + ((size_t)qi * 8u + (size_t)qh) * 256u + off;
    half4 oa, ob;
    oa.x = half(acc[0] * inv); oa.y = half(acc[1] * inv);
    oa.z = half(acc[2] * inv); oa.w = half(acc[3] * inv);
    ob.x = half(acc[4] * inv); ob.y = half(acc[5] * inv);
    ob.z = half(acc[6] * inv); ob.w = half(acc[7] * inv);
    *reinterpret_cast<device half4*>(optr) = oa;
    *reinterpret_cast<device half4*>(optr + 4) = ob;
}

// Causal GQA flash attention using Metal 4.1 MPP tensor-core matmuls:
//   S[32,128]  = Q[32,256] * K[128,256]^T  (matmul2d half -> float acc)
//   row-wise online softmax in threadgroup shared memory -> P half
//   O[32,256] += P[32,128] * V[128,256]    (two 128-wide matmul2d tiles)
// Q/K/V are read directly from the interleaved [T,H,256] layouts with strides.
// Grid ((T+31)/32, 8), 128 threads (4 simdgroups). Output O is accumulated in
// float cooperative tensors, normalized by l and stored as half.
kernel void attn_flash_mpp(
    device half* q [[buffer(0)]],
    device half* k [[buffer(1)]],
    device half* v [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant FlashParams& p [[buffer(4)]],
    device const half* qg [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int q0 = int(tgid.x) * 32;
    if (q0 >= p.T) return;
    const int qh = int(tgid.y);
    const int kvh = qh >> 2;
    const int qn = min(32, p.T - q0);

    threadgroup float shS[32 * 128];
    threadgroup half shP[32 * 128];
    threadgroup float shM[32];
    threadgroup float shL[32];
    threadgroup float shAlpha[32];

    for (int i = int(tid); i < 32; i += 128) {
        shM[i] = -INFINITY;
        shL[i] = 0.0f;
        shAlpha[i] = 0.0f;
    }
    for (int i = int(tid); i < 32 * 128; i += 128) shP[i] = half(0.0h);

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 128, static_cast<int>(dynamic_extent), false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        q + (size_t)qh * 256u, dextents<int32_t, 2>(256, p.T),
        metal::array<int32_t, 2>{1, 2048});
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        k + (size_t)kvh * 256u, dextents<int32_t, 2>(256, p.T),
        metal::array<int32_t, 2>{1, 512});
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        shP, dextents<int32_t, 2>(128, 32));
    // Types for the PV destination cooperative tensors.
    auto mP0 = tP.slice(0, 0);
    auto tVd = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        v, dextents<int32_t, 2>(128, 128), metal::array<int32_t, 2>{1, 512});
    auto mVd = tVd.slice(0, 0);
    auto O1 = op_pv.get_destination_cooperative_tensor<decltype(mP0), decltype(mVd), float>();
    auto O2 = op_pv.get_destination_cooperative_tensor<decltype(mP0), decltype(mVd), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < O1.get_capacity(); ++i) {
        if (O1.is_valid_element(i)) {
            O1[i] = 0.0f;
            O2[i] = 0.0f;
        }
    }

    auto mAq = tQ.slice(0, q0);
    const int kend = min(p.T - 1, q0 + qn - 1);
    for (int k0 = 0; k0 <= kend; k0 += 128) {
        // Score tile.
        for (int i = int(tid); i < 32 * 128; i += 128) shS[i] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mBk = tK.slice(0, k0);
        auto accS = op_qk.get_destination_cooperative_tensor<decltype(mAq), decltype(mBk), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < accS.get_capacity(); ++i) {
            if (accS.is_valid_element(i)) accS[i] = 0.0f;
        }
        op_qk.run(mAq, mBk, accS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < accS.get_capacity(); ++i) {
            if (accS.is_valid_element(i)) {
                auto idx = accS.get_multidimensional_index(i);
                const int row = idx[1];
                const int col = idx[0];
                float val = accS[i] * p.scale;
                if (k0 + col > q0 + row) val = -INFINITY;
                shS[row * 128 + col] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Row-wise online softmax: 4 threads per row (32 columns each).
        const int row = int(tid) >> 2;
        const int sub = int(tid) & 3;
        const int cbase = row * 128 + sub * 32;
        float bmax = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 32; ++i) bmax = max(bmax, shS[cbase + i]);
        bmax = max(bmax, simd_shuffle_xor(bmax, ushort(1)));
        bmax = max(bmax, simd_shuffle_xor(bmax, ushort(2)));
        const float oldm = shM[row];
        const float newm = (oldm == -INFINITY && bmax == -INFINITY) ? 0.0f : max(oldm, bmax);
        const float alpha = exp(oldm - newm);
        float psum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float pv = exp(shS[cbase + i] - newm);
            shP[cbase + i] = half(pv);
            psum += pv;
        }
        psum += simd_shuffle_xor(psum, ushort(1));
        psum += simd_shuffle_xor(psum, ushort(2));
        if (sub == 0) {
            shM[row] = newm;
            shL[row] = shL[row] * alpha + psum;
            shAlpha[row] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale running output accumulators.
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < O1.get_capacity(); ++i) {
            if (O1.is_valid_element(i)) {
                auto idx = O1.get_multidimensional_index(i);
                const float a = shAlpha[idx[1]];
                O1[i] *= a;
                O2[i] *= a;
            }
        }
        // P * V for both 128-dim halves.
        auto mA_pv = tP.slice(0, 0);
        auto tV0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            v + (size_t)k0 * 512u + (size_t)kvh * 256u,
            dextents<int32_t, 2>(128, 128), metal::array<int32_t, 2>{1, 512});
        auto tV1 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            v + (size_t)k0 * 512u + (size_t)kvh * 256u + 128u,
            dextents<int32_t, 2>(128, 128), metal::array<int32_t, 2>{1, 512});
        auto mB0 = tV0.slice(0, 0);
        auto mB1 = tV1.slice(0, 0);
        op_pv.run(mA_pv, mB0, O1);
        op_pv.run(mA_pv, mB1, O2);
    }

    // Normalize and store.
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < O1.get_capacity(); ++i) {
        if (O1.is_valid_element(i)) {
            auto idx = O1.get_multidimensional_index(i);
            const int row = idx[1];
            const int col = idx[0];
            const int t = q0 + row;
            if (t < p.T) {
                const float l = shL[row];
                const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
                const size_t o = ((size_t)t * 8u + (size_t)qh) * 256u;
                const half a0 = half(O1[i] * inv);
                const half a1 = half(O2[i] * inv);
                if (p.apply_gate != 0) {
                    const size_t gb = (size_t)t * 4096u + (size_t)qh * 512u + 256u;
                    const float g0 = float(qg[gb + (size_t)col]);
                    const float g1 = float(qg[gb + (size_t)col + 128u]);
                    const half s0 = half(1.0f / (1.0f + exp(-g0)));
                    const half s1 = half(1.0f / (1.0f + exp(-g1)));
                    out[o + (size_t)col] = half(float(a0) * float(s0));
                    out[o + (size_t)(col + 128)] = half(float(a1) * float(s1));
                } else {
                    out[o + (size_t)col] = a0;
                    out[o + (size_t)(col + 128)] = a1;
                }
            }
        }
    }
}

// out = half(attn * gate_sig), both fp16 [T,2048].
kernel void attn_gate_mul(
    device const half* attn [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant GateParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.y);
    if (t >= p.T) return;
    const int j = int(tgid.x) * 256 + int(tid);
    const size_t idx = (size_t)t * 2048u + (size_t)j;
    out[idx] = half(float(attn[idx]) * float(gate[idx]));
}

// Fused attn gate multiply + per-token W8A8 int8 quantization. One 256-thread
// threadgroup per token (8 dims/thread over 2048). Writes fp16 gated output
// (identical to attn_gate_mul) plus int8 [T,2048] and fp32 x_scale[T].
struct GateMulParams {
    int T;
    int write_out;
};

kernel void attn_gate_mul_q(
    device const half* attn [[buffer(0)]],
    device const half* gate [[buffer(1)]],
    device half* out [[buffer(2)]],
    device int8_t* out_q [[buffer(3)]],
    device float* x_scale [[buffer(4)]],
    constant GateMulParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (int(t) >= p.T) return;
    const size_t base = (size_t)t * 2048u;
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = int(tid) + 256 * i;
        const size_t idx = base + (size_t)j;
        const half yh = half(float(attn[idx]) * float(gate[idx]));
        if (p.write_out != 0) out[idx] = yh;
        vals[i] = float(yh);
        amax = max(amax, fabs(vals[i]));
    }
    amax = simd_max(amax);
    threadgroup float sh[8];
    if (lane == 0u) sh[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = max(m, sh[i]);
        sh[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh[0] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[t] = scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = int(tid) + 256 * i;
        out_q[base + (size_t)j] =
            int8_t(int(clamp(rint(vals[i] * inv), -127.0f, 127.0f)));
    }
}

// ---------------------------------------------------------------------------
// Elementwise: residual add (fp16 rounded) and SwiGLU.
// ---------------------------------------------------------------------------
struct ElemParams {
    int n;
};

kernel void add_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) >= p.n) return;
    out[gid] = half(float(a[gid]) + float(b[gid]));
}

struct SwiGLUParams {
    int T;
    int D;
};

kernel void swiglu_f16(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant SwiGLUParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int t = int(tgid.y);
    if (t >= p.T) return;
    const int j = int(tgid.x) * 256 + int(tid);
    if (j >= p.D) return;
    const size_t idx = (size_t)t * (size_t)p.D + (size_t)j;
    const float g = float(gate[idx]);
    const float u = float(up[idx]);
    const half s = half(g / (1.0f + exp(-g)));
    out[idx] = half(float(s) * u);
}

// Fused SwiGLU + per-token W8A8 int8 quantization for down_proj. One 256-thread
// threadgroup per token (D=3584, 14 dims/thread). Writes the same fp16 swiglu
// output as swiglu_f16 plus int8 [T,3584] and fp32 x_scale[T].
struct SwiGLUQParams {
    int T;
    int D;
    int write_out;
};

kernel void swiglu_f16_q(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    device int8_t* out_q [[buffer(3)]],
    device float* x_scale [[buffer(4)]],
    constant SwiGLUQParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (int(t) >= p.T || p.D != 3584) return;
    const size_t base = (size_t)t * 3584u;
    float vals[14];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        const int j = int(tid) + 256 * i;
        const size_t idx = base + (size_t)j;
        const float g = float(gate[idx]);
        const float u = float(up[idx]);
        const half s = half(g / (1.0f + fast::exp(-g)));
        const half yh = half(float(s) * u);
        if (p.write_out != 0) out[idx] = yh;
        vals[i] = float(yh);
        amax = max(amax, fabs(vals[i]));
    }
    amax = simd_max(amax);
    threadgroup float sh[8];
    if (lane == 0u) sh[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = max(m, sh[i]);
        sh[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh[0] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[t] = scale;
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        const int j = int(tid) + 256 * i;
        out_q[base + (size_t)j] =
            int8_t(int(clamp(rint(vals[i] * inv), -127.0f, 127.0f)));
    }
}

// ---------------------------------------------------------------------------
// Optional diagnostic kernels (DEXTER_DEBUG_LAYERS=1): per-row activation
// outlier stats (max/RMS) and per-layer residual snapshot copies. Not used on
// the default path (no dispatch encoded unless debugging).
// ---------------------------------------------------------------------------
struct DebugCopyParams {
    long n;
    long dst_offset;
    long src_offset;
};

kernel void debug_copy_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DebugCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (long(gid) >= p.n) return;
    dst[p.dst_offset + long(gid)] = src[p.src_offset + long(gid)];
}

struct DebugStatsParams {
    int rows;
    int dim;
};

kernel void debug_row_stats(
    device const half* src [[buffer(0)]],
    device float* stats [[buffer(1)]],
    constant DebugStatsParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (int(row) >= p.rows) return;
    threadgroup float sh[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float amax = 0.0f;
    float ss = 0.0f;
    device const half* xr = src + (size_t)row * (size_t)p.dim;
    for (int d = int(tid); d < p.dim; d += 128) {
        const float x = float(xr[d]);
        amax = max(amax, fabs(x));
        ss += x * x;
    }
    amax = simd_max(amax);
    ss = simd_sum(ss);
    if (lane == 0u) {
        sh[sg] = amax;
        sh[4 + sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f, s = 0.0f;
        for (int i = 0; i < 4; ++i) {
            m = max(m, sh[i]);
            s += sh[4 + i];
        }
        stats[(size_t)row * 2u + 0u] = m;
        stats[(size_t)row * 2u + 1u] = sqrt(s / float(p.dim));
    }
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
// Fused producers for the FWHT-rotated W8A8 path (B=256):
//  - rmsnorm_centred_add_fwht_q_1024: residual add + centred RMSNorm + block
//    FWHT + per-token int8 quant. Same 128-thread/row layout and RMS reduction
//    as rmsnorm_centred_f16_add_q; FWHT butterflies are applied in ascending
//    bit order (bits 0..7), matching fwht_quant_256 bit-for-bit while skipping
//    the intermediate fp16 normalize + FWHT read/quant round-trips.
//  - swiglu_fwht_q_3584: SwiGLU + block FWHT + per-token int8 quant (256
//    threads = one 256-element block index per thread, 14 blocks of D=3584).
// ---------------------------------------------------------------------------
kernel void rmsnorm_centred_add_fwht_q_1024(
    device half* in [[buffer(0)]],
    device const half* resid [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device int8_t* out_q [[buffer(3)]],
    device float* x_scale [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    device half* out [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= uint(p.rows) || p.dim != 1024) return;
    threadgroup float sh[8];
    threadgroup float shv[128 * 8];
    threadgroup float shv2[128 * 8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    device half* xrow = in + (size_t)row * 1024u;
    device const half* rrow = resid + (size_t)row * 1024u;
    float xv[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        const half xn = half(float(xrow[d]) + float(rrow[d]));
        xrow[d] = xn;
        xv[i] = float(xn);
        ss += xv[i] * xv[i];
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt(sh[0] / 1024.0f + p.eps);
    float yv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        const half yh = half(xv[i] * r * (1.0f + w[d]));
        if (p.pad0 != 0) out[(size_t)row * 1024u + (size_t)d] = yh;
        yv[i] = float(yh);
    }
    // Element index within each 256-block = tid + 128*s (bits 0..6 = tid,
    // bit7 = s where i = 2*block + s). Ascending FWHT stages bits0..7.
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int mask = 1 << stage;
        const bool hi = (int(lane) & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = yv[i];
            const float o = simd_shuffle_xor(a, ushort(mask));
            yv[i] = hi ? (o - a) : (a + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) shv[int(tid) * 8 + i] = yv[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // stage 0 (mask 32): read shv, write shv2
        const int tidp = int(tid) ^ 32;
        const bool hi = (int(tid) & 32) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = yv[i];
            const float o = shv[tidp * 8 + i];
            shv2[int(tid) * 8 + i] = hi ? (o - a) : (a + o);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // stage 1 (mask 64): read shv2 into registers
        const int tidp = int(tid) ^ 64;
        const bool hi = (int(tid) & 64) != 0;
        float nv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = shv2[int(tid) * 8 + i];
            const float o = shv2[tidp * 8 + i];
            nv[i] = hi ? (o - a) : (a + o);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) yv[i] = nv[i];
    }
    // bit7 stage (pairs s=0/1 within each 256-block)
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float a = yv[2 * b];
        const float c = yv[2 * b + 1];
        yv[2 * b] = a + c;
        yv[2 * b + 1] = a - c;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yv[i] *= 0.0625f;
        amax = max(amax, fabs(yv[i]));
    }
    amax = simd_max(amax);
    if (lane == 0u) sh[4 + sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 4; ++i) m = max(m, sh[4 + i]);
        sh[4] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh[4] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[row] = scale;
    device int8_t* qrow = out_q + (size_t)row * 1024u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + 128 * i;
        qrow[d] = int8_t(int(clamp(rint(yv[i] * inv), -127.0f, 127.0f)));
    }
}

struct SwiGLUFwhtParams {
    int T;
};

kernel void swiglu_fwht_q_3584(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device int8_t* out_q [[buffer(2)]],
    device float* x_scale [[buffer(3)]],
    constant SwiGLUFwhtParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (int(t) >= p.T) return;
    threadgroup float shv[256 * 14];
    threadgroup float shv2[256 * 14];
    threadgroup float shm[8];
    const size_t base = (size_t)t * 3584u;
    float yv[14];
    #pragma unroll
    for (int b = 0; b < 14; ++b) {
        const int j = int(tid) + 256 * b;
        const float g = float(gate[base + (size_t)j]);
        const float u = float(up[base + (size_t)j]);
        const half s = half(g / (1.0f + fast::exp(-g)));
        const half yh = half(float(s) * u);
        yv[b] = float(yh);
    }
    // Element index within each 256-block = tid (bits0..4 lane, bits5..7 warp).
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int mask = 1 << stage;
        const bool hi = (int(lane) & mask) != 0;
        #pragma unroll
        for (int b = 0; b < 14; ++b) {
            const float a = yv[b];
            const float o = simd_shuffle_xor(a, ushort(mask));
            yv[b] = hi ? (o - a) : (a + o);
        }
    }
    #pragma unroll
    for (int b = 0; b < 14; ++b) shv[int(tid) * 14 + b] = yv[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // stage 0 (mask 32): read shv, write shv2
        const int tidp = int(tid) ^ 32;
        const bool hi = (int(tid) & 32) != 0;
        #pragma unroll
        for (int b = 0; b < 14; ++b) {
            const float a = shv[int(tid) * 14 + b];
            const float o = shv[tidp * 14 + b];
            shv2[int(tid) * 14 + b] = hi ? (o - a) : (a + o);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // stage 1 (mask 64): read shv2, write shv
        const int tidp = int(tid) ^ 64;
        const bool hi = (int(tid) & 64) != 0;
        #pragma unroll
        for (int b = 0; b < 14; ++b) {
            const float a = shv2[int(tid) * 14 + b];
            const float o = shv2[tidp * 14 + b];
            shv[int(tid) * 14 + b] = hi ? (o - a) : (a + o);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // stage 2 (mask 128): read shv into registers
        const int tidp = int(tid) ^ 128;
        const bool hi = (int(tid) & 128) != 0;
        #pragma unroll
        for (int b = 0; b < 14; ++b) {
            const float a = shv[int(tid) * 14 + b];
            const float o = shv[tidp * 14 + b];
            yv[b] = hi ? (o - a) : (a + o);
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int b = 0; b < 14; ++b) {
        yv[b] *= 0.0625f;
        amax = max(amax, fabs(yv[b]));
    }
    amax = simd_max(amax);
    if (lane == 0u) shm[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = max(m, shm[i]);
        shm[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = shm[0] * (1.0f / 127.0f);
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    if (tid == 0u) x_scale[t] = scale;
    #pragma unroll
    for (int b = 0; b < 14; ++b) {
        const int j = int(tid) + 256 * b;
        out_q[base + (size_t)j] =
            int8_t(int(clamp(rint(yv[b] * inv), -127.0f, 127.0f)));
    }
}
