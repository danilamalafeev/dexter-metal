// Standalone validation of Metal 4.1 MPP W8A8 int8 GEMM vs CPU reference.
// Build/run:
//   SDK=$(xcrun --show-sdk-path)
//   MPP=$SDK/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers
//   clang++ -std=c++20 -fobjc-arc -O2 -I"$MPP" tests/i8_gemm_test.mm \
//     -framework Foundation -framework Metal -o build/i8_gemm_test
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct I8GemmParams { int M; int N; int K; };

kernel void gemm_w8a8_bm64(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device float* w_scale [[buffer(2)]],
    device float* x_scale [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant I8GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const int m0 = int(tgid.y) * 64;
    const int n0 = int(tgid.x) * 128;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>(p.K, p.N));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, false,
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
)METAL";

static float f16_round(float v) {
  __fp16 h = static_cast<__fp16>(v);
  return static_cast<float>(h);
}

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "no device\n"); return 1; }
    NSError* e = nil;
    NSString* src = [NSString stringWithUTF8String:kSrc];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.fastMathEnabled = NO;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
    if (!lib) { std::fprintf(stderr, "compile fail: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"gemm_w8a8_bm64"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) { std::fprintf(stderr, "pso fail: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    struct Case { int M, N, K; };
    Case cases[] = {{37, 512, 1024}, {1117, 512, 1024}, {1117, 2048, 2048}, {1117, 3584, 1024}, {64, 128, 128}, {1117, 1024, 3584}, {1117, 6144, 1024}};
    std::mt19937 rng(1234);
    int fails = 0;
    for (auto c : cases) {
      const int M = c.M, N = c.N, K = c.K;
      const int Mp = (M + 63) / 64 * 64, Np = N;
      std::vector<int8_t> A(Mp * K, 0), B(Np * K);
      std::vector<float> sx(Mp, 0.0f), sw(N, 0.0f);
      std::uniform_int_distribution<int> dq(-127, 127);
      for (int i = 0; i < M; ++i) sx[i] = 0.01f + 0.0001f * float(rng() % 100);
      for (int n = 0; n < N; ++n) {
        sw[n] = 0.005f + 0.00005f * float(rng() % 100);
        for (int k = 0; k < K; ++k) B[(size_t)n * K + k] = (int8_t)dq(rng);
      }
      for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) A[(size_t)m * K + k] = (int8_t)dq(rng);

      id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:A.size() options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:B.size() options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW = [dev newBufferWithBytes:sw.data() length:sw.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bX = [dev newBufferWithBytes:sx.data() length:sx.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bY = [dev newBufferWithLength:(size_t)Mp * N * 2 options:MTLResourceStorageModeShared];
      struct P { int M, N, K; } p{M, N, K};

      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bA offset:0 atIndex:0];
      [enc setBuffer:bB offset:0 atIndex:1];
      [enc setBuffer:bW offset:0 atIndex:2];
      [enc setBuffer:bX offset:0 atIndex:3];
      [enc setBuffer:bY offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((N + 127) / 128, (M + 63) / 64, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "GPU failed: %s\n", cb.error.localizedDescription.UTF8String);
        return 1;
      }
      const uint16_t* yh = static_cast<const uint16_t*>(bY.contents);
      double max_err = 0.0, mean_err = 0.0;
      int bad = 0;
      // Check a subset of rows/cols + all boundary rows for speed on big case.
      for (int m = 0; m < M; ++m) {
        if (M > 200 && m > 8 && m < M - 8 && (m % 37) != 0) continue;
        for (int n = 0; n < N; ++n) {
          if (N > 1024 && n > 8 && n < N - 8 && (n % 53) != 0) continue;
          int32_t acc = 0;
          const int8_t* a = &A[(size_t)m * K];
          const int8_t* b = &B[(size_t)n * K];
          for (int k = 0; k < K; ++k) acc += int32_t(a[k]) * int32_t(b[k]);
          float ref = f16_round(float(acc) * sx[m] * sw[n]);
          __fp16 hh;
          std::memcpy(&hh, &yh[(size_t)m * N + n], 2);
          float got = static_cast<float>(hh);
          double d = std::fabs(got - ref);
          if (d > max_err) max_err = d;
          mean_err += d;
          if (d > 1e-3) {
            if (bad < 3)
              std::fprintf(stderr, "  mismatch m=%d n=%d ref=%g got=%g acc=%d\n", m, n, ref, got, acc);
            ++bad;
          }
        }
      }
      std::printf("case M=%d N=%d K=%d max_err=%g bad=%d\n", M, N, K, max_err, bad);
      if (bad) ++fails;
    }
    return fails ? 1 : 0;
  }
}
