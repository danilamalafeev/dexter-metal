// Phase 3 Track 3: single-command-buffer pipeline orchestration.
//
// Additive helper compiled only into dexter-server. Uses the new opaque
// encode_into / encode_backbone_into / run_heads_after_backbone engine APIs;
// existing VisionEngine::encode / TextEngine::run paths are untouched.
#include "dexter/pipeline.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

#include "dexter/api.h"
#include "dexter/text_engine.h"
#include "dexter/vision_engine.h"

namespace dexter {
namespace {

// Same math and buffer layout as embed_gather in shaders/text_backbone.metal,
// except the vision token inputs are read directly as fp16 (the vision merger
// output is fp16 and the legacy path round-tripped it through fp32, so
// half(float(half)) == half is bit-identical).
const char* kEmbedHalfMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct EmbedParams {
    int T;
    int frame_tokens;
    int fovea_tokens;
};

kernel void embed_gather_half_tokens(
    device const int* token_ids [[buffer(0)]],
    device const int* segment [[buffer(1)]],
    device const int* index [[buffer(2)]],
    device const float* projection_state [[buffer(3)]],
    device const half* frame_tokens [[buffer(4)]],
    device const half* fovea_tokens [[buffer(5)]],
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
        v = fovea_tokens[(size_t)idx * 1024u + (size_t)d];
    } else if (seg == 4) {
        v = head_tokens[(size_t)idx * 1024u + (size_t)d];
    } else if (seg == 5) {
        v = frame_tokens[(size_t)idx * 1024u + (size_t)d];
    }
    out[(size_t)t * 1024u + (size_t)d] = v;
}
)METAL";

struct PipelineState {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pso_embed_half = nil;
  bool ready = false;
  bool init_attempted = false;
};

PipelineState& state() {
  static PipelineState s;
  return s;
}

}  // namespace

bool pipeline_init(std::string* err) {
  PipelineState& s = state();
  if (s.ready) return true;
  if (s.init_attempted) {
    if (err) *err = "pipeline already failed to initialize";
    return false;
  }
  s.init_attempted = true;
  s.device = MTLCreateSystemDefaultDevice();
  if (!s.device) {
    if (err) *err = "no Metal device";
    return false;
  }
  s.queue = [s.device newCommandQueue];
  if (!s.queue) {
    if (err) *err = "failed to create pipeline command queue";
    return false;
  }
  NSError* e = nil;
  NSString* src = [[NSString alloc] initWithBytes:kEmbedHalfMetalSource
                                           length:std::strlen(kEmbedHalfMetalSource)
                                         encoding:NSUTF8StringEncoding];
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.languageVersion = MTLLanguageVersion4_1;
  opts.fastMathEnabled = NO;
  id<MTLLibrary> lib = [s.device newLibraryWithSource:src options:opts error:&e];
  if (!lib) {
    if (err) {
      *err = std::string("pipeline shader compile failed: ") +
             (e.localizedDescription ? e.localizedDescription.UTF8String : "unknown");
    }
    return false;
  }
  id<MTLFunction> fn = [lib newFunctionWithName:@"embed_gather_half_tokens"];
  if (!fn) {
    if (err) *err = "missing pipeline function embed_gather_half_tokens";
    return false;
  }
  s.pso_embed_half = [s.device newComputePipelineStateWithFunction:fn error:&e];
  if (!s.pso_embed_half) {
    if (err) {
      *err = std::string("pipeline PSO creation failed: ") +
             (e.localizedDescription ? e.localizedDescription.UTF8String : "unknown");
    }
    return false;
  }
  s.ready = true;
  return true;
}

bool pipeline_available() { return state().ready; }

bool run_single_cb_step(VisionEngine& vision, TextEngine& text, const Preprocessed& pre,
                        const TextInputs& ti, StepResult& res, std::string* err) {
  PipelineState& s = state();
  if (!s.ready) {
    if (err) *err = "single-CB pipeline not initialized";
    return false;
  }
  static const bool prof = std::getenv("DEXTER_STEP_PROFILE") != nullptr;
  auto now = []() { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  std::chrono::steady_clock::time_point t0{}, t1{}, t2{}, t3{};
  if (prof) t0 = now();

  id<MTLCommandBuffer> cb = [s.queue commandBuffer];
  if (!cb) {
    if (err) *err = "failed to create command buffer";
    return false;
  }
  const int frame_n = (pre.frame_gh / 2) * (pre.frame_gw / 2);
  const int fovea_n = (pre.fovea_gh / 2) * (pre.fovea_gw / 2);

  // 1) vision frame + fovea (slots 0/1) and 2) text backbone, all in ONE CB.
  if (!vision.encode_into((__bridge void*)cb, 0, pre.frame_patches.data(), pre.frame_gh,
                          pre.frame_gw, err))
    return false;
  const void* frame_tokens_dev = vision.tokens_buffer(0);
  if (!frame_tokens_dev) {
    if (err) *err = "vision frame token buffer missing";
    return false;
  }
  if (!vision.encode_into((__bridge void*)cb, 1, pre.fovea_patches.data(), pre.fovea_gh,
                          pre.fovea_gw, err))
    return false;
  const void* fovea_tokens_dev = vision.tokens_buffer(1);
  if (!fovea_tokens_dev) {
    if (err) *err = "vision fovea token buffer missing";
    return false;
  }
  // ti.vit_frame_tokens / vit_fovea_tokens are intentionally ignored when the
  // device buffers + counts are supplied here.
  TextInputs tin = ti;
  tin.frame_tokens = frame_n;
  tin.fovea_tokens = fovea_n;
  if (!text.encode_backbone_into((__bridge void*)cb, tin, frame_tokens_dev, frame_n,
                                 fovea_tokens_dev, fovea_n, (__bridge void*)s.pso_embed_half,
                                 err))
    return false;
  if (prof) t1 = now();

  [cb commit];
  [cb waitUntilCompleted];
  if (prof) t2 = now();
  if (cb.status != MTLCommandBufferStatusCompleted) {
    NSError* e = cb.error;
    if (err) {
      *err = std::string("single-CB step command buffer failed: ") +
             (e && e.localizedDescription ? e.localizedDescription.UTF8String : "unknown");
    }
    return false;
  }
  if (!text.run_heads_after_backbone(tin, res, err)) return false;
  if (prof) {
    t3 = now();
    const double gpu = cb.GPUEndTime > cb.GPUStartTime
                           ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
                           : 0.0;
    std::fprintf(stderr,
                 "SPROF encode=%.3f commitwait=%.3f heads=%.3f gpu=%.3f total=%.3f T=%d\n",
                 ms(t0, t1), ms(t1, t2), ms(t2, t3), gpu, ms(t0, t3), tin.seq_len);
  }
  return true;
}

}  // namespace dexter
