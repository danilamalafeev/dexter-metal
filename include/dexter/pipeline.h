#pragma once
#include <string>

namespace dexter {

class VisionEngine;
class TextEngine;
struct Preprocessed;
struct TextInputs;
struct StepResult;

// Phase 3 Track 3: single command buffer per step (additive plumbing).
//
// Records the vision frame pass, the vision fovea pass and the full language
// backbone (embed + 24 layers + final norm) into ONE MTLCommandBuffer, commits
// and waits once, then runs the FP32 CPU heads on the shared hidden buffer.
// Vision fp16 token buffers are consumed directly by the backbone embed kernel
// (no CPU fp16->fp32 conversion, no host re-upload). All dynamic buffers are
// persistent; no per-step Metal allocations.
//
// pipeline_init() creates the shared command queue and compiles the small
// half-token embed pipeline; call once after both engines are initialized
// (the server's warmup probe then executes the full path).
bool pipeline_init(std::string* err);

// Returns true if pipeline_init() succeeded.
bool pipeline_available();

// Runs one model step (prep->vision->backbone->heads). `pre` must hold valid
// patches/layout from preprocess_fire; `ti` is filled by the caller except that
// vit_frame_tokens/vit_fovea_tokens may be null (vision device buffers are used).
// Returns false on any model error.
bool run_single_cb_step(VisionEngine& vision, TextEngine& text, const Preprocessed& pre,
                        const TextInputs& ti, StepResult& res, std::string* err);

}  // namespace dexter
