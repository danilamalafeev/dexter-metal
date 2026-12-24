// Standalone Track-1 link stubs for the Track-2/3 engine classes.
// Do NOT compile this file into the integrated engine build (CMake) — it only
// exists so build/dexter-server links without vision_engine.cpp/text_engine.cpp
// for --fake-model protocol tests. Symbols are weak so a linked strong engine
// implementation overrides them if both objects end up in one link.
#include <string>
#include <vector>

#include "dexter/text_engine.h"
#include "dexter/vision_engine.h"

#define DEXTER_WEAK __attribute__((weak))

namespace dexter {

DEXTER_WEAK VisionEngine::VisionEngine() {}
DEXTER_WEAK VisionEngine::~VisionEngine() {}
DEXTER_WEAK bool VisionEngine::init(const std::string&, std::string* err) {
  if (err) *err = "VisionEngine is not linked in the Track 1 standalone build";
  return false;
}
DEXTER_WEAK bool VisionEngine::encode(const uint16_t*, int, int, std::vector<float>&,
                                      std::string* err) {
  if (err) *err = "VisionEngine is not linked in the Track 1 standalone build";
  return false;
}

DEXTER_WEAK TextEngine::TextEngine() {}
DEXTER_WEAK TextEngine::~TextEngine() {}
DEXTER_WEAK bool TextEngine::init(const std::string&, std::string* err) {
  if (err) *err = "TextEngine is not linked in the Track 1 standalone build";
  return false;
}
DEXTER_WEAK bool TextEngine::run_backbone(const TextInputs&, std::vector<float>&,
                                          std::string* err) {
  if (err) *err = "TextEngine is not linked in the Track 1 standalone build";
  return false;
}
DEXTER_WEAK bool TextEngine::run_heads(const TextInputs&, const float*, StepResult&,
                                       std::string* err) {
  if (err) *err = "TextEngine is not linked in the Track 1 standalone build";
  return false;
}
DEXTER_WEAK bool TextEngine::run(const TextInputs&, StepResult&, std::string* err) {
  if (err) *err = "TextEngine is not linked in the Track 1 standalone build";
  return false;
}

}  // namespace dexter
