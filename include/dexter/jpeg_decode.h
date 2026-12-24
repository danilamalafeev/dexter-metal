#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dexter {

// Decodes JPEG bytes to RGB8 (HWC, row-major, top-down). The underlying decoder
// is a patched single-header stb_image (see third_party/stb_image.h) whose IDCT,
// chroma upsampling and YCbCr->RGB conversion match libjpeg-turbo (PIL) bit-for-bit.
bool decode_jpeg_rgb8(const uint8_t* data, size_t len, int& width, int& height,
                      std::vector<uint8_t>& rgb, std::string* err);

// Header-only JPEG dimension probe (equivalent to PIL Image.open().size) that
// also rejects data that is not a JPEG. Does not decode pixel data.
bool read_jpeg_dimensions(const uint8_t* data, size_t len, int& width, int& height,
                          std::string* err);

}  // namespace dexter
