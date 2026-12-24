#include "dexter/jpeg_decode.h"

#define STBI_NO_SIMD
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace dexter {

bool decode_jpeg_rgb8(const uint8_t* data, size_t len, int& width, int& height,
                      std::vector<uint8_t>& rgb, std::string* err) {
  if (data == nullptr || len == 0) {
    if (err) *err = "a frame is no JPEG";
    return false;
  }
  int w = 0, h = 0, comp = 0;
  unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
  if (pixels == nullptr) {
    if (err) *err = "a frame is no JPEG";
    return false;
  }
  width = w;
  height = h;
  const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
  rgb.assign(pixels, pixels + n);
  stbi_image_free(pixels);
  return true;
}

bool read_jpeg_dimensions(const uint8_t* data, size_t len, int& width, int& height,
                          std::string* err) {
  auto fail = [&]() {
    if (err) *err = "a frame is no JPEG";
    return false;
  };
  if (data == nullptr || len < 4 || data[0] != 0xFF || data[1] != 0xD8) return fail();
  size_t i = 2;
  while (i + 1 < len) {
    // Skip fill bytes before marker.
    if (data[i] != 0xFF) return fail();
    while (i < len && data[i] == 0xFF) ++i;
    if (i >= len) return fail();
    uint8_t marker = data[i++];
    if (marker == 0x00) return fail();
    if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
      continue;  // standalone marker
    }
    if (marker == 0xD9) return fail();  // EOI before SOF
    if (i + 2 > len) return fail();
    uint16_t seg_len = static_cast<uint16_t>((data[i] << 8) | data[i + 1]);
    if (seg_len < 2 || i + seg_len > len) return fail();
    const bool is_sof = (marker >= 0xC0 && marker <= 0xC3) ||
                        (marker >= 0xC5 && marker <= 0xC7) ||
                        (marker >= 0xC9 && marker <= 0xCB) ||
                        (marker >= 0xCD && marker <= 0xCF);
    if (is_sof) {
      if (seg_len < 8) return fail();
      uint8_t precision = data[i + 2];
      int h = (data[i + 3] << 8) | data[i + 4];
      int w = (data[i + 5] << 8) | data[i + 6];
      if (precision == 0 || w <= 0 || h <= 0) return fail();
      width = w;
      height = h;
      return true;
    }
    if (marker == 0xDA) return fail();  // SOS before SOF
    i += seg_len;
  }
  return fail();
}

}  // namespace dexter
