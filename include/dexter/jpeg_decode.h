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

// Reusable per-thread scratch for decode_two_jpegs_rgb8_fast.
struct JpegFastScratch {
  std::vector<int16_t> coeff[2];
};

// Opaque handles to decoded YCbCr component planes of two JPEGs (phase A+B
// done, rows not yet converted to RGB). Allows callers to fuse per-row RGB
// conversion with downstream row-oriented work.
struct JpegPlanesDecoded {
  void* impl[2] = {nullptr, nullptr};
  int width[2] = {0, 0};
  int height[2] = {0, 0};
};

// Decodes both JPEGs through entropy -> parallel IDCT. Returns 0 on success
// (caller must call jpeg_planes_free), 1 if ineligible/failed (nothing to free).
int decode_two_jpegs_planes_fast(const uint8_t* d0, size_t n0, const uint8_t* d1, size_t n1,
                                 JpegPlanesDecoded& out, JpegFastScratch& scratch);

// Converts one row (0 <= y < height[which]) of decoded planes to RGB8 HWC into
// rgb_row (width[which]*3 bytes). Thread-safe for concurrent rows (uses
// per-thread chroma line buffers).
void jpeg_planes_to_rgb_row(const JpegPlanesDecoded& jp, int which, int y, uint8_t* rgb_row);

void jpeg_planes_free(JpegPlanesDecoded& jp);

// Fused two-image decode pipeline for baseline 4:2:0 YCbCr JPEGs:
// entropy decode of both images in parallel, then parallel IDCT over all
// blocks, then parallel resample + YCbCr->RGB over all rows. Outputs are
// bit-identical to decode_jpeg_rgb8. Returns 0 on success; 1 if inputs are not
// eligible (caller should use decode_jpeg_rgb8); -1 on error (err0/err1 set).
int decode_two_jpegs_rgb8_fast(const uint8_t* d0, size_t n0, const uint8_t* d1, size_t n1,
                               std::vector<uint8_t>& rgb0, std::vector<uint8_t>& rgb1,
                               int& w0, int& h0, int& w1, int& h1, std::string* err0,
                               std::string* err1, JpegFastScratch& scratch);

// Header-only JPEG dimension probe (equivalent to PIL Image.open().size) that
// also rejects data that is not a JPEG. Does not decode pixel data.
bool read_jpeg_dimensions(const uint8_t* data, size_t len, int& width, int& height,
                          std::string* err);

}  // namespace dexter
