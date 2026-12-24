#include "dexter/jpeg_decode.h"

#include <cstring>
#include <memory>

#include "dexter/parallel.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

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

namespace {

struct FastImg {
  stbi__context s;
  stbi__jpeg z;
  int width = 0;
  int height = 0;
  short* coeff[4] = {};
};

constexpr int kDecodeThreads = 12;
constexpr int kMaxRowScratch = 4096;

void fast_img_cleanup(FastImg* img) {
  if (!img) return;
  stbi__cleanup_jpeg(&img->z);
}

// Phase A: parse header + entropy decode, storing dequantized blocks into
// scratch.coeff and leaving IDCT for the parallel phase.
bool fast_phase_a(const uint8_t* data, size_t len, FastImg& img, std::vector<int16_t>& scratch) {
  if (data == nullptr || len == 0 || len > 0x7FFFFFFF) return false;
  std::memset(&img.z, 0, sizeof(img.z));
  std::memset(&img.s, 0, sizeof(img.s));
  img.z.s = &img.s;
  stbi__start_mem(&img.s, data, static_cast<int>(len));
  stbi__setup_jpeg(&img.z);
  if (!stbi__decode_jpeg_header(&img.z, STBI__SCAN_load)) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  stbi__context* s = img.z.s;
  if (img.z.progressive || s->img_n != 3) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  const int is_rgb = (img.z.rgb == 3 || (img.z.app14_color_transform == 0 && !img.z.jfif));
  if (is_rgb) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  // Require classic 4:2:0: luma 1x1, chroma 2x2.
  const int h_max = img.z.img_h_max, v_max = img.z.img_v_max;
  if (h_max % img.z.img_comp[0].h != 0 || v_max % img.z.img_comp[0].v != 0) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  auto hs = [&](int i) { return h_max / img.z.img_comp[i].h; };
  auto vs = [&](int i) { return v_max / img.z.img_comp[i].v; };
  if (hs(0) != 1 || vs(0) != 1 || hs(1) != 2 || vs(1) != 2 || hs(2) != 2 || vs(2) != 2) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  if (static_cast<int>(s->img_x) + 4 > kMaxRowScratch) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  // Require each component to have integer block extents and matching chroma
  // heights (standard 4:2:0).
  size_t total_shorts = 0;
  for (int i = 0; i < 3; ++i) {
    if (img.z.img_comp[i].w2 <= 0 || img.z.img_comp[i].h2 <= 0 ||
        (img.z.img_comp[i].w2 & 7) || (img.z.img_comp[i].h2 & 7)) {
      stbi__cleanup_jpeg(&img.z);
      return false;
    }
    const size_t cw = static_cast<size_t>(img.z.img_comp[i].w2 / 8);
    const size_t ch = static_cast<size_t>(img.z.img_comp[i].h2 / 8);
    total_shorts += cw * ch * 64;
  }
  if (scratch.size() < total_shorts) scratch.resize(total_shorts);
  size_t off = 0;
  for (int i = 0; i < 3; ++i) {
    const size_t cw = static_cast<size_t>(img.z.img_comp[i].w2 / 8);
    const size_t ch = static_cast<size_t>(img.z.img_comp[i].h2 / 8);
    img.z.img_comp[i].coeff_w = static_cast<int>(cw);
    img.z.img_comp[i].coeff_h = static_cast<int>(ch);
    img.z.img_comp[i].raw_coeff = nullptr;
    img.z.img_comp[i].coeff = scratch.data() + off;
    img.coeff[i] = img.z.img_comp[i].coeff;
    off += cw * ch * 64;
  }
  img.z.dex_defer_idct = 1;
  img.z.restart_interval = 0;

  // Decode loop (mirrors stbi__decode_jpeg_image, baseline only).
  int got_data = 0;
  int m = stbi__get_marker(&img.z);
  while (!stbi__EOI(m)) {
    if (stbi__SOS(m)) {
      got_data = 1;
      if (!stbi__process_scan_header(&img.z)) {
        stbi__cleanup_jpeg(&img.z);
        return false;
      }
      if (!stbi__parse_entropy_coded_data(&img.z)) {
        stbi__cleanup_jpeg(&img.z);
        return false;
      }
      if (img.z.marker == STBI__MARKER_none) img.z.marker = stbi__skip_jpeg_junk_at_end(&img.z);
      m = stbi__get_marker(&img.z);
      if (STBI__RESTART(m)) m = stbi__get_marker(&img.z);
    } else if (stbi__DNL(m)) {
      int Ld = stbi__get16be(&img.s);
      stbi__uint32 NL = stbi__get16be(&img.s);
      if (Ld != 4 || NL != img.s.img_y) {
        stbi__cleanup_jpeg(&img.z);
        return false;
      }
      m = stbi__get_marker(&img.z);
    } else {
      if (!stbi__process_marker(&img.z, m)) {
        stbi__cleanup_jpeg(&img.z);
        return false;
      }
      m = stbi__get_marker(&img.z);
    }
  }
  if (!got_data) {
    stbi__cleanup_jpeg(&img.z);
    return false;
  }
  img.width = static_cast<int>(s->img_x);
  img.height = static_cast<int>(s->img_y);
  return true;
}

struct BlockSeg {
  FastImg* img;
  int comp;
  int bw;
  int bh;
  int start;
};

}  // namespace

namespace {

int decode_planes_impl(const uint8_t* d0, size_t n0, const uint8_t* d1, size_t n1,
                       std::unique_ptr<FastImg>& img0, std::unique_ptr<FastImg>& img1,
                       JpegFastScratch& scratch) {
  img0 = std::make_unique<FastImg>();
  img1 = std::make_unique<FastImg>();
  bool ok0 = false, ok1 = false;
  parallel_for(2, 2, [&](int which) {
    if (which == 0) {
      ok0 = fast_phase_a(d0, n0, *img0, scratch.coeff[0]);
    } else {
      ok1 = fast_phase_a(d1, n1, *img1, scratch.coeff[1]);
    }
  });
  if (!ok0 || !ok1) {
    if (ok0) fast_img_cleanup(img0.get());
    if (ok1) fast_img_cleanup(img1.get());
    img0.reset();
    img1.reset();
    return 1;
  }

  // Phase B: parallel IDCT across all blocks of both images.
  BlockSeg segs[6];
  int nsegs = 0;
  int total_blocks = 0;
  FastImg* imgs[2] = {img0.get(), img1.get()};
  for (int ii = 0; ii < 2; ++ii) {
    FastImg* img = imgs[ii];
    for (int c = 0; c < 3; ++c) {
      const int bw = (img->z.img_comp[c].x + 7) >> 3;
      const int bh = (img->z.img_comp[c].y + 7) >> 3;
      if (bw <= 0 || bh <= 0) continue;
      segs[nsegs++] = {img, c, bw, bh, total_blocks};
      total_blocks += bw * bh;
    }
  }
  parallel_for(total_blocks, kDecodeThreads, [&](int idx) {
    int si = 0;
    while (si + 1 < nsegs && idx >= segs[si].start + segs[si].bw * segs[si].bh) ++si;
    const BlockSeg& sg = segs[si];
    const int local = idx - sg.start;
    const int bx = local % sg.bw;
    const int by = local / sg.bw;
    auto& comp = sg.img->z.img_comp[sg.comp];
    const short* coeff = comp.coeff + 64 * (bx + by * comp.coeff_w);
    stbi_uc* out = comp.data + static_cast<size_t>(by) * 8 * comp.w2 + bx * 8;
    sg.img->z.idct_block_kernel(out, comp.w2, const_cast<short*>(coeff));
  });
  return 0;
}

}  // namespace

int decode_two_jpegs_planes_fast(const uint8_t* d0, size_t n0, const uint8_t* d1, size_t n1,
                                 JpegPlanesDecoded& out, JpegFastScratch& scratch) {
  std::unique_ptr<FastImg> img0, img1;
  if (decode_planes_impl(d0, n0, d1, n1, img0, img1, scratch) != 0) return 1;
  out.width[0] = img0->width;
  out.height[0] = img0->height;
  out.width[1] = img1->width;
  out.height[1] = img1->height;
  out.impl[0] = img0.release();
  out.impl[1] = img1.release();
  return 0;
}

void jpeg_planes_to_rgb_row(const JpegPlanesDecoded& jp, int which, int y, uint8_t* rgb_row) {
  FastImg* img = static_cast<FastImg*>(jp.impl[which]);
  const int W = jp.width[which];
  stbi__jpeg& z = img->z;
  stbi_uc* coutput[4];
  coutput[0] = z.img_comp[0].data + static_cast<size_t>(y) * z.img_comp[0].w2;
  static thread_local stbi_uc row_lbuf[2][kMaxRowScratch];
  const int m = y >> 1;
  const int w_lores = (W + 1) >> 1;
  for (int c = 1; c <= 2; ++c) {
    const int cy = z.img_comp[c].y;
    int near_row = m;
    if (near_row >= cy) near_row = cy - 1;
    int far_row;
    if ((y & 1) == 0) {
      far_row = (m > 0) ? (m - 1) : 0;
    } else {
      far_row = (m + 1 < cy) ? (m + 1) : (cy - 1);
    }
    if (far_row < 0) far_row = 0;
    stbi_uc* near = z.img_comp[c].data + static_cast<size_t>(near_row) * z.img_comp[c].w2;
    stbi_uc* far = z.img_comp[c].data + static_cast<size_t>(far_row) * z.img_comp[c].w2;
    coutput[c] = z.resample_row_hv_2_kernel(row_lbuf[c - 1], near, far, w_lores, 2);
  }
  z.YCbCr_to_RGB_kernel(rgb_row, coutput[0], coutput[1], coutput[2], W, 3);
}

void jpeg_planes_free(JpegPlanesDecoded& jp) {
  for (int i = 0; i < 2; ++i) {
    if (jp.impl[i]) {
      FastImg* img = static_cast<FastImg*>(jp.impl[i]);
      fast_img_cleanup(img);
      delete img;
      jp.impl[i] = nullptr;
    }
  }
}

int decode_two_jpegs_rgb8_fast(const uint8_t* d0, size_t n0, const uint8_t* d1, size_t n1,
                               std::vector<uint8_t>& rgb0, std::vector<uint8_t>& rgb1,
                               int& w0, int& h0, int& w1, int& h1, std::string* err0,
                               std::string* err1, JpegFastScratch& scratch) {
  (void)err0;
  (void)err1;
  JpegPlanesDecoded jp;
  if (decode_two_jpegs_planes_fast(d0, n0, d1, n1, jp, scratch) != 0) return 1;
  w0 = jp.width[0];
  h0 = jp.height[0];
  w1 = jp.width[1];
  h1 = jp.height[1];
  rgb0.resize(static_cast<size_t>(w0) * h0 * 3);
  rgb1.resize(static_cast<size_t>(w1) * h1 * 3);
  const int rows0 = h0;
  const int total_rows = h0 + h1;
  parallel_for(total_rows, kDecodeThreads, [&](int rid) {
    if (rid < rows0) {
      jpeg_planes_to_rgb_row(jp, 0, rid, rgb0.data() + static_cast<size_t>(rid) * w0 * 3);
    } else {
      const int y = rid - rows0;
      jpeg_planes_to_rgb_row(jp, 1, y, rgb1.data() + static_cast<size_t>(y) * w1 * 3);
    }
  });
  jpeg_planes_free(jp);
  return 0;
}

}  // namespace dexter
