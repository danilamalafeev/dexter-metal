// Qwen3.5 byte-level BPE tokenizer (GPT-2 bytes_to_unicode, Qwen3.5 pre-tokenizer
// regex, merges as id pairs) loaded from tokenizer.bin.
//
// Shared header include/dexter/tokenizer.h is intentionally unchanged.
#include "dexter/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace dexter {
namespace {

#include "nfc_data.inc"


bool read_u32(const std::vector<uint8_t>& buf, size_t& off, uint32_t& out) {
  if (off + 4 > buf.size()) return false;
  out = static_cast<uint32_t>(buf[off]) | (static_cast<uint32_t>(buf[off + 1]) << 8) |
        (static_cast<uint32_t>(buf[off + 2]) << 16) |
        (static_cast<uint32_t>(buf[off + 3]) << 24);
  off += 4;
  return true;
}

bool read_i32(const std::vector<uint8_t>& buf, size_t& off, int32_t& out) {
  uint32_t u;
  if (!read_u32(buf, off, u)) return false;
  out = static_cast<int32_t>(u);
  return true;
}

bool read_bytes(const std::vector<uint8_t>& buf, size_t& off, size_t n, std::string& out) {
  if (n > buf.size() - off) return false;
  out.assign(reinterpret_cast<const char*>(buf.data() + off), n);
  off += n;
  return true;
}

// GPT-2 byte -> unicode codepoint mapping.
const std::array<uint32_t, 256>& byte_to_unicode_codepoint() {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> map{};
    bool in_bs[256] = {};
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    for (int b : bs) in_bs[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (in_bs[b]) {
        map[b] = static_cast<uint32_t>(b);
      } else {
        map[b] = static_cast<uint32_t>(256 + n);
        ++n;
      }
    }
    return map;
  }();
  return table;
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

struct Cp {
  uint32_t cp = 0;
  size_t byte_start = 0;
  size_t byte_end = 0;
};

// Decode UTF-8 into codepoints with byte offsets. Invalid bytes are mapped to
// U+FFFD one byte at a time (the tokenizer does not see malformed UTF-8 in the
// protocol; this avoids any undefined behavior).
std::vector<Cp> decode_utf8(const std::string& text) {
  std::vector<Cp> out;
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  size_t i = 0;
  while (i < n) {
    size_t start = i;
    uint32_t cp = 0xFFFD;
    uint8_t c = p[i];
    if (c < 0x80) {
      cp = c;
      i += 1;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n && (p[i + 1] & 0xC0) == 0x80) {
      cp = ((c & 0x1F) << 6) | (p[i + 1] & 0x3F);
      if (cp < 0x80) cp = 0xFFFD;
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n && (p[i + 1] & 0xC0) == 0x80 &&
               (p[i + 2] & 0xC0) == 0x80) {
      cp = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
      if (cp < 0x800) cp = 0xFFFD;
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n && (p[i + 1] & 0xC0) == 0x80 &&
               (p[i + 2] & 0xC0) == 0x80 && (p[i + 3] & 0xC0) == 0x80) {
      cp = ((c & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) |
           ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
      if (cp < 0x10000 || cp > 0x10FFFF) cp = 0xFFFD;
      i += 4;
    } else {
      i += 1;
    }
    out.push_back(Cp{cp, start, i});
  }
  return out;
}

// Basic Unicode property classification (ASCII exact, broad ranges for common
// scripts). Sufficient for the GUI prompts seen in practice; see README/report
// for the limitation on exotic Unicode categories.
bool is_letter_cp(uint32_t c) {
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
  if (c == 0x00AA || c == 0x00B5 || c == 0x00BA) return true;
  if (c >= 0x00C0 && c <= 0x02FF) {
    if (c == 0x00D7 || c == 0x00F7) return false;
    return true;
  }
  if (c >= 0x0370 && c <= 0x03FF) return c != 0x0374 && c != 0x0375 && c != 0x037E &&
                                             c != 0x0384 && c != 0x0385 && c != 0x0387;
  if (c >= 0x0400 && c <= 0x052F) return true;
  if (c >= 0x0531 && c <= 0x0587) return true;
  if (c >= 0x05D0 && c <= 0x05EA) return true;
  if (c >= 0x0620 && c <= 0x064A) return true;
  if (c >= 0x0904 && c <= 0x0939) return true;
  if (c >= 0x3041 && c <= 0x3096) return true;   // Hiragana
  if (c >= 0x30A1 && c <= 0x30FA) return true;   // Katakana
  if (c >= 0x3400 && c <= 0x4DBF) return true;   // CJK ext A
  if (c >= 0x4E00 && c <= 0x9FFF) return true;   // CJK unified
  if (c >= 0xAC00 && c <= 0xD7A3) return true;   // Hangul syllables
  if (c >= 0xFF21 && c <= 0xFF3A) return true;
  if (c >= 0xFF41 && c <= 0xFF5A) return true;
  if (c >= 0x1E00 && c <= 0x1EFF) return true;   // Latin extended additional
  return false;
}

bool is_mark_cp(uint32_t c) {
  if (c >= 0x0300 && c <= 0x036F) return true;
  if (c >= 0x0483 && c <= 0x0489) return true;
  if (c >= 0x0591 && c <= 0x05BD) return true;
  if (c >= 0x0610 && c <= 0x061A) return true;
  if (c >= 0x064B && c <= 0x065F) return true;
  if (c >= 0x1AB0 && c <= 0x1AFF) return true;
  if (c >= 0x1DC0 && c <= 0x1DFF) return true;
  if (c >= 0x20D0 && c <= 0x20FF) return true;
  if (c >= 0xFE20 && c <= 0xFE2F) return true;
  return false;
}

bool is_number_cp(uint32_t c) {
  if (c >= '0' && c <= '9') return true;
  if (c >= 0x0660 && c <= 0x0669) return true;
  if (c >= 0x06F0 && c <= 0x06F9) return true;
  if (c >= 0x0966 && c <= 0x096F) return true;
  if (c >= 0x09E6 && c <= 0x09EF) return true;
  if (c >= 0x0A66 && c <= 0x0A6F) return true;
  if (c >= 0xFF10 && c <= 0xFF19) return true;
  if (c >= 0x1D7CE && c <= 0x1D7FF) return true;
  if (c == 0x00B2 || c == 0x00B3 || c == 0x00B9) return true;
  if (c >= 0x00BC && c <= 0x00BE) return true;
  if (c >= 0x2070 && c <= 0x2079) return true;
  if (c >= 0x2080 && c <= 0x2089) return true;
  if (c >= 0x2150 && c <= 0x2188) return true;
  if (c >= 0x2460 && c <= 0x24FF) return true;
  if (c >= 0x2776 && c <= 0x2793) return true;
  if (c >= 0x3007 && c <= 0x3007) return true;
  if (c >= 0x3021 && c <= 0x3029) return true;
  if (c >= 0x3038 && c <= 0x303A) return true;
  if (c >= 0x3192 && c <= 0x3195) return true;
  if (c >= 0x3220 && c <= 0x3229) return true;
  if (c >= 0x3251 && c <= 0x325F) return true;
  if (c >= 0x3280 && c <= 0x3289) return true;
  if (c >= 0x32B1 && c <= 0x32BF) return true;
  if (c >= 0x1F100 && c <= 0x1F10C) return true;
  return false;
}

bool is_space_cp(uint32_t c) {
  if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return true;
  if (c == 0x0085 || c == 0x00A0 || c == 0x1680) return true;
  if (c >= 0x2000 && c <= 0x200A) return true;
  if (c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return true;
  return false;
}

bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }

char ascii_lower(char c) {
  if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
  return c;
}

// Match the Qwen3.5 pre-tokenizer regex at position i (in codepoints):
// (?i:'s|'t|'re|'ve|'m|'ll|'d)
// |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// |\p{N}|
//  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// |\s*[\r\n]+
// |\s+(?!\S)
// |\s+
// Returns the end index (> i) of the matched piece.
size_t match_piece(const std::vector<Cp>& cps, size_t i) {
  const size_t n = cps.size();
  auto cp = [&](size_t k) -> uint32_t { return cps[k].cp; };
  auto is_punctish = [&](uint32_t c) {
    return !is_space_cp(c) && !is_letter_cp(c) && !is_mark_cp(c) && !is_number_cp(c);
  };

  // 1. ASCII case-insensitive contractions.
  if (cp(i) == '\'') {
    auto at = [&](size_t k) -> char {
      if (i + k >= n || cp(i + k) > 0x7F) return 0;
      return static_cast<char>(cp(i + k));
    };
    char c1 = ascii_lower(at(1));
    char c2 = ascii_lower(at(2));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return i + 2;
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
        (c1 == 'l' && c2 == 'l'))
      return i + 3;
  }

  // 2. Optional non-CR/LF/L/N prefix + one or more L/M.
  if (is_letter_cp(cp(i)) || is_mark_cp(cp(i))) {
    size_t j = i + 1;
    while (j < n && (is_letter_cp(cp(j)) || is_mark_cp(cp(j)))) ++j;
    return j;
  }
  if (!is_crlf(cp(i)) && !is_letter_cp(cp(i)) && !is_number_cp(cp(i)) && i + 1 < n &&
      (is_letter_cp(cp(i + 1)) || is_mark_cp(cp(i + 1)))) {
    size_t j = i + 2;
    while (j < n && (is_letter_cp(cp(j)) || is_mark_cp(cp(j)))) ++j;
    return j;
  }

  // 3. Single number.
  if (is_number_cp(cp(i))) return i + 1;

  // 4. Optional space + run of non-space/non-letter/non-mark/non-number + CR/LF*.
  {
    size_t j = i;
    if (cp(j) == ' ' && j + 1 < n && is_punctish(cp(j + 1))) {
      j = j + 1;
    }
    if (is_punctish(cp(j))) {
      while (j < n && is_punctish(cp(j))) ++j;
      while (j < n && is_crlf(cp(j))) ++j;
      return j;
    }
  }

  if (is_space_cp(cp(i))) {
    // 5. \s*[\r\n]+ : find the end of contiguous whitespace, then match up to
    // the last CR/LF in that run (leftmost match; greedy with backtracking).
    size_t run_end = i;
    while (run_end < n && is_space_cp(cp(run_end))) ++run_end;
    // Find the last CR/LF in the whitespace run.
    size_t last = run_end;
    for (size_t k = run_end; k > i; --k) {
      if (is_crlf(cp(k - 1))) {
        last = k - 1;
        break;
      }
    }
    if (last < run_end) {
      // The matched span ends at the last CR/LF + 1 (as derived from greedy
      // \s* backtracking leaving one CR/LF for [\r\n]+).
      return last + 1;
    }
    // 6. \s+(?!\S)
    if (run_end == n) return run_end;  // whole trailing run
    if (run_end - i >= 2) return run_end - 1;  // leave last space before \S
    // 7. \s+
    return run_end;
  }

  // Fallback: single codepoint (should not happen for valid regex matches).
  return i + 1;
}

uint32_t compose_pair(uint32_t base, uint32_t mark) {
  // Binary search in kNfcCompose (sorted by base, then mark).
  size_t lo = 0, hi = sizeof(kNfcCompose) / sizeof(kNfcCompose[0]);
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    uint32_t a = kNfcCompose[mid][0], b = kNfcCompose[mid][1];
    if (a < base || (a == base && b < mark)) {
      lo = mid + 1;
    } else if (a == base && b == mark) {
      return kNfcCompose[mid][2];
    } else {
      hi = mid;
    }
  }
  return 0;
}

std::string nfc_normalize(const std::string& text) {
  // Fast path: pure ASCII is already NFC.
  bool ascii = true;
  for (unsigned char c : text) {
    if (c >= 0x80) { ascii = false; break; }
  }
  if (ascii) return text;
  std::vector<Cp> cps = decode_utf8(text);
  std::vector<uint32_t> out;
  out.reserve(cps.size());
  for (const Cp& c : cps) {
    if (!out.empty()) {
      uint32_t composed = compose_pair(out.back(), c.cp);
      if (composed != 0) {
        out.back() = composed;
        continue;
      }
    }
    out.push_back(c.cp);
  }
  std::string res;
  res.reserve(text.size());
  for (uint32_t cp : out) append_utf8(res, cp);
  return res;
}

std::vector<std::string> piece_strings(const std::string& text) {
  std::vector<Cp> cps = decode_utf8(text);
  std::vector<std::string> pieces;
  size_t i = 0;
  while (i < cps.size()) {
    size_t end = match_piece(cps, i);
    if (end <= i) end = i + 1;
    size_t b0 = cps[i].byte_start;
    size_t b1 = cps[end - 1].byte_end;
    pieces.push_back(text.substr(b0, b1 - b0));
    i = end;
  }
  return pieces;
}

}  // namespace

bool Tokenizer::load(const std::string& path, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err) *err = "cannot open tokenizer file " + path;
    return false;
  }
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                           std::istreambuf_iterator<char>());
  if (buf.size() < 16) {
    if (err) *err = "tokenizer file too short";
    return false;
  }
  if (std::memcmp(buf.data(), "DXT1TOK\0", 8) != 0) {
    if (err) *err = "bad tokenizer magic";
    return false;
  }
  size_t off = 8;
  uint32_t version = 0, n_vocab = 0;
  if (!read_u32(buf, off, version) || !read_u32(buf, off, n_vocab)) {
    if (err) *err = "truncated tokenizer header";
    return false;
  }
  if (version != 1) {
    if (err) *err = "unsupported tokenizer version";
    return false;
  }
  id_to_token_.clear();
  token_to_id_.clear();
  merge_rank_.clear();
  added_.clear();
  id_to_token_.reserve(n_vocab);
  token_to_id_.reserve(n_vocab * 2);
  for (uint32_t i = 0; i < n_vocab; ++i) {
    uint32_t len = 0;
    std::string tok;
    if (!read_u32(buf, off, len) || !read_bytes(buf, off, len, tok)) {
      if (err) *err = "truncated tokenizer vocab";
      return false;
    }
    id_to_token_.push_back(tok);
    token_to_id_[tok] = static_cast<int>(i);
  }
  uint32_t n_added = 0;
  if (!read_u32(buf, off, n_added)) {
    if (err) *err = "truncated tokenizer added tokens";
    return false;
  }
  for (uint32_t i = 0; i < n_added; ++i) {
    uint32_t id = 0, len = 0;
    std::string content;
    if (!read_u32(buf, off, id) || !read_u32(buf, off, len) ||
        !read_bytes(buf, off, len, content)) {
      if (err) *err = "truncated tokenizer added token";
      return false;
    }
    added_[content] = static_cast<int>(id);
  }
  uint32_t n_merges = 0;
  if (!read_u32(buf, off, n_merges)) {
    if (err) *err = "truncated tokenizer merges";
    return false;
  }
  for (uint32_t i = 0; i < n_merges; ++i) {
    int32_t a = 0, b = 0;
    if (!read_i32(buf, off, a) || !read_i32(buf, off, b)) {
      if (err) *err = "truncated tokenizer merge";
      return false;
    }
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                   static_cast<uint32_t>(b);
    merge_rank_[key] = static_cast<int>(i);
  }
  if (off != buf.size()) {
    // Tolerate trailing bytes? The converter writes exact; reject to catch corruption.
    if (err) *err = "trailing bytes in tokenizer file";
    return false;
  }
  return true;
}

int Tokenizer::added_token_id(const std::string& content) const {
  auto it = added_.find(content);
  return it == added_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
  std::vector<int> out;
  if (text.empty()) return out;

  const auto& b2u = byte_to_unicode_codepoint();
  // Single-byte symbol token ids for GPT-2 byte-level encoding.
  std::array<int, 256> byte_ids{};
  byte_ids.fill(-1);
  for (int b = 0; b < 256; ++b) {
    std::string s;
    append_utf8(s, b2u[b]);
    auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) byte_ids[b] = it->second;
  }

  auto bpe_piece = [&](const std::string& piece) {
    if (piece.empty()) return;
    struct Sym {
      int id;
    };
    std::vector<int> syms;
    syms.reserve(piece.size());
    for (unsigned char c : piece) {
      int id = byte_ids[c];
      if (id < 0) continue;
      syms.push_back(id);
    }
    while (syms.size() >= 2) {
      int best_rank = INT32_MAX;
      size_t best_i = 0;
      for (size_t i = 0; i + 1 < syms.size(); ++i) {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                       static_cast<uint32_t>(syms[i + 1]);
        auto it = merge_rank_.find(key);
        if (it != merge_rank_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_i = i;
        }
      }
      if (best_rank == INT32_MAX) break;
      int a = syms[best_i], b = syms[best_i + 1];
      std::string merged = id_to_token_[a] + id_to_token_[b];
      auto it = token_to_id_.find(merged);
      if (it == token_to_id_.end()) break;
      syms[best_i] = it->second;
      syms.erase(syms.begin() + static_cast<long>(best_i) + 1);
    }
    for (int id : syms) out.push_back(id);
  };

  auto bpe_text = [&](const std::string& chunk) {
    if (chunk.empty()) return;
    std::string normalized = nfc_normalize(chunk);
    for (const std::string& piece : piece_strings(normalized)) bpe_piece(piece);
  };

  // Added tokens are matched by exact content before pre-tokenization (HF
  // AddedVocabulary; add_special_tokens=False still recognizes them).
  size_t pos = 0;
  while (pos < text.size()) {
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    int best_id = -1;
    for (const auto& kv : added_) {
      if (kv.first.empty()) continue;
      size_t found = text.find(kv.first, pos);
      if (found == std::string::npos) continue;
      if (best_pos == std::string::npos || found < best_pos ||
          (found == best_pos && kv.first.size() > best_len)) {
        best_pos = found;
        best_len = kv.first.size();
        best_id = kv.second;
      }
    }
    if (best_pos == std::string::npos) {
      bpe_text(text.substr(pos));
      break;
    }
    if (best_pos > pos) bpe_text(text.substr(pos, best_pos - pos));
    out.push_back(best_id);
    pos = best_pos + best_len;
  }
  return out;
}

}  // namespace dexter
