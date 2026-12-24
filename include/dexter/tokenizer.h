#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dexter {

// Qwen3.5 byte-level BPE tokenizer loaded from tokenizer.bin (built by
// scripts/convert_dexter.py from processor/tokenizer.json).
class Tokenizer {
 public:
  bool load(const std::string& path, std::string* err);
  // add_special_tokens=False behavior (parse added tokens by exact match too).
  std::vector<int> encode(const std::string& text) const;
  int added_token_id(const std::string& content) const;  // -1 if absent

 private:
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> token_to_id_;
  std::unordered_map<uint64_t, int> merge_rank_;  // key = (a<<32)|b
  std::unordered_map<std::string, int> added_;
};

}  // namespace dexter
