#include "qwen35x/tokenizer/tokenizer.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

int main() try {
  const auto dir = fs::temp_directory_path() /
    ("q35-tokenizer-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  if (!fs::create_directory(dir)) throw std::runtime_error("Could not create fixture directory");
  struct Cleanup {
    fs::path path;
    ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
  } cleanup{dir};

  // Byte-level vocabulary for two letters, Markdown, code, indentation and NFC.
  std::ofstream(dir / "vocab.json")
    << R"({"a":0,"b":1,"##":2,"#include":3,"\u0120":4,"\u0120a":5,"\u00c3":6,"\u00a4":7,"<tag>":8})";
  std::ofstream(dir / "merges.txt")
    << "#version: 0.2\n# #\ni n\nin c\ninc l\nincl u\ninclu d\ninclud e\n# include\n\xc4\xa0 a\n";

  qwen35x::QwenTokenizer tokenizer;
  std::string error;
  if (!qwen35x::QwenTokenizer::load_from_hf_directory(dir.string(), tokenizer, error))
    throw std::runtime_error(error);
  std::vector<std::int32_t> ids;
  auto check = [&](const std::string &text, const std::vector<std::int32_t> &expected) {
    for (int repeat = 0; repeat < 2; ++repeat) {
      if (!tokenizer.encode(text, ids, error)) throw std::runtime_error(error);
      if (ids != expected) throw std::runtime_error("Unexpected token IDs for " + text);
    }
  };
  check("##", {2});
  check("#include", {3});
  check("  a", {4, 5});
  check("a\xcc\x88", {6, 7});
  check("\xc3\xa4", {6, 7});
  check("ab<tag>ba", {0, 1, 8, 1, 0});

  // More distinct single pieces than cache slots. Collisions must replace
  // the complete entry and never let another word's IDs escape.
  std::string word(16, 'a');
  std::vector<std::int32_t> expected(word.size());
  for (unsigned i = 0; i < (1u << 16); ++i) {
    for (std::size_t j = 0; j < word.size(); ++j) {
      expected[j] = (i >> j) & 1u;
      word[j] = expected[j] ? 'b' : 'a';
    }
    check(word, expected);
  }
  for (auto size : {64, 65, 4096})
    check(std::string(size, 'a'), std::vector<std::int32_t>(size, 0));
  check("##<tag>#include", {2, 8, 3});
  for (int i = 0; i < 2; ++i)
    if (tokenizer.encode("abz", ids, error) || error.empty())
      throw std::runtime_error("Missing vocabulary entry was cached as a success");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
