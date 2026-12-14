#include "../src/runtime/sampling_candidates.h"

#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
// Compare the entire ordered list, including the original STL tie behavior.
// Matching just the set of IDs would not preserve seeded nucleus sampling.
void check(const std::vector<float> &scores, std::size_t k) {
  std::vector<int> expected(scores.size());
  std::iota(expected.begin(), expected.end(), 0);
  auto higher = [&](int a, int b) { return scores[a] > scores[b]; };
  if (k && k < expected.size()) {
    std::nth_element(expected.begin(), expected.begin() + k, expected.end(), higher);
    expected.resize(k);
  }
  std::sort(expected.begin(), expected.end(), higher);
  if (qwen35x::detail::sampling_candidates(scores, k) != expected)
    throw std::runtime_error("Candidate order differs at size " + std::to_string(scores.size()) +
                             ", k=" + std::to_string(k));
}

void check_ranked_distribution() {
  using qwen35x::detail::sample_ranked_distribution;
  const float masked = -std::numeric_limits<float>::infinity();
  std::mt19937 gen(57), reference(124), actual(124);
  for (int n : {4095, 4096, 4097, 248320}) {
    std::vector<float> scores(n);
    for (float &v : scores) v = std::uniform_real_distribution<float>(-25, 25)(gen);
    scores[0] = masked;
    scores[1] = -0.0f;
    scores[2] = 0.0f;
    scores[3] = std::numeric_limits<float>::lowest();
    scores[4] = std::numeric_limits<float>::min();
    scores[5] = -scores[4];
    auto sorted = scores;
    std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });
    if (qwen35x::detail::descending_scores(scores) != sorted)
      throw std::runtime_error("Incorrect radix order across signs or masked scores");

    // k == n requests the original full index sort without truncation.
    const auto compare = [&](float p) {
      const int expected = sample_ranked_distribution(scores, scores.size(), p, reference);
      const int id = sample_ranked_distribution(scores, 0, p, actual);
      if (id != expected || actual != reference)
        throw std::runtime_error("Ranked draw or RNG state changed");
    };
    for (float p : {0.01f, 0.5f, 0.9f, 1.0f}) compare(p);
    if (n == 248320) continue;

    std::fill(scores.begin(), scores.end(), masked);
    compare(1.0f); // Original all-masked fallback consumes no draw.
    scores[n - 1] = -0.0f;
    scores[15] = scores[22] = scores[28] = 0.0f;
    for (float p : {0.1f, 0.5f, 0.9f, 1.0f}) compare(p);
    for (float &v : scores) v = static_cast<float>(gen() % 8) - 4;
    for (int i = 0; i < 8; ++i) compare(0.9f);
  }
}

void check_full_distribution() {
  const float masked = -std::numeric_limits<float>::infinity();
  const auto check_draw = [](std::vector<float> scores, double draw, int expected) {
    if (qwen35x::detail::sample_full_distribution(scores, draw) != expected)
      throw std::runtime_error("Incorrect full-distribution draw");
  };
  check_draw({}, 0.0, -1);
  check_draw({masked, masked}, 0.0, -1);
  check_draw({masked, 1000, -1000, masked}, 0.0, 1);
  check_draw({masked, 1000, -1000, masked}, 1.0, 1);
  check_draw({masked, 4, masked, 4, masked}, 0.499, 1);
  check_draw({masked, 4, masked, 4, masked}, 0.5, 3);

  // The token probabilities in vocabulary order are 1/4, 0, 1/2 and 1/4.
  for (int i = 0; i < 100; ++i)
    check_draw({0, masked, std::log(2.0f), 0}, (i + 0.5) / 100, i < 25 ? 0 : i < 75 ? 2 : 3);

  // A long tail of small weights must contribute even after a dominant token.
  std::vector<float> scores(248320, -18.0f);
  scores.front() = 0;
  if (qwen35x::detail::sample_full_distribution(scores, 0.999) <= 0)
    throw std::runtime_error("Lost probability mass in the vocabulary tail");
}
} // namespace

int main() try {
  check_ranked_distribution();
  check_full_distribution();
  std::mt19937 rng(123);
  const auto masked = -std::numeric_limits<float>::infinity();
  for (int n : {1, 2, 20, 21, 22, 65, 66, 257, 4096}) {
    std::vector<float> scores(n);
    for (int pattern = 0; pattern < 5; ++pattern) {
      for (int i = 0; i < n; ++i) {
        switch (pattern) {
        case 0: scores[i] = static_cast<float>(i - n); break;
        case 1: scores[i] = static_cast<float>(rng() % 1000000); break;
        case 2: scores[i] = static_cast<float>(rng() % 8); break;
        case 3: scores[i] = 0; break;
        case 4: scores[i] = (i % 7 == 0) ? static_cast<float>(-i) : masked; break;
        }
      }
      for (auto k : {0, 1, 2, 4, 19, 20, 21, 63, 64, 65, 8192}) check(scores, k);
    }
  }
  check({5, 1, 2, 5, 3, 0}, 3); // Tie among winners.
  check({4, 3, 1, 3, 2, 0}, 2); // Tie at the cutoff.
  std::vector<float> vocab(248320);
  std::iota(vocab.begin(), vocab.end(), -120000.0f);
  std::shuffle(vocab.begin(), vocab.end(), rng);
  check(vocab, 20);
  check(vocab, 64);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
