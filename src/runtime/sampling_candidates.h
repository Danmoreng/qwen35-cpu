#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace qwen35x::detail {

// For unrestricted, unseeded sampling the categorical draw can use vocabulary
// order. Reuse the adjusted logits row for unnormalized softmax weights.
inline int sample_full_distribution(std::span<float> scores, double draw) {
  float maximum = -std::numeric_limits<float>::infinity();
  for (float score : scores) maximum = std::max(maximum, score);
  if (!std::isfinite(maximum)) return -1;

  double total = 0;
  for (float &score : scores) {
    score = std::exp(score - maximum);
    total += score;
  }
  if (!(total > 0)) return -1;

  // Half-open intervals skip zero weights even at a draw of zero. Keep a
  // rounded upper endpoint inside the distribution, ahead of any masked tail.
  const double target = std::min(draw * total, std::nextafter(total, 0.0));
  double cumulative = 0;
  for (std::size_t i = 0; i < scores.size(); ++i) {
    cumulative += scores[i];
    if (target < cumulative) return static_cast<int>(i);
  }
  return -1;
}

// Scores must already include constraints, repetition penalties and temperature.
// The original full selection also defines the ordering of ties for seeded draws.
inline std::vector<int> sampling_candidates(std::span<const float> scores,
                                            std::size_t k) {
  const auto higher = [&](int a, int b) { return scores[a] > scores[b]; };
  std::vector<int> ids;
  if (k > 0 && k <= 64 && k + 1 < scores.size()) {
    // Keep the best excluded ID too, so we can detect a tie across the cutoff.
    ids.resize(k + 1);
    std::iota(ids.begin(), ids.end(), 0);
    std::make_heap(ids.begin(), ids.end(), higher);
    for (std::size_t i = ids.size(); i < scores.size(); ++i) {
      if (scores[i] <= scores[ids.front()]) continue;
      std::pop_heap(ids.begin(), ids.end(), higher);
      ids.back() = static_cast<int>(i);
      std::push_heap(ids.begin(), ids.end(), higher);
    }
    std::sort_heap(ids.begin(), ids.end(), higher);
    const auto tied = [&](int a, int b) { return scores[a] == scores[b]; };
    if (std::adjacent_find(ids.begin(), ids.end(), tied) == ids.end()) {
      ids.pop_back();
      return ids;
    }
  }

  ids.resize(scores.size());
  std::iota(ids.begin(), ids.end(), 0);
  if (k && k < ids.size()) {
    std::nth_element(ids.begin(), ids.begin() + k, ids.end(), higher);
    ids.resize(k);
  }
  std::sort(ids.begin(), ids.end(), higher);
  return ids;
}

} // namespace qwen35x::detail
