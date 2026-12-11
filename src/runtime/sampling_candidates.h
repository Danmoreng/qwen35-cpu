#pragma once

#include <algorithm>
#include <numeric>
#include <span>
#include <vector>

namespace qwen35x::detail {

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
