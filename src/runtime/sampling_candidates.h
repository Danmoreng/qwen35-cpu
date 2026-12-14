#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace qwen35x::detail {

// Sort only scores. Token IDs are needed for just the selected rank.
inline std::vector<float> descending_scores(std::span<const float> scores) {
  std::array<unsigned, 2048> low{}, middle{};
  std::array<unsigned, 1024> high{};
  // For IEEE binary32, negative bit patterns already increase as values fall.
  // Reverse the positive magnitudes and place them before the negative range.
  static_assert(std::numeric_limits<float>::is_iec559);
  const auto key = [](float score) {
    const auto u = std::bit_cast<std::uint32_t>(score);
    return u ^ ((u >> 31) ? 0u : 0x7fffffffu);
  };
  for (float v : scores) {
    const auto u = key(v);
    ++low[u & 2047];
    ++middle[(u >> 11) & 2047];
    ++high[u >> 22];
  }
  const auto offsets = [](auto &bins) {
    unsigned n = 0;
    for (auto &x : bins) {
      const auto count = x;
      x = n;
      n += count;
    }
  };
  offsets(low);
  offsets(middle);
  offsets(high);
  std::vector<float> a(scores.size()), b(scores.size());
  for (float v : scores) a[low[key(v) & 2047]++] = v;
  for (float v : a) b[middle[(key(v) >> 11) & 2047]++] = v;
  for (float v : b) a[high[key(v) >> 22]++] = v;
  return a;
}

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

// Input is a nonempty row of adjusted logits. Keep the original float
// accumulation order and RNG draw for seeded and nucleus sampling.
inline int sample_ranked_distribution(std::span<const float> logits, std::size_t k,
                                      float top_p, std::mt19937 &rng) {
  const bool radix = k == 0 && logits.size() >= 4096 &&
      std::none_of(logits.begin(), logits.end(), [](float x) {
        return std::isnan(x) || x == std::numeric_limits<float>::infinity();
      });
  const auto ranked = radix ? descending_scores(logits) : std::vector<float>{};
  const auto ids = radix ? std::vector<int>{} : sampling_candidates(logits, k);
  const std::size_t count = radix ? ranked.size() : ids.size();
  const auto resolve = [&](std::size_t i) {
    if (!radix) return ids[i];
    const float v = ranked[i];
    // Ties depend on the original STL sort, even across a nucleus cutoff.
    if ((i && ranked[i - 1] == v) || (i + 1 < count && ranked[i + 1] == v))
      return sampling_candidates(logits, 0)[i];
    return static_cast<int>(std::find(logits.begin(), logits.end(), v) - logits.begin());
  };

  const float max_logit = radix ? ranked.front() : logits[ids.front()];
  std::vector<float> probs(count);
  float denom = 0.0f;
  for (std::size_t i = 0; i < count; ++i) {
    const float p = std::exp((radix ? ranked[i] : logits[ids[i]]) - max_logit);
    probs[i] = p;
    denom += p;
  }
  if (!(denom > 0.0f)) {
    return resolve(0);
  }
  for (float &p : probs) {
    p /= denom;
  }

  if (top_p < 1.0f) {
    float cumulative = 0.0f;
    std::size_t nucleus_keep = 0;
    for (; nucleus_keep < probs.size(); ++nucleus_keep) {
      cumulative += probs[nucleus_keep];
      if (cumulative >= top_p) {
        ++nucleus_keep;
        break;
      }
    }
    probs.resize(nucleus_keep);
  }
  float renorm = 0.0f;
  for (float p : probs) {
    renorm += p;
  }
  if (!(renorm > 0.0f)) {
    return resolve(0);
  }
  for (float &p : probs) {
    p /= renorm;
  }

  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  const float r = dist(rng);
  float cumulative = 0.0f;
  for (std::size_t i = 0; i + 1 < probs.size(); ++i) {
    cumulative += probs[i];
    if (r <= cumulative) return resolve(i);
  }

  return resolve(probs.size() - 1);
}

} // namespace qwen35x::detail
