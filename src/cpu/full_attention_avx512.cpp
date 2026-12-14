#include "qwen35x/cpu/full_attention.h"

#include <algorithm>
#include <immintrin.h>
#include <limits>
#include <utility>

namespace qwen35x::cpu::detail {
void attention_decode_softmax_avx2(float *scores, int count, float maximum) noexcept;
void attention_decode_gate_avx2(float *output, const float *gate, int count) noexcept;

namespace {
__m512 load_half16(const std::uint16_t *source) noexcept {
  return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(source)));
}

float decode_dot_sum(__m512 accumulator) noexcept {
  const auto lower = _mm512_castps512_ps256(accumulator);
  const auto higher = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(accumulator), 1));
  // The two halves are the same independent FMA chains as in paired AVX2.
  const auto merged = _mm256_add_ps(lower, higher);
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(merged), _mm256_extractf128_ps(merged, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

template <std::size_t... Head>
void decode_f16(const float *query, const float *gates, const std::uint16_t *keys,
    const std::uint16_t *values, float *scores, float *output, std::size_t score_stride,
    std::size_t kv_stride, std::size_t offset, int tokens, float scale,
    const AttentionKvRows *pages, std::index_sequence<Head...>) noexcept {
  constexpr int dimension = 256;
  constexpr int token_tile = 64;
  const auto *key_rows = pages ? pages->keys : nullptr;
  const auto *value_rows = pages ? pages->values : nullptr;
  float maxima[] = {((void)Head, -std::numeric_limits<float>::infinity())...};
  // Interleave independent keys to hide FMA latency. Each score still
  // accumulates its columns in the same order as the paired AVX2 kernel.
  const auto score_keys = [&]<std::size_t... Row>(int first, std::index_sequence<Row...>) {
    const std::uint16_t *rows[] = {
        (attention_cache_row(keys, key_rows, first + Row, kv_stride) + offset)...};
    __m512 sum[sizeof...(Row)][sizeof...(Head)]{};
    for (int column = 0; column < dimension; column += 16) {
      const auto dot = [&]<std::size_t R>() {
        const auto key = load_half16(rows[R] + column);
        ((sum[R][Head] = _mm512_fmadd_ps(_mm512_loadu_ps(query + Head * dimension + column),
                                         key, sum[R][Head])), ...);
      };
      (dot.template operator()<Row>(), ...);
    }
    const auto reduce = [&]<std::size_t R>() {
      const auto score = [&]<std::size_t H>() {
        const float value = decode_dot_sum(sum[R][H]) * scale;
        scores[H * score_stride + first + R] = value;
        maxima[H] = std::max(maxima[H], value);
      };
      (score.template operator()<Head>(), ...);
    };
    (reduce.template operator()<Row>(), ...);
  };
  int token = 0;
  for (; token <= tokens - 4; token += 4) score_keys(token, std::make_index_sequence<4>{});
  for (; token < tokens; ++token) score_keys(token, std::make_index_sequence<1>{});
  (attention_decode_softmax_avx2(scores + Head * score_stride, tokens, maxima[Head]), ...);

  // Keep 16 accumulators live for either two or four query heads. Each
  // probability then serves 128 or 64 columns, in causal order throughout.
  constexpr int vectors = 16 / sizeof...(Head);
  for (int first = 0; first < tokens; first += token_tile) {
    const int last = std::min(tokens, first + token_tile);
    for (int column = 0; column < dimension; column += 16 * vectors) {
      __m512 out[sizeof...(Head)][vectors]{};
      if (first) {
        for (int j = 0; j < vectors; ++j)
          ((out[Head][j] = _mm512_loadu_ps(output + Head * dimension + column + 16 * j)), ...);
      }
      for (int t = first; t < last; ++t) {
        const auto *row = attention_cache_row(values, value_rows, t, kv_stride) + offset + column;
        const __m512 probability[] = {_mm512_set1_ps(scores[Head * score_stride + t])...};
        for (int j = 0; j < vectors; ++j) {
          const auto value = load_half16(row + 16 * j);
          ((out[Head][j] = _mm512_fmadd_ps(probability[Head], value, out[Head][j])), ...);
        }
      }
      for (int j = 0; j < vectors; ++j)
        (_mm512_storeu_ps(output + Head * dimension + column + 16 * j, out[Head][j]), ...);
    }
  }
  (attention_decode_gate_avx2(output + Head * dimension, gates + Head * dimension, dimension), ...);
}
}

void causal_attention_decode_gqa_pairs_f16_avx512(const float *query, const float *gate,
    const std::uint16_t *keys, const std::uint16_t *values, float *scores, float *output,
    std::size_t score_stride, std::size_t kv_stride, int tokens, float scale,
    std::size_t begin, std::size_t end, const AttentionKvRows *pages) noexcept {
  constexpr std::size_t dimension = 256;
  for (std::size_t pair = begin; pair < end;) {
    const auto offset = 2 * pair * dimension;
    const auto value_offset = pair / 2 * dimension;
    if (pair % 2 == 0 && pair + 2 <= end) {
      decode_f16(query + offset, gate + offset, keys, values, scores + 2 * pair * score_stride,
                 output + offset, score_stride, kv_stride, value_offset, tokens, scale, pages,
                 std::make_index_sequence<4>{});
      pair += 2;
    } else {
      decode_f16(query + offset, gate + offset, keys, values, scores + 2 * pair * score_stride,
                 output + offset, score_stride, kv_stride, value_offset, tokens, scale, pages,
                 std::make_index_sequence<2>{});
      ++pair;
    }
  }
}
} // namespace qwen35x::cpu::detail
