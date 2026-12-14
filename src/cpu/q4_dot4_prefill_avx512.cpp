#include "q4_dot4_internal.h"
#include "f16c_compat.h"

#include <immintrin.h>
#include <cstring>
#include <limits>
#include <utility>

namespace qwen35x::cpu::detail {
namespace {
#if defined(_MSC_VER)
#define PREFILL_INLINE __forceinline
#else
#define PREFILL_INLINE inline __attribute__((always_inline))
#endif

PREFILL_INLINE __m512i join(__m256i low, __m256i high) noexcept {
  return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
}

struct Nibbles16 {
  __m512i low, high;
};

PREFILL_INLINE __m256i nl_lut_256() noexcept {
  return _mm256_broadcastsi128_si256(
    _mm_setr_epi8(0, 12, 22, 31, 39, 46, 53, 59, 65, 71, 77, 83, 91, 99, 109, 121));
}

template <bool NL>
PREFILL_INLINE Nibbles16 unpack_part(const Q4_0BlockX8 &a, const Q4_0BlockX8 &b,
                                    unsigned part) noexcept {
  if constexpr (NL) {
    const auto raw_a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs + 32 * part));
    const auto raw_b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b.qs + 32 * part));
    const auto mask = _mm256_set1_epi8(15);
    const auto lut = nl_lut_256();
    const auto lo_a = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw_a, mask));
    const auto lo_b = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw_b, mask));
    const auto hi_a = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw_a, 4), mask));
    const auto hi_b = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw_b, 4), mask));
    return {join(lo_a, lo_b), join(hi_a, hi_b)};
  } else {
    const auto bits = join(
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs + 32 * part)),
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b.qs + 32 * part)));
    const auto mask = _mm512_set1_epi8(15);
    return {_mm512_and_si512(bits, mask), _mm512_and_si512(_mm512_srli_epi32(bits, 4), mask)};
  }
}

struct Weights16 {
  __m512i low[4], high[4];
  __m512 scales;
};

template <bool NL>
PREFILL_INLINE Weights16 load(const Q4_0BlockX8 & a,
                              const Q4_0BlockX8 & b) noexcept {
  Weights16 w;
  for (unsigned part = 0; part < 4; ++part) {
    const auto nibbles = unpack_part<NL>(a, b, part);
    w.low[part] = nibbles.low;
    w.high[part] = nibbles.high;
  }
  w.scales = _mm512_castsi512_ps(join(
    _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a.d)))),
    _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b.d))))));
  return w;
}

PREFILL_INLINE __m512i broadcast4(const std::int8_t * values) noexcept {
  int bytes;
  std::memcpy(&bytes, values, sizeof(bytes));
  return _mm512_set1_epi32(bytes);
}

template <bool NL, std::size_t Token, typename Block>
PREFILL_INLINE void accumulate(const Weights16 & w, const Block * vectors,
                               std::size_t blocks, std::size_t block,
                               __m512 & accumulator) noexcept {
  constexpr auto lanes = sizeof(Block::sums) / sizeof(std::int16_t);
  const auto & a = vectors[(Token / lanes) * blocks + block];
  const auto * qs = a.qs + (Token % lanes) * 32;
  auto low = _mm512_setzero_si512(), high = _mm512_setzero_si512();
  for (int part = 0; part < 4; ++part) {
    low = _mm512_dpbusd_epi32(low, w.low[part], broadcast4(qs + 8 * part));
    high = _mm512_dpbusd_epi32(high, w.high[part], broadcast4(qs + 8 * part + 4));
  }
  constexpr int zero_point = NL ? 64 : 8;
  auto dot = _mm512_sub_epi32(_mm512_add_epi32(low, high),
    _mm512_set1_epi32(zero_point * static_cast<int>(a.sums[Token % lanes])));
  const auto scale = _mm512_mul_ps(w.scales, _mm512_set1_ps(a.scales[Token % lanes]));
  // Preserve the original per-block integer result and floating-point FMA order.
  accumulator = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), scale, accumulator);
}

template <bool NL, typename Block, std::size_t... Token>
PREFILL_INLINE void tile(const Q4_0BlockX8 * matrix, const Block * vectors,
                         float * output, std::size_t blocks, std::size_t stride,
                         std::index_sequence<Token...>) noexcept {
  __m512 accumulators[sizeof...(Token)] = {((void)Token, _mm512_setzero_ps())...};
  for (std::size_t block = 0; block < blocks; ++block) {
    const auto w = load<NL>(matrix[block], matrix[blocks + block]);
    (accumulate<NL, Token>(w, vectors, blocks, block, accumulators[Token]), ...);
  }
  (_mm512_storeu_ps(output + Token * stride, accumulators[Token]), ...);
}

// Eight prompt tokens share each weight load. Broadcasting the same four
// activation bytes to both row pairs covers 32 output rows per broadcast.
template <bool NL>
PREFILL_INLINE void tile_32x8(const Q4_0BlockX8 *matrix, const Q8_0BlockX4 *vectors,
                             float *output, std::size_t blocks, std::size_t stride) noexcept {
  constexpr unsigned pairs = 2;
  constexpr unsigned tokens = 8;
  constexpr int zero_point = NL ? 64 : 8;
  __m512 accumulators[pairs][tokens]{};
  for (std::size_t block = 0; block < blocks; ++block) {
    __m512i dots[pairs][tokens];
    for (unsigned t = 0; t < tokens; ++t) {
      const auto &activation = vectors[(t / 4) * blocks + block];
      // Subtract the Q4 zero point once per block before adding unsigned-nibble dots.
      const auto correction = _mm512_set1_epi32(-zero_point * static_cast<int>(activation.sums[t % 4]));
      for (unsigned pair = 0; pair < pairs; ++pair) dots[pair][t] = correction;
    }
    for (unsigned part = 0; part < 4; ++part) {
      Nibbles16 weights[pairs];
      for (unsigned pair = 0; pair < pairs; ++pair) {
        const auto *rows = matrix + (2 * pair) * blocks + block;
        weights[pair] = unpack_part<NL>(rows[0], rows[blocks], part);
      }
      for (unsigned t = 0; t < tokens; ++t) {
        const auto &activation = vectors[(t / 4) * blocks + block];
        const auto *bytes = activation.qs + (t % 4) * 32 + 8 * part;
        const auto low = broadcast4(bytes);
        const auto high = broadcast4(bytes + 4);
        for (unsigned pair = 0; pair < pairs; ++pair) {
          dots[pair][t] = _mm512_dpbusd_epi32(dots[pair][t], weights[pair].low, low);
          dots[pair][t] = _mm512_dpbusd_epi32(dots[pair][t], weights[pair].high, high);
        }
      }
    }
    for (unsigned pair = 0; pair < pairs; ++pair) {
      const auto *rows = matrix + (2 * pair) * blocks + block;
      const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rows[0].d));
      const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rows[blocks].d));
      const auto weight_scales = _mm512_cvtph_ps(
        _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1));
      for (unsigned t = 0; t < tokens; ++t) {
        const auto &activation = vectors[(t / 4) * blocks + block];
        const auto scale = _mm512_mul_ps(weight_scales, _mm512_set1_ps(activation.scales[t % 4]));
        accumulators[pair][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots[pair][t]),
                                                scale, accumulators[pair][t]);
      }
    }
  }
  for (unsigned pair = 0; pair < pairs; ++pair)
    for (unsigned t = 0; t < tokens; ++t)
      _mm512_storeu_ps(output + t * stride + pair * 16, accumulators[pair][t]);
}

template <bool NL>
void matmul_x1_impl(const Q4_0BlockX8 *matrix, const Q8_0BlockX1 *vectors,
                    float *output, std::size_t rows, std::size_t count,
                    std::size_t blocks, std::size_t stride) noexcept {
  auto project = [&](auto tokens) {
    std::size_t row = 0;
    for (; row + 16 <= rows; row += 16)
      tile<NL>(matrix + (row / 8) * blocks, vectors, output + row, blocks, stride, tokens);
    if (row < rows)
      for (std::size_t i = 0; i < count; ++i)
        (NL ? q4_nl_dot4_matvec_evex : q4_dot4_matvec_evex)(
          matrix + (row / 8) * blocks, vectors + i * blocks,
          output + i * stride + row, rows - row, blocks);
  };
  switch (count) {
    case 2: project(std::make_index_sequence<2>{}); break;
    case 3: project(std::make_index_sequence<3>{}); break;
    case 5: project(std::make_index_sequence<5>{}); break;
  }
}

// MSVC leaves the token loop in the 32x4 kernel indexed through the stack.
// Fix the indices for those tiles only. Keep the existing loops for wider
// tiles and for compilers that already unroll the four-token case.
#if defined(_MSC_VER) && !defined(__clang__)
template <unsigned Width, unsigned N, class Fn>
PREFILL_INLINE void panel_indices(Fn fn) noexcept {
  if constexpr (Width == 4) {
    static_assert(N == 2 || N == 4);
    fn(0);
    fn(1);
    if constexpr (N == 4) {
      fn(2);
      fn(3);
    }
  } else {
    for (unsigned i = 0; i < N; ++i) fn(i);
  }
}
#define FOR_PANEL_INDEX(width, n, i, ...) \
  panel_indices<width, n>([&](unsigned i) [[msvc::forceinline]] __VA_ARGS__)
#else
#define FOR_PANEL_INDEX(width, n, i, ...) for (unsigned i = 0; i < n; ++i) __VA_ARGS__
#endif

template <bool NL, bool Compact>
PREFILL_INLINE void matmul_rows32_panel(const Q4_0BlockX8 *matrix, const Q8_0BlockX4 *vectors,
                                        float *output, std::size_t count,
                                        std::size_t blocks, std::size_t stride) noexcept {
  constexpr unsigned pairs = 2;
  // Four tokens leave room for both the integer dots and the FP32 block sums.
  constexpr unsigned tokens = 4;
  constexpr std::size_t k_tile = 16; // 16 KiB of unpacked weights plus 2 KiB of FP32 scales
  constexpr int zero_point = NL ? 64 : 8;
  alignas(64) __m512i panel_lo[k_tile][4][pairs];
  alignas(64) __m512i panel_hi[k_tile][4][pairs];
  alignas(64) __m512 panel_scales[k_tile][pairs];
  // Avoid revisiting strided destination pages for every K panel. Only
  // the last panel publishes its sums to the caller's output.
  alignas(64) float partial[Compact ? 128 : 1][32];

  for (std::size_t k0 = 0; k0 < blocks; k0 += k_tile) {
    const std::size_t kb = (k0 + k_tile <= blocks) ? k_tile : (blocks - k0);
    for (std::size_t bk = 0; bk < kb; ++bk) {
      const std::size_t block = k0 + bk;
      for (unsigned pair = 0; pair < pairs; ++pair) {
        const auto *rows = matrix + (2 * pair) * blocks + block;
        for (unsigned part = 0; part < 4; ++part) {
          const auto unpacked = unpack_part<NL>(rows[0], rows[blocks], part);
          panel_lo[bk][part][pair] = unpacked.low;
          panel_hi[bk][part][pair] = unpacked.high;
        }
        const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rows[0].d));
        const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rows[blocks].d));
        panel_scales[bk][pair] = _mm512_cvtph_ps(
          _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1));
      }
    }
    for (std::size_t token = 0; token + tokens <= count; token += tokens) {
      const Q8_0BlockX4 *vec_base = vectors + (token / 4) * blocks;
      float *out_base = output + token * stride;
      __m512 accumulators[pairs][tokens];
      if (k0 == 0) {
        FOR_PANEL_INDEX(tokens, pairs, pair, {
          for (unsigned t = 0; t < tokens; ++t)
            accumulators[pair][t] = _mm512_setzero_ps();
        });
      } else {
        FOR_PANEL_INDEX(tokens, pairs, pair, {
          for (unsigned t = 0; t < tokens; ++t)
            accumulators[pair][t] = Compact ? _mm512_load_ps(partial[token + t] + pair * 16)
                                            : _mm512_loadu_ps(out_base + t * stride + pair * 16);
        });
      }
      for (std::size_t bk = 0; bk < kb; ++bk) {
        const std::size_t block = k0 + bk;
        __m512i dots[pairs][tokens];
        FOR_PANEL_INDEX(tokens, tokens, t, {
          const auto &activation = vec_base[(t / 4) * blocks + block];
          const auto correction = _mm512_set1_epi32(-zero_point * static_cast<int>(activation.sums[t % 4]));
          for (unsigned pair = 0; pair < pairs; ++pair) dots[pair][t] = correction;
        });
        for (unsigned part = 0; part < 4; ++part) {
          const auto wlo0 = panel_lo[bk][part][0];
          const auto whi0 = panel_hi[bk][part][0];
          const auto wlo1 = panel_lo[bk][part][1];
          const auto whi1 = panel_hi[bk][part][1];
          FOR_PANEL_INDEX(tokens, tokens, t, {
            const auto &activation = vec_base[(t / 4) * blocks + block];
            const auto *bytes = activation.qs + (t % 4) * 32 + 8 * part;
            const auto low = broadcast4(bytes);
            const auto high = broadcast4(bytes + 4);
            dots[0][t] = _mm512_dpbusd_epi32(dots[0][t], wlo0, low);
            dots[0][t] = _mm512_dpbusd_epi32(dots[0][t], whi0, high);
            dots[1][t] = _mm512_dpbusd_epi32(dots[1][t], wlo1, low);
            dots[1][t] = _mm512_dpbusd_epi32(dots[1][t], whi1, high);
          });
        }
        for (unsigned pair = 0; pair < pairs; ++pair) {
          const auto weight_scales = panel_scales[bk][pair];
          for (unsigned t = 0; t < tokens; ++t) {
            const auto &activation = vec_base[(t / 4) * blocks + block];
            const auto scale = _mm512_mul_ps(weight_scales, _mm512_set1_ps(activation.scales[t % 4]));
            accumulators[pair][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots[pair][t]),
                                                    scale, accumulators[pair][t]);
          }
        }
      }
      FOR_PANEL_INDEX(tokens, pairs, pair, {
        for (unsigned t = 0; t < tokens; ++t) {
          if (Compact && k0 + kb < blocks)
            _mm512_store_ps(partial[token + t] + pair * 16, accumulators[pair][t]);
          else
            _mm512_storeu_ps(out_base + t * stride + pair * 16, accumulators[pair][t]);
        }
      });
    }
  }
}

template <bool NL>
void matmul_impl(const Q4_0BlockX8 * matrix, const Q8_0BlockX4 * vectors,
                 float * output, std::size_t rows, std::size_t count,
                 std::size_t blocks, std::size_t stride) noexcept {
  const auto evex_tail = NL ? q4_nl_dot4_matmul_evex : q4_dot4_matmul_evex;
  std::size_t row = 0;
  if (count >= 16) {
    for (; row + 32 <= rows; row += 32) {
      std::size_t token = 0;
      if constexpr (NL) {
        if (count >= 32) {
          const std::size_t full_tokens = count & ~std::size_t{3};
          matmul_rows32_panel<NL, false>(matrix + (row / 8) * blocks, vectors,
                                  output + row, full_tokens, blocks, stride);
          token = full_tokens;
        } else {
          for (; token + 8 <= count; token += 8)
            tile_32x8<NL>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                          output + token * stride + row, blocks, stride);
        }
      } else {
        for (; token + 8 <= count; token += 8)
          tile_32x8<NL>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                        output + token * stride + row, blocks, stride);
      }
      if (token + 4 <= count) {
        tile<NL>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                 output + token * stride + row, blocks, stride, std::make_index_sequence<4>{});
        tile<NL>(matrix + ((row + 16) / 8) * blocks, vectors + (token / 4) * blocks,
                 output + token * stride + row + 16, blocks, stride, std::make_index_sequence<4>{});
        token += 4;
      }
      if (token < count) {
        evex_tail(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                  output + token * stride + row, 32, count - token, blocks, stride);
      }
    }
  }
  for (; row + 16 <= rows; row += 16) {
    std::size_t token = 0;
    if (count >= 64) {
      for (; token + 16 <= count; token += 16)
        tile<NL>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                 output + token * stride + row, blocks, stride, std::make_index_sequence<16>{});
    }
    for (; token + 8 <= count; token += 8)
      tile<NL>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
               output + token * stride + row, blocks, stride, std::make_index_sequence<8>{});
    for (; token + 4 <= count; token += 4)
      tile<NL>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
               output + token * stride + row, blocks, stride, std::make_index_sequence<4>{});
    if (token < count)
      evex_tail(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                output + token * stride + row, 16, count - token, blocks, stride);
  }
  if (row < rows)
    evex_tail(matrix + (row / 8) * blocks, vectors,
              output + row, rows - row, count, blocks, stride);
}
#undef PREFILL_INLINE
} // namespace

void q4_dot4_matvec_avx512(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector,
                          float * output, std::size_t rows, std::size_t blocks) noexcept {
  std::size_t row = 0;
  for (; row + 16 <= rows; row += 16)
    tile<false>(matrix + (row / 8) * blocks, vector, output + row,
                blocks, 16, std::make_index_sequence<1>{});
  if (row < rows)
    q4_dot4_matvec_evex(matrix + (row / 8) * blocks, vector, output + row,
                       rows - row, blocks);
}

Q4_0ArgmaxResult q4_dot4_argmax_avx512(const Q4_0BlockX8 * matrix,
    const Q8_0BlockX1 * vector, const int * counts, float penalty,
    std::size_t offset, std::size_t rows, std::size_t blocks) noexcept {
  Q4_0ArgmaxResult best{-std::numeric_limits<float>::infinity(), offset};
  alignas(64) float values[16];
  std::size_t row = 0;
  for (; row + 16 <= rows; row += 16) {
    tile<false>(matrix + (row / 8) * blocks, vector, values,
                blocks, 16, std::make_index_sequence<1>{});
    for (std::size_t lane = 0; lane < 16; ++lane) {
      const std::size_t index = offset + row + lane;
      float value = values[lane];
      if (counts != nullptr && counts[index] > 0 && penalty > 1.0F)
        value = value > 0.0F ? value / penalty : value * penalty;
      if (value > best.value) best = {value, index};
    }
  }
  if (row < rows) {
    const auto tail = q4_dot4_argmax_evex(matrix + (row / 8) * blocks, vector,
      counts, penalty, offset + row, rows - row, blocks);
    if (tail.value > best.value) best = tail;
  }
  return best;
}

void q4_dot4_matmul_x1_avx512(const Q4_0BlockX8 *matrix, const Q8_0BlockX1 *vectors,
                             float *output, std::size_t rows, std::size_t count,
                             std::size_t blocks, std::size_t stride) noexcept {
  matmul_x1_impl<false>(matrix, vectors, output, rows, count, blocks, stride);
}

void q4_dot4_matmul_avx512(const Q4_0BlockX8 * matrix, const Q8_0BlockX4 * vectors,
                          float * output, std::size_t rows, std::size_t count,
                          std::size_t blocks, std::size_t stride) noexcept {
  matmul_impl<false>(matrix, vectors, output, rows, count, blocks, stride);
}

void q4_nl_dot4_matmul_x1_avx512(const Q4_0BlockX8 *matrix, const Q8_0BlockX1 *vectors,
                                float *output, std::size_t rows, std::size_t count,
                                std::size_t blocks, std::size_t stride) noexcept {
  matmul_x1_impl<true>(matrix, vectors, output, rows, count, blocks, stride);
}

void q4_nl_dot4_matmul_avx512(const Q4_0BlockX8 * matrix, const Q8_0BlockX4 * vectors,
                             float * output, std::size_t rows, std::size_t count,
                             std::size_t blocks, std::size_t stride) noexcept {
  matmul_impl<true>(matrix, vectors, output, rows, count, blocks, stride);
}

void q4_nl_dot4_matmul_compact_avx512(const Q4_0BlockX8 *matrix, const Q8_0BlockX4 *vectors,
                                      float *output, std::size_t rows, std::size_t count,
                                      std::size_t blocks, std::size_t stride) noexcept {
  std::size_t row = 0;
  if (count <= 128 && count % 4 == 0) {
    for (; row + 32 <= rows; row += 32)
      matmul_rows32_panel<true, true>(matrix + (row / 8) * blocks, vectors,
                                     output + row, count, blocks, stride);
  }
  if (row < rows)
    matmul_impl<true>(matrix + (row / 8) * blocks, vectors, output + row, rows - row, count, blocks, stride);
}

namespace {
#if defined(_MSC_VER)
#define Q8_PREFILL_INLINE __forceinline
#else
#define Q8_PREFILL_INLINE inline __attribute__((always_inline))
#endif

Q8_PREFILL_INLINE __m512i q8_load_part(const Q8_0WeightX8 & a, const Q8_0WeightX8 & b,
                                       unsigned part) noexcept {
  return join(
    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs + 32 * part)),
    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b.qs + 32 * part)));
}

template <std::size_t Token, typename Block>
Q8_PREFILL_INLINE void q8_accumulate(const __m512i (&w)[8], __m512 scales, const Block * vectors,
                                     std::size_t blocks, std::size_t block,
                                     __m512 & accumulator) noexcept {
  constexpr auto lanes = sizeof(Block::sums) / sizeof(std::int16_t);
  const auto & a = vectors[(Token / lanes) * blocks + block];
  const auto * qs = a.qs + (Token % lanes) * 32;
  auto low = _mm512_setzero_si512(), high = _mm512_setzero_si512();
  for (int part = 0; part < 4; ++part) {
    low = _mm512_dpbusd_epi32(low, w[2 * part], broadcast4(qs + 8 * part));
    high = _mm512_dpbusd_epi32(high, w[2 * part + 1], broadcast4(qs + 8 * part + 4));
  }
  auto dot = _mm512_sub_epi32(_mm512_add_epi32(low, high),
    _mm512_set1_epi32(128 * static_cast<int>(a.sums[Token % lanes])));
  const auto scale = _mm512_mul_ps(scales, _mm512_set1_ps(a.scales[Token % lanes]));
  accumulator = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), scale, accumulator);
}

template <typename Block, std::size_t... Token>
Q8_PREFILL_INLINE void q8_tile(const Q8_0WeightX8 * matrix, const Block * vectors,
                               float * output, std::size_t blocks, std::size_t stride,
                               std::index_sequence<Token...>) noexcept {
  __m512 accumulators[sizeof...(Token)] = {((void)Token, _mm512_setzero_ps())...};
  for (std::size_t block = 0; block < blocks; ++block) {
    __m512i w[8];
    for (unsigned part = 0; part < 8; ++part)
      w[part] = q8_load_part(matrix[block], matrix[blocks + block], part);
    const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i *>(matrix[block].d));
    const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i *>(matrix[blocks + block].d));
    const auto scales = _mm512_cvtph_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1));
    (q8_accumulate<Token>(w, scales, vectors, blocks, block, accumulators[Token]), ...);
  }
  (_mm512_storeu_ps(output + Token * stride, accumulators[Token]), ...);
}

template <unsigned tokens>
Q8_PREFILL_INLINE void q8_tile_32_rows(const Q8_0WeightX8 * matrix, const Q8_0BlockX4 * vectors,
                                    float * output, std::size_t blocks, std::size_t stride) noexcept {
  constexpr unsigned pairs = 2;
#if defined(_MSC_VER) && !defined(__clang__)
  // Aggregate zero-initialization emits memset and anchors the sums in memory.
  __m512 accumulators[pairs][tokens];
  FOR_PANEL_INDEX(tokens, tokens, t, {
    accumulators[0][t] = accumulators[1][t] = _mm512_setzero_ps();
  });
#else
  __m512 accumulators[pairs][tokens]{};
#endif
  for (std::size_t block = 0; block < blocks; ++block) {
    __m512i dots[pairs][tokens];
    FOR_PANEL_INDEX(tokens, tokens, t, {
      const auto & activation = vectors[(t / 4) * blocks + block];
      const auto correction = _mm512_set1_epi32(-128 * static_cast<int>(activation.sums[t % 4]));
      for (unsigned pair = 0; pair < pairs; ++pair) dots[pair][t] = correction;
    });
    const auto * r0 = matrix + block;
    const auto * r1 = matrix + 2 * blocks + block;
    for (unsigned part = 0; part < 8; ++part) {
      const auto w0 = q8_load_part(r0[0], r0[blocks], part);
      const auto w1 = q8_load_part(r1[0], r1[blocks], part);
      for (unsigned t = 0; t < tokens; ++t) {
        const auto & activation = vectors[(t / 4) * blocks + block];
        const auto a4 = broadcast4(activation.qs + (t % 4) * 32 + 4 * part);
        dots[0][t] = _mm512_dpbusd_epi32(dots[0][t], w0, a4);
        dots[1][t] = _mm512_dpbusd_epi32(dots[1][t], w1, a4);
      }
    }
    FOR_PANEL_INDEX(tokens, pairs, pair, {
      const auto * rows = matrix + (2 * pair) * blocks + block;
      const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rows[0].d));
      const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rows[blocks].d));
      const auto weight_scales = _mm512_cvtph_ps(
        _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1));
      for (unsigned t = 0; t < tokens; ++t) {
        const auto & activation = vectors[(t / 4) * blocks + block];
        const auto scale = _mm512_mul_ps(weight_scales, _mm512_set1_ps(activation.scales[t % 4]));
        accumulators[pair][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots[pair][t]),
                                                scale, accumulators[pair][t]);
      }
    });
  }
  FOR_PANEL_INDEX(tokens, pairs, pair, {
    for (unsigned t = 0; t < tokens; ++t)
      _mm512_storeu_ps(output + t * stride + pair * 16, accumulators[pair][t]);
  });
}
#undef FOR_PANEL_INDEX
#undef Q8_PREFILL_INLINE
} // namespace

void q8_dot4_matmul_x1_avx512(const Q8_0WeightX8 * matrix, const Q8_0BlockX1 * vectors,
                              float * output, std::size_t rows, std::size_t count,
                              std::size_t blocks, std::size_t stride) noexcept {
  auto project = [&](auto tokens) {
    std::size_t row = 0;
    for (; row + 16 <= rows; row += 16)
      q8_tile(matrix + (row / 8) * blocks, vectors, output + row, blocks, stride, tokens);
    if (row < rows)
      for (std::size_t i = 0; i < count; ++i)
        q8_dot4_matvec_evex(matrix + (row / 8) * blocks, vectors + i * blocks,
                            output + i * stride + row, rows - row, blocks);
  };
  switch (count) {
    case 2: project(std::make_index_sequence<2>{}); break;
    case 3: project(std::make_index_sequence<3>{}); break;
    case 5: project(std::make_index_sequence<5>{}); break;
  }
}

void q8_dot4_matmul_avx512(const Q8_0WeightX8 * matrix, const Q8_0BlockX4 * vectors,
                           float * output, std::size_t rows, std::size_t count,
                           std::size_t blocks, std::size_t stride) noexcept {
  std::size_t row = 0;
  if (count >= 16) {
    for (; row + 32 <= rows; row += 32) {
      std::size_t token = 0;
      if (count >= 64) {
        for (; token + 4 <= count; token += 4)
          q8_tile_32_rows<4>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                          output + token * stride + row, blocks, stride);
      } else {
        for (; token + 8 <= count; token += 8)
          q8_tile_32_rows<8>(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                          output + token * stride + row, blocks, stride);
      }
      if (token + 4 <= count) {
        q8_tile(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                output + token * stride + row, blocks, stride, std::make_index_sequence<4>{});
        q8_tile(matrix + ((row + 16) / 8) * blocks, vectors + (token / 4) * blocks,
                output + token * stride + row + 16, blocks, stride, std::make_index_sequence<4>{});
        token += 4;
      }
      if (token < count)
        q8_dot4_matmul_evex(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                            output + token * stride + row, 32, count - token, blocks, stride);
    }
  }
  for (; row + 16 <= rows; row += 16) {
    std::size_t token = 0;
    if (count >= 64) {
      for (; token + 16 <= count; token += 16)
        q8_tile(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                output + token * stride + row, blocks, stride, std::make_index_sequence<16>{});
    }
    for (; token + 8 <= count; token += 8)
      q8_tile(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
              output + token * stride + row, blocks, stride, std::make_index_sequence<8>{});
    for (; token + 4 <= count; token += 4)
      q8_tile(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
              output + token * stride + row, blocks, stride, std::make_index_sequence<4>{});
    if (token < count)
      q8_dot4_matmul_evex(matrix + (row / 8) * blocks, vectors + (token / 4) * blocks,
                          output + token * stride + row, 16, count - token, blocks, stride);
  }
  if (row < rows)
    q8_dot4_matmul_evex(matrix + (row / 8) * blocks, vectors,
                        output + row, rows - row, count, blocks, stride);
}
} // namespace qwen35x::cpu::detail
