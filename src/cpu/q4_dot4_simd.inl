#include "q4_dot4_internal.h"
#include "f16c_compat.h"
#include <immintrin.h>
#include <cstring>
#include <limits>
#include <utility>
#if defined(_MSC_VER)
#define DOT4_INLINE __forceinline
#else
#define DOT4_INLINE inline __attribute__((always_inline))
#endif
namespace qwen35x::cpu::detail {
namespace {
struct Dot4Weights { __m256i lo[4], hi[4]; __m256 scales; };
DOT4_INLINE __m256i nl_lut_256() noexcept {
  return _mm256_broadcastsi128_si256(
    _mm_setr_epi8(0, 12, 22, 31, 39, 46, 53, 59, 65, 71, 77, 83, 91, 99, 109, 121));
}
template <bool NL>
DOT4_INLINE Dot4Weights load_weights(const Q4_0BlockX8 & w) noexcept {
  Dot4Weights result;
  const __m256i mask = _mm256_set1_epi8(15);
  const __m256i lut = NL ? nl_lut_256() : _mm256_setzero_si256();
  auto decode = [&](const __m256i nibbles) noexcept {
    if constexpr (NL) return _mm256_shuffle_epi8(lut, nibbles);
    else return nibbles;
  };
  const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.qs + 0));
  result.lo[0] = decode(_mm256_and_si256(raw0, mask));
  result.hi[0] = decode(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask));
  const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.qs + 32));
  result.lo[1] = decode(_mm256_and_si256(raw1, mask));
  result.hi[1] = decode(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask));
  const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.qs + 64));
  result.lo[2] = decode(_mm256_and_si256(raw2, mask));
  result.hi[2] = decode(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask));
  const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.qs + 96));
  result.lo[3] = decode(_mm256_and_si256(raw3, mask));
  result.hi[3] = decode(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask));
  result.scales = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w.d)));
  return result;
}
DOT4_INLINE __m256i broadcast4(const std::int8_t * values) noexcept {
  int bytes;
  std::memcpy(&bytes, values, sizeof(bytes));
  return _mm256_set1_epi32(bytes);
}
template <bool NL, std::size_t Token, typename Block>
DOT4_INLINE void accumulate(const Dot4Weights & w, const Block * vectors, std::size_t blocks,
                           std::size_t block, __m256 & accumulator) noexcept {
  const auto & a = vectors[(Token / 4) * blocks + block];
  const auto * qs = a.qs + (Token % 4) * 32;
#if DOT4_AVX2
  __m256i dot;
  if constexpr (NL) {
    // Each maddubs product pair is bounded by 2*121*127=30734 < 32767; widen immediately to int32.
    const __m256i ones = _mm256_set1_epi16(1);
    dot = _mm256_madd_epi16(_mm256_maddubs_epi16(w.lo[0], broadcast4(qs + 0)), ones);
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.hi[0], broadcast4(qs + 4)), ones));
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.lo[1], broadcast4(qs + 8)), ones));
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.hi[1], broadcast4(qs + 12)), ones));
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.lo[2], broadcast4(qs + 16)), ones));
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.hi[2], broadcast4(qs + 20)), ones));
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.lo[3], broadcast4(qs + 24)), ones));
    dot = _mm256_add_epi32(dot, _mm256_madd_epi16(_mm256_maddubs_epi16(w.hi[3], broadcast4(qs + 28)), ones));
  } else {
    // Each int16 lane sums 16 products, bounded by 16*15*128=30720.
    __m256i pairs = _mm256_setzero_si256();
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.lo[0], broadcast4(qs + 0)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.hi[0], broadcast4(qs + 4)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.lo[1], broadcast4(qs + 8)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.hi[1], broadcast4(qs + 12)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.lo[2], broadcast4(qs + 16)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.hi[2], broadcast4(qs + 20)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.lo[3], broadcast4(qs + 24)));
    pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(w.hi[3], broadcast4(qs + 28)));
    dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
  }
#else
  __m256i low = _mm256_setzero_si256(), high = _mm256_setzero_si256();
  low = DOT4_DPBUSD(low, w.lo[0], broadcast4(qs + 0));
  high = DOT4_DPBUSD(high, w.hi[0], broadcast4(qs + 4));
  low = DOT4_DPBUSD(low, w.lo[1], broadcast4(qs + 8));
  high = DOT4_DPBUSD(high, w.hi[1], broadcast4(qs + 12));
  low = DOT4_DPBUSD(low, w.lo[2], broadcast4(qs + 16));
  high = DOT4_DPBUSD(high, w.hi[2], broadcast4(qs + 20));
  low = DOT4_DPBUSD(low, w.lo[3], broadcast4(qs + 24));
  high = DOT4_DPBUSD(high, w.hi[3], broadcast4(qs + 28));
  __m256i dot = _mm256_add_epi32(low, high);
#endif
  constexpr int zero_point = NL ? 64 : 8;
  dot = _mm256_sub_epi32(dot, _mm256_set1_epi32(zero_point * static_cast<int>(a.sums[Token % 4])));
  const __m256 scale = _mm256_mul_ps(w.scales, _mm256_set1_ps(a.scales[Token % 4]));
  accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scale, accumulator);
}
#if DOT4_AVX2
// Streaming four-token dots avoid holding all eight unpacked weights alongside
// four floating-point accumulators on a machine with only sixteen YMM registers.
template <std::size_t Token, typename Block>
DOT4_INLINE void accumulate_chunk(__m256i lo, __m256i hi, const Block *vectors,
    std::size_t blocks, std::size_t block, std::size_t chunk, __m256i &pairs) noexcept {
  const auto *qs = vectors[(Token / 4) * blocks + block].qs + (Token % 4) * 32;
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(lo, broadcast4(qs + chunk * 8)));
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(hi, broadcast4(qs + chunk * 8 + 4)));
#if defined(__GNUC__) || defined(__clang__)
  // Prevent reassociation across segments, which otherwise makes GCC keep
  // many products live and spill them. This emits no machine instructions.
  __asm__("" : "+x"(pairs));
#endif
}
#endif
#if DOT4_AVX2
template <std::size_t... Token>
DOT4_INLINE void paired_tile(const Q4_0BlockX8 *matrix, const Q8_0BlockX4 *vectors,
                             float *output, std::size_t blocks, std::size_t stride,
                             std::index_sequence<Token...>) noexcept {
  __m256 sum0[sizeof...(Token)] = {((void)Token, _mm256_setzero_ps())...};
  __m256 sum1[sizeof...(Token)] = {((void)Token, _mm256_setzero_ps())...};
  const auto mask = _mm256_set1_epi8(15);
  for (std::size_t block = 0; block < blocks; ++block) {
#if defined(__GNUC__) || defined(__clang__)
    // Separate the live ranges of the FP sums and integer dot products.
    __asm__("" : "+m"(sum0), "+m"(sum1));
#endif
    const auto &activation = vectors[block];
    const auto &weights0 = matrix[block];
    const auto &weights1 = matrix[block + blocks];
    __m256i pairs0[sizeof...(Token)] = {((void)Token, _mm256_setzero_si256())...};
    __m256i pairs1[sizeof...(Token)] = {((void)Token, _mm256_setzero_si256())...};
    for (std::size_t chunk = 0; chunk < 4; ++chunk) {
      const auto raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(weights0.qs + chunk * 32));
      const auto raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(weights1.qs + chunk * 32));
      const auto lo0 = _mm256_and_si256(raw0, mask);
      const auto lo1 = _mm256_and_si256(raw1, mask);
      const auto hi0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask);
      const auto hi1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask);
      const auto accumulate_pair = [&]<std::size_t T>() {
        const auto *values = activation.qs + T * 32 + chunk * 8;
        const auto low = broadcast4(values);
        const auto high = broadcast4(values + 4);
        pairs0[T] = _mm256_add_epi16(pairs0[T],
            _mm256_add_epi16(_mm256_maddubs_epi16(lo0, low), _mm256_maddubs_epi16(hi0, high)));
        pairs1[T] = _mm256_add_epi16(pairs1[T],
            _mm256_add_epi16(_mm256_maddubs_epi16(lo1, low), _mm256_maddubs_epi16(hi1, high)));
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+x"(pairs0[T]), "+x"(pairs1[T]));
#endif
      };
      (accumulate_pair.template operator()<Token>(), ...);
    }
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+m"(sum0), "+m"(sum1));
#endif
    const auto scales0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(weights0.d)));
    const auto scales1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(weights1.d)));
    const auto finish = [&]<std::size_t T>() {
      // Sixteen products per int16 lane fit even at the maximum byte values.
      const auto correction = _mm256_set1_epi32(8 * static_cast<int>(activation.sums[T]));
      const auto scale = _mm256_set1_ps(activation.scales[T]);
      const auto dot0 = _mm256_sub_epi32(_mm256_madd_epi16(pairs0[T], _mm256_set1_epi16(1)), correction);
      const auto dot1 = _mm256_sub_epi32(_mm256_madd_epi16(pairs1[T], _mm256_set1_epi16(1)), correction);
      sum0[T] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_mul_ps(scales0, scale), sum0[T]);
      sum1[T] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_mul_ps(scales1, scale), sum1[T]);
    };
    (finish.template operator()<Token>(), ...);
  }
  (_mm256_storeu_ps(output + Token * stride, sum0[Token]), ...);
  (_mm256_storeu_ps(output + Token * stride + 8, sum1[Token]), ...);
}
#endif

template <bool NL, typename Block, std::size_t... Token>
DOT4_INLINE void tile(const Q4_0BlockX8 * matrix, const Block * vectors, float * output,
                     std::size_t blocks, std::size_t stride, std::index_sequence<Token...>) noexcept {
  __m256 accumulators[sizeof...(Token)] = {((void)Token, _mm256_setzero_ps())...};
  for (std::size_t block = 0; block < blocks; ++block) {
#if DOT4_AVX2
    if constexpr (!NL && sizeof...(Token) == 4) {
      __m256i pairs[sizeof...(Token)] = {((void)Token, _mm256_setzero_si256())...};
      const auto mask = _mm256_set1_epi8(15);
      for (std::size_t chunk = 0; chunk < 4; ++chunk) {
        const auto raw = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(matrix[block].qs + chunk * 32));
        const auto lo = _mm256_and_si256(raw, mask);
        const auto hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
        (accumulate_chunk<Token>(lo, hi, vectors, blocks, block, chunk, pairs[Token]), ...);
      }
      const auto scales = _mm256_cvtph_ps(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(matrix[block].d)));
      const auto finish = [&]<std::size_t T>() {
        const auto &a = vectors[(T / 4) * blocks + block];
        // Sixteen products per int16 lane: 16*15*128 = 30720, no overflow.
        auto dot = _mm256_madd_epi16(pairs[T], _mm256_set1_epi16(1));
        dot = _mm256_sub_epi32(dot, _mm256_set1_epi32(8 * static_cast<int>(a.sums[T % 4])));
        const auto scale = _mm256_mul_ps(scales, _mm256_set1_ps(a.scales[T % 4]));
        accumulators[T] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scale, accumulators[T]);
      };
      (finish.template operator()<Token>(), ...);
    } else
#endif
    {
      const auto weights = load_weights<NL>(matrix[block]);
      (accumulate<NL, Token>(weights, vectors, blocks, block, accumulators[Token]), ...);
    }
  }
  (_mm256_storeu_ps(output + Token * stride, accumulators[Token]), ...);
}

template <bool NL>
void matvec_impl(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector, float * output,
                 std::size_t rows, std::size_t blocks) noexcept {
  for (std::size_t r = 0; r < rows / 8; ++r)
    tile<NL>(matrix + r * blocks, vector, output + r * 8, blocks, 8, std::make_index_sequence<1>{});
}

template <bool NL>
void matmul_impl(const Q4_0BlockX8 * matrix, const Q8_0BlockX4 * vectors, float * output,
                 std::size_t rows, std::size_t count, std::size_t blocks, std::size_t stride) noexcept {
#if DOT4_AVX2
  std::size_t r = 0;
  if constexpr (!NL) {
    if (count >= 128) {
      for (; r + 2 <= rows / 8; r += 2) {
        for (std::size_t token = 0; token + 4 <= count; token += 4) {
          paired_tile(matrix + r * blocks, vectors + (token / 4) * blocks,
                      output + token * stride + r * 8, blocks, stride,
                      std::make_index_sequence<4>{});
        }
      }
    }
  }
  for (; r < rows / 8; ++r)
    for (std::size_t token = 0; token + 4 <= count; token += 4)
      tile<NL>(matrix + r * blocks, vectors + (token / 4) * blocks,
               output + token * stride + r * 8, blocks, stride, std::make_index_sequence<4>{});
#else
  std::size_t token = 0;
#if DOT4_WIDE
  for (; token + 16 <= count; token += 16) {
    for (std::size_t r = 0; r < rows / 8; ++r)
      tile<NL>(matrix + r * blocks, vectors + (token / 4) * blocks, output + token * stride + r * 8,
               blocks, stride, std::make_index_sequence<16>{});
  }
#endif
  for (; token + 4 <= count; token += 4) {
    for (std::size_t r = 0; r < rows / 8; ++r)
      tile<NL>(matrix + r * blocks, vectors + (token / 4) * blocks, output + token * stride + r * 8,
               blocks, stride, std::make_index_sequence<4>{});
  }
#endif
}

template <bool NL>
Q4_0ArgmaxResult argmax_impl(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector,
    const int * counts, float penalty, std::size_t offset, std::size_t rows, std::size_t blocks) noexcept {
  Q4_0ArgmaxResult best{-std::numeric_limits<float>::infinity(), offset};
  alignas(32) float values[8];
  for (std::size_t r = 0; r < rows / 8; ++r) {
    tile<NL>(matrix + r * blocks, vector, values, blocks, 8, std::make_index_sequence<1>{});
    for (std::size_t lane = 0; lane < 8; ++lane) {
      const std::size_t index = offset + r * 8 + lane;
      float value = values[lane];
      if (counts != nullptr && counts[index] > 0 && penalty > 1.0F)
        value = value > 0.0F ? value / penalty : value * penalty;
      if (value > best.value) best = {value, index};
    }
  }
  return best;
}
}
void DOT4_FN(matvec)(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector, float * output,
                     std::size_t rows, std::size_t blocks) noexcept {
  matvec_impl<false>(matrix, vector, output, rows, blocks);
}
void DOT4_FN(matmul)(const Q4_0BlockX8 * matrix, const Q8_0BlockX4 * vectors, float * output,
                     std::size_t rows, std::size_t count, std::size_t blocks, std::size_t stride) noexcept {
  matmul_impl<false>(matrix, vectors, output, rows, count, blocks, stride);
}
Q4_0ArgmaxResult DOT4_FN(argmax)(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector,
    const int * counts, float penalty, std::size_t offset, std::size_t rows, std::size_t blocks) noexcept {
  return argmax_impl<false>(matrix, vector, counts, penalty, offset, rows, blocks);
}
void DOT4_NL_FN(matvec)(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector, float * output,
                        std::size_t rows, std::size_t blocks) noexcept {
  matvec_impl<true>(matrix, vector, output, rows, blocks);
}
void DOT4_NL_FN(matmul)(const Q4_0BlockX8 * matrix, const Q8_0BlockX4 * vectors, float * output,
                        std::size_t rows, std::size_t count, std::size_t blocks, std::size_t stride) noexcept {
  matmul_impl<true>(matrix, vectors, output, rows, count, blocks, stride);
}
Q4_0ArgmaxResult DOT4_NL_FN(argmax)(const Q4_0BlockX8 * matrix, const Q8_0BlockX1 * vector,
    const int * counts, float penalty, std::size_t offset, std::size_t rows, std::size_t blocks) noexcept {
  return argmax_impl<true>(matrix, vector, counts, penalty, offset, rows, blocks);
}
#if !DOT4_AVX2
namespace {
template <std::size_t Token, typename Block>
DOT4_INLINE void q8_accumulate(const __m256i (&w)[8], __m256 scales, const Block * vectors,
                               std::size_t blocks, std::size_t block, __m256 & accumulator) noexcept {
  const auto & a = vectors[(Token / 4) * blocks + block];
  const auto * qs = a.qs + (Token % 4) * 32;
  __m256i low = _mm256_setzero_si256(), high = _mm256_setzero_si256();
  low = DOT4_DPBUSD(low, w[0], broadcast4(qs + 0));
  high = DOT4_DPBUSD(high, w[1], broadcast4(qs + 4));
  low = DOT4_DPBUSD(low, w[2], broadcast4(qs + 8));
  high = DOT4_DPBUSD(high, w[3], broadcast4(qs + 12));
  low = DOT4_DPBUSD(low, w[4], broadcast4(qs + 16));
  high = DOT4_DPBUSD(high, w[5], broadcast4(qs + 20));
  low = DOT4_DPBUSD(low, w[6], broadcast4(qs + 24));
  high = DOT4_DPBUSD(high, w[7], broadcast4(qs + 28));
  __m256i dot = _mm256_sub_epi32(_mm256_add_epi32(low, high),
    _mm256_set1_epi32(128 * static_cast<int>(a.sums[Token % 4])));
  const __m256 scale = _mm256_mul_ps(scales, _mm256_set1_ps(a.scales[Token % 4]));
  accumulator = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scale, accumulator);
}

template <typename Block, std::size_t... Token>
DOT4_INLINE void q8_tile(const Q8_0WeightX8 * matrix, const Block * vectors, float * output,
                         std::size_t blocks, std::size_t stride, std::index_sequence<Token...>) noexcept {
  __m256 accumulators[sizeof...(Token)] = {((void)Token, _mm256_setzero_ps())...};
  for (std::size_t block = 0; block < blocks; ++block) {
    __m256i w[8];
    for (int part = 0; part < 8; ++part)
      w[part] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(matrix[block].qs + 32 * part));
    const __m256 scales = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(matrix[block].d)));
    (q8_accumulate<Token>(w, scales, vectors, blocks, block, accumulators[Token]), ...);
  }
  (_mm256_storeu_ps(output + Token * stride, accumulators[Token]), ...);
}
} // namespace
void DOT4_Q8_FN(matvec)(const Q8_0WeightX8 * matrix, const Q8_0BlockX1 * vector, float * output,
                        std::size_t rows, std::size_t blocks) noexcept {
  for (std::size_t r = 0; r < rows / 8; ++r)
    q8_tile(matrix + r * blocks, vector, output + r * 8, blocks, 8, std::make_index_sequence<1>{});
}
void DOT4_Q8_FN(matmul)(const Q8_0WeightX8 * matrix, const Q8_0BlockX4 * vectors, float * output,
                        std::size_t rows, std::size_t count, std::size_t blocks, std::size_t stride) noexcept {
  std::size_t token = 0;
#if DOT4_WIDE
  for (; token + 16 <= count; token += 16) {
    for (std::size_t r = 0; r < rows / 8; ++r)
      q8_tile(matrix + r * blocks, vectors + (token / 4) * blocks, output + token * stride + r * 8,
              blocks, stride, std::make_index_sequence<16>{});
  }
#endif
  for (; token + 4 <= count; token += 4) {
    for (std::size_t r = 0; r < rows / 8; ++r)
      q8_tile(matrix + r * blocks, vectors + (token / 4) * blocks, output + token * stride + r * 8,
              blocks, stride, std::make_index_sequence<4>{});
  }
}
#endif
}
#undef DOT4_INLINE
