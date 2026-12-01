#include "q4_h128_internal.h"
#include "f16c_compat.h"
#include "qwen35x/cpu/q4_h128.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace qwen35x::cpu::detail {
namespace {

inline __m256 exp_f32_avx2(__m256 value) noexcept {
  value = _mm256_min_ps(value, _mm256_set1_ps(88.3762626647949F));
  value = _mm256_max_ps(value, _mm256_set1_ps(-88.3762626647949F));
  __m256 exponent = _mm256_fmadd_ps(
    value, _mm256_set1_ps(1.44269504088896341F), _mm256_set1_ps(0.5F));
  exponent = _mm256_floor_ps(exponent);
  value = _mm256_fnmadd_ps(exponent, _mm256_set1_ps(0.693359375F), value);
  value = _mm256_fnmadd_ps(exponent, _mm256_set1_ps(-2.12194440e-4F), value);
  const __m256 squared = _mm256_mul_ps(value, value);
  __m256 polynomial = _mm256_set1_ps(1.9875691500e-4F);
  polynomial = _mm256_fmadd_ps(polynomial, value, _mm256_set1_ps(1.3981999507e-3F));
  polynomial = _mm256_fmadd_ps(polynomial, value, _mm256_set1_ps(8.3334519073e-3F));
  polynomial = _mm256_fmadd_ps(polynomial, value, _mm256_set1_ps(4.1665795894e-2F));
  polynomial = _mm256_fmadd_ps(polynomial, value, _mm256_set1_ps(1.6666665459e-1F));
  polynomial = _mm256_fmadd_ps(polynomial, value, _mm256_set1_ps(5.0000001201e-1F));
  polynomial = _mm256_fmadd_ps(polynomial, squared, value);
  polynomial = _mm256_add_ps(polynomial, _mm256_set1_ps(1.0F));
  __m256i integer_exponent = _mm256_cvttps_epi32(exponent);
  integer_exponent = _mm256_add_epi32(integer_exponent, _mm256_set1_epi32(127));
  integer_exponent = _mm256_slli_epi32(integer_exponent, 23);
  return _mm256_mul_ps(polynomial, _mm256_castsi256_ps(integer_exponent));
}

// Separate SiLU-mul pass over 128 floats into a 512-byte L1 buffer avoids
// spilling YMM registers inside the 4-vector H32 butterfly on 16-YMM AVX2.
inline void silu_mul_128_avx2(const float * gate, const float * up, float * output) noexcept {
  const __m256 one = _mm256_set1_ps(1.0F);
  const __m256 zero = _mm256_setzero_ps();
  for (std::size_t index = 0; index < q4_h128_transform_size; index += 8) {
    const __m256 value = _mm256_loadu_ps(gate + index);
    const __m256 sigmoid = _mm256_div_ps(
      one, _mm256_add_ps(one, exp_f32_avx2(_mm256_sub_ps(zero, value))));
    _mm256_store_ps(
      output + index,
      _mm256_mul_ps(_mm256_mul_ps(value, sigmoid), _mm256_loadu_ps(up + index)));
  }
}

inline __m256 signed_h8_vec(
  const __m256 raw, const std::uint32_t sign_byte,
  const __m256i left_shifts, const __m256i sign_bit_mask) noexcept {
  const __m256i sign_mask = _mm256_and_si256(
    _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(sign_byte)), left_shifts),
    sign_bit_mask);
  __m256 values = _mm256_xor_ps(raw, _mm256_castsi256_ps(sign_mask));

  __m256 shuffled = _mm256_permute_ps(values, 0xb1);
  __m256 sums = _mm256_add_ps(values, shuffled);
  __m256 differences = _mm256_sub_ps(values, shuffled);
  values = _mm256_blend_ps(sums, _mm256_permute_ps(differences, 0xb1), 0xaa);

  shuffled = _mm256_permute_ps(values, 0x4e);
  sums = _mm256_add_ps(values, shuffled);
  differences = _mm256_sub_ps(values, shuffled);
  values = _mm256_blend_ps(sums, _mm256_permute_ps(differences, 0x4e), 0xcc);

  shuffled = _mm256_permute2f128_ps(values, values, 0x01);
  sums = _mm256_add_ps(values, shuffled);
  differences = _mm256_sub_ps(values, shuffled);
  return _mm256_blend_ps(sums, _mm256_permute2f128_ps(differences, differences, 0x01), 0xf0);
}

inline void h32_quarter(
  const float * input, float * mid, const std::uint32_t sign32,
  const __m256i left_shifts, const __m256i sign_bit_mask) noexcept {
  const __m256 v0 = signed_h8_vec(_mm256_loadu_ps(input + 0),  sign32,        left_shifts, sign_bit_mask);
  const __m256 v1 = signed_h8_vec(_mm256_loadu_ps(input + 8),  sign32 >> 8U,  left_shifts, sign_bit_mask);
  const __m256 v2 = signed_h8_vec(_mm256_loadu_ps(input + 16), sign32 >> 16U, left_shifts, sign_bit_mask);
  const __m256 v3 = signed_h8_vec(_mm256_loadu_ps(input + 24), sign32 >> 24U, left_shifts, sign_bit_mask);
  // Stage 4 (stride 8)
  const __m256 a0 = _mm256_add_ps(v0, v1), a1 = _mm256_sub_ps(v0, v1);
  const __m256 a2 = _mm256_add_ps(v2, v3), a3 = _mm256_sub_ps(v2, v3);
  // Stage 5 (stride 16)
  _mm256_store_ps(mid + 0,  _mm256_add_ps(a0, a2));
  _mm256_store_ps(mid + 8,  _mm256_add_ps(a1, a3));
  _mm256_store_ps(mid + 16, _mm256_sub_ps(a0, a2));
  _mm256_store_ps(mid + 24, _mm256_sub_ps(a1, a3));
}

inline std::int32_t horizontal_sum_i32(const __m256i value) noexcept {
  const __m128i low = _mm256_castsi256_si128(value);
  const __m128i high = _mm256_extracti128_si256(value, 1);
  __m128i sum = _mm_add_epi32(low, high);
  sum = _mm_hadd_epi32(sum, sum);
  sum = _mm_hadd_epi32(sum, sum);
  return _mm_cvtsi128_si32(sum);
}

inline float horizontal_max_f32(const __m256 value) noexcept {
  __m128 max4 = _mm_max_ps(
    _mm256_castps256_ps128(value),
    _mm256_extractf128_ps(value, 1));
  max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
  max4 = _mm_max_ss(max4, _mm_shuffle_ps(max4, max4, 1));
  return _mm_cvtss_f32(max4);
}

template <typename Block>
inline void quantize_32_with_max(
  const float * values, const __m256 abs_max_vec,
  Block & output, const std::size_t token,
  const __m256i pack_order) noexcept {
  const float max_scalar = horizontal_max_f32(abs_max_vec);
  const float scale = max_scalar / 127.0F;
  const float inverse_scalar = scale == 0.0F ? 0.0F : 1.0F / scale;
  output.scales[token] =
    f16c_half_to_float(f16c_float_to_half(scale)) * q4_h128_inverse_sqrt_size;

  const __m256 inverse = _mm256_set1_ps(inverse_scalar);
  const __m256 sign_bit = _mm256_set1_ps(-0.0F);
  const __m256 half = _mm256_set1_ps(0.5F);
  const __m256i minimum = _mm256_set1_epi32(-127);
  const __m256i maximum = _mm256_set1_epi32(127);

  auto quant8 = [&](const float * ptr) {
    const __m256 scaled = _mm256_mul_ps(_mm256_load_ps(ptr), inverse);
    const __m256 sign = _mm256_and_ps(scaled, sign_bit);
    const __m256i rounded = _mm256_cvttps_epi32(_mm256_add_ps(scaled, _mm256_or_ps(half, sign)));
    return _mm256_min_epi32(_mm256_max_epi32(rounded, minimum), maximum);
  };
  __m256i i0 = quant8(values + 0);
  __m256i i1 = quant8(values + 8);
  __m256i i2 = quant8(values + 16);
  __m256i i3 = quant8(values + 24);
  output.sums[token] = static_cast<std::int16_t>(horizontal_sum_i32(
    _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3))));
  i0 = _mm256_packs_epi32(i0, i1);
  i2 = _mm256_packs_epi32(i2, i3);
  const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i0, i2), pack_order);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(output.qs + token * 32), packed);
}

template <typename Block>
inline void transform_and_quantize_128_avx2(
  const float * input, Block * output,
  const std::size_t token, const std::uint64_t s0, const std::uint64_t s1) noexcept {
  alignas(32) float mid[q4_h128_transform_size];
  alignas(32) float out[q4_h128_transform_size];
  const __m256i left_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  const __m256i sign_bit_mask = _mm256_set1_epi32(static_cast<int>(0x80000000U));

  h32_quarter(input + 0,  mid + 0,  static_cast<std::uint32_t>(s0),        left_shifts, sign_bit_mask);
  h32_quarter(input + 32, mid + 32, static_cast<std::uint32_t>(s0 >> 32U), left_shifts, sign_bit_mask);
  h32_quarter(input + 64, mid + 64, static_cast<std::uint32_t>(s1),        left_shifts, sign_bit_mask);
  h32_quarter(input + 96, mid + 96, static_cast<std::uint32_t>(s1 >> 32U), left_shifts, sign_bit_mask);

  const __m256 sign_bit = _mm256_set1_ps(-0.0F);
  __m256 max0 = _mm256_setzero_ps(), max1 = _mm256_setzero_ps();
  __m256 max2 = _mm256_setzero_ps(), max3 = _mm256_setzero_ps();
  for (std::size_t j = 0; j < 32; j += 8) {
    const __m256 a = _mm256_load_ps(mid + 0 + j);
    const __m256 b = _mm256_load_ps(mid + 32 + j);
    const __m256 c = _mm256_load_ps(mid + 64 + j);
    const __m256 d = _mm256_load_ps(mid + 96 + j);
    const __m256 t0 = _mm256_add_ps(a, b);
    const __m256 t1 = _mm256_sub_ps(a, b);
    const __m256 t2 = _mm256_add_ps(c, d);
    const __m256 t3 = _mm256_sub_ps(c, d);
    const __m256 o0 = _mm256_add_ps(t0, t2);
    const __m256 o1 = _mm256_add_ps(t1, t3);
    const __m256 o2 = _mm256_sub_ps(t0, t2);
    const __m256 o3 = _mm256_sub_ps(t1, t3);
    _mm256_store_ps(out + 0 + j, o0);
    _mm256_store_ps(out + 32 + j, o1);
    _mm256_store_ps(out + 64 + j, o2);
    _mm256_store_ps(out + 96 + j, o3);
    if (j == 0) {
      max0 = _mm256_andnot_ps(sign_bit, o0);
      max1 = _mm256_andnot_ps(sign_bit, o1);
      max2 = _mm256_andnot_ps(sign_bit, o2);
      max3 = _mm256_andnot_ps(sign_bit, o3);
    } else {
      max0 = _mm256_max_ps(max0, _mm256_andnot_ps(sign_bit, o0));
      max1 = _mm256_max_ps(max1, _mm256_andnot_ps(sign_bit, o1));
      max2 = _mm256_max_ps(max2, _mm256_andnot_ps(sign_bit, o2));
      max3 = _mm256_max_ps(max3, _mm256_andnot_ps(sign_bit, o3));
    }
  }
  const __m256i pack_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  quantize_32_with_max(out + 0,  max0, output[0], token, pack_order);
  quantize_32_with_max(out + 32, max1, output[1], token, pack_order);
  quantize_32_with_max(out + 64, max2, output[2], token, pack_order);
  quantize_32_with_max(out + 96, max3, output[3], token, pack_order);
}

template <bool FuseSilu>
void prepare_activations_4_loop_avx2(
  const float * input, Q8_0BlockX4 * output, const std::size_t vector_count,
  const std::size_t column_count, const std::uint64_t sign_seed,
  const Q4H128SignBlock * signs) noexcept {
  const std::size_t blocks_per_vector = column_count / q8_0_values_per_block;
  const std::size_t transform_blocks = column_count / q4_h128_transform_size;
  const std::size_t vector_tiles = vector_count / q8_0_packed_vectors;
  alignas(32) float hidden[FuseSilu ? q4_h128_transform_size : 1];
  for (std::size_t vector_tile = 0; vector_tile < vector_tiles; ++vector_tile) {
    Q8_0BlockX4 * const tile_out = output + vector_tile * blocks_per_vector;
    for (std::size_t transform_block = 0; transform_block < transform_blocks; ++transform_block) {
      const std::uint64_t s0 = signs ? signs[transform_block].words[0]
                                     : q4_h128_sign_word(transform_block, 0, sign_seed);
      const std::uint64_t s1 = signs ? signs[transform_block].words[1]
                                     : q4_h128_sign_word(transform_block, 1, sign_seed);
      Q8_0BlockX4 * const block_out = tile_out + transform_block * q4_h128_q4_blocks_per_transform;
      const std::size_t col_offset = transform_block * q4_h128_transform_size;
      for (std::size_t token = 0; token < q8_0_packed_vectors; ++token) {
        const std::size_t vector = vector_tile * q8_0_packed_vectors + token;
        if constexpr (FuseSilu) {
          const float * gate = input + vector * 2 * column_count + col_offset;
          silu_mul_128_avx2(gate, gate + column_count, hidden);
          transform_and_quantize_128_avx2(hidden, block_out, token, s0, s1);
        } else {
          const float * src = input + vector * column_count + col_offset;
          transform_and_quantize_128_avx2(src, block_out, token, s0, s1);
        }
      }
    }
  }
}

} // namespace

void q4_h128_transform_block_avx2_unscaled(
  const float * input,
  float * output,
  const std::size_t transform_block_index,
  const std::uint64_t sign_seed) noexcept {
  const std::uint64_t sign_words[2] = {
    q4_h128_sign_word(transform_block_index, 0, sign_seed),
    q4_h128_sign_word(transform_block_index, 1, sign_seed),
  };
  q4_h128_transform_block_avx2_signed(input, output, sign_words);
}

void q4_h128_transform_block_avx2_signed(
  const float * input, float * output, const std::uint64_t * sign_words) noexcept {
  alignas(32) float mid[q4_h128_transform_size];
  const __m256i left_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  const __m256i sign_bit_mask = _mm256_set1_epi32(static_cast<int>(0x80000000U));
  const std::uint64_t s0 = sign_words[0];
  const std::uint64_t s1 = sign_words[1];

  h32_quarter(input + 0,  mid + 0,  static_cast<std::uint32_t>(s0),        left_shifts, sign_bit_mask);
  h32_quarter(input + 32, mid + 32, static_cast<std::uint32_t>(s0 >> 32U), left_shifts, sign_bit_mask);
  h32_quarter(input + 64, mid + 64, static_cast<std::uint32_t>(s1),        left_shifts, sign_bit_mask);
  h32_quarter(input + 96, mid + 96, static_cast<std::uint32_t>(s1 >> 32U), left_shifts, sign_bit_mask);

  for (std::size_t j = 0; j < 32; j += 8) {
    const __m256 a = _mm256_load_ps(mid + 0 + j);
    const __m256 b = _mm256_load_ps(mid + 32 + j);
    const __m256 c = _mm256_load_ps(mid + 64 + j);
    const __m256 d = _mm256_load_ps(mid + 96 + j);
    const __m256 t0 = _mm256_add_ps(a, b);
    const __m256 t1 = _mm256_sub_ps(a, b);
    const __m256 t2 = _mm256_add_ps(c, d);
    const __m256 t3 = _mm256_sub_ps(c, d);
    _mm256_storeu_ps(output + 0 + j, _mm256_add_ps(t0, t2));
    _mm256_storeu_ps(output + 32 + j, _mm256_add_ps(t1, t3));
    _mm256_storeu_ps(output + 64 + j, _mm256_sub_ps(t0, t2));
    _mm256_storeu_ps(output + 96 + j, _mm256_sub_ps(t1, t3));
  }
}

void q4_h128_transform_block_avx2(
  const float * input,
  float * output,
  const std::size_t transform_block_index,
  const std::uint64_t sign_seed) noexcept {
  q4_h128_transform_block_avx2_unscaled(
    input, output, transform_block_index, sign_seed);
  const __m256 scale = _mm256_set1_ps(q4_h128_inverse_sqrt_size);
  for (std::size_t index = 0; index < q4_h128_transform_size; index += 8) {
    _mm256_storeu_ps(
      output + index,
      _mm256_mul_ps(_mm256_loadu_ps(output + index), scale));
  }
}

void q4_h128_prepare_activation_1_avx2(
  const float * input, Q8_0BlockX1 * output, const std::size_t column_count,
  const std::uint64_t sign_seed, const Q4H128SignBlock * signs) noexcept {
  const std::size_t blocks = column_count / q4_h128_transform_size;
  for (std::size_t block = 0; block < blocks; ++block) {
    const std::uint64_t s0 = signs ? signs[block].words[0]
                                   : q4_h128_sign_word(block, 0, sign_seed);
    const std::uint64_t s1 = signs ? signs[block].words[1]
                                   : q4_h128_sign_word(block, 1, sign_seed);
    transform_and_quantize_128_avx2(
      input + block * q4_h128_transform_size,
      output + block * q4_h128_q4_blocks_per_transform, 0, s0, s1);
  }
}

void q4_h128_prepare_activations_4_avx2(
  const float * input, Q8_0BlockX4 * output, const std::size_t vector_count,
  const std::size_t column_count, const std::uint64_t sign_seed,
  const Q4H128SignBlock * signs, const bool fuse_silu) noexcept {
  if (fuse_silu) {
    prepare_activations_4_loop_avx2<true>(input, output, vector_count, column_count, sign_seed, signs);
  } else {
    prepare_activations_4_loop_avx2<false>(input, output, vector_count, column_count, sign_seed, signs);
  }
}

} // namespace qwen35x::cpu::detail
