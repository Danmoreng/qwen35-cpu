#include "q4_h128_internal.h"
#include "f16c_compat.h"
#include <immintrin.h>

namespace qwen35x::cpu::detail {
namespace {

inline __m512 exp_f32_avx512(__m512 value) noexcept {
  value = _mm512_min_ps(value, _mm512_set1_ps(88.3762626647949F));
  value = _mm512_max_ps(value, _mm512_set1_ps(-88.3762626647949F));
  __m512 exponent = _mm512_fmadd_ps(
    value, _mm512_set1_ps(1.44269504088896341F), _mm512_set1_ps(0.5F));
  exponent = _mm512_floor_ps(exponent);
  value = _mm512_fnmadd_ps(exponent, _mm512_set1_ps(0.693359375F), value);
  value = _mm512_fnmadd_ps(exponent, _mm512_set1_ps(-2.12194440e-4F), value);
  const __m512 squared = _mm512_mul_ps(value, value);
  __m512 polynomial = _mm512_set1_ps(1.9875691500e-4F);
  polynomial = _mm512_fmadd_ps(polynomial, value, _mm512_set1_ps(1.3981999507e-3F));
  polynomial = _mm512_fmadd_ps(polynomial, value, _mm512_set1_ps(8.3334519073e-3F));
  polynomial = _mm512_fmadd_ps(polynomial, value, _mm512_set1_ps(4.1665795894e-2F));
  polynomial = _mm512_fmadd_ps(polynomial, value, _mm512_set1_ps(1.6666665459e-1F));
  polynomial = _mm512_fmadd_ps(polynomial, value, _mm512_set1_ps(5.0000001201e-1F));
  polynomial = _mm512_fmadd_ps(polynomial, squared, value);
  polynomial = _mm512_add_ps(polynomial, _mm512_set1_ps(1.0F));
  __m512i integer_exponent = _mm512_cvttps_epi32(exponent);
  integer_exponent = _mm512_add_epi32(integer_exponent, _mm512_set1_epi32(127));
  integer_exponent = _mm512_slli_epi32(integer_exponent, 23);
  return _mm512_mul_ps(polynomial, _mm512_castsi512_ps(integer_exponent));
}

inline __m512 silu_mul_16(const float * gate, const float * up) noexcept {
  const __m512 one = _mm512_set1_ps(1.0F);
  const __m512 value = _mm512_loadu_ps(gate);
  const __m512 sigmoid = _mm512_div_ps(
    one, _mm512_add_ps(one, exp_f32_avx512(_mm512_sub_ps(_mm512_setzero_ps(), value))));
  return _mm512_mul_ps(_mm512_mul_ps(value, sigmoid), _mm512_loadu_ps(up));
}

inline __m512 signed_h16_vec(const __m512 raw, const __mmask16 signs) noexcept {
  const __m512i bits = _mm512_castps_si512(raw);
  __m512 v = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
    bits, signs, bits, _mm512_set1_epi32(static_cast<int>(0x80000000U))));
  __m512 shuffled = _mm512_permute_ps(v, 0xb1);
  __m512 sums = _mm512_add_ps(v, shuffled);
  __m512 differences = _mm512_sub_ps(v, shuffled);
  v = _mm512_mask_blend_ps(0xaaaa, sums, _mm512_permute_ps(differences, 0xb1));
  shuffled = _mm512_permute_ps(v, 0x4e);
  sums = _mm512_add_ps(v, shuffled);
  differences = _mm512_sub_ps(v, shuffled);
  v = _mm512_mask_blend_ps(0xcccc, sums, _mm512_permute_ps(differences, 0x4e));
  shuffled = _mm512_shuffle_f32x4(v, v, 0xb1);
  sums = _mm512_add_ps(v, shuffled);
  differences = _mm512_sub_ps(v, shuffled);
  v = _mm512_mask_blend_ps(0xf0f0, sums, _mm512_shuffle_f32x4(differences, differences, 0xb1));
  shuffled = _mm512_shuffle_f32x4(v, v, 0x4e);
  sums = _mm512_add_ps(v, shuffled);
  differences = _mm512_sub_ps(v, shuffled);
  return _mm512_mask_blend_ps(0xff00, sums, _mm512_shuffle_f32x4(differences, differences, 0x4e));
}

inline __m512 signed_h16(const float * input, const __mmask16 signs) noexcept {
  return signed_h16_vec(_mm512_loadu_ps(input), signs);
}

template <typename Block>
inline void quantize_32_registers(const __m512 low, const __m512 high,
                                  Block & output, const std::size_t token) noexcept {
  const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
  const __m512 abs_max = _mm512_max_ps(
    _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(low), abs_mask)),
    _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(high), abs_mask)));
  const float max_scalar = _mm512_reduce_max_ps(abs_max);
  const float scale = max_scalar / 127.0F;
  const float inverse_scalar = scale == 0.0F ? 0.0F : 1.0F / scale;
  output.scales[token] = f16c_half_to_float(f16c_float_to_half(scale)) * q4_h128_inverse_sqrt_size;

  const __m512 inverse = _mm512_set1_ps(inverse_scalar);
  const __m512i sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000U));
  const __m512i half_bits = _mm512_castps_si512(_mm512_set1_ps(0.5F));
  const __m512i lo_bound = _mm512_set1_epi32(-127);
  const __m512i hi_bound = _mm512_set1_epi32(127);
  auto quantize_16 = [&](const __m512 values) {
    const __m512 scaled = _mm512_mul_ps(values, inverse);
    const __m512i sign = _mm512_and_si512(_mm512_castps_si512(scaled), sign_mask);
    const __m512 biased = _mm512_add_ps(scaled, _mm512_castsi512_ps(_mm512_or_si512(sign, half_bits)));
    const __m512i rounded = _mm512_cvttps_epi32(biased);
    return _mm512_min_epi32(_mm512_max_epi32(rounded, lo_bound), hi_bound);
  };
  const __m512i q0 = quantize_16(low);
  const __m512i q1 = quantize_16(high);
  output.sums[token] = static_cast<std::int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1)));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(output.qs + token * 32), _mm512_cvtsepi32_epi8(q0));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(output.qs + token * 32 + 16), _mm512_cvtsepi32_epi8(q1));
}

template <bool FuseSilu, typename Block>
inline void transform_and_quantize_128(
    const float * input, const float * up, Block * output,
    const std::size_t token, const std::uint64_t s0, const std::uint64_t s1) noexcept {
  auto load_h16 = [&](std::size_t offset, __mmask16 mask) {
    if constexpr (FuseSilu)
      return signed_h16_vec(silu_mul_16(input + offset, up + offset), mask);
    else
      return signed_h16(input + offset, mask);
  };
  __m512 v0 = load_h16(0, static_cast<__mmask16>(s0 >> 0));
  __m512 v1 = load_h16(16, static_cast<__mmask16>(s0 >> 16));
  __m512 v2 = load_h16(32, static_cast<__mmask16>(s0 >> 32));
  __m512 v3 = load_h16(48, static_cast<__mmask16>(s0 >> 48));
  __m512 v4 = load_h16(64, static_cast<__mmask16>(s1 >> 0));
  __m512 v5 = load_h16(80, static_cast<__mmask16>(s1 >> 16));
  __m512 v6 = load_h16(96, static_cast<__mmask16>(s1 >> 32));
  __m512 v7 = load_h16(112, static_cast<__mmask16>(s1 >> 48));
  { const __m512 a = v0; v0 = _mm512_add_ps(a, v1); v1 = _mm512_sub_ps(a, v1); }
  { const __m512 a = v2; v2 = _mm512_add_ps(a, v3); v3 = _mm512_sub_ps(a, v3); }
  { const __m512 a = v4; v4 = _mm512_add_ps(a, v5); v5 = _mm512_sub_ps(a, v5); }
  { const __m512 a = v6; v6 = _mm512_add_ps(a, v7); v7 = _mm512_sub_ps(a, v7); }
  { const __m512 a = v0; v0 = _mm512_add_ps(a, v2); v2 = _mm512_sub_ps(a, v2); }
  { const __m512 a = v1; v1 = _mm512_add_ps(a, v3); v3 = _mm512_sub_ps(a, v3); }
  { const __m512 a = v4; v4 = _mm512_add_ps(a, v6); v6 = _mm512_sub_ps(a, v6); }
  { const __m512 a = v5; v5 = _mm512_add_ps(a, v7); v7 = _mm512_sub_ps(a, v7); }
  { const __m512 a = v0; v0 = _mm512_add_ps(a, v4); v4 = _mm512_sub_ps(a, v4); }
  { const __m512 a = v1; v1 = _mm512_add_ps(a, v5); v5 = _mm512_sub_ps(a, v5); }
  { const __m512 a = v2; v2 = _mm512_add_ps(a, v6); v6 = _mm512_sub_ps(a, v6); }
  { const __m512 a = v3; v3 = _mm512_add_ps(a, v7); v7 = _mm512_sub_ps(a, v7); }
  quantize_32_registers(v0, v1, output[0], token);
  quantize_32_registers(v2, v3, output[1], token);
  quantize_32_registers(v4, v5, output[2], token);
  quantize_32_registers(v6, v7, output[3], token);
}

template <bool FuseSilu>
void prepare_activations_4_loop(
    const float * input, Q8_0BlockX4 * output, const std::size_t vector_count,
    const std::size_t column_count, const std::uint64_t sign_seed,
    const Q4H128SignBlock * signs) noexcept {
  const std::size_t blocks_per_vector = column_count / q8_0_values_per_block;
  const std::size_t transform_blocks = column_count / q4_h128_transform_size;
  const std::size_t vector_tiles = vector_count / q8_0_packed_vectors;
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
          transform_and_quantize_128<true>(gate, gate + column_count, block_out, token, s0, s1);
        } else {
          const float * src = input + vector * column_count + col_offset;
          transform_and_quantize_128<false>(src, nullptr, block_out, token, s0, s1);
        }
      }
    }
  }
}

} // namespace

// Eight live ZMM vectors keep the outer three butterfly stages in registers.
// Each element follows the same add/subtract order as the scalar/AVX2 kernel.
void q4_h128_transform_block_avx512_signed(
  const float * input, float * output, const std::uint64_t * signs) noexcept {
  __m512 v0 = signed_h16(input + 0, static_cast<__mmask16>(signs[0] >> 0));
  __m512 v1 = signed_h16(input + 16, static_cast<__mmask16>(signs[0] >> 16));
  __m512 v2 = signed_h16(input + 32, static_cast<__mmask16>(signs[0] >> 32));
  __m512 v3 = signed_h16(input + 48, static_cast<__mmask16>(signs[0] >> 48));
  __m512 v4 = signed_h16(input + 64, static_cast<__mmask16>(signs[1] >> 0));
  __m512 v5 = signed_h16(input + 80, static_cast<__mmask16>(signs[1] >> 16));
  __m512 v6 = signed_h16(input + 96, static_cast<__mmask16>(signs[1] >> 32));
  __m512 v7 = signed_h16(input + 112, static_cast<__mmask16>(signs[1] >> 48));
  { const __m512 a = v0; v0 = _mm512_add_ps(a, v1); v1 = _mm512_sub_ps(a, v1); }
  { const __m512 a = v2; v2 = _mm512_add_ps(a, v3); v3 = _mm512_sub_ps(a, v3); }
  { const __m512 a = v4; v4 = _mm512_add_ps(a, v5); v5 = _mm512_sub_ps(a, v5); }
  { const __m512 a = v6; v6 = _mm512_add_ps(a, v7); v7 = _mm512_sub_ps(a, v7); }
  { const __m512 a = v0; v0 = _mm512_add_ps(a, v2); v2 = _mm512_sub_ps(a, v2); }
  { const __m512 a = v1; v1 = _mm512_add_ps(a, v3); v3 = _mm512_sub_ps(a, v3); }
  { const __m512 a = v4; v4 = _mm512_add_ps(a, v6); v6 = _mm512_sub_ps(a, v6); }
  { const __m512 a = v5; v5 = _mm512_add_ps(a, v7); v7 = _mm512_sub_ps(a, v7); }
  { const __m512 a = v0; v0 = _mm512_add_ps(a, v4); v4 = _mm512_sub_ps(a, v4); }
  { const __m512 a = v1; v1 = _mm512_add_ps(a, v5); v5 = _mm512_sub_ps(a, v5); }
  { const __m512 a = v2; v2 = _mm512_add_ps(a, v6); v6 = _mm512_sub_ps(a, v6); }
  { const __m512 a = v3; v3 = _mm512_add_ps(a, v7); v7 = _mm512_sub_ps(a, v7); }
  _mm512_storeu_ps(output + 0, v0);
  _mm512_storeu_ps(output + 16, v1);
  _mm512_storeu_ps(output + 32, v2);
  _mm512_storeu_ps(output + 48, v3);
  _mm512_storeu_ps(output + 64, v4);
  _mm512_storeu_ps(output + 80, v5);
  _mm512_storeu_ps(output + 96, v6);
  _mm512_storeu_ps(output + 112, v7);
}

void q4_h128_prepare_activation_1_avx512(
    const float * input, Q8_0BlockX1 * output, const std::size_t column_count,
    const std::uint64_t sign_seed, const Q4H128SignBlock * signs) noexcept {
  const std::size_t blocks = column_count / q4_h128_transform_size;
  for (std::size_t block = 0; block < blocks; ++block) {
    const std::uint64_t s0 = signs ? signs[block].words[0] : q4_h128_sign_word(block, 0, sign_seed);
    const std::uint64_t s1 = signs ? signs[block].words[1] : q4_h128_sign_word(block, 1, sign_seed);
    transform_and_quantize_128<false>(
      input + block * q4_h128_transform_size, nullptr,
      output + block * q4_h128_q4_blocks_per_transform, 0, s0, s1);
  }
}

void q4_h128_prepare_activations_4_avx512(
    const float * input, Q8_0BlockX4 * output, const std::size_t vector_count,
    const std::size_t column_count, const std::uint64_t sign_seed,
    const Q4H128SignBlock * signs, const bool fuse_silu) noexcept {
  if (fuse_silu) {
    prepare_activations_4_loop<true>(input, output, vector_count, column_count, sign_seed, signs);
  } else {
    prepare_activations_4_loop<false>(input, output, vector_count, column_count, sign_seed, signs);
  }
}

} // namespace qwen35x::cpu::detail
