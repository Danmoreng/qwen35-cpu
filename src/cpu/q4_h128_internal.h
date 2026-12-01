#pragma once

#include "qwen35x/cpu/q4_h128.h"

#include <cstddef>
#include <cstdint>

#ifndef QWEN35X_Q8_0_HAS_AVX2_TU
#define QWEN35X_Q8_0_HAS_AVX2_TU 0
#endif

#ifndef QWEN35X_Q8_0_HAS_AVX512_TU
#define QWEN35X_Q8_0_HAS_AVX512_TU 0
#endif

namespace qwen35x::cpu::detail {
#if QWEN35X_HAS_WASM_SIMD_TU
void q4_h128_transform_block_wasm_signed(const float *, float *, const std::uint64_t *) noexcept;
#endif

[[nodiscard]] std::uint64_t q4_h128_sign_word(
  std::size_t transform_block_index,
  std::size_t word_index,
  std::uint64_t sign_seed) noexcept;

void q4_h128_transform_block_scalar(
  const float * input,
  float * output,
  std::size_t transform_block_index,
  std::uint64_t sign_seed) noexcept;

void q4_h128_transform_block_scalar_unscaled(
  const float * input,
  float * output,
  std::size_t transform_block_index,
  std::uint64_t sign_seed) noexcept;

#if QWEN35X_Q8_0_HAS_AVX2_TU
void q4_h128_transform_block_avx2_signed(
  const float * input, float * output, const std::uint64_t * sign_words) noexcept;
void q4_h128_transform_block_avx2(
  const float * input,
  float * output,
  std::size_t transform_block_index,
  std::uint64_t sign_seed) noexcept;
void q4_h128_transform_block_avx2_unscaled(
  const float * input,
  float * output,
  std::size_t transform_block_index,
  std::uint64_t sign_seed) noexcept;
void q4_h128_prepare_activation_1_avx2(
  const float * input, Q8_0BlockX1 * output, std::size_t column_count,
  std::uint64_t sign_seed, const Q4H128SignBlock * signs) noexcept;
void q4_h128_prepare_activations_4_avx2(
  const float * input, Q8_0BlockX4 * output, std::size_t vector_count,
  std::size_t column_count, std::uint64_t sign_seed, const Q4H128SignBlock * signs,
  bool fuse_silu) noexcept;
#endif

#if QWEN35X_Q8_0_HAS_AVX512_TU
void q4_h128_transform_block_avx512_signed(
  const float * input, float * output, const std::uint64_t * sign_words) noexcept;
void q4_h128_prepare_activation_1_avx512(
  const float * input, Q8_0BlockX1 * output, std::size_t column_count,
  std::uint64_t sign_seed, const Q4H128SignBlock * signs) noexcept;
void q4_h128_prepare_activations_4_avx512(
  const float * input, Q8_0BlockX4 * output, std::size_t vector_count,
  std::size_t column_count, std::uint64_t sign_seed, const Q4H128SignBlock * signs,
  bool fuse_silu) noexcept;
#endif

} // namespace qwen35x::cpu::detail
