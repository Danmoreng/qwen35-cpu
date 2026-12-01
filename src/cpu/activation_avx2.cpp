#include "qwen35x/cpu/activation.h"

#include <immintrin.h>

#include <cmath>
#include <cstddef>

namespace qwen35x::cpu::detail {

namespace {

[[nodiscard]] float horizontal_sum_f32(const __m256 value) noexcept {
  const __m128 low = _mm256_castps256_ps128(value);
  const __m128 high = _mm256_extractf128_ps(value, 1);
  __m128 sum = _mm_add_ps(low, high);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

[[nodiscard]] __m256 exp_f32_avx2(__m256 value) noexcept {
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

} // namespace

void add_f32_avx2(
  const float * lhs,
  const float * rhs,
  float * output,
  const std::size_t count) noexcept {
  std::size_t index = 0;
  for (; index + 32 <= count; index += 32) {
    _mm256_storeu_ps(output + index, _mm256_add_ps(
      _mm256_loadu_ps(lhs + index), _mm256_loadu_ps(rhs + index)));
    _mm256_storeu_ps(output + index + 8, _mm256_add_ps(
      _mm256_loadu_ps(lhs + index + 8), _mm256_loadu_ps(rhs + index + 8)));
    _mm256_storeu_ps(output + index + 16, _mm256_add_ps(
      _mm256_loadu_ps(lhs + index + 16), _mm256_loadu_ps(rhs + index + 16)));
    _mm256_storeu_ps(output + index + 24, _mm256_add_ps(
      _mm256_loadu_ps(lhs + index + 24), _mm256_loadu_ps(rhs + index + 24)));
  }
  for (; index + 8 <= count; index += 8) {
    _mm256_storeu_ps(output + index, _mm256_add_ps(
      _mm256_loadu_ps(lhs + index), _mm256_loadu_ps(rhs + index)));
  }
  for (; index < count; ++index) {
    output[index] = lhs[index] + rhs[index];
  }
}

void rope_f32_avx2(
  float * values,
  const std::size_t head_count,
  const std::size_t head_dim,
  const std::size_t rope_dim,
  const float * cosine,
  const float * sine) noexcept {
  const std::size_t half = rope_dim / 2;
  for (std::size_t head = 0; head < head_count; ++head) {
    float * first = values + head * head_dim;
    float * second = first + half;
    std::size_t index = 0;
    for (; index + 8 <= half; index += 8) {
      const __m256 x0 = _mm256_loadu_ps(first + index);
      const __m256 x1 = _mm256_loadu_ps(second + index);
      const __m256 c = _mm256_loadu_ps(cosine + index);
      const __m256 s = _mm256_loadu_ps(sine + index);
      _mm256_storeu_ps(
        first + index,
        _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
      _mm256_storeu_ps(
        second + index,
        _mm256_fmadd_ps(x1, c, _mm256_mul_ps(x0, s)));
    }
    for (; index < half; ++index) {
      const float x0 = first[index];
      const float x1 = second[index];
      first[index] = x0 * cosine[index] - x1 * sine[index];
      second[index] = x1 * cosine[index] + x0 * sine[index];
    }
  }
}

void causal_conv1d_silu_f32_avx2(
  float * state,
  std::size_t ring_index,
  const float * input,
  std::size_t input_stride,
  const float * kernel_major_weights,
  float * output,
  std::size_t batch_size,
  std::size_t channel_count,
  std::size_t kernel_size,
  std::size_t channel_begin,
  std::size_t channel_end) noexcept {
  if (batch_size == 0 || channel_begin >= channel_end) {
    return;
  }
  const std::size_t history = kernel_size - 1;
  const __m256 one = _mm256_set1_ps(1.0F);
  const __m256 zero = _mm256_setzero_ps();
  if (history == 3) {
    // Specialize the standard kernel_size=4 path: avoid per-channel integer
    // modulo and keep the 4 weights and 3 history states in YMM registers
    // across token tiles while staying cache-friendly on strided inputs.
    const float * const w0_base = kernel_major_weights + 0 * channel_count;
    const float * const w1_base = kernel_major_weights + 1 * channel_count;
    const float * const w2_base = kernel_major_weights + 2 * channel_count;
    const float * const w3_base = kernel_major_weights + 3 * channel_count;
    constexpr std::size_t token_tile = 16;
    for (std::size_t t0 = 0; t0 < batch_size; t0 += token_tile) {
      const std::size_t t_count = (batch_size - t0) < token_tile ? (batch_size - t0) : token_tile;
      const std::size_t s0 = ring_index;
      const std::size_t s1 = s0 + 1 == 3 ? 0 : s0 + 1;
      const std::size_t s2 = s1 + 1 == 3 ? 0 : s1 + 1;
      const std::size_t r_end = (s0 + t_count) % 3;
      const std::size_t e0 = r_end;
      const std::size_t e1 = e0 + 1 == 3 ? 0 : e0 + 1;
      const std::size_t e2 = e1 + 1 == 3 ? 0 : e1 + 1;
      float * const st0 = state + s0 * channel_count;
      float * const st1 = state + s1 * channel_count;
      float * const st2 = state + s2 * channel_count;
      float * const en0 = state + e0 * channel_count;
      float * const en1 = state + e1 * channel_count;
      float * const en2 = state + e2 * channel_count;

      std::size_t channel = channel_begin;
      for (; channel + 8 <= channel_end; channel += 8) {
        const __m256 w0 = _mm256_loadu_ps(w0_base + channel);
        const __m256 w1 = _mm256_loadu_ps(w1_base + channel);
        const __m256 w2 = _mm256_loadu_ps(w2_base + channel);
        const __m256 w3 = _mm256_loadu_ps(w3_base + channel);
        __m256 h0 = _mm256_loadu_ps(st0 + channel);
        __m256 h1 = _mm256_loadu_ps(st1 + channel);
        __m256 h2 = _mm256_loadu_ps(st2 + channel);
        const float * in_ptr = input + t0 * input_stride + channel;
        float * out_ptr = output + t0 * channel_count + channel;
        for (std::size_t t = 0; t < t_count; ++t) {
          const __m256 in = _mm256_loadu_ps(in_ptr);
          __m256 sum = _mm256_mul_ps(in, w3);
          sum = _mm256_fmadd_ps(h0, w0, sum);
          sum = _mm256_fmadd_ps(h1, w1, sum);
          sum = _mm256_fmadd_ps(h2, w2, sum);
          h0 = h1;
          h1 = h2;
          h2 = in;
          const __m256 sigmoid = _mm256_div_ps(
            one, _mm256_add_ps(one, exp_f32_avx2(_mm256_sub_ps(zero, sum))));
          _mm256_storeu_ps(out_ptr, _mm256_mul_ps(sum, sigmoid));
          in_ptr += input_stride;
          out_ptr += channel_count;
        }
        _mm256_storeu_ps(en0 + channel, h0);
        _mm256_storeu_ps(en1 + channel, h1);
        _mm256_storeu_ps(en2 + channel, h2);
      }
      for (; channel < channel_end; ++channel) {
        const float w0 = w0_base[channel];
        const float w1 = w1_base[channel];
        const float w2 = w2_base[channel];
        const float w3 = w3_base[channel];
        float h0 = st0[channel];
        float h1 = st1[channel];
        float h2 = st2[channel];
        for (std::size_t t = 0; t < t_count; ++t) {
          const float in = input[(t0 + t) * input_stride + channel];
          const float sum = in * w3 + h0 * w0 + h1 * w1 + h2 * w2;
          h0 = h1;
          h1 = h2;
          h2 = in;
          const float exponential = std::exp(-std::fabs(sum));
          const float sigmoid = sum >= 0.0F
            ? 1.0F / (1.0F + exponential)
            : exponential / (1.0F + exponential);
          output[(t0 + t) * channel_count + channel] = sum * sigmoid;
        }
        en0[channel] = h0;
        en1[channel] = h1;
        en2[channel] = h2;
      }
      ring_index = r_end;
    }
    return;
  }
  for (std::size_t token = 0; token < batch_size; ++token) {
    std::size_t channel = channel_begin;
    for (; channel + 8 <= channel_end; channel += 8) {
      const __m256 input_value = _mm256_loadu_ps(
        input + token * input_stride + channel);
      __m256 sum = _mm256_mul_ps(
        input_value,
        _mm256_loadu_ps(kernel_major_weights + history * channel_count + channel));
      for (std::size_t kernel = 0; kernel < history; ++kernel) {
        const std::size_t slot = (ring_index + kernel) % history;
        sum = _mm256_fmadd_ps(
          _mm256_loadu_ps(state + slot * channel_count + channel),
          _mm256_loadu_ps(kernel_major_weights + kernel * channel_count + channel),
          sum);
      }
      if (history != 0) {
        _mm256_storeu_ps(
          state + ring_index * channel_count + channel, input_value);
      }
      const __m256 sigmoid = _mm256_div_ps(
        one, _mm256_add_ps(one, exp_f32_avx2(_mm256_sub_ps(zero, sum))));
      _mm256_storeu_ps(
        output + token * channel_count + channel,
        _mm256_mul_ps(sum, sigmoid));
    }
    for (; channel < channel_end; ++channel) {
      const float input_value = input[token * input_stride + channel];
      float sum = input_value *
        kernel_major_weights[history * channel_count + channel];
      for (std::size_t kernel = 0; kernel < history; ++kernel) {
        const std::size_t slot = history == 0 ? 0 : (ring_index + kernel) % history;
        sum += state[slot * channel_count + channel] *
          kernel_major_weights[kernel * channel_count + channel];
      }
      if (history != 0) {
        state[ring_index * channel_count + channel] = input_value;
      }
      const float exponential = std::exp(-std::fabs(sum));
      const float sigmoid = sum >= 0.0F
        ? 1.0F / (1.0F + exponential)
        : exponential / (1.0F + exponential);
      output[token * channel_count + channel] = sum * sigmoid;
    }
    if (history != 0) {
      ring_index = (ring_index + 1) % history;
    }
  }
}

void rms_norm_f32_avx2(
  const float * input,
  const float * weight,
  float * output,
  const std::size_t row_count,
  const std::size_t width,
  const float eps,
  const float weight_offset) noexcept {
  const __m256 offset = _mm256_set1_ps(weight_offset);
  for (std::size_t row = 0; row < row_count; ++row) {
    const float * x = input + row * width;
    float * y = output + row * width;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    std::size_t column = 0;
    for (; column + 32 <= width; column += 32) {
      const __m256 x0 = _mm256_loadu_ps(x + column);
      const __m256 x1 = _mm256_loadu_ps(x + column + 8);
      const __m256 x2 = _mm256_loadu_ps(x + column + 16);
      const __m256 x3 = _mm256_loadu_ps(x + column + 24);
      sum0 = _mm256_fmadd_ps(x0, x0, sum0);
      sum1 = _mm256_fmadd_ps(x1, x1, sum1);
      sum2 = _mm256_fmadd_ps(x2, x2, sum2);
      sum3 = _mm256_fmadd_ps(x3, x3, sum3);
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    sum2 = _mm256_add_ps(sum2, sum3);
    float squared_sum = horizontal_sum_f32(_mm256_add_ps(sum0, sum2));
    for (; column < width; ++column) {
      squared_sum += x[column] * x[column];
    }
    const float inverse_scalar = 1.0F /
      std::sqrt(squared_sum / static_cast<float>(width) + eps);
    const __m256 inverse = _mm256_set1_ps(inverse_scalar);
    column = 0;
    for (; column + 8 <= width; column += 8) {
      _mm256_storeu_ps(
        y + column,
        _mm256_mul_ps(
          _mm256_mul_ps(_mm256_loadu_ps(x + column), inverse),
          _mm256_add_ps(_mm256_loadu_ps(weight + column), offset)));
    }
    for (; column < width; ++column) {
      y[column] = x[column] * inverse_scalar * (weight[column] + weight_offset);
    }
  }
}

void l2_normalize_f32_avx2(
  float * values,
  const std::size_t row_count,
  const std::size_t width,
  const float eps,
  const float output_scale) noexcept {
  for (std::size_t row = 0; row < row_count; ++row) {
    float * current = values + row * width;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    std::size_t column = 0;
    for (; column + 16 <= width; column += 16) {
      const __m256 x0 = _mm256_loadu_ps(current + column);
      const __m256 x1 = _mm256_loadu_ps(current + column + 8);
      sum0 = _mm256_fmadd_ps(x0, x0, sum0);
      sum1 = _mm256_fmadd_ps(x1, x1, sum1);
    }
    float squared_sum = horizontal_sum_f32(_mm256_add_ps(sum0, sum1));
    for (; column < width; ++column) {
      squared_sum += current[column] * current[column];
    }
    const __m256 multiplier = _mm256_set1_ps(
      output_scale / std::sqrt(squared_sum + eps));
    column = 0;
    for (; column + 8 <= width; column += 8) {
      _mm256_storeu_ps(
        current + column,
        _mm256_mul_ps(_mm256_loadu_ps(current + column), multiplier));
    }
    const float multiplier_scalar = _mm_cvtss_f32(_mm256_castps256_ps128(multiplier));
    for (; column < width; ++column) {
      current[column] *= multiplier_scalar;
    }
  }
}

void silu_f32_avx2(
  const float * input,
  float * output,
  const std::size_t count) noexcept {
  const __m256 one = _mm256_set1_ps(1.0F);
  std::size_t index = 0;
  for (; index + 8 <= count; index += 8) {
    const __m256 value = _mm256_loadu_ps(input + index);
    const __m256 sigmoid = _mm256_div_ps(
      one, _mm256_add_ps(one, exp_f32_avx2(_mm256_sub_ps(_mm256_setzero_ps(), value))));
    _mm256_storeu_ps(output + index, _mm256_mul_ps(value, sigmoid));
  }
  for (; index < count; ++index) {
    const float value = input[index];
    const float exponential = std::exp(-std::fabs(value));
    const float sigmoid = value >= 0.0F
      ? 1.0F / (1.0F + exponential)
      : exponential / (1.0F + exponential);
    output[index] = value * sigmoid;
  }
}

void silu_mul_f32_avx2(
  const float * gate,
  const float * up,
  float * output,
  const std::size_t count) noexcept {
  const __m256 one = _mm256_set1_ps(1.0F);
  std::size_t index = 0;
  for (; index + 8 <= count; index += 8) {
    const __m256 value = _mm256_loadu_ps(gate + index);
    const __m256 sigmoid = _mm256_div_ps(
      one, _mm256_add_ps(one, exp_f32_avx2(_mm256_sub_ps(_mm256_setzero_ps(), value))));
    _mm256_storeu_ps(
      output + index,
      _mm256_mul_ps(_mm256_mul_ps(value, sigmoid), _mm256_loadu_ps(up + index)));
  }
  for (; index < count; ++index) {
    const float value = gate[index];
    const float exponential = std::exp(-std::fabs(value));
    const float sigmoid = value >= 0.0F
      ? 1.0F / (1.0F + exponential)
      : exponential / (1.0F + exponential);
    output[index] = value * sigmoid * up[index];
  }
}

} // namespace qwen35x::cpu::detail
