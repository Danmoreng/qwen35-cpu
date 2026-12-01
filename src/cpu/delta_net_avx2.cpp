#include "qwen35x/cpu/delta_net.h"

#include <immintrin.h>

#include <cstddef>

namespace qwen35x::cpu::detail {

namespace {

[[nodiscard]] float horizontal_sum_f32(const __m256 value) noexcept {
  const __m128 low = _mm256_castps256_ps128(value);
  const __m128 high = _mm256_extractf128_ps(value, 1);
  __m128 sum = _mm_add_ps(low, high);
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
  return _mm_cvtss_f32(sum);
}

template <std::size_t RowCount>
void update_value_rows(
  float * state,
  const float * q,
  const float * k,
  const float * v,
  const float decay_scalar,
  const float beta_scalar,
  float * output,
  const std::size_t key_dim) noexcept {
  const __m256 decay = _mm256_set1_ps(decay_scalar);
  __m256 state_dot_k_vectors[RowCount]{};
  for (std::size_t row = 0; row < RowCount; ++row) {
    state_dot_k_vectors[row] = _mm256_setzero_ps();
  }

  std::size_t column = 0;
  for (; column + 8 <= key_dim; column += 8) {
    const __m256 k_values = _mm256_loadu_ps(k + column);
    for (std::size_t row = 0; row < RowCount; ++row) {
      const __m256 decayed = _mm256_mul_ps(
        _mm256_loadu_ps(state + row * key_dim + column), decay);
      state_dot_k_vectors[row] = _mm256_fmadd_ps(
        decayed, k_values, state_dot_k_vectors[row]);
    }
  }

  float state_dot_k[RowCount];
  for (std::size_t row = 0; row < RowCount; ++row) {
    state_dot_k[row] = horizontal_sum_f32(state_dot_k_vectors[row]);
  }
  for (; column < key_dim; ++column) {
    for (std::size_t row = 0; row < RowCount; ++row) {
      const float decayed = state[row * key_dim + column] * decay_scalar;
      state_dot_k[row] += decayed * k[column];
    }
  }

  float deltas[RowCount];
  for (std::size_t row = 0; row < RowCount; ++row) {
    deltas[row] = (v[row] - state_dot_k[row]) * beta_scalar;
  }

  __m256 state_dot_q_vectors[RowCount]{};
  for (std::size_t row = 0; row < RowCount; ++row) {
    state_dot_q_vectors[row] = _mm256_setzero_ps();
  }
  column = 0;
  for (; column + 8 <= key_dim; column += 8) {
    const __m256 k_values = _mm256_loadu_ps(k + column);
    const __m256 q_values = _mm256_loadu_ps(q + column);
    for (std::size_t row = 0; row < RowCount; ++row) {
      const __m256 updated = _mm256_fmadd_ps(
        _mm256_set1_ps(deltas[row]),
        k_values,
        _mm256_mul_ps(
          _mm256_loadu_ps(state + row * key_dim + column), decay));
      _mm256_storeu_ps(state + row * key_dim + column, updated);
      state_dot_q_vectors[row] = _mm256_fmadd_ps(
        updated, q_values, state_dot_q_vectors[row]);
    }
  }
  float state_dot_q[RowCount];
  for (std::size_t row = 0; row < RowCount; ++row) {
    state_dot_q[row] = horizontal_sum_f32(state_dot_q_vectors[row]);
  }
  for (; column < key_dim; ++column) {
    for (std::size_t row = 0; row < RowCount; ++row) {
      const float updated = state[row * key_dim + column] * decay_scalar +
        deltas[row] * k[column];
      state[row * key_dim + column] = updated;
      state_dot_q[row] += updated * q[column];
    }
  }
  for (std::size_t row = 0; row < RowCount; ++row) {
    output[row] = state_dot_q[row];
  }
}

void update_value_row_tile(
  const std::size_t row_count,
  float * state,
  const float * q,
  const float * k,
  const float * v,
  const float decay,
  const float beta,
  float * output,
  const std::size_t key_dim) noexcept {
  switch (row_count) {
    case 4:
      update_value_rows<4>(state, q, k, v, decay, beta, output, key_dim);
      break;
    case 3:
      update_value_rows<3>(state, q, k, v, decay, beta, output, key_dim);
      break;
    case 2:
      update_value_rows<2>(state, q, k, v, decay, beta, output, key_dim);
      break;
    default:
      update_value_rows<1>(state, q, k, v, decay, beta, output, key_dim);
      break;
  }
}

inline __m256 sum_column_chains_avx2(const __m256 sums[8]) noexcept {
  const __m256 low_high_0 = _mm256_add_ps(sums[0], sums[4]);
  const __m256 low_high_1 = _mm256_add_ps(sums[1], sums[5]);
  const __m256 low_high_2 = _mm256_add_ps(sums[2], sums[6]);
  const __m256 low_high_3 = _mm256_add_ps(sums[3], sums[7]);
  const __m256 pair_0 = _mm256_add_ps(low_high_0, low_high_2);
  const __m256 pair_1 = _mm256_add_ps(low_high_1, low_high_3);
  return _mm256_add_ps(pair_0, pair_1);
}

inline void transpose8(const float * in, std::size_t src_stride,
                       float * out, std::size_t dst_stride) noexcept {
  const __m256 r0 = _mm256_loadu_ps(in + 0 * src_stride);
  const __m256 r1 = _mm256_loadu_ps(in + 1 * src_stride);
  const __m256 r2 = _mm256_loadu_ps(in + 2 * src_stride);
  const __m256 r3 = _mm256_loadu_ps(in + 3 * src_stride);
  const __m256 r4 = _mm256_loadu_ps(in + 4 * src_stride);
  const __m256 r5 = _mm256_loadu_ps(in + 5 * src_stride);
  const __m256 r6 = _mm256_loadu_ps(in + 6 * src_stride);
  const __m256 r7 = _mm256_loadu_ps(in + 7 * src_stride);
  const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
  const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
  const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
  const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
  const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xee);
  const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xee);
  const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xee);
  const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xee);
  _mm256_storeu_ps(out + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(out + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(out + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(out + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(out + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(out + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(out + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(out + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

} // namespace

void gated_delta_net_prefill_128_avx2(
  float * state, const float * q, const float * k, const float * v,
  const float * alpha, const float * beta, float * output,
  const std::size_t batch, const std::size_t heads, const std::size_t value_dim,
  const std::size_t head_begin, const std::size_t head_end,
  const std::size_t values_per_key) noexcept {
  constexpr std::size_t columns = 128, rows = 8;
  alignas(32) float tile[columns * rows];
  for (std::size_t head = head_begin; head < head_end; ++head) {
    const std::size_t key_head = head / values_per_key;
    for (std::size_t row = 0; row < value_dim; row += rows) {
      float * state_rows = state + (head * value_dim + row) * columns;
      for (std::size_t col = 0; col < columns; col += rows)
        transpose8(state_rows + col, columns, tile + col * rows, rows);

      for (std::size_t token = 0; token < batch; ++token) {
        const std::size_t ht = head * batch + token;
        const std::size_t key_token = key_head * batch + token;
        const float * keys = k + key_token * columns;
        const float * queries = q + key_token * columns;
        const __m256 decay = _mm256_set1_ps(alpha[ht]);
        __m256 key_sums[8]{};
        for (std::size_t col = 0; col < columns; col += 8) {
          for (std::size_t chain = 0; chain < 8; ++chain) {
            const float * values = tile + (col + chain) * rows;
            const __m256 decayed = _mm256_mul_ps(_mm256_load_ps(values), decay);
            key_sums[chain] = _mm256_fmadd_ps(
              decayed, _mm256_set1_ps(keys[col + chain]), key_sums[chain]);
          }
        }
        const __m256 target = _mm256_loadu_ps(v + ht * value_dim + row);
        const __m256 delta = _mm256_mul_ps(
          _mm256_sub_ps(target, sum_column_chains_avx2(key_sums)), _mm256_set1_ps(beta[ht]));
        __m256 query_sums[8]{};
        for (std::size_t col = 0; col < columns; col += 8) {
          for (std::size_t chain = 0; chain < 8; ++chain) {
            float * values = tile + (col + chain) * rows;
            const __m256 decayed = _mm256_mul_ps(_mm256_load_ps(values), decay);
            const __m256 next = _mm256_fmadd_ps(delta, _mm256_set1_ps(keys[col + chain]), decayed);
            _mm256_store_ps(values, next);
            query_sums[chain] = _mm256_fmadd_ps(
              next, _mm256_set1_ps(queries[col + chain]), query_sums[chain]);
          }
        }
        _mm256_storeu_ps(output + (token * heads + head) * value_dim + row,
                         sum_column_chains_avx2(query_sums));
      }

      for (std::size_t col = 0; col < columns; col += rows)
        transpose8(tile + col * rows, rows, state_rows + col, columns);
    }
  }
}

void gated_delta_net_update_rows_avx2(
  float * state,
  const float * q,
  const float * k,
  const float * v,
  const float * alpha,
  const float * beta,
  float * output,
  const std::size_t key_dim,
  const std::size_t value_dim,
  const std::size_t row_begin,
  const std::size_t row_end) noexcept {
  for (std::size_t flat_row = row_begin; flat_row < row_end; ++flat_row) {
    const std::size_t head = flat_row / value_dim;
    const std::size_t value_row = flat_row - head * value_dim;
    float * state_row = state + flat_row * key_dim;
    const float * q_head = q + head * key_dim;
    const float * k_head = k + head * key_dim;
    const __m256 decay = _mm256_set1_ps(alpha[head]);

    __m256 state_dot_k_vector = _mm256_setzero_ps();
    std::size_t column = 0;
    for (; column + 8 <= key_dim; column += 8) {
      const __m256 decayed = _mm256_mul_ps(_mm256_loadu_ps(state_row + column), decay);
      _mm256_storeu_ps(state_row + column, decayed);
      state_dot_k_vector = _mm256_fmadd_ps(
        decayed, _mm256_loadu_ps(k_head + column), state_dot_k_vector);
    }
    float state_dot_k = horizontal_sum_f32(state_dot_k_vector);
    for (; column < key_dim; ++column) {
      const float decayed = state_row[column] * alpha[head];
      state_row[column] = decayed;
      state_dot_k += decayed * k_head[column];
    }

    const float delta_scalar =
      (v[head * value_dim + value_row] - state_dot_k) * beta[head];
    const __m256 delta = _mm256_set1_ps(delta_scalar);
    __m256 state_dot_q_vector = _mm256_setzero_ps();
    column = 0;
    for (; column + 8 <= key_dim; column += 8) {
      const __m256 updated = _mm256_fmadd_ps(
        delta, _mm256_loadu_ps(k_head + column), _mm256_loadu_ps(state_row + column));
      _mm256_storeu_ps(state_row + column, updated);
      state_dot_q_vector = _mm256_fmadd_ps(
        updated, _mm256_loadu_ps(q_head + column), state_dot_q_vector);
    }
    float state_dot_q = horizontal_sum_f32(state_dot_q_vector);
    for (; column < key_dim; ++column) {
      const float updated = state_row[column] + delta_scalar * k_head[column];
      state_row[column] = updated;
      state_dot_q += updated * q_head[column];
    }
    output[head * value_dim + value_row] = state_dot_q;
  }
}

void gated_delta_net_update_batch_rows_avx2(
  float * state,
  const float * q,
  const float * k,
  const float * v,
  const float * alpha,
  const float * beta,
  float * output,
  const std::size_t batch_size,
  const std::size_t head_count,
  const std::size_t key_dim,
  const std::size_t value_dim,
  const std::size_t head_begin,
  const std::size_t head_end, std::size_t values_per_key) noexcept {
  const std::size_t state_rows = head_count * value_dim;
  for (std::size_t head = head_begin; head < head_end; ++head) {
    const std::size_t key_head = head / values_per_key;
    for (std::size_t token = 0; token < batch_size; ++token) {
      const std::size_t head_token = head * batch_size + token;
      const auto key_token = key_head * batch_size + token;
      const float * q_head = q + key_token * key_dim;
      const float * k_head = k + key_token * key_dim;
      for (std::size_t value_row = 0; value_row < value_dim; value_row += 4) {
        const std::size_t flat_row = head * value_dim + value_row;
        const std::size_t tile_rows = value_dim - value_row < 4
          ? value_dim - value_row : 4;
        update_value_row_tile(
          tile_rows,
          state + flat_row * key_dim,
          q_head,
          k_head,
          v + head_token * value_dim + value_row,
          alpha[head_token],
          beta[head_token],
          output + token * state_rows + flat_row,
          key_dim);
      }
    }
  }
}

} // namespace qwen35x::cpu::detail
