#include "qwen35x/cpu/q4_dot4.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace qwen35x::cpu;
namespace {
bool same_outputs(const float * actual, const float * expected, std::size_t count,
                  bool exact) {
  if (exact) return std::memcmp(actual, expected, count * sizeof(float)) == 0;
  // The old scalar kernel uses separate multiply/add, DOT4 explicitly uses
  // FMA to match SIMD. On machines without AVX2, compare that legacy reference
  // numerically; packing, embedding and argmax indices are still exact.
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
        std::fabs(actual[i] - expected[i]) >
          2.0e-5F * std::max({1.0F, std::fabs(actual[i]), std::fabs(expected[i])})) return false;
  }
  return true;
}

}
int main() {
  std::mt19937 random(3701);
  const auto reference_backend = q8_0_backend_available(Q8_0Backend::avx2)
    ? Q8_0Backend::avx2 : Q8_0Backend::scalar;
  const bool exact = reference_backend == Q8_0Backend::avx2;
  std::size_t cases = 0;
  // 33 K blocks exercise a partial panel after two complete panels.
  for (std::size_t blocks : {1U, 2U, 3U, 4U, 32U, 33U, 64U, 112U}) {
    for (std::size_t rows : {8U, 16U, 24U, 32U, 40U, 48U, 56U, 64U, 72U}) {
      for (int pattern = 0; pattern < 3; ++pattern) {
        std::vector<Q4_0Block> canonical(rows*blocks), unpacked(rows*blocks);
        for (auto & w : canonical) {
          const std::uint16_t scales[] = {0, 0x3c00, 0xbc00, 0x2810};
          w.d = scales[random()%4];
          for (auto & q : w.qs) q = pattern == 0 ? 255 : pattern == 1 ? 0 : static_cast<std::uint8_t>(random());
        }
        std::vector<Q4_0BlockX8> legacy(rows/8*blocks), dot4(legacy.size());
        q4_0_pack_rows_8(canonical.data(), legacy.data(), rows, blocks);
        q4_dot4_pack_rows_8(canonical.data(), dot4.data(), rows, blocks);
        q4_dot4_unpack_rows_8(dot4.data(), unpacked.data(), rows, blocks);
        if (std::memcmp(canonical.data(), unpacked.data(), canonical.size()*sizeof(Q4_0Block))) return 1;
        std::vector<float> embedding(blocks*32), expected_embedding(embedding.size());
        q4_dot4_dequantize_row(dot4.data(), rows-1, embedding.data(), blocks);
        q4_0_packed_dequantize_row(legacy.data(), rows-1, expected_embedding.data(), blocks);
        if (embedding != expected_embedding) return 2;

        for (std::size_t tokens : {4U, 8U, 12U, 16U, 20U, 24U, 28U, 32U, 36U, 60U, 64U, 68U, 124U, 128U, 132U}) {
          std::vector<Q8_0BlockX4> batch((tokens/4)*blocks);
          for (auto & a : batch) for (int t = 0; t < 4; ++t) {
            a.scales[t] = 0.001F * static_cast<float>(1 + random()%31);
            a.sums[t] = 0;
            for (int k = 0; k < 32; ++k) {
              const auto q = static_cast<std::int8_t>(pattern == 0 ? -128 : pattern == 1 ? 127 : static_cast<int>(random()%256)-128);
              a.qs[t*32+k] = q;
              a.sums[t] += q;
            }
          }
          std::vector<Q8_0BlockX1> vector(blocks);
          for (std::size_t b = 0; b < blocks; ++b) {
            vector[b].scales[0] = batch[b].scales[0];
            vector[b].sums[0] = batch[b].sums[0];
            std::copy_n(batch[b].qs, 32, vector[b].qs);
          }
          const std::size_t stride = rows + 7;
          std::vector<float> expected(stride*tokens, -123.0F), actual(expected.size(), -123.0F);
          q4_0_packed_matmul_q8_0(legacy.data(), batch.data(), expected.data(), rows, tokens, blocks, stride, reference_backend);
          std::vector<int> counts(rows+7, 0);
          for (std::size_t i = 0; i < counts.size(); i += 3) counts[i] = 2;
          const auto expected_best = q4_0_packed_matvec_prepared_q8_0_argmax(
            legacy.data(), vector.data(), counts.data(), 1.05F, 7, rows, blocks, reference_backend);
          for (auto backend : {Q8_0Backend::scalar, Q8_0Backend::avx2, Q8_0Backend::avx_vnni, Q8_0Backend::avx512_vnni}) {
            if (!q8_0_backend_available(backend)) continue;
            std::fill(actual.begin(), actual.end(), -123.0F);
            q4_dot4_matmul(dot4.data(), batch.data(), actual.data(), rows, tokens, blocks, stride, backend);
            if (!same_outputs(actual.data(), expected.data(), actual.size(), exact)) { std::cerr << "DOT4 prefill mismatch\n"; return 3; }
            if (tokens == 8) {
              std::vector<Q8_0BlockX1> separate(5 * blocks);
              for (std::size_t t = 0; t < 5; ++t)
                for (std::size_t b = 0; b < blocks; ++b) {
                  const auto &src = batch[(t / 4) * blocks + b];
                  auto &dst = separate[t * blocks + b];
                  dst.scales[0] = src.scales[t % 4];
                  dst.sums[0] = src.sums[t % 4];
                  std::copy_n(src.qs + 32 * (t % 4), 32, dst.qs);
                }
              for (std::size_t n : {2U, 3U, 5U}) {
                std::vector<float> result(n * stride, -123.0F);
                q4_dot4_matmul_x1(dot4.data(), separate.data(), result.data(), rows, n, blocks, stride, backend);
                if (!same_outputs(result.data(), expected.data(), result.size(), exact)) return 7;
              }
            }
            std::fill(actual.begin(), actual.end(), -123.0F);
            q4_dot4_matvec(dot4.data(), vector.data(), actual.data(), rows, blocks, backend);
            if (!same_outputs(actual.data(), expected.data(), rows, exact)) return 4;
            if (!std::all_of(actual.begin() + rows, actual.end(),
                            [](float value) { return value == -123.0F; })) return 6;
            const auto best = q4_dot4_argmax(dot4.data(), vector.data(), counts.data(), 1.05F, 7, rows, blocks, backend);
            if (!same_outputs(&best.value, &expected_best.value, 1, exact) || best.index != expected_best.index) return 5;
            if (tokens == 4) {
              const auto first_max = std::max_element(actual.begin(), actual.begin() + rows);
              const auto unpenalized = q4_dot4_argmax(
                dot4.data(), vector.data(), nullptr, 1.0F, 7, rows, blocks, backend);
              if (unpenalized.value != *first_max ||
                  unpenalized.index != 7 + static_cast<std::size_t>(first_max - actual.begin())) return 16;
            }
            ++cases;
          }
          // Non-linear IQ4_NL DOT4 bitwise parity across all available backends (including extreme -128/+127).
          std::vector<float> nl_expected(stride * tokens, -123.0F);
          q4_nl_dot4_matmul(dot4.data(), batch.data(), nl_expected.data(), rows, tokens, blocks, stride, Q8_0Backend::scalar);
          const auto nl_expected_best = q4_nl_dot4_argmax(
            dot4.data(), vector.data(), counts.data(), 1.05F, 7, rows, blocks, Q8_0Backend::scalar);
          for (auto backend : {Q8_0Backend::avx2, Q8_0Backend::avx_vnni, Q8_0Backend::avx512_vnni}) {
            if (!q8_0_backend_available(backend)) continue;
            std::fill(actual.begin(), actual.end(), -123.0F);
            q4_nl_dot4_matmul(dot4.data(), batch.data(), actual.data(), rows, tokens, blocks, stride, backend);
            if (std::memcmp(actual.data(), nl_expected.data(), actual.size() * sizeof(float)) != 0) {
              std::cerr << "IQ4_NL DOT4 prefill mismatch\n";
              return 8;
            }
            if (tokens >= 32 && rows >= 32) {
              std::fill(actual.begin(), actual.end(), -123.0F);
              q4_nl_dot4_matmul_compact(dot4.data(), batch.data(), actual.data(), rows, tokens,
                                        blocks, stride, backend);
              if (!same_outputs(actual.data(), nl_expected.data(), actual.size(), true)) return 16;
            }
            if (tokens == 8) {
              std::vector<Q8_0BlockX1> separate(5 * blocks);
              for (std::size_t t = 0; t < 5; ++t)
                for (std::size_t b = 0; b < blocks; ++b) {
                  const auto &src = batch[(t / 4) * blocks + b];
                  auto &dst = separate[t * blocks + b];
                  dst.scales[0] = src.scales[t % 4];
                  dst.sums[0] = src.sums[t % 4];
                  std::copy_n(src.qs + 32 * (t % 4), 32, dst.qs);
                }
              for (std::size_t n : {2U, 3U, 5U}) {
                std::vector<float> result(n * stride, -123.0F);
                q4_nl_dot4_matmul_x1(dot4.data(), separate.data(), result.data(), rows, n, blocks, stride, backend);
                if (std::memcmp(result.data(), nl_expected.data(), result.size() * sizeof(float)) != 0) {
                  std::cerr << "IQ4_NL DOT4 x1 mismatch\n";
                  return 9;
                }
              }
            }
            std::fill(actual.begin(), actual.end(), -123.0F);
            q4_nl_dot4_matvec(dot4.data(), vector.data(), actual.data(), rows, blocks, backend);
            if (std::memcmp(actual.data(), nl_expected.data(), rows * sizeof(float)) != 0) {
              std::cerr << "IQ4_NL DOT4 matvec mismatch\n";
              return 10;
            }
            const auto nl_best = q4_nl_dot4_argmax(dot4.data(), vector.data(), counts.data(), 1.05F, 7, rows, blocks, backend);
            std::fill(actual.begin(), actual.end(), -123.0F);
            q4_nl_dot4_matvec_stream(dot4.data(), vector.data(), actual.data(), rows, blocks, backend);
            if (!same_outputs(actual.data(), nl_expected.data(), rows, true)) return 17;
            const auto stream_best = q4_nl_dot4_argmax_stream(
              dot4.data(), vector.data(), counts.data(), 1.05F, 7, rows, blocks, backend);
            if (stream_best.index != nl_best.index ||
                std::memcmp(&stream_best.value, &nl_best.value, sizeof(float))) return 18;
            if (nl_best.index != nl_expected_best.index ||
                std::memcmp(&nl_best.value, &nl_expected_best.value, sizeof(float)) != 0) {
              std::cerr << "IQ4_NL DOT4 argmax mismatch\n";
              return 11;
            }
          }
          // Packed Q8_0 DOT4 bitwise parity across VNNI backends (including extreme -128/+127).
          const bool small_q8 = blocks <= 4 && rows <= 40 &&
              (tokens == 4 || tokens == 8 || tokens == 16 || tokens == 20 || tokens == 32 || tokens == 68);
          // Exercise the 32x4 kernel at its dispatch boundary and across
          // repeated row tiles, including a final eight-row tail.
          const bool wide_q8 = (blocks == 32 || blocks == 64) && (rows == 64 || rows == 72) &&
              (tokens == 64 || tokens == 128);
          if (small_q8 || wide_q8) {
            std::vector<Q8_0Block> q8_rows(rows * blocks);
            for (auto & b : q8_rows) {
              const std::uint16_t scales[] = {0, 0x3c00, 0xbc00, 0x2810};
              b.d = scales[random() % 4];
              for (auto & q : b.qs)
                q = static_cast<std::int8_t>(pattern == 0 ? -128 : pattern == 1 ? 127 : static_cast<int>(random() % 256) - 128);
            }
            std::vector<Q8_0WeightX8> q8_packed((rows / 8) * blocks);
            q8_dot4_pack_rows_8(q8_rows.data(), q8_packed.data(), rows, blocks);
            std::vector<float> q8_emb(blocks * 32), q8_emb_ref(blocks * 32);
            q8_dot4_dequantize_row(q8_packed.data(), rows - 1, q8_emb.data(), blocks);
            q8_0_dequantize(q8_rows.data() + (rows - 1) * blocks, q8_emb_ref.data(), blocks, Q8_0Backend::scalar);
            if (q8_emb != q8_emb_ref) { std::cerr << "Q8 DOT4 dequantize mismatch\n"; return 12; }
            std::vector<float> q8_expected(stride * tokens, -123.0F);
            q8_dot4_matmul(q8_packed.data(), batch.data(), q8_expected.data(), rows, tokens, blocks, stride, Q8_0Backend::scalar);
            for (auto backend : {Q8_0Backend::avx_vnni, Q8_0Backend::avx512_vnni}) {
              if (!q8_0_backend_available(backend)) continue;
              std::fill(actual.begin(), actual.end(), -123.0F);
              q8_dot4_matmul(q8_packed.data(), batch.data(), actual.data(), rows, tokens, blocks, stride, backend);
              if (std::memcmp(actual.data(), q8_expected.data(), actual.size() * sizeof(float)) != 0) {
                std::cerr << "Q8 DOT4 prefill mismatch\n";
                return 13;
              }
              std::fill(actual.begin(), actual.end(), -123.0F);
              q8_dot4_matvec(q8_packed.data(), vector.data(), actual.data(), rows, blocks, backend);
              if (std::memcmp(actual.data(), q8_expected.data(), rows * sizeof(float)) != 0) {
                std::cerr << "Q8 DOT4 matvec mismatch\n";
                return 14;
              }
              if (tokens == 8) {
                std::vector<Q8_0BlockX1> separate(5 * blocks);
                for (std::size_t t = 0; t < 5; ++t)
                  for (std::size_t b = 0; b < blocks; ++b) {
                    const auto &src = batch[(t / 4) * blocks + b];
                    auto &dst = separate[t * blocks + b];
                    dst.scales[0] = src.scales[t % 4];
                    dst.sums[0] = src.sums[t % 4];
                    std::copy_n(src.qs + 32 * (t % 4), 32, dst.qs);
                  }
                for (std::size_t n : {2U, 3U, 5U}) {
                  std::vector<float> result(n * stride, -123.0F);
                  q8_dot4_matmul_x1(q8_packed.data(), separate.data(), result.data(), rows, n, blocks, stride, backend);
                  if (std::memcmp(result.data(), q8_expected.data(), result.size() * sizeof(float)) != 0) {
                    std::cerr << "Q8 DOT4 x1 mismatch\n";
                    return 15;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  std::cout << "DOT4 roundtrip, embedding, decode, prefill/tail and argmax: " << cases << " cases passed\n";
}
