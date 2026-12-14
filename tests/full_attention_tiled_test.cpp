#include "../src/cpu/q8_0_internal.h"
#include "qwen35x/cpu/executor.h"
#include "qwen35x/cpu/full_attention.h"
#include "qwen35x/cpu/full_attention_tiled.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace qwen35x::cpu;
struct Job {
  TiledAttention a;
  Q8_0Backend backend;
  std::vector<float> scratch;
  std::size_t stride;
};
void execute(void *p, std::size_t begin, std::size_t end) noexcept {
  auto &j = *static_cast<Job *>(p);
  for (auto t = begin; t < end; ++t)
    causal_attention_tiled(j.a, t, j.scratch.data() + t * j.stride + 1, j.backend);
}

bool test_split_merge(TiledAttention args, Q8_0Backend backend) {
  const auto heads = static_cast<std::size_t>(args.heads);
  const auto dim = static_cast<std::size_t>(args.dimension);
  const auto end = args.position + args.tokens;
  const auto * expected = args.output;
  std::vector<float> scratch(tiled_attention_scratch_floats(args));
  std::vector<float> partial(heads * dim), combined(partial.size());
  std::vector<float> maxima(heads), sums(heads), combined_max(heads, -std::numeric_limits<float>::infinity()), combined_sum(heads);
  args.output = partial.data();
  args.partial_maxima = maxima.data();
  args.partial_sums = sums.data();
  const std::size_t boundaries[] = {0, 31, 96, end, end};
  for (int i = 0; i < 4; ++i) {
    args.kv_begin = boundaries[i];
    args.kv_end = boundaries[i + 1];
    for (std::size_t task = 0; task < tiled_attention_tasks(args); ++task)
      if (!causal_attention_tiled(args, task, scratch.data(), backend)) return false;
    for (std::size_t head = 0; head < heads; ++head)
      merge_attention_partial(combined_max[head], combined_sum[head], combined.data() + head * dim,
        maxima[head], sums[head], partial.data() + head * dim, dim);
  }
  for (std::size_t i = 0; i < combined.size(); ++i) {
    const float gate = 1.0F / (1.0F + std::exp(-args.gates[i]));
    const float actual = combined[i] / combined_sum[i / dim] * gate;
    if (!std::isfinite(actual) || std::abs(actual - expected[i]) > 2.0e-5F) return false;
  }
  return true;
}

bool test_decode_fp16_gqa4() {
  if (!q8_0_backend_available(Q8_0Backend::avx512) ||
      !q8_0_backend_available(Q8_0Backend::avx2))
    return true;
  constexpr int dimension = 256;
  std::mt19937 rng(914);
  std::uniform_real_distribution<float> distribution(-0.2F, 0.2F);
  for (const int head_count : {8, 16}) {
    const auto query_width = head_count * dimension;
    const auto kv_heads = head_count / 4;
    const auto kv_width = kv_heads * dimension;
    std::vector<float> q(query_width), g(query_width);
    for (auto *vec : {&q, &g})
      for (float &v : *vec) v = distribution(rng);
    for (const int tokens : {511, 512, 513, 514, 515, 2047, 2048, 4099}) {
      std::vector<float> keys(tokens * kv_width), values(keys.size());
      for (auto *vec : {&keys, &values})
        for (float &v : *vec) v = distribution(rng);
      std::vector<std::uint16_t> half_keys(keys.size()), half_values(keys.size());
      attention_cache_store_f16(keys.data(), half_keys.data(), keys.size(), Q8_0Backend::avx2);
      attention_cache_store_f16(values.data(), half_values.data(), values.size(), Q8_0Backend::avx2);
      std::vector<const std::uint16_t *> key_rows(tokens), value_rows(tokens);
      for (int p = 0; p < tokens; ++p) {
        key_rows[p] = half_keys.data() + p * kv_width;
        value_rows[p] = half_values.data() + p * kv_width;
      }
      const AttentionKvRows row_views{key_rows.data(), value_rows.data()};
      for (const bool paged : {false, true}) {
        for (const bool narrow : {false, true}) {
          const auto begin = narrow ? 1U : 0U;
          const auto end = narrow ? 3U : static_cast<unsigned>(head_count / 2);
          std::vector<float> expected(query_width, -123.0F), actual = expected;
          std::vector<float> s0(tokens * head_count, -123.0F), s1 = s0;
          const auto run = [&](float *output, float *scores, Q8_0Backend isa) {
            causal_attention_decode_gqa_pairs(q.data(), g.data(), nullptr, nullptr,
              paged ? nullptr : half_keys.data(), paged ? nullptr : half_values.data(),
              scores, output, tokens, query_width, kv_width, tokens, head_count, kv_heads,
              dimension, 0.0625F, begin, end, isa, paged ? &row_views : nullptr);
          };
          run(expected.data(), s0.data(), Q8_0Backend::avx2);
          run(actual.data(), s1.data(), Q8_0Backend::avx512);
          if (std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) ||
              std::memcmp(s0.data(), s1.data(), s0.size() * sizeof(float))) {
            std::cerr << "Decode attention differs for head count " << head_count
                      << ", tokens " << tokens << ", paged " << paged << ", range " << begin
                      << ".." << end << '\n';
            return false;
          }
        }
      }
    }
  }
  return true;
}

// Exercise the long FP16 prefill pack on the same bit patterns as the FP32 pack.
bool test_long_fp16_prefill(TiledAttention a, const float *keys, const float *values) {
  const auto size = a.tokens * a.query_stride;
  const auto *contiguous_output = a.output;
  std::vector<float> output(size), scratch(tiled_attention_scratch_floats(a));
  a.output = output.data();
  const auto matches = [&]() {
    std::fill(output.begin(), output.end(), -999.f);
    for (std::size_t task = 0; task < tiled_attention_tasks(a); ++task)
      if (!causal_attention_tiled(a, task, scratch.data(), Q8_0Backend::avx512)) return false;
    return std::memcmp(contiguous_output, output.data(), size * sizeof(float)) == 0;
  };
  const auto *half_keys = a.keys_f16;
  const auto *half_values = a.values_f16;
  a.keys_f16 = a.values_f16 = nullptr;
  a.keys = keys;
  a.values = values;
  if (!matches()) return false;

  // Interleave K and V rows so each page pointer genuinely changes the stride.
  const auto rows = a.position + a.tokens;
  std::vector<std::uint16_t> storage(2 * rows * a.kv_stride);
  std::vector<const std::uint16_t *> key_rows(rows), value_rows(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    auto *key = storage.data() + 2 * i * a.kv_stride;
    auto *value = key + a.kv_stride;
    std::copy_n(half_keys + i * a.kv_stride, a.kv_stride, key);
    std::copy_n(half_values + i * a.kv_stride, a.kv_stride, value);
    key_rows[i] = key;
    value_rows[i] = value;
  }
  const AttentionKvRows pages{key_rows.data(), value_rows.data()};
  a.keys = a.values = nullptr;
  a.pages = &pages;
  return matches();
}

int main() {
  if (!test_decode_fp16_gqa4()) return 9;
  std::mt19937 rng(1701);
  std::uniform_real_distribution<float> random(-1.f, 1.f);
  double worst = 0;
  int cases = 0;
  for (auto backend : {Q8_0Backend::avx2, Q8_0Backend::avx512}) {
    if (std::string(tiled_attention_kernel(backend)) == "rows")
      continue;
    for (bool share : {false, true})
      for (bool half : {false, true})
        for (int tokens : {1, 7, 17, 65})
          for (int pos : {0, 37, 129, 4032})
            for (int bq : {4, 8, 16})
              for (int bk : {32, 64, 128}) {
                const bool long_avx2_tile = backend == Q8_0Backend::avx2 && share && half && bq == 16;
                if (pos == 4032 && (tokens != 65 || (bq != 8 && !long_avx2_tile) || bk != 32))
                  continue;
                constexpr int H = 8, HK = 2, D = 256;
                const int count = pos + tokens;
                std::vector<float> q(tokens * H * D), g(q.size()), k(count * HK * D), v(k.size()),
                    out(q.size() + 2, -999.f);
                const float magnitude = cases % 7 == 0   ? 0.f
                                        : cases % 7 == 1 ? 1e-5f
                                        : cases % 7 == 2 ? 20.f
                                                         : 1.f;
                for (auto &x : q)
                  x = random(rng) * magnitude;
                for (auto &x : g)
                  x = random(rng) * 10;
                for (auto &x : k)
                  x = random(rng);
                for (auto &x : v)
                  x = random(rng);
                if (cases % 11 == 0) {
                  std::fill(q.begin(), q.end(), 50.f);
                  std::fill(k.begin(), k.end(), 50.f);
                }
                std::vector<std::uint16_t> kh(k.size()), vh(v.size());
                if (half) {
                  attention_cache_store_f16(k.data(), kh.data(), k.size(), backend);
                  attention_cache_store_f16(v.data(), vh.data(), v.size(), backend);
                  for (std::size_t i = 0; i < k.size(); ++i) {
                    k[i] = detail::half_to_float(kh[i]);
                    v[i] = detail::half_to_float(vh[i]);
                  }
                }
                TiledAttention a{q.data(),
                                 g.data(),
                                 half ? nullptr : k.data(),
                                 half ? nullptr : v.data(),
                                 half ? kh.data() : nullptr,
                                 half ? vh.data() : nullptr,
                                 out.data() + 1,
                                 static_cast<std::size_t>(tokens),
                                 static_cast<std::size_t>(pos),
                                 H * D,
                                 HK * D,
                                 H,
                                 HK,
                                 D,
                                 1.f / 16,
                                 bq,
                                 bk,
                                 share};
                const auto tasks = tiled_attention_tasks(a),
                           stride = tiled_attention_scratch_floats(a) + 2;
                Job job{a, backend, std::vector<float>(tasks * stride, -999.f), stride};
                std::error_code ec;
                auto executor = CpuExecutor::create({3, 1, 0}, ec);
                if (!executor ||
                    executor->parallel_for_rows(tasks, execute, &job) != CpuExecutorStatus::ok)
                  return 1;
                for (std::size_t t = 0; t < tasks; ++t)
                  if (job.scratch[t * stride] != -999.f ||
                      job.scratch[(t + 1) * stride - 1] != -999.f)
                    return 2;
                if (out.front() != -999.f || out.back() != -999.f)
                  return 3;
                if (backend == Q8_0Backend::avx512 && half && share &&
                    tokens == 65 && pos == 4032 && bq == 8 && bk == 32 &&
                    !test_long_fp16_prefill(a, k.data(), v.data())) {
                  std::cerr << "Long FP16 prefill differs from the widened or paged cache\n";
                  return 10;
                }
                if (share && tokens == 1 && pos == 129 && bq == 4 && bk == 32 &&
                    !test_split_merge(a, backend)) return 8;
                for (int t = 0; t < tokens; ++t)
                  for (int h = 0; h < H; ++h) {
                    std::vector<double> scores(pos + t + 1);
                    double maximum = -INFINITY, total = 0;
                    for (int c = 0; c <= pos + t; ++c) {
                      double dot = 0;
                      for (int d = 0; d < D; ++d)
                        dot += double(q[(t * H + h) * D + d]) * k[(c * HK + h / (H / HK)) * D + d];
                      scores[c] = dot / 16;
                      maximum = std::max(maximum, scores[c]);
                    }
                    for (auto &s : scores) {
                      s = std::exp(s - maximum);
                      total += s;
                    }
                    for (int d = 0; d < D; ++d) {
                      double value = 0;
                      for (int c = 0; c <= pos + t; ++c)
                        value += scores[c] * v[(c * HK + h / (H / HK)) * D + d];
                      auto offset = (t * H + h) * D + d;
                      value = value / total / (1 + std::exp(-double(g[offset])));
                      const double error = std::abs(value - out[offset + 1]);
                      worst = std::max(worst, error);
                      if (!std::isfinite(out[offset + 1]) || error > 2e-5) {
                        std::cerr << "oracle error " << error << " pos " << pos << " tokens "
                                  << tokens << '\n';
                        return 4;
                      }
                    }
                  }
                // Whole-chunk KV is populated before execution. Altering future tokens
                // must never affect outputs for query zero, including diagonal tiles.
                const auto first_output = out;
                for (std::size_t i = (pos + 1) * HK * D; i < k.size(); ++i) {
                  k[i] = 123.f;
                  v[i] = -321.f;
                  kh[i] = 0x57b0;
                  vh[i] = 0xdd04;
                }
                execute(&job, 0, tasks);
                for (int d = 0; d < H * D; ++d)
                  if (out[d + 1] != first_output[d + 1])
                    return 5;
                ++cases;
              }
  }
  std::cout << cases << " tiled attention cases; maximum absolute FP64 error " << worst << '\n';
}
