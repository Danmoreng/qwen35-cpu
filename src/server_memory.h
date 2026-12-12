#pragma once
#include "server_protocol.h"
#include "qwen35x/cpu/kv_pages.h"
#include "runtime/prefill_chunk.h"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace qwen35x::server {

// Estimates are relative to free memory *after* loading the model. Shared
// weights are already accounted for. Plan for independent full contexts, even
// when much of the live workload can reuse KV pages or skip the output head.
struct MemoryPlan {
  static constexpr auto unknown = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t available_bytes = unknown, headroom_bytes = 0, prefix_bytes = 0;
  std::uint64_t shared_scratch_bytes = 0, kv_bytes = 0, recurrent_bytes = 0;
  std::uint64_t mtp_bytes = 0, resident_bytes = 0;
  std::size_t resident_limit = 1;
  bool fits_one = true;

  Json report() const {
    return {{"available_bytes", available_bytes == unknown ? Json(nullptr) : Json(available_bytes)},
            {"headroom_bytes", headroom_bytes}, {"prefix_budget_bytes", prefix_bytes},
            {"shared_scratch_bytes", shared_scratch_bytes}, {"kv_bytes_per_request", kv_bytes},
            {"recurrent_bytes_per_request", recurrent_bytes}, {"mtp_bytes_per_request", mtp_bytes},
            {"estimated_bytes_per_request", resident_bytes}, {"resident_limit", resident_limit},
            {"fits_one", available_bytes == unknown ? Json(nullptr) : Json(fits_one)}};
  }
};

namespace memory_detail {
// Context, chunk and cache limits are caller-supplied. Never let a huge
// setting wrap around into an optimistic estimate before engine validation.
inline std::uint64_t product(std::uint64_t n, std::uint64_t bytes) {
  return bytes && n > MemoryPlan::unknown / bytes ? MemoryPlan::unknown : n * bytes;
}
inline std::uint64_t sum(std::initializer_list<std::uint64_t> terms) {
  std::uint64_t total = 0;
  for (auto bytes : terms) {
    if (bytes > MemoryPlan::unknown - total) return MemoryPlan::unknown;
    total += bytes;
  }
  return total;
}

// Dimensions come from CpuModel's validated Qwen text profile.
struct Features { bool default_fp16, native_vnni, mtp; };
inline MemoryPlan plan(const ModelProfile &profile, const CpuEngineConfig &cfg,
                       std::uint64_t available, Features features) {
  MemoryPlan result;
  result.available_bytes = available;
  result.prefix_bytes = cfg.max_prefix_bytes;
  const auto &d = profile.text;
  const auto &layers = profile.fingerprint.attention_schedule;
  const std::uint64_t full = std::count(layers.begin(), layers.end(), AttentionBlock::full);
  const std::uint64_t linear = layers.size() - full;
  const std::uint64_t context = cfg.max_context, head = d.head_dim;
  const std::uint64_t kv = head * d.num_key_value_heads, query = head * d.num_attention_heads;
  const std::uint64_t value_heads = d.linear_num_value_heads;
  const auto values = value_heads * d.linear_value_head_dim;
  const auto channels = 2ULL * d.linear_num_key_heads * d.linear_key_head_dim + values;
  const bool fp16 = cfg.shared_kv_pages || cfg.kv_cache_bits == 16 ||
                    (!cfg.kv_cache_bits && features.default_fp16);
  constexpr auto page = cpu::KvPagesF16::page_tokens;
  const auto kv_rows = cfg.shared_kv_pages ? product(context / page + (context % page != 0), page) : context;
  result.kv_bytes = product(kv_rows, full * 2 * kv * (fp16 ? sizeof(std::uint16_t) : sizeof(float)));
  const auto pointers = cfg.shared_kv_pages ? product(context, full * 2 * sizeof(void *)) : 0;
  result.recurrent_bytes = linear * sizeof(float) *
      (values * d.linear_key_head_dim + channels * (d.linear_conv_kernel_dim - 1));
  if (features.mtp)
    result.mtp_bytes = product(context, 2 * kv * sizeof(std::uint16_t));

  // RoPE tables, prompt and output IDs, decode scores, repetition counts,
  // sequence logits and one full batched output row.
  const auto rotary = static_cast<std::uint64_t>(std::clamp(
      static_cast<float>(d.head_dim) * d.partial_rotary_factor, 0.0F, static_cast<float>(d.head_dim)));
  const auto row_state = product(context, (rotary + d.num_attention_heads) * sizeof(float) +
                                         2 * sizeof(std::int32_t));
  const auto sampling = std::uint64_t(d.vocab_size) * (sizeof(int) + 2 * sizeof(float));
  result.resident_bytes = sum({result.kv_bytes, pointers, result.recurrent_bytes,
                               result.mtp_bytes, row_state, sampling});

  // Forward, linear and full-attention workspaces retain separate buffers.
  // Shared prefill only combines suffixes of up to 128 tokens per request.
  const auto chunk = std::min(cfg.max_context, qwen35x::detail::native_prefill_chunk_size(
      cfg.prefill_chunk_size, cfg.max_context, d.hidden_size, features.native_vnni));
  const auto grouped = product(std::min<std::size_t>(128, chunk),
                               std::min(cfg.max_prefill_requests, cfg.max_resident_requests));
  const auto rows = std::max<std::uint64_t>(chunk, grouped);
  const auto projection = std::max<std::uint64_t>(channels + values + 2 * value_heads, 2 * (query + kv));
  const auto forward = 8ULL * d.hidden_size + 3ULL * d.intermediate_size + projection;
  const auto attention = 2 * channels + values + 2 * value_heads + 3 * query + kv;
  result.shared_scratch_bytes = product(rows, (forward + attention) * sizeof(float));

  result.resident_limit = std::max<std::size_t>(1, cfg.max_resident_requests);
  if (available == MemoryPlan::unknown) return result;
  // Leave room for the rest of the process, allocator slack and other users.
  result.headroom_bytes = std::max<std::uint64_t>(64ULL << 20, available / 8);
  const auto fixed = sum({result.headroom_bytes, result.prefix_bytes, result.shared_scratch_bytes});
  const auto budget = available > fixed ? available - fixed : 0;
  const auto fit = budget / std::max<std::uint64_t>(1, result.resident_bytes);
  result.fits_one = fit != 0;
  if (fit < result.resident_limit)
    result.resident_limit = std::max<std::size_t>(1, static_cast<std::size_t>(fit));
  return result;
}
} // namespace memory_detail

inline MemoryPlan model_memory_plan(const CpuModel &model, const CpuEngineConfig &cfg,
                                    std::uint64_t available_bytes) {
  const auto backend = model.backend();
  return memory_detail::plan(model.profile(), cfg, available_bytes,
      {cpu::q8_0_backend_uses_avx2(backend),
       backend == cpu::Q8_0Backend::avx512_vnni && !std::string_view(model.weight_format()).starts_with("gguf"),
       model.has_mtp_weights()});
}
} // namespace qwen35x::server
