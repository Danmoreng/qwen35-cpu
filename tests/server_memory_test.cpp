#include "server_memory.h"
#include <iostream>

namespace {
using namespace qwen35x;
using namespace qwen35x::server;
constexpr std::uint64_t mib = 1024 * 1024;
constexpr memory_detail::Features native{true, true, false};

// Keep the planner test independent of model files, host RAM and CPU features.
ModelProfile small_profile() {
  ModelProfile p;
  auto &d = p.text;
  d.num_hidden_layers = 24;
  d.hidden_size = 1024;
  d.intermediate_size = 3584;
  d.vocab_size = 248320;
  d.head_dim = 256;
  d.num_attention_heads = 8;
  d.num_key_value_heads = 2;
  d.linear_num_key_heads = d.linear_num_value_heads = 16;
  d.linear_key_head_dim = d.linear_value_head_dim = 128;
  d.linear_conv_kernel_dim = 4;
  for (int i = 1; i <= d.num_hidden_layers; ++i)
    p.fingerprint.attention_schedule.push_back(i % 4 ? AttentionBlock::linear : AttentionBlock::full);
  return p;
}

void check_layout() {
  auto p = small_profile();
  CpuEngineConfig cfg;
  cfg.shared_kv_pages = true;
  cfg.max_context = 8192;
  const auto paged = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(paged.kv_bytes == 96 * mib, "0.8B FP16 KV payload");
  require(paged.recurrent_bytes == 18 * (262144 + 3 * 6144) * sizeof(float), "DeltaNet and convolution state");
  require(paged.resident_bytes > paged.kv_bytes + paged.recurrent_bytes, "Missing request buffers");
  cfg.max_context = 257;
  const auto partial = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(partial.kv_bytes == 6 * mib, "Partial pages must round up");
  cfg.shared_kv_pages = false;
  cfg.kv_cache_bits = 32;
  const auto fp32 = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(fp32.kv_bytes == 257 * 6 * 2 * 512 * sizeof(float), "Contiguous FP32 KV");
  cfg.kv_cache_bits = 0;
  const auto fp16 = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(fp32.kv_bytes == 2 * fp16.kv_bytes, "Backend default KV precision");
  p.text.hidden_size = 2048;
  p.text.intermediate_size = 6144;
  const auto medium = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(medium.kv_bytes == fp16.kv_bytes && medium.shared_scratch_bytes > fp16.shared_scratch_bytes,
          "2B has the same KV geometry but wider feed-forward layers");
  p.text.hidden_size = 2560;
  p.text.intermediate_size = 9216;
  p.text.num_attention_heads = 16;
  p.text.num_key_value_heads = 4;
  p.text.linear_num_value_heads = 32;
  p.text.num_hidden_layers = 32;
  for (int i = 25; i <= 32; ++i)
    p.fingerprint.attention_schedule.push_back(i % 4 ? AttentionBlock::linear : AttentionBlock::full);
  const auto wider = memory_detail::plan(p, cfg, 1024 * mib, {true, true, true});
  require(wider.kv_bytes == 257 * 8 * 2 * 1024 * sizeof(std::uint16_t) &&
          wider.mtp_bytes == wider.kv_bytes / 8 && wider.recurrent_bytes > medium.recurrent_bytes,
          "4B wider heads, additional layers and MTP sidecar");
}

void check_budget() {
  const auto p = small_profile();
  CpuEngineConfig cfg;
  cfg.max_resident_requests = 16;
  cfg.shared_kv_pages = true;
  const auto base = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(base.headroom_bytes == 128 * mib && base.fits_one && base.resident_limit == 4,
          "Expected four independent 8192-token residents in this budget");
  cfg.max_prefix_bytes = 0;
  const auto uncached = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(uncached.resident_limit > base.resident_limit, "Prefix reserve did not affect admission");
  cfg.max_prefill_requests = 4;
  const auto grouped = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(grouped.shared_scratch_bytes > uncached.shared_scratch_bytes, "Missing shared prefill scratch");
  const auto limited = memory_detail::plan(p, cfg, 1, native);
  require(!limited.fits_one && limited.resident_limit == 1, "Low memory must not wrap or admit zero");
  const auto unknown = memory_detail::plan(p, cfg, MemoryPlan::unknown, native);
  require(unknown.resident_limit == 16 && unknown.report().at("available_bytes").is_null(),
          "Missing platform memory telemetry");
  cfg.max_context = std::numeric_limits<std::size_t>::max();
  cfg.max_prefix_bytes = std::numeric_limits<std::size_t>::max();
  const auto huge = memory_detail::plan(p, cfg, 1024 * mib, native);
  require(!huge.fits_one && huge.resident_limit == 1 && huge.kv_bytes > 1024 * mib,
          "Large user-supplied limits must not wrap the estimate");
}
} // namespace

int main() try {
  check_layout();
  check_budget();
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
