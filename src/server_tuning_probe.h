#pragma once
#include "server_cpu_topology.h"
#include <array>
#include <chrono>
#include <optional>

namespace qwen35x::server {
struct ThreadChoice {
  int threads;
  CpuPlacement placement;
};

inline std::vector<unsigned> owner_cpus(const CpuPlacement &placement) {
  if (placement.name == "physical-pinned" && !placement.cpus.empty())
    return {placement.cpus.front()};
  return placement.cpus;
}

inline bool bind_workers(CpuEngine &engine, const CpuPlacement &placement) {
  if (placement.name == "physical-pinned") return affinity::pin_workers(engine, placement.cpus);
  return placement.cpus.empty() || engine.initialize_workers([](const void *context) noexcept {
    return bind_current_cpu_set(static_cast<const CpuPlacement *>(context)->cpus);
  }, &placement);
}

// A thread count alone is ambiguous on a machine with SMT or multiple LLCs.
// Keep a scheduler-managed candidate and a smaller alternative for machines
// with just one cache domain or an externally restricted affinity mask.
inline std::vector<ThreadChoice> thread_choices(const CpuTopology &topology, unsigned cap, int fixed,
                                                bool prefill = false) {
  if (fixed) return {{fixed, {"system", {}}}};
  std::vector<ThreadChoice> choices;
  // Large prompt probes can exhaust the tuning budget. Try one worker per
  // physical core early, retaining the shared mask and OS alternatives.
  if (prefill) {
    for (const auto &p : topology.candidates)
      if (p.name == "physical" && p.cpus.size() > 1)
        choices.push_back({static_cast<int>(p.cpus.size()), {"physical-pinned", p.cpus}});
  }
  for (const auto &p : topology.candidates) {
    if (p.name == "logical") continue;
    if (choices.size() == 5) break;
    choices.push_back({static_cast<int>(p.cpus.size()), p});
  }
  const int count = static_cast<int>(std::min(cap, topology.physical ? topology.physical : 8u));
  if (count > 2) choices.push_back({count / 2, {"system", {}}});
  choices.push_back({count, {"system", {}}});
  // An all-SMT executor can spend most of a short calibration waiting at
  // barriers. Try it last, after giving physical and OS placement a chance.
  for (const auto &p : topology.candidates)
    if (p.name == "logical") choices.push_back({static_cast<int>(p.cpus.size()), p});
  if (!topology.physical && cap > static_cast<unsigned>(count))
    choices.push_back({static_cast<int>(cap), {"system", {}}});
  return choices;
}

using TuneClock = std::chrono::steady_clock;
struct ProbeWorkload {
  std::span<const std::int32_t> options;
  bool selected;
  std::size_t prompt, outputs;
  bool decode_only = false;
  bool prefill_only = false;

  static ProbeWorkload prompt_processing(std::size_t context) {
    if (!context) throw std::runtime_error("Prefill calibration requires a nonempty context");
    return {{}, false, std::min<std::size_t>(512, context), 1, false, true};
  }

  static ProbeWorkload greedy_decode(std::size_t context, bool sustained = false) {
    if (context < 2) throw std::runtime_error("Decode calibration requires at least two context positions");
    // The first output belongs to prefill. Reserve a prompt position even
    // for small contexts, then fit the remaining decode steps.
    const auto forwards = std::min<std::size_t>(sustained ? 127 : 8, context - 1);
    const auto prompt = std::min<std::size_t>(sustained ? 512 : 8, context - forwards);
    return {{}, false, prompt, forwards + 1, true};
  }

  CpuRequestSpec request(std::size_t row, std::size_t length) const {
    CpuRequestSpec spec;
    constexpr std::array<int, 8> sample{785, 2747, 315, 279, 3170, 1495, 374, 220};
    for (std::size_t i = 0; i < length; ++i) spec.prompt_tokens.push_back(sample[(i + row) % sample.size()]);
    spec.max_new_tokens = outputs;
    // Match /v1/chat/completions, including its unrestricted sampling path.
    spec.sampling = SamplingOptions{decode_only || prefill_only ? 0.0F : 1.0F, 1.0F, 0, 1.0F, -1};
    if (!options.empty()) {
      spec.forced_output_tokens = {options.front()};
      if (selected) {
        spec.selected_logit_tokens.assign(options.begin(), options.begin() + std::min<std::size_t>(3, options.size()));
        spec.selected_logits_callback = [](void *, std::size_t, std::int32_t, const float *, std::size_t,
                                           std::string &) { return true; };
      }
    }
    return spec;
  }
};

struct ProbeResult {
  double rate, group_seconds;
  Json record;
};

// Measure one complete request group through the same admission, prefill,
// sampling and decode scheduler as the server. Never time a partial window.
inline std::optional<ProbeResult> measure_group(const std::shared_ptr<const CpuModel> &model,
    CpuEngineConfig cfg, const ThreadChoice &choice, const ProbeWorkload &work,
    std::size_t width, TuneClock::time_point deadline) {
  if (TuneClock::now() >= deadline) return std::nullopt;
  CpuAffinity owner(choice.placement.cpus);
  if (!owner.applied()) return std::nullopt;
  cfg.threads = choice.threads;
  std::string error;
  auto engine = CpuEngine::create(model, cfg, error);
  // Large pools can exceed OS thread quotas even when a smaller one works.
  // The chosen serving configuration is checked separately at startup.
  if (!engine || !bind_workers(*engine, choice.placement)) return std::nullopt;
  // Bind the owner after creation so newly spawned workers can inherit the
  // whole pool on systems where affinity is inherited from the parent.
  CpuAffinity pinned_owner(choice.placement.name == "physical-pinned"
      ? owner_cpus(choice.placement) : std::vector<unsigned>{});
  if (!pinned_owner.applied()) return std::nullopt;
  std::vector<CpuRequestSpec> requests;
  for (std::size_t row = 0; row < width; ++row) requests.push_back(work.request(row, work.prompt));
  std::array<double, 3> samples{}, decode_rates{};
  CpuEngineStats warm;
  for (int pass = -1; pass < 3; ++pass) {
    const auto start = TuneClock::now();
    if (start >= deadline) return std::nullopt;
    std::vector<CpuRequestId> ids;
    for (const auto &spec : requests) {
      auto id = engine->submit(spec, error);
      if (!id) throw std::runtime_error(error);
      ids.push_back(id);
    }
    std::size_t remaining = ids.size();
    std::optional<TuneClock::time_point> decode_start;
    while (remaining) {
      // The soft deadline can overrun by one non-interruptible scheduler step.
      if (TuneClock::now() >= deadline) return std::nullopt;
      bool progressed = false;
      if (!engine->step(progressed, error)) throw std::runtime_error(error);
      if (!progressed) throw std::runtime_error("Tuning scheduler stalled");
      for (auto &id : ids) {
        if (!id) continue;
        CpuRequestResult result;
        if (!engine->result(id, result)) throw std::runtime_error("Missing tuning result");
        if (result.status == CpuRequestStatus::failed) throw std::runtime_error(result.error);
        // The first generated token belongs to prefill. Start the B1 clock
        // only after it, including scheduling and selection on every step.
        if (work.decode_only && !decode_start && result.status == CpuRequestStatus::decode)
          decode_start = TuneClock::now();
        if (result.status != CpuRequestStatus::complete) continue;
        if (work.prefill_only && (width != 1 || result.cached_prefix_tokens ||
            result.prefill_tokens != work.prompt || result.decode_forwards != 0))
          throw std::runtime_error("Expected uncached single-request prefill");
        if (work.decode_only) {
          if (width != 1 || !decode_start || result.cached_prefix_tokens ||
              result.prefill_tokens != work.prompt || result.decode_forwards != work.outputs - 1)
            throw std::runtime_error("Expected uncached single-request decode");
          const auto elapsed = std::chrono::duration<double>(TuneClock::now() - *decode_start).count();
          if (pass >= 0) decode_rates[pass] = result.decode_forwards / std::max(elapsed, 1e-9);
        }
        if (result.generated_tokens != work.outputs || !engine->release(id))
          throw std::runtime_error("Incomplete tuning request");
        id = 0;
        --remaining;
      }
    }
    const auto seconds = std::chrono::duration<double>(TuneClock::now() - start).count();
    if (pass < 0) warm = engine->stats();
    else samples[pass] = width * work.outputs / std::max(seconds, 1e-9);
  }
  std::sort(samples.begin(), samples.end());
  const auto stats = engine->stats();
  ProbeResult result{samples[1], width * work.outputs / samples[1],
      {{"threads", choice.threads}, {"placement", choice.placement.name},
      {"width", width}, {"prompt_tokens", work.prompt}, {"outputs", work.outputs},
      {"prefill_requests", cfg.max_prefill_requests}, {"chunk", cfg.prefill_chunk_size},
      {"positions_per_second", samples[1]}, {"min_positions_per_second", samples.front()},
      {"max_positions_per_second", samples.back()}, {"median_group_ms", width * work.outputs * 1000.0 / samples[1]},
      {"shared_prefill_ticks", stats.shared_prefill_ticks - warm.shared_prefill_ticks},
      {"batch_ticks", stats.batch_ticks - warm.batch_ticks}}};
  if (work.prefill_only) {
    result.rate = work.prompt / result.group_seconds;
    result.record["prefill_tokens_per_second"] = result.rate;
    result.record["cached_prefix_tokens"] = 0;
  } else if (work.decode_only) {
    std::sort(decode_rates.begin(), decode_rates.end());
    result.rate = decode_rates[1];
    result.record["decode_tokens_per_second"] = result.rate;
    result.record["decode_forwards"] = work.outputs - 1;
    result.record["cached_prefix_tokens"] = 0;
  }
  return result;
}
} // namespace qwen35x::server
