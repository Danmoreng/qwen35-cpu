#pragma once
#include "server_memory.h"
#include "server_tuning_probe.h"
#include "server_tuning_cache.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#ifdef __linux__
#include <sched.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace qwen35x::server {
#ifdef __linux__
inline std::filesystem::path batch_cgroup() {
  const std::filesystem::path root = "/sys/fs/cgroup";
  std::string line;
  std::ifstream groups("/proc/self/cgroup");
  while (std::getline(groups, line))
    if (line.starts_with("0::/") && line.find("..") == std::string::npos)
      return root / std::filesystem::path(line.substr(3)).relative_path();
  return root;
}
#endif

inline std::uint64_t batch_available_memory() {
  std::uint64_t available = std::numeric_limits<std::uint64_t>::max();
#ifdef __linux__
  std::ifstream mem("/proc/meminfo");
  std::string line;
  while (std::getline(mem, line)) {
    if (line.starts_with("MemAvailable:")) {
      std::istringstream values(line.substr(13));
      std::uint64_t kib;
      if (values >> kib)
        available = kib * 1024;
      break;
    }
  }
  for (auto path = batch_cgroup(); path.has_relative_path(); path = path.parent_path()) {
    std::uint64_t maximum, used;
    if (std::ifstream(path / "memory.max") >> maximum && std::ifstream(path / "memory.current") >> used)
      available = std::min(available, maximum > used ? maximum - used : std::uint64_t(0));
    if (path == "/sys/fs/cgroup")
      break;
  }
#elif defined(_WIN32)
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof(memory);
  if (GlobalMemoryStatusEx(&memory))
    available = std::min(memory.ullAvailPhys, memory.ullAvailPageFile);
#endif
  return available;
}
inline unsigned batch_cpu_capacity() {
  auto n = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
    n = std::max(1, CPU_COUNT(&mask));
  // Read the task's effective v2 quota, including any tighter ancestor.
  const std::filesystem::path root = "/sys/fs/cgroup";
  auto path = batch_cgroup();
  for (;;) {
    long long quota = 0, period = 0;
    if (std::ifstream(path / "cpu.max") >> quota >> period && quota > 0 && period > 0)
      n = static_cast<unsigned>(std::min<long long>(n, std::max(1LL, (quota + period - 1) / period)));
    if (path == root || !path.has_relative_path())
      break;
    path = path.parent_path();
  }
#elif defined(_WIN32)
  DWORD_PTR process_mask = 0, system_mask = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask)) {
    unsigned count = 0;
    while (process_mask) {
      process_mask &= process_mask - 1;
      ++count;
    }
    if (count)
      n = count;
  }
#endif
  return n;
}

struct TuningOptions {
  std::string profile = "auto";
  unsigned budget_ms = 6000;
  bool fixed_residents = false, fixed_prefill = false, tune_chunk = false, refresh = false;
  std::filesystem::path cache_dir = default_tuning_cache_dir();
};

struct BatchTuning {
  unsigned cpus = 1;
  ThreadChoice choice{1, {"system", {}}};
  std::size_t width = 1, residents = 1, prefill_chunk = 0, prefill_requests = 1;
  std::string profile, cache = "skipped";
  unsigned budget_ms = 0, discarded_probes = 0;
  bool budget_exhausted = false, placement_failed = false;
  double elapsed_ms = 0;
  Json topology, memory;
  Json probes = Json::array(), chunk_probes = Json::array();

  bool cacheable(bool auto_threads) const {
    // A width sweep may complete after the longer thread workload timed
    // out. Do not persist a CPU selection that was never measured.
    if (auto_threads)
      return std::any_of(probes.begin(), probes.end(), [](const Json &p) {
        return p.is_object() && p.contains("phase") && p.at("phase") == "threads";
      });
    return !probes.empty() || !chunk_probes.empty();
  }

  Json selection() const {
    return {{"threads", choice.threads}, {"placement", {{"name", choice.placement.name}, {"cpus", choice.placement.cpus}}},
            {"batch_width", width}, {"prefill_chunk", prefill_chunk}, {"prefill_requests", prefill_requests},
            {"probes", probes}, {"chunk_probes", chunk_probes}, {"budget_exhausted", budget_exhausted},
            {"discarded_probes", discarded_probes}};
  }
  Json report() const {
    auto result = selection();
    result.update(Json{{"cpu_capacity", cpus}, {"residents", residents}, {"profile", profile}, {"cache", cache},
        {"topology", topology}, {"memory", memory}, {"budget_ms", budget_ms}, {"elapsed_ms", elapsed_ms},
        {"placement_failed", placement_failed}});
    return result;
  }
};

inline std::string resolve_profile(std::string_view profile, bool qev) {
  if (profile == "auto") return qev ? "decision" : "latency";
  if (profile == "decode" || profile == "decode-long" || profile == "prefill") {
    if (qev) throw std::runtime_error("Prefill and decode profiles require a text generation model");
    return std::string(profile);
  }
  if (profile == "decision" && !qev) throw std::runtime_error("Decision profile requires a Qev model");
  if (profile != "decision" && profile != "throughput" && profile != "latency")
    throw std::runtime_error("Invalid tuning profile");
  return std::string(profile);
}

inline Json tuning_inputs(const CpuLoadOptions &load, bool qev) {
  auto dir = std::filesystem::path(load.model_dir);
  Json files = Json::array({tuning_file_identity(tuning_executable_path()),
                            tuning_file_identity(load.cpu_q4_h128_path), tuning_file_identity(dir / "config.json")});
  if (!load.mtp_weights_path.empty()) files.push_back(tuning_file_identity(load.mtp_weights_path));
  if (qev) files.push_back(tuning_file_identity(dir / "qev_config.json"));
  for (const auto &file : files) if (file.is_null()) return nullptr;
  return files;
}

// Only restore choices valid for today's affinity and memory limits. Never
// accept a CPU mask, thread count or request limit solely from a cache file.
inline bool restore_selection(BatchTuning &out, const Json &saved, const std::vector<ThreadChoice> &choices,
    std::size_t limit, std::size_t fixed_width, bool tune_prefill, bool tune_chunk) try {
  for (const auto *key : {"threads", "batch_width", "prefill_requests", "prefill_chunk"})
    if (!saved.at(key).is_number_integer()) return false;
  const auto &placement = saved.at("placement");
  auto it = std::find_if(choices.begin(), choices.end(), [&](const ThreadChoice &c) {
    return saved.at("threads") == c.threads && placement.at("name") == c.placement.name &&
           placement.at("cpus") == Json(c.placement.cpus);
  });
  const auto width = saved.at("batch_width").get<std::size_t>();
  const auto prefill = saved.at("prefill_requests").get<std::size_t>();
  const auto chunk = saved.at("prefill_chunk").get<std::size_t>();
  if (it == choices.end() || !width ||
      (fixed_width ? width != fixed_width : (width > limit || (width & (width - 1)))) ||
      (tune_prefill ? (prefill != std::min<std::size_t>(width, 4)) : prefill != out.prefill_requests) ||
      (chunk != out.prefill_chunk && !(tune_chunk && chunk == 128)) ||
      !saved.at("probes").is_array() || !saved.at("chunk_probes").is_array() ||
      !saved.at("budget_exhausted").is_boolean() || !saved.at("discarded_probes").is_number_integer()) return false;
  out.choice = *it;
  out.width = width;
  out.prefill_chunk = chunk;
  out.prefill_requests = prefill;
  out.probes = saved.at("probes");
  out.chunk_probes = saved.at("chunk_probes");
  out.budget_exhausted = saved.at("budget_exhausted");
  out.discarded_probes = saved.at("discarded_probes");
  return true;
} catch (const Json::exception &) { return false; }

// Probes share the loaded weights with the eventual server. Only one private
// scheduler is alive at a time. Never use client prompts for calibration.
inline BatchTuning tune_batches(const std::shared_ptr<const CpuModel> &model, CpuEngineConfig &serving,
    const CpuLoadOptions &load, const TuningOptions &options, std::size_t fixed_width,
    std::span<const std::int32_t> decision_ids, bool selected_head) {
  const auto start = TuneClock::now();
  const auto budget = std::chrono::milliseconds(options.budget_ms);
  const auto deadline = start + budget;
  BatchTuning out;
  out.budget_ms = options.budget_ms;
  const bool decision = !decision_ids.empty();
  out.profile = resolve_profile(options.profile, decision);
  const bool tune_threads = serving.threads == 0;
  const bool tune_prefill = decision && selected_head && !fixed_width && !options.fixed_prefill;
  const bool tune_chunk = decision && selected_head && options.tune_chunk && serving.max_context >= 74;
  out.cpus = batch_cpu_capacity();
  auto topology = detect_topology(out.cpus);
  out.cpus = std::max(1u, std::min(out.cpus, topology.logical));
  out.topology = topology.report();
  auto planned = serving;
  if (tune_prefill) planned.max_prefill_requests = 4;
  if (tune_chunk && planned.max_context <= 128) planned.prefill_chunk_size = 128;
  const auto memory = model_memory_plan(*model, planned, batch_available_memory());
  out.memory = memory.report();
  // Respect an explicitly requested resident count or offline width. Only
  // automatic widths are capped by our estimate, including with fixed residents.
  if (!options.fixed_residents)
    serving.max_resident_requests = std::max(memory.resident_limit, fixed_width);
  out.residents = serving.max_resident_requests;
  serving.max_decode_batch_size = std::min(serving.max_decode_batch_size, out.residents);
  const auto limit = std::min<std::size_t>(16, memory.resident_limit);
  const auto choices = thread_choices(topology, out.cpus, serving.threads, out.profile == "prefill");
  out.choice = choices.front();
  out.width = fixed_width ? fixed_width : 1;
  out.prefill_requests = serving.max_prefill_requests;
  out.prefill_chunk = serving.prefill_chunk_size;
  const bool measure = memory.fits_one && (tune_threads || !fixed_width || tune_chunk);
  Json key;
  if (measure && !options.cache_dir.empty()) {
    auto files = tuning_inputs(load, decision);
    if (!files.is_null())
      key = {{"files", std::move(files)}, {"cpu", topology.identity}, {"capacity", out.cpus},
             {"backend", static_cast<int>(model->backend())}, {"profile", out.profile},
             {"budget_ms", out.budget_ms}, {"decision", decision}, {"selected_head", selected_head},
             {"context", serving.max_context}, {"residents", out.residents}, {"limit", limit},
             {"prefix", serving.max_prefix_bytes}, {"threads", serving.threads}, {"width", fixed_width},
             {"chunk", out.prefill_chunk}, {"tune_chunk", tune_chunk}, {"tune_prefill", tune_prefill},
             {"prefill_requests", out.prefill_requests}};
    if (!options.refresh)
      if (auto saved = read_tuning_cache(options.cache_dir, key);
          saved && restore_selection(out, *saved, choices, limit, fixed_width, tune_prefill, tune_chunk))
        out.cache = "hit";
  }
  if (measure && out.cache != "hit") {
    const auto context = serving.max_context;
    const auto outputs = decision ? 1u : std::min<std::size_t>(5, context);
    const auto prompt = std::min<std::size_t>(decision ? 74 : 48, context - outputs + 1);
    const ProbeWorkload workload{decision_ids, selected_head, prompt, outputs};
    auto probe = [&](const ThreadChoice &choice, const ProbeWorkload &work, std::size_t width,
                     const char *phase, TuneClock::time_point until) -> std::pair<double, double> {
      auto cfg = serving;
      if (tune_prefill) cfg.max_prefill_requests = std::min<std::size_t>(width, 4);
      auto sample = measure_group(model, cfg, choice, work, width, until);
      if (!sample) {
        ++out.discarded_probes;
        if (TuneClock::now() >= deadline) out.budget_exhausted = true;
        return {};
      }
      sample->record["phase"] = phase;
      out.probes.push_back(std::move(sample->record));
      return {sample->rate, sample->group_seconds};
    };
    // Latency and decision profiles optimize a single active request first.
    // Throughput uses a small concurrent group, independent of the width sweep.
    double single_rate = 0;
    if (tune_threads) {
      const auto thread_end = (fixed_width && !tune_chunk) ? deadline : start + budget / 2;
      const auto width = out.profile == "throughput"
          ? std::min<std::size_t>(2, fixed_width ? std::min(limit, fixed_width) : limit) : 1;
      auto thread_work = workload;
      if (out.profile == "decode" || out.profile == "decode-long")
        thread_work = ProbeWorkload::greedy_decode(context, out.profile == "decode-long");
      if (out.profile == "prefill") thread_work = ProbeWorkload::prompt_processing(context);
      // Include a longer ticket with a partial final group for Qev latency.
      // Width probes below exercise short, shareable decision prompts.
      if (out.profile == "decision") thread_work.prompt = std::min<std::size_t>(173, context);
      double best = 0, best_group_seconds = 0;
      for (const auto &choice : choices) {
        if (TuneClock::now() >= thread_end) { out.budget_exhausted = true; break; }
        // Discard a very slow candidate rather than letting it consume the
        // rest of the sweep. Allow twice the incumbent's four-window cost.
        auto until = thread_end;
        if (best > 0) {
          const auto allowance = std::chrono::duration<double>(8.0 * best_group_seconds);
          until = std::min(until, TuneClock::now() + std::chrono::duration_cast<TuneClock::duration>(allowance));
        }
        const auto [rate, group_seconds] = probe(choice, thread_work, width, "threads", until);
        if (rate > best * 1.03) {
          out.choice = choice;
          best = rate;
          best_group_seconds = group_seconds;
        }
      }
      if (width == 1 && !thread_work.decode_only && !thread_work.prefill_only &&
          thread_work.prompt == workload.prompt && !tune_chunk)
        single_rate = best;
    }
    // Preserve the two-ended short Qev chunk check. An incomplete comparison
    // must keep the original schedule, even if the first length was faster.
    if (tune_chunk) {
      const auto upper = std::min<std::size_t>(128, context);
      auto chunk_rate = [&](std::size_t length, std::size_t chunk) {
        auto cfg = serving;
        cfg.prefill_chunk_size = chunk;
        auto work = workload;
        work.prompt = length;
        auto sample = measure_group(model, cfg, out.choice, work, 1, deadline);
        if (!sample) {
          ++out.discarded_probes;
          if (TuneClock::now() >= deadline) out.budget_exhausted = true;
          return 0.0;
        }
        out.chunk_probes.push_back({{"prompt_tokens", length}, {"chunk", chunk},
                                    {"decisions_per_second", sample->rate}});
        return sample->rate;
      };
      const auto baseline = chunk_rate(74, 0), fixed = chunk_rate(74, 128);
      bool faster = baseline > 0 && fixed > 1.03 * baseline;
      if (upper > 74) {
        const auto fixed_upper = chunk_rate(upper, 128), baseline_upper = chunk_rate(upper, 0);
        faster = faster && baseline_upper > 0 && fixed_upper > 1.03 * baseline_upper;
      }
      if (faster) out.prefill_chunk = serving.prefill_chunk_size = 128;
    }
    if (!fixed_width) {
      double best = single_rate;
      for (auto width : {1u, 2u, 4u, 8u, 16u}) {
        if (width == 1 && single_rate > 0) continue;
        if (width > limit) break;
        if (TuneClock::now() >= deadline) { out.budget_exhausted = true; break; }
        const auto rate = probe(out.choice, workload, width, "width", deadline).first;
        if (rate > best * 1.03) {
          best = rate;
          out.width = width;
          if (tune_prefill) out.prefill_requests = std::min<std::size_t>(width, 4);
        }
      }
    }
    if (options.cache_dir.empty()) out.cache = "off";
    else if (out.cacheable(tune_threads))
      out.cache = write_tuning_cache(options.cache_dir, key, out.selection()) ? "stored" : "unavailable";
  }
  serving.threads = out.choice.threads;
  serving.prefill_chunk_size = out.prefill_chunk;
  serving.max_prefill_requests = out.prefill_requests;
  out.elapsed_ms = std::chrono::duration<double, std::milli>(TuneClock::now() - start).count();
  return out;
}
} // namespace qwen35x::server
