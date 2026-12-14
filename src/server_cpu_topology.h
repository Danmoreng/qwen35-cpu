#pragma once
#include "server_protocol.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace qwen35x::server {
struct CpuPlacement {
  std::string name;
  std::vector<unsigned> cpus;
};

struct CpuTopology {
  unsigned logical = 0, physical = 0;
  std::string identity;
  std::vector<CpuPlacement> candidates;
  Json smt_siblings = Json::array(), l3_groups = Json::array(), efficiency_classes = Json::array();

  Json report() const {
    Json sets = Json::array();
    for (const auto &p : candidates) sets.push_back({{"name", p.name}, {"cpus", p.cpus}});
    return {{"logical", logical}, {"physical", physical}, {"smt_siblings", smt_siblings}, {"l3_groups", l3_groups},
            {"efficiency_classes", efficiency_classes}, {"candidates", sets}};
  }
};

namespace topology {
struct Core {
  std::vector<unsigned> siblings;
  unsigned efficiency = 0;
};
struct L3 {
  std::vector<unsigned> cpus;
  std::uint64_t bytes = 0;
};

// Each list contains only allowed CPU IDs. Ordering also determines which
// CPUs are retained if the process has a quota smaller than its affinity.
inline CpuTopology rank(unsigned capacity, std::string model, std::vector<Core> cores, std::vector<L3> caches) {
  CpuTopology out;
  if (cores.empty()) {
    out.logical = capacity;
    out.identity = model + ":unbound:" + std::to_string(capacity);
    return out;
  }
  std::sort(cores.begin(), cores.end(), [](const Core &a, const Core &b) {
    if (a.efficiency != b.efficiency) return a.efficiency > b.efficiency;
    return a.siblings.front() < b.siblings.front();
  });
  std::sort(caches.begin(), caches.end(), [](const L3 &a, const L3 &b) {
    if (a.bytes != b.bytes) return a.bytes > b.bytes;
    if (a.cpus.size() != b.cpus.size()) return a.cpus.size() > b.cpus.size();
    return a.cpus.front() < b.cpus.front();
  });
  std::map<unsigned, std::vector<unsigned>> classes;
  std::vector<unsigned> physical, smt;
  for (const auto &core : cores) {
    physical.push_back(core.siblings.front());
    classes[core.efficiency].push_back(core.siblings.front());
    smt.insert(smt.end(), core.siblings.begin() + 1, core.siblings.end());
    if (core.siblings.size() > 1) out.smt_siblings.push_back(core.siblings);
  }
  out.physical = static_cast<unsigned>(physical.size());
  out.logical = out.physical + static_cast<unsigned>(smt.size());
  for (const auto &[level, cpus] : classes)
    out.efficiency_classes.push_back({{"class", level}, {"cores", cpus}});
  auto add = [&](std::string name, std::vector<unsigned> cpus) {
    if (cpus.size() > capacity) cpus.resize(capacity);
    if (cpus.empty()) return;
    for (const auto &old : out.candidates) if (old.cpus == cpus) return;
    out.candidates.push_back({std::move(name), std::move(cpus)});
  };
  std::vector<CpuPlacement> domains;
  for (const auto &cache : caches) {
    out.l3_groups.push_back({{"bytes", cache.bytes}, {"cpus", cache.cpus}});
    std::vector<unsigned> ids;
    for (auto cpu : physical)
      if (std::find(cache.cpus.begin(), cache.cpus.end(), cpu) != cache.cpus.end()) ids.push_back(cpu);
    if (!ids.empty()) domains.push_back({"l3-" + std::to_string(cache.cpus.front()), std::move(ids)});
  }
  if (domains.size() > 1) {
    add(domains.front().name, domains.front().cpus);
    // Test a half-width pool across the L3 domains before the more expensive
    // all-core probe. Only use complete rounds of allowed physical cores.
    auto per_domain = std::min<std::size_t>(capacity, physical.size() / 2) / domains.size();
    for (const auto &domain : domains) per_domain = std::min(per_domain, domain.cpus.size());
    std::vector<unsigned> balanced;
    for (const auto &domain : domains)
      balanced.insert(balanced.end(), domain.cpus.begin(), domain.cpus.begin() + per_domain);
    std::sort(balanced.begin(), balanced.end());
    if (std::adjacent_find(balanced.begin(), balanced.end()) == balanced.end())
      add("l3-balanced", std::move(balanced));
  }
  add("physical", physical);
  if (classes.size() > 1) add("performance", classes.rbegin()->second);
  // A single shared cache can saturate its memory channels before every
  // physical core is busy. Compare a smaller bound pool with OS placement.
  if (domains.size() == 1 && domains.front().cpus == physical && classes.size() == 1) {
    const auto count = std::min<std::size_t>(capacity, physical.size());
    if (count >= 4)
      add("physical-compact", {physical.begin(), physical.begin() + (2 * count + 1) / 3});
  }
  for (auto &domain : domains) add(domain.name, std::move(domain.cpus));
  physical.insert(physical.end(), smt.begin(), smt.end());
  add("logical", std::move(physical));
  out.identity = model + ":" + out.report().dump();
  return out;
}

#if defined(_WIN32)
using Mask = DWORD_PTR;
inline bool current_mask(Mask &allowed) noexcept {
  // A flattened mask cannot represent multiple processor groups. Also defer
  // to explicitly assigned Windows CPU sets rather than overriding those.
  Mask process{}, system{};
  GROUP_AFFINITY thread{};
  if (GetActiveProcessorGroupCount() != 1 ||
      !GetProcessAffinityMask(GetCurrentProcess(), &process, &system) ||
      !GetThreadGroupAffinity(GetCurrentThread(), &thread)) return false;
#if _WIN32_WINNT >= 0x0A00
  ULONG count{};
  if (!GetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0, &count) || count ||
      !GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count) || count) return false;
#endif
  allowed = process & thread.Mask;
  return allowed != 0;
}
inline bool bind(const std::vector<unsigned> &ids, Mask &previous) noexcept {
  Mask selected{}, allowed{};
  if (!current_mask(allowed)) return false;
  for (auto cpu : ids) {
    if (cpu >= sizeof(Mask) * 8) return false;
    selected |= Mask{1} << cpu;
  }
  if (!selected || (selected & allowed) != selected) return false;
  previous = SetThreadAffinityMask(GetCurrentThread(), selected);
  return previous != 0;
}
inline void restore(Mask previous) noexcept { SetThreadAffinityMask(GetCurrentThread(), previous); }
inline void read(std::string &model, std::vector<Core> &cores, std::vector<L3> &caches) {
  SYSTEM_INFO info{};
  GetNativeSystemInfo(&info);
  model = "windows:" + std::to_string(info.wProcessorArchitecture) + ":" +
          std::to_string(info.wProcessorLevel) + ":" + std::to_string(info.wProcessorRevision);
  Mask allowed{};
  if (!current_mask(allowed)) return;
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
  std::vector<unsigned char> data(bytes);
  using Entry = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
  if (!bytes || !GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<Entry *>(data.data()), &bytes))
    return;
  auto ids = [allowed](Mask mask) {
    std::vector<unsigned> cpus;
    for (unsigned i = 0; i < sizeof(Mask) * 8; ++i)
      if (mask & allowed & (Mask{1} << i)) cpus.push_back(i);
    return cpus;
  };
  for (DWORD i = 0; i < bytes;) {
    const auto &entry = *reinterpret_cast<const Entry *>(data.data() + i);
    if (entry.Relationship == RelationProcessorCore && entry.Processor.GroupCount) {
      auto cpus = ids(entry.Processor.GroupMask[0].Mask);
      if (!cpus.empty()) cores.push_back({std::move(cpus), entry.Processor.EfficiencyClass});
    } else if (entry.Relationship == RelationCache && entry.Cache.Level == 3) {
      auto cpus = ids(entry.Cache.GroupMask.Mask);
      if (!cpus.empty()) caches.push_back({std::move(cpus), entry.Cache.CacheSize});
    }
    i += entry.Size;
  }
}
#elif defined(__linux__)
using Mask = cpu_set_t;
inline bool current_mask(Mask &allowed) noexcept { return sched_getaffinity(0, sizeof(allowed), &allowed) == 0; }
inline bool bind(const std::vector<unsigned> &ids, Mask &previous) noexcept {
  if (ids.empty() || !current_mask(previous)) return false;
  Mask selected{};
  for (auto cpu : ids) {
    if (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &previous)) return false;
    CPU_SET(cpu, &selected);
  }
  return sched_setaffinity(0, sizeof(selected), &selected) == 0;
}
inline void restore(const Mask &previous) noexcept { sched_setaffinity(0, sizeof(previous), &previous); }
inline void read(std::string &model, std::vector<Core> &cores, std::vector<L3> &caches) {
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line))
    if (line.starts_with("model name")) { model = line; break; }
  Mask allowed{};
  if (!current_mask(allowed)) return;
  std::map<std::string, Core> siblings;
  std::map<std::string, L3> groups;
  for (unsigned cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &allowed)) continue;
    const auto base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    std::string list;
    if (!(std::ifstream(base + "/topology/thread_siblings_list") >> list)) return;
    auto &core = siblings[list];
    core.siblings.push_back(cpu);
    if (!(std::ifstream(base + "/cpu_capacity") >> core.efficiency))
      std::ifstream(base + "/topology/core_type") >> core.efficiency;
    for (unsigned i = 0; i < 16; ++i) {
      const auto root = base + "/cache/index" + std::to_string(i) + "/";
      unsigned level;
      if (!(std::ifstream(root + "level") >> level)) break;
      if (level != 3 || !(std::ifstream(root + "shared_cpu_list") >> list)) continue;
      auto &group = groups[list];
      group.cpus.push_back(cpu);
      std::uint64_t value;
      char suffix;
      if (std::ifstream(root + "size") >> value >> suffix)
        group.bytes = value * (suffix == 'M' ? 1024 * 1024 : 1024);
      break;
    }
  }
  for (auto &[key, core] : siblings) cores.push_back(std::move(core));
  for (auto &[key, group] : groups) caches.push_back(std::move(group));
}
#else
using Mask = unsigned;
inline bool bind(const std::vector<unsigned> &, Mask &) noexcept { return false; }
inline void restore(Mask) noexcept {}
inline void read(std::string &, std::vector<Core> &, std::vector<L3> &) {}
#endif
} // namespace topology

inline CpuTopology detect_topology(unsigned capacity) {
  std::string model;
  std::vector<topology::Core> cores;
  std::vector<topology::L3> caches;
  topology::read(model, cores, caches);
  return topology::rank(capacity, std::move(model), std::move(cores), std::move(caches));
}

// Permanent binding is only for the lifetime of a private executor worker.
inline bool bind_current_cpu_set(const std::vector<unsigned> &cpus) noexcept {
  topology::Mask previous{};
  return cpus.empty() || topology::bind(cpus, previous);
}
class CpuAffinity {
  topology::Mask previous_{};
  bool bound_, applied_;
public:
  explicit CpuAffinity(const std::vector<unsigned> &cpus) noexcept
      : bound_(!cpus.empty() && topology::bind(cpus, previous_)), applied_(cpus.empty() || bound_) {}
  CpuAffinity(const CpuAffinity &) = delete;
  CpuAffinity &operator=(const CpuAffinity &) = delete;
  ~CpuAffinity() { if (bound_) topology::restore(previous_); }
  bool applied() const noexcept { return applied_; }
};
} // namespace qwen35x::server
