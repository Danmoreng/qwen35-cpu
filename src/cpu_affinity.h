#pragma once
#include "qwen35x/runtime/cpu_engine.h"
#include <atomic>
#include <span>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace qwen35x::affinity {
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
inline bool bind(std::span<const unsigned> ids, Mask &previous) noexcept {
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
#elif defined(__linux__)
using Mask = cpu_set_t;
inline bool current_mask(Mask &allowed) noexcept { return sched_getaffinity(0, sizeof(allowed), &allowed) == 0; }
inline bool bind(std::span<const unsigned> ids, Mask &previous) noexcept {
  if (ids.empty() || !current_mask(previous)) return false;
  Mask selected{};
  for (auto cpu : ids) {
    if (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &previous)) return false;
    CPU_SET(cpu, &selected);
  }
  return sched_setaffinity(0, sizeof(selected), &selected) == 0;
}
inline void restore(const Mask &previous) noexcept { sched_setaffinity(0, sizeof(previous), &previous); }
#else
using Mask = unsigned;
inline bool bind(std::span<const unsigned>, Mask &) noexcept { return false; }
inline void restore(Mask) noexcept {}
#endif

// Permanent binding is only for the lifetime of a private executor worker.
inline bool bind_current_cpu_set(const std::vector<unsigned> &cpus) noexcept {
  Mask previous{};
  return cpus.empty() || affinity::bind(cpus, previous);
}
class CpuAffinity {
  Mask previous_{};
  bool bound_, applied_;
public:
  explicit CpuAffinity(const std::vector<unsigned> &cpus) noexcept
      : bound_(!cpus.empty() && affinity::bind(cpus, previous_)), applied_(cpus.empty() || bound_) {}
  CpuAffinity(const CpuAffinity &) = delete;
  CpuAffinity &operator=(const CpuAffinity &) = delete;
  ~CpuAffinity() { if (bound_) restore(previous_); }
  bool applied() const noexcept { return applied_; }
};

// Reserve the first CPU for the calling thread. The engine runs the callback
// exactly once on each private worker, in unspecified order.
inline bool pin_workers(CpuEngine &engine, std::span<const unsigned> cpus) {
  if (cpus.empty()) return false;
  struct Assignment {
    std::span<const unsigned> cpus;
    mutable std::atomic<std::size_t> next{1};
  } assignment{cpus};
  return engine.initialize_workers([](const void *context) noexcept {
    const auto &job = *static_cast<const Assignment *>(context);
    const auto i = job.next.fetch_add(1, std::memory_order_relaxed);
    Mask previous{};
    return i < job.cpus.size() && affinity::bind(job.cpus.subspan(i, 1), previous);
  }, &assignment) && assignment.next.load() == cpus.size();
}

inline std::vector<unsigned> allowed_cpus() {
  std::vector<unsigned> ids;
#if defined(_WIN32) || defined(__linux__)
  Mask allowed{};
  if (!current_mask(allowed)) return ids;
#if defined(_WIN32)
  for (unsigned i = 0; i < sizeof(Mask) * 8; ++i)
    if (allowed & (Mask{1} << i)) ids.push_back(i);
#else
  for (unsigned i = 0; i < CPU_SETSIZE; ++i)
    if (CPU_ISSET(i, &allowed)) ids.push_back(i);
#endif
#endif
  return ids;
}
} // namespace qwen35x::affinity
