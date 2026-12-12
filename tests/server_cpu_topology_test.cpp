#include "server_cpu_topology.h"
#include <iostream>

using namespace qwen35x::server;
namespace {
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }

void ranking() {
  // Only siblings allowed by the caller are present. The larger L3 is on
  // the second chiplet and the first allowed hardware thread is odd.
  std::vector<topology::Core> cores = {{{1}, 0}, {{2, 3}, 0}, {{4, 5}, 0}, {{7}, 0}};
  std::vector<topology::L3> caches = {{{1, 2, 3}, 32U << 20}, {{4, 5, 7}, 96U << 20}};
  const auto dual = topology::rank(6, "cpu", cores, caches);
  check(dual.logical == 6 && dual.physical == 4 && dual.candidates.size() == 4, "SMT/core count");
  check(dual.report().at("smt_siblings") == Json::array({{2, 3}, {4, 5}}), "SMT sibling map");
  check(dual.candidates[0].cpus == std::vector<unsigned>{4, 7}, "Large L3 was not first");
  check(dual.candidates[1].cpus == std::vector<unsigned>{1, 2, 4, 7}, "Duplicate physical cores");
  check(dual.candidates[2].cpus == std::vector<unsigned>{1, 2}, "Second L3 group");
  check(dual.candidates[3].cpus == std::vector<unsigned>{1, 2, 4, 7, 3, 5}, "SMT ordering");
  std::reverse(caches.begin(), caches.end());
  std::reverse(cores.begin(), cores.end());
  check(dual.identity == topology::rank(6, "cpu", cores, caches).identity, "Unstable topology identity");
  caches.front().bytes /= 2;
  check(dual.identity != topology::rank(6, "cpu", cores, caches).identity, "L3 omitted from identity");
  cores[0].efficiency = cores[1].efficiency = 1;
  const auto hybrid = topology::rank(3, "cpu", cores, {});
  check(hybrid.candidates.size() == 2 && hybrid.candidates[0].cpus == std::vector<unsigned>{4, 7, 1},
        "Quota or class ordering");
  check(hybrid.candidates[1].name == "performance" && hybrid.candidates[1].cpus == std::vector<unsigned>{4, 7},
        "Missing performance-only placement");
  const auto unbound = topology::rank(5, "cpu", {}, {});
  check(unbound.logical == 5 && unbound.candidates.empty(), "Unsupported CPU fallback");
}

void affinity() {
  check(CpuAffinity({}).applied() && bind_current_cpu_set({}), "Empty placement is a no-op");
  check(!CpuAffinity({65535}).applied() && !bind_current_cpu_set({65535}), "Impossible CPU accepted");
#if defined(_WIN32) || defined(__linux__)
  const auto original = detect_topology(128);
  if (original.candidates.empty()) return;
  const auto cpu = original.candidates.front().cpus.front();
  {
    CpuAffinity one({cpu});
    // Sandboxes can permit introspection while denying affinity changes.
    if (!one.applied()) return;
    const auto restricted = detect_topology(128);
    check(restricted.logical == 1 && restricted.physical == 1, "Thread mask not honored");
    check(restricted.candidates.size() == 1 && restricted.candidates.front().cpus == std::vector<unsigned>{cpu},
          "Restricted candidates");
    if (original.logical > 1) {
      check(original.identity != restricted.identity, "Affinity omitted from cache key");
      for (const auto &placement : original.candidates)
        for (auto other : placement.cpus)
          if (other != cpu) check(!CpuAffinity({other}).applied(), "Widened upstream affinity");
    }
  }
  check(detect_topology(128).identity == original.identity, "Failed to restore calling thread");
#endif
}
} // namespace

int main() try {
  ranking();
  affinity();
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
