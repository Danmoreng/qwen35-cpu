#pragma once

#if QWEN35X_Q8_0_HAS_AVX512_TU
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

namespace qwen35x::cpu::detail {

inline bool is_amd_family_19h() noexcept {
  static const bool matches = [] {
    // CPUID leaf 0 returns "AuthenticAMD" in EBX, EDX and ECX.
    constexpr unsigned amd_ebx = 0x68747541;
    constexpr unsigned amd_edx = 0x69746e65;
    constexpr unsigned amd_ecx = 0x444d4163;
#if defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 1 || registers[1] != amd_ebx ||
        registers[3] != amd_edx || registers[2] != amd_ecx) {
      return false;
    }
    __cpuid(registers, 1);
    const auto signature = static_cast<unsigned>(registers[0]);
#else
    unsigned signature, ebx, ecx, edx;
    if (!__get_cpuid(0, &signature, &ebx, &ecx, &edx) ||
        ebx != amd_ebx || edx != amd_edx || ecx != amd_ecx ||
        !__get_cpuid(1, &signature, &ebx, &ecx, &edx)) {
      return false;
    }
#endif
    const unsigned base_family = (signature >> 8) & 0xf;
    const unsigned extended_family = (signature >> 20) & 0xff;
    return base_family == 0xf && base_family + extended_family == 0x19;
  }();
  return matches;
}

} // namespace qwen35x::cpu::detail
#endif
