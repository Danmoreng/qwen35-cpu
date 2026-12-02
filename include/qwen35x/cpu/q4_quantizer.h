#pragma once
#include "qwen35x/cpu/q4_h128.h"

namespace qwen35x::cpu {
enum class Q4Quantizer { legacy_absmax15, mse16, iq4nl };
enum class Q4CovarianceRefinement { none, scales, scales_and_codes };

// 7-bit non-linear Gaussian codebook (shifted by +64 -> unsigned [0..121],
// overflow-free for both AVX2 vpmaddubsw and AVX-512 VNNI vpdpbusd).
inline constexpr int q4_nl_zero_point = 64;
inline constexpr std::int8_t q4_nl_lut[16] = {
  -64, -52, -42, -33, -25, -18, -11, -5,
    1,   7,  13,  19,  27,  35,  45, 57,
};
inline constexpr std::uint8_t q4_nl_lut_u8[16] = {
    0,  12,  22,  31,  39,  46,  53, 59,
   65,  71,  77,  83,  91,  99, 109, 121,
};

// Offline only. Rejects non-finite inputs and blocks whose legacy scale
// overflows binary16. Zero/subnormal scales use the stored binary16 value.
// Code ties round away from zero; equal objective candidates retain the first.
// Optional importance is in the SAME basis as input, one weight per value.
[[nodiscard]] bool q4_quantize_offline(const float * input, Q4_0Block * output,
    std::size_t blocks, Q4Quantizer recipe, const float * importance = nullptr) noexcept;

// Offline block-local error compensation. Each 128-channel covariance block
// contains H[128][128], then upper Cholesky(inv(H + damping I)). Input/output
// groups remain canonical G32. Retains the lower-loss result of the diagonal
// and compensated fits, optionally refining its stored scales and codes.
[[nodiscard]] bool q4_quantize_covariance128(const float * input, Q4_0Block * output,
    std::size_t columns, const float * importance, const float * covariance,
    Q4Quantizer recipe = Q4Quantizer::mse16,
    Q4CovarianceRefinement refinement = Q4CovarianceRefinement::none) noexcept;
}
