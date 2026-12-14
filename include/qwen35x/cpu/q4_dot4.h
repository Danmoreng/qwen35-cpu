#pragma once
#include "qwen35x/cpu/q4_0.h"

namespace qwen35x::cpu {
// Explicit DOT4 layout, same 144-byte storage type as X8, different encoding.
// qs[32*t+4*r+j] = u[r][8*t+j] | (u[r][8*t+4+j] << 4).
void q4_dot4_pack_rows_8(const Q4_0Block *, Q4_0BlockX8 *, std::size_t rows, std::size_t blocks) noexcept;
void q4_dot4_unpack_rows_8(const Q4_0BlockX8 *, Q4_0Block *, std::size_t rows, std::size_t blocks) noexcept;
void q4_dot4_dequantize_row(const Q4_0BlockX8 *, std::size_t row, float *, std::size_t blocks) noexcept;
void q4_dot4_matvec(const Q4_0BlockX8 *, const Q8_0BlockX1 *, float *, std::size_t rows, std::size_t blocks,
                    Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
void q4_dot4_matmul(const Q4_0BlockX8 *, const Q8_0BlockX4 *, float *, std::size_t rows, std::size_t vectors,
                    std::size_t blocks, std::size_t stride, Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
bool q4_dot4_has_x1_tile(std::size_t count, Q8_0Backend backend) noexcept;
// Project independently prepared X1 rows with the same output stride as matmul.
void q4_dot4_matmul_x1(const Q4_0BlockX8 *, const Q8_0BlockX1 *, float *, std::size_t rows,
                       std::size_t count, std::size_t blocks, std::size_t stride,
                       Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
Q4_0ArgmaxResult q4_dot4_argmax(const Q4_0BlockX8 *, const Q8_0BlockX1 *, const int *, float penalty,
                    std::size_t offset, std::size_t rows, std::size_t blocks,
                    Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;

// Non-linear 4-bit Gaussian LUT (IQ4_NL 7-bit shifted codebook) in DOT4 layout.
// Streaming variants fall back to regular dispatch without AVX-512 VNNI.
void q4_nl_dot4_matvec_stream(const Q4_0BlockX8 *, const Q8_0BlockX1 *, float *, std::size_t rows,
                              std::size_t blocks, Q8_0Backend) noexcept;
Q4_0ArgmaxResult q4_nl_dot4_argmax_stream(const Q4_0BlockX8 *, const Q8_0BlockX1 *, const int *, float penalty,
    std::size_t offset, std::size_t rows, std::size_t blocks, Q8_0Backend) noexcept;
void q4_nl_dot4_dequantize_row(const Q4_0BlockX8 *, std::size_t row, float *, std::size_t blocks) noexcept;
void q4_nl_dot4_matvec(const Q4_0BlockX8 *, const Q8_0BlockX1 *, float *, std::size_t rows, std::size_t blocks,
                       Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
void q4_nl_dot4_matmul(const Q4_0BlockX8 *, const Q8_0BlockX4 *, float *, std::size_t rows, std::size_t vectors,
                       std::size_t blocks, std::size_t stride, Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
// Keep intermediate panel sums local where supported. Same layout and arithmetic.
bool q4_nl_dot4_has_compact_panel(std::size_t vectors, std::size_t blocks, Q8_0Backend) noexcept;
void q4_nl_dot4_matmul_compact(const Q4_0BlockX8 *, const Q8_0BlockX4 *, float *, std::size_t rows,
                               std::size_t vectors, std::size_t blocks, std::size_t stride, Q8_0Backend) noexcept;
void q4_nl_dot4_matmul_x1(const Q4_0BlockX8 *, const Q8_0BlockX1 *, float *, std::size_t rows,
                          std::size_t count, std::size_t blocks, std::size_t stride,
                          Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
Q4_0ArgmaxResult q4_nl_dot4_argmax(const Q4_0BlockX8 *, const Q8_0BlockX1 *, const int *, float penalty,
                       std::size_t offset, std::size_t rows, std::size_t blocks,
                       Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;

// Packed 8-row x 32-column Q8_0 weight tile in DOT4 unsigned-offset layout.
// qs[32*t + 4*r + j] = uint8_t(int(q[r][4*t + j]) + 128) for t in [0..7], r in [0..7], j in [0..3].
struct alignas(16) Q8_0WeightX8 {
  std::uint16_t d[8];
  std::uint8_t qs[256];
};
static_assert(sizeof(Q8_0WeightX8) == 272);

bool q8_dot4_backend_supported(Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
void q8_dot4_pack_rows_8(const Q8_0Block *, Q8_0WeightX8 *, std::size_t rows, std::size_t blocks) noexcept;
void q8_dot4_dequantize_row(const Q8_0WeightX8 *, std::size_t row, float *, std::size_t blocks) noexcept;
void q8_dot4_matvec(const Q8_0WeightX8 *, const Q8_0BlockX1 *, float *, std::size_t rows, std::size_t blocks,
                    Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
void q8_dot4_matmul(const Q8_0WeightX8 *, const Q8_0BlockX4 *, float *, std::size_t rows, std::size_t vectors,
                    std::size_t blocks, std::size_t stride, Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
void q8_dot4_matmul_x1(const Q8_0WeightX8 *, const Q8_0BlockX1 *, float *, std::size_t rows,
                       std::size_t count, std::size_t blocks, std::size_t stride,
                       Q8_0Backend backend = Q8_0Backend::auto_select) noexcept;
}
