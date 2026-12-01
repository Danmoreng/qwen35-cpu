#pragma once

#include "qwen35x/runtime/cpu_engine.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace qwen35x {

struct QevImageEmbeddings {
  std::size_t width;
  std::size_t height;
  std::vector<float> rows;

  CpuImagePatchGrid grid() const { return {0, width, height, rows}; }
};

enum class QevVisionWeights { stored, expand_q8_to_f16 };

std::string qev_image_digest(std::span<const unsigned char> image_bytes);

class QevVisionSidecar {
public:
  QevVisionSidecar(const std::filesystem::path &path, int threads,
                   int max_image_tokens = max_supported_image_tokens, QevVisionWeights weights = QevVisionWeights::stored);
  ~QevVisionSidecar();

  // The encoder owns mutable GGML work buffers. Serialize calls per instance.
  QevImageEmbeddings encode(std::span<const unsigned char> image_bytes);

  static constexpr std::size_t max_image_bytes = 16 * 1024 * 1024;
  static constexpr int pixels_per_image_token_side = 32;
  static constexpr int max_supported_image_tokens = 196;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace qwen35x
