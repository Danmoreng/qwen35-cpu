#pragma once

#include "qwen35x/runtime/cpu_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>

namespace qwen35x::detail {

inline bool valid_image_grid(const CpuImagePatchGrid &image, std::size_t tokens,
                             std::size_t hidden, std::string &error) {
  if (image.width == 0 || image.height == 0 || image.token_offset == 0 ||
      image.token_offset >= tokens ||
      image.width > (tokens - image.token_offset - 1) / image.height) {
    error = "Image grid must fit between text tokens in the prompt.";
    return false;
  }
  if (hidden == 0 || image.embeddings.size() % hidden != 0 ||
      image.embeddings.size() / hidden != image.width * image.height ||
      !std::all_of(image.embeddings.begin(), image.embeddings.end(),
                   [](float v) { return std::isfinite(v); })) {
    error = "Image embeddings must contain one finite model-width row per image patch.";
    return false;
  }
  return true;
}

inline void set_image_rope(std::span<const float> inverse_frequency,
                           std::span<float> rope_cosine,
                           std::span<float> rope_sine,
                           const CpuImagePatchGrid &image, std::size_t tokens,
                           const std::array<int, 3> &sections) {
  const auto pairs = inverse_frequency.size();
  const auto image_end = image.token_offset + image.width * image.height;
  const auto text_after_image =
      image.token_offset + std::max(image.width, image.height);
  // KV and recurrent cursors advance by row count. The following text rotary
  // position starts after the largest side of the merged image grid.
  for (auto position = image.token_offset; position < tokens; ++position) {
    std::array<std::size_t, 3> coordinates;
    if (position < image_end) {
      const auto patch = position - image.token_offset;
      coordinates = {image.token_offset, image.token_offset + patch / image.width,
                     image.token_offset + patch % image.width};
    } else {
      coordinates.fill(text_after_image + (position - image_end));
    }
    for (std::size_t pair = 0; pair < pairs; ++pair) {
      const auto axis = pair % 3;
      const auto coordinate =
          coordinates[pair / 3 < static_cast<std::size_t>(sections[axis]) ? axis : 0];
      const auto angle =
          static_cast<float>(coordinate) * inverse_frequency[pair];
      rope_cosine[position * pairs + pair] = std::cos(angle);
      rope_sine[position * pairs + pair] = std::sin(angle);
    }
  }
}

struct ImageChunk {
  std::span<const float> rows;
  std::size_t offset = 0;
};

inline ImageChunk image_chunk(const CpuImagePatchGrid &image, std::size_t start,
                              std::size_t count, std::size_t hidden) {
  const auto first = std::max(start, image.token_offset);
  const auto last =
      std::min(start + count, image.token_offset + image.width * image.height);
  if (first >= last) return {};
  return {image.embeddings.subspan((first - image.token_offset) * hidden,
                                   (last - first) * hidden),
          first - start};
}

} // namespace qwen35x::detail
