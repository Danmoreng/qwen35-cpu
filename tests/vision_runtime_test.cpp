#include "../src/runtime/vision_image.h"
#include "qwen35x/compiler/compiler.h"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace qwen35x;

namespace {

bool approx(float a, float b, float tol = 1e-6F) {
  return std::fabs(a - b) <= tol;
}

bool test_valid_image_grid() {
  constexpr std::size_t hidden = 4;
  std::vector<float> emb(6 * hidden, 1.0F);
  std::string error;

  // Valid 3x2 grid at token_offset = 2 within 10 tokens (indices 2..7, trailing text at 8..9).
  if (!detail::valid_image_grid({2, 3, 2, emb}, 10, hidden, error)) {
    std::cerr << "Valid image grid rejected: " << error << '\n';
    return false;
  }

  // Exact fit: 1 leading text token (0), 6 image patches (1..6), 1 trailing text token (7).
  if (!detail::valid_image_grid({1, 3, 2, emb}, 8, hidden, error)) {
    std::cerr << "Exact-fit image grid rejected: " << error << '\n';
    return false;
  }

  // Missing leading text token (token_offset == 0).
  if (detail::valid_image_grid({0, 3, 2, emb}, 8, hidden, error)) return false;

  // Missing trailing text token (tokens == 7 -> patches occupy 1..6, no trailing token).
  if (detail::valid_image_grid({1, 3, 2, emb}, 7, hidden, error)) return false;

  // Zero dimensions.
  if (detail::valid_image_grid({1, 0, 2, {}}, 8, hidden, error)) return false;
  if (detail::valid_image_grid({1, 3, 0, {}}, 8, hidden, error)) return false;

  // Mismatched embedding count.
  std::vector<float> short_emb(5 * hidden, 1.0F);
  if (detail::valid_image_grid({1, 3, 2, short_emb}, 8, hidden, error)) return false;

  // Non-finite embedding value (NaN / Inf).
  auto bad_nan = emb;
  bad_nan[7] = std::numeric_limits<float>::quiet_NaN();
  if (detail::valid_image_grid({1, 3, 2, bad_nan}, 8, hidden, error)) return false;

  auto bad_inf = emb;
  bad_inf[3] = std::numeric_limits<float>::infinity();
  if (detail::valid_image_grid({1, 3, 2, bad_inf}, 8, hidden, error)) return false;

  return true;
}

bool test_image_chunk() {
  constexpr std::size_t hidden = 2;
  // 6 patches at token positions [4, 10)
  std::vector<float> emb{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  const CpuImagePatchGrid grid{4, 3, 2, emb};

  // Entirely before image: [0, 4)
  auto c = detail::image_chunk(grid, 0, 4, hidden);
  if (!c.rows.empty() || c.offset != 0) return false;

  // Overlaps image start: [2, 6) -> patches 0, 1 at chunk offset 2.
  c = detail::image_chunk(grid, 2, 4, hidden);
  if (c.offset != 2 || c.rows.size() != 2 * hidden || c.rows[0] != 0.0F || c.rows[3] != 3.0F)
    return false;

  // Completely inside image: [6, 8) -> patches 2, 3 at chunk offset 0.
  c = detail::image_chunk(grid, 6, 2, hidden);
  if (c.offset != 0 || c.rows.size() != 2 * hidden || c.rows[0] != 4.0F || c.rows[3] != 7.0F)
    return false;

  // Overlaps image end: [8, 12) -> patches 4, 5 at chunk offset 0.
  c = detail::image_chunk(grid, 8, 4, hidden);
  if (c.offset != 0 || c.rows.size() != 2 * hidden || c.rows[0] != 8.0F || c.rows[3] != 11.0F)
    return false;

  // Entirely after image (e.g. post-prefix-restore tail): [10, 16)
  c = detail::image_chunk(grid, 10, 6, hidden);
  if (!c.rows.empty() || c.offset != 0) return false;

  return true;
}

bool test_set_image_rope() {
  constexpr std::size_t rope_dim = 64;
  constexpr std::size_t pairs = rope_dim / 2; // 32
  constexpr std::size_t prompt_tokens = 12;
  constexpr std::size_t capacity = 16; // includes post-prompt decode capacity
  constexpr std::array<int, 3> sections{11, 11, 10};

  std::vector<float> inv_freq(pairs);
  for (std::size_t i = 0; i < pairs; ++i)
    inv_freq[i] = std::pow(10000000.0F, -static_cast<float>(2 * i) / rope_dim);

  std::vector<float> cos_buf(capacity * pairs);
  std::vector<float> sin_buf(capacity * pairs);
  for (std::size_t p = 0; p < capacity; ++p)
    for (std::size_t i = 0; i < pairs; ++i) {
      const float angle = static_cast<float>(p) * inv_freq[i];
      cos_buf[p * pairs + i] = std::cos(angle);
      sin_buf[p * pairs + i] = std::sin(angle);
    }

  // 3x2 grid at token_offset = 3 -> image covers positions [3, 9), text_after_image = 3 + max(3,2) = 6.
  std::vector<float> emb(6 * 4, 0.0F);
  const CpuImagePatchGrid grid{3, 3, 2, emb};
  detail::set_image_rope(inv_freq, cos_buf, sin_buf, grid, capacity, sections);

  // 1. Pre-image positions [0, 3) remain 1D coordinates 0, 1, 2.
  for (std::size_t p = 0; p < 3; ++p)
    for (std::size_t i = 0; i < pairs; ++i) {
      const float angle = static_cast<float>(p) * inv_freq[i];
      if (!approx(cos_buf[p * pairs + i], std::cos(angle)) ||
          !approx(sin_buf[p * pairs + i], std::sin(angle)))
        return false;
    }

  // 2. Image patch positions [3, 9) use interleaved (t=3, h=3+r, w=3+c) with sections [11, 11, 10].
  for (std::size_t patch = 0; patch < 6; ++patch) {
    const std::size_t p = 3 + patch;
    const std::array<std::size_t, 3> coords{3, 3 + patch / 3, 3 + patch % 3};
    for (std::size_t i = 0; i < pairs; ++i) {
      const std::size_t axis = i % 3;
      const std::size_t coord =
          coords[i / 3 < static_cast<std::size_t>(sections[axis]) ? axis : 0];
      const float angle = static_cast<float>(coord) * inv_freq[i];
      if (!approx(cos_buf[p * pairs + i], std::cos(angle)) ||
          !approx(sin_buf[p * pairs + i], std::sin(angle)))
        return false;
    }
  }

  // 3. Post-image positions [9, capacity), INCLUDING decode positions >= prompt_tokens (12..15),
  //    all advance linearly from text_after_image = 6.
  for (std::size_t p = 9; p < capacity; ++p) {
    const std::size_t expected_coord = 6 + (p - 9);
    for (std::size_t i = 0; i < pairs; ++i) {
      const float angle = static_cast<float>(expected_coord) * inv_freq[i];
      if (!approx(cos_buf[p * pairs + i], std::cos(angle)) ||
          !approx(sin_buf[p * pairs + i], std::sin(angle)))
        return false;
    }
  }
  // Confirm the section fallback triggers when sections[axis] is exceeded.
  constexpr std::array<int, 3> narrow_sections{11, 10, 10};
  detail::set_image_rope(inv_freq, cos_buf, sin_buf, grid, capacity, narrow_sections);
  // Patch 4 is (r=1, c=1) -> coords {3, 4, 4}. Pair 31 has axis=1, 31/3=10 >= 10 -> falls back to axis 0 (3).
  const std::size_t p = 3 + 4;
  const float fallback_angle = 3.0F * inv_freq[31];
  if (!approx(cos_buf[p * pairs + 31], std::cos(fallback_angle)) ||
      !approx(sin_buf[p * pairs + 31], std::sin(fallback_angle)))
    return false;

  (void)prompt_tokens;
  return true;
}

bool test_profile_loader_mrope() {
  const auto dir = std::filesystem::temp_directory_path() /
                   ("q35-vision-profile-" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{dir};
  std::filesystem::create_directories(dir);

  auto write_cfg = [&](const std::string &rope_block) {
    std::ofstream f(dir / "config.json");
    f << R"({
  "model_type": "qwen3_5",
  "text_config": {
    "model_type": "qwen3_5_text",
    "num_hidden_layers": 24,
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": true,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "rope_parameters": {)" << rope_block << R"(}
  }
})";
  };

  std::string error;
  write_cfg(R"("rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [11, 11, 10])");
  auto prof = ProfileLoader::load_from_hf_directory(dir.string(), error);
  if (!prof || prof->text.interleaved_rope_sections != std::array<int, 3>{11, 11, 10} ||
      text_architecture(*prof) != TextArchitecture::qwen35_0_8b) {
    std::cerr << "Failed to parse interleaved mrope_section: " << error << '\n';
    return false;
  }

  write_cfg(R"("rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_interleaved": false, "mrope_section": [11, 11, 10])");
  prof = ProfileLoader::load_from_hf_directory(dir.string(), error);
  if (!prof || prof->text.interleaved_rope_sections != std::array<int, 3>{0, 0, 0}) {
    std::cerr << "mrope_interleaved=false should leave interleaved_rope_sections zeroed\n";
    return false;
  }

  return true;
}

} // namespace

int main() {
  if (!test_valid_image_grid()) {
    std::cerr << "valid_image_grid tests failed\n";
    return 1;
  }
  if (!test_image_chunk()) {
    std::cerr << "image_chunk tests failed\n";
    return 2;
  }
  if (!test_set_image_rope()) {
    std::cerr << "set_image_rope tests failed\n";
    return 3;
  }
  if (!test_profile_loader_mrope()) {
    std::cerr << "ProfileLoader M-RoPE tests failed\n";
    return 4;
  }
  std::cout << "Vision runtime unit tests passed\n";
  return 0;
}
