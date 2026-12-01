#include "qev_vision_sidecar.h"

#include <hash/hash.h>
#include <mtmd-image.h>
#include <stb/stb_image.h>

#include <stdexcept>

namespace qwen35x {
namespace {
constexpr int decoder_width = 1024;
constexpr std::int64_t max_image_pixels = 20'000'000;
constexpr int max_image_dimension = 46'000; // clip_image_size::area limit
using Clip = std::unique_ptr<clip_ctx, decltype(&clip_free)>;

Clip load_projector(const std::filesystem::path &path, int max_image_tokens, QevVisionWeights weights) {
  ggml_time_init();
  clip_context_params params{};
  params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_AUTO;
  params.image_min_tokens = -1;
  params.image_max_tokens = max_image_tokens;
  const bool expand = weights == QevVisionWeights::expand_q8_to_f16;
#ifdef QWEN35_LLAMA_VISION_EXPAND_Q8
  const auto loaded = clip_init(path.string().c_str(), params, expand);
#else
  if (expand) throw std::invalid_argument("Q8 expansion requires the patched CPU vision library");
  const auto loaded = clip_init(path.string().c_str(), params);
#endif
  Clip vision(loaded.ctx_v, clip_free), audio(loaded.ctx_a, clip_free), generator(loaded.ctx_gen_a, clip_free);
  if (!vision || audio || generator || clip_get_projector_type(vision.get()) != PROJECTOR_TYPE_QWEN3VL ||
      clip_n_mmproj_embd(vision.get()) != decoder_width) {
    throw std::runtime_error("Expected a Qev 0.8B image sidecar");
  }
  const auto &hparams = *clip_get_hparams(vision.get());
  if (hparams.patch_size != 16 || hparams.n_merge != 2) {
    throw std::runtime_error("Expected the Qev 32-pixel merged patch size");
  }
  return vision;
}
} // namespace

struct QevVisionSidecar::Impl {
  Impl(const std::filesystem::path &path, int threads, int max_image_tokens, QevVisionWeights weights)
      : threads(threads), max_image_tokens(max_image_tokens), clip(load_projector(path, max_image_tokens, weights)),
        preprocess(clip.get()) {}

  int threads;
  int max_image_tokens;
  Clip clip;
  mtmd_image_preprocessor_dyn_size preprocess;
};

QevVisionSidecar::QevVisionSidecar(const std::filesystem::path &path, int threads, int max_image_tokens,
                                   QevVisionWeights weights) {
  if (threads <= 0 || max_image_tokens < 8 || max_image_tokens > max_supported_image_tokens) {
    throw std::invalid_argument("Invalid Qev image encoder thread or token limit");
  }
  impl_ = std::make_unique<Impl>(path, threads, max_image_tokens, weights);
}

QevVisionSidecar::~QevVisionSidecar() = default;

std::string qev_image_digest(std::span<const unsigned char> image_bytes) {
  return hash_sha256_hex(image_bytes.data(), image_bytes.size());
}

QevImageEmbeddings QevVisionSidecar::encode(std::span<const unsigned char> image_bytes) {
  if (image_bytes.empty() || image_bytes.size() > max_image_bytes) {
    throw std::invalid_argument("Expected an image of at most 16 MiB");
  }
  const auto bytes = static_cast<int>(image_bytes.size());
  int width = 0, height = 0, channels = 0;
  if (!stbi_info_from_memory(image_bytes.data(), bytes, &width, &height, &channels) ||
      width <= 0 || height <= 0 || width > max_image_dimension || height > max_image_dimension ||
      std::int64_t{width} * height > max_image_pixels) {
    throw std::invalid_argument("Expected a readable image of at most 20 megapixels");
  }
  const auto target = mtmd_image_preprocessor_dyn_size::get_target_size(
      impl_->preprocess.hparams, {width, height});
  if (target.width <= 0 || target.height <= 0 ||
      std::int64_t{target.width} * target.height >
          impl_->max_image_tokens * pixels_per_image_token_side * pixels_per_image_token_side) {
    throw std::invalid_argument("Image aspect ratio exceeds the Qev image token budget");
  }
  int x = 0, y = 0;
  const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(
      stbi_load_from_memory(image_bytes.data(), bytes, &x, &y, &channels, 3), stbi_image_free);
  if (!rgb || x != width || y != height) throw std::invalid_argument("Could not decode the image");

  clip_image_u8 input;
  input.set_size({x, y}, true);
  input.cpy_buf({rgb.get(), rgb.get() + static_cast<std::size_t>(x) * y * 3});
  auto prepared = impl_->preprocess.preprocess(input);
  if (prepared.entries.size() != 1 || prepared.has_overview()) {
    throw std::runtime_error("Expected one Qev image grid");
  }
  auto *clip = impl_->clip.get();
  const auto &entry = prepared.entries.front();
  const int grid_width = clip_n_output_tokens_x(clip, &entry), grid_height = clip_n_output_tokens_y(clip, &entry);
  const int n = clip_n_output_tokens(clip, &entry);
  if (grid_width <= 0 || grid_height <= 0 || n <= 0 || n > impl_->max_image_tokens ||
      std::int64_t{grid_width} * grid_height != n) {
    throw std::runtime_error("Unexpected Qev image grid or token count");
  }
  clip_image_f32_batch batch;
  batch.entries = std::move(prepared.entries);
  QevImageEmbeddings result{static_cast<std::size_t>(grid_width), static_cast<std::size_t>(grid_height),
                            std::vector<float>(static_cast<std::size_t>(n) * decoder_width)};
  if (!clip_image_batch_encode(clip, impl_->threads, &batch, result.rows)) {
    throw std::runtime_error("Could not project the Qev image");
  }
  return result;
}

} // namespace qwen35x
