#include "qwen35x/compiler/compiler.h"
#include "qwen35x/runtime/cpu_engine.h"
#include "systemone.h"
#include <llama.h>
#include <mtmd-helper.h>
#include <mtmd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>

namespace {
using namespace qwen35x;
using systemone::Json;
using systemone::require;

struct LlamaBackend {
  LlamaBackend() { llama_backend_init(); }
  ~LlamaBackend() { llama_backend_free(); }
};

class ImageProjector {
public:
  ImageProjector(const char *tokenizer_gguf, const char *projector_gguf, int threads) {
    auto params = llama_model_default_params();
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.n_gpu_layers = 0;
    metadata_.reset(llama_model_load_from_file(tokenizer_gguf, params));
    require(metadata_ && llama_model_n_embd_inp(metadata_.get()) == 1024,
            "Expected a compatible Qwen3.5-0.8B GGUF vocabulary and profile");
    auto settings = mtmd_context_params_default();
    settings.use_gpu = false;
    settings.n_threads = threads;
    settings.warmup = false;
    settings.image_max_tokens = 196;
    context_.reset(mtmd_init_from_file(projector_gguf, metadata_.get(), settings));
    require(context_ && mtmd_support_vision(context_.get()) && mtmd_decode_use_mrope(context_.get()),
            "Expected a Qwen vision projector with multimodal RoPE");
  }

  CpuImagePatchGrid project(const std::filesystem::path &path) {
    const auto loaded = mtmd_helper_bitmap_init_from_file(context_.get(), path.string().c_str(),
                                                          false, mtmd_helper_init_opt_default());
    const std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(loaded.bitmap, mtmd_bitmap_free);
    const std::unique_ptr<mtmd_helper_video, decltype(&mtmd_helper_video_free)> video(loaded.video_ctx,
                                                                                   mtmd_helper_video_free);
    require(bitmap && !video && !mtmd_bitmap_is_audio(bitmap.get()), "Expected one readable image: " + path.string());
    const std::string_view media_marker = mtmd_default_marker();
    const mtmd_input_text input{media_marker.data(), media_marker.size(), false, true};
    const mtmd_bitmap *image = bitmap.get();
    const std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    require(chunks && mtmd_tokenize(context_.get(), chunks.get(), &input, &image, 1) == 0,
            "Could not prepare image: " + path.string());

    const mtmd_input_chunk *chunk = nullptr;
    for (std::size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
      const auto *candidate = mtmd_input_chunks_get(chunks.get(), i);
      if (mtmd_input_chunk_get_type(candidate) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        require(!chunk, "Expected one projected grid per image");
        chunk = candidate;
      }
    }
    require(chunk && !mtmd_decode_use_non_causal(context_.get(), chunk),
            "The probe requires one causal Qwen image grid");
    const auto n = mtmd_input_chunk_get_n_tokens(chunk);
    const auto *patches = mtmd_input_chunk_get_tokens_image(chunk);
    require(patches && n > 0 && n <= 196, "Image exceeds the probe's 196-token limit");
    const auto last = mtmd_image_tokens_get_decoder_pos(patches, 0, n - 1);
    const auto width = static_cast<std::size_t>(last.x) + 1;
    const auto height = static_cast<std::size_t>(last.y) + 1;
    require(width <= n && height <= n && width * height == n &&
            mtmd_input_chunk_get_n_pos(chunk) == static_cast<llama_pos>(std::max(width, height)),
            "Unexpected Qwen image patch positions");
    for (std::size_t i = 0; i < n; ++i) {
      const auto position = mtmd_image_tokens_get_decoder_pos(patches, 0, i);
      require(position.t == 0 && position.x == i % width && position.y == i / width,
              "Expected a row-major Qwen image grid");
    }
    require(mtmd_encode_chunk(context_.get(), chunk) == 0, "Could not project image: " + path.string());
    const auto *embeddings = mtmd_get_output_embd(context_.get());
    require(embeddings, "The vision projector returned no embeddings");
    return {0, width, height, {embeddings, n * 1024}};
  }

private:
  LlamaBackend backend_;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> metadata_{nullptr, llama_model_free};
  std::unique_ptr<mtmd_context, decltype(&mtmd_free)> context_{nullptr, mtmd_free};
};

std::int32_t special(const QwenTokenizer &tokenizer, const std::string &text) {
  auto tokens = systemone::encode(tokenizer, text);
  require(tokens.size() == 1, "Qwen tokenizer did not encode " + text + " as a single token");
  return tokens.front();
}
} // namespace

int main(int argc, char **argv) try {
  using namespace qwen35x;
  require(argc == 7 || argc == 8,
          "Usage: qev-vision-probe MODEL_DIR GGUF MMPROJ REQUESTS.jsonl IMAGE_ROOT THREADS [PREFILL_CHUNK]");
  const std::string directory = argv[1];
  const auto threads = std::stoi(argv[6]);
  require(threads > 0, "Threads must be positive");
  std::string error;
  QwenTokenizer tokenizer;
  if (!QwenTokenizer::load_from_hf_directory(directory, tokenizer, error)) throw std::runtime_error(error);
  const auto protocol = systemone::Config::load(directory, tokenizer);
  require(protocol.has_value(), "Expected the released Qev decision configuration");
  const auto profile = ProfileLoader::load_from_hf_directory(directory, error);
  require(profile.has_value(), error);
  CpuLoadOptions load;
  load.model_dir = directory;
  load.cpu_q4_h128_path = directory + "/model.q35h";
  const auto model = CpuModel::load(*profile, load, error);
  require(bool(model), error);
  CpuEngineConfig settings;
  settings.threads = threads;
  settings.max_context = 4096;
  settings.max_resident_requests = 1;
  if (argc == 8) settings.prefill_chunk_size = std::stoul(argv[7]);
  auto engine = CpuEngine::create(model, settings, error);
  require(bool(engine), error);
  ImageProjector projector(argv[2], argv[3], threads);
  const auto vision_start = special(tokenizer, "<|vision_start|>");
  const auto vision_end = special(tokenizer, "<|vision_end|>");
  const auto image_pad = special(tokenizer, "<|image_pad|>");
  constexpr std::string_view marker = "<image:bench>";
  std::ifstream input(argv[4]);
  require(bool(input), "Could not open requests file");
  for (std::string line; std::getline(input, line);) {
    if (line.empty()) continue;
    auto row = Json::parse(line);
    auto request = systemone::parse(row.at("request").dump(), "per_question");
    require(request.encoding == "per_question", "The image probe uses one row per question");
    auto state = systemone::state_text(request.state);
    const auto place = state.find(marker);
    require(place != std::string::npos && state.find(marker, place + marker.size()) == std::string::npos,
            "Expected one <image:bench> marker in the state");
    state.replace(place, marker.size(), "<|vision_start|><|image_pad|><|vision_end|>");
    request.state = std::move(state);
    systemone::prepare(request, tokenizer, *protocol, settings.max_context);
    const auto path = std::filesystem::path(argv[5]) / row.at("image").get<std::string>();
    auto image = projector.project(path);
    const auto count = image.width * image.height;
    std::size_t inputs = 0;
    for (std::size_t i = 0; i < request.rows.size(); ++i) {
      auto &tokens = request.rows[i];
      const auto pad = std::find(tokens.begin(), tokens.end(), image_pad);
      require(pad != tokens.end() && pad != tokens.begin() && pad + 1 != tokens.end() &&
              *(pad - 1) == vision_start && *(pad + 1) == vision_end &&
              std::find(pad + 1, tokens.end(), image_pad) == tokens.end(), "Invalid Qwen image marker layout");
      image.token_offset = static_cast<std::size_t>(pad - tokens.begin());
      tokens.insert(pad + 1, count - 1, image_pad);
      inputs += tokens.size();
      const auto &question = request.questions[i];
      const auto selected = std::span(protocol->ids).first(question.options.size());
      std::vector<float> logits;
      if (!engine->prefill_image_logits(tokens, image, selected, logits, error)) throw std::runtime_error(error);
      request.answers[question.id] = systemone::answer(question, logits, *protocol);
    }
    std::cout << Json{{"id", row.at("id")}, {"answers", request.answers}, {"image_tokens", count},
                     {"image_grid", {image.width, image.height}}, {"input_tokens", inputs}}.dump() << '\n';
  }
  if (input.bad() || !std::cout) throw std::runtime_error("Image probe input or output failed");
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
