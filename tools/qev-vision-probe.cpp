#include "qwen35x/compiler/compiler.h"
#include "qwen35x/runtime/cpu_engine.h"
#include "systemone_vision.h"
#include "qev_vision_sidecar.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace {
using namespace qwen35x;
using systemone::Json;
using systemone::require;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::uint64_t peak_rss_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS counters{};
  return GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))
             ? counters.PeakWorkingSetSize : 0;
#else
#ifdef __linux__
  // VmHWM describes this executable's address space. getrusage also sees the
  // launcher's high-water mark when the child was forked before exec.
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmHWM:")) return std::stoull(line.substr(6)) * 1024;
  }
#endif
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__APPLE__)
  return usage.ru_maxrss;
#else
  return std::uint64_t(usage.ru_maxrss) * 1024;
#endif
#endif
}

std::vector<unsigned char> read_image(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size > 0 && size <= static_cast<std::streamoff>(QevVisionSidecar::max_image_bytes),
          "Expected a readable image of at most 16 MiB: " + path.string());
  std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
  input.seekg(0);
  require(bool(input.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()))),
          "Could not read " + path.string());
  return bytes;
}

int benchmark(int argc, char **argv) {
  const bool expand = argc == 10 && std::string_view(argv[7]) == "--expand-q8";
  require((argc == 9 || expand) && std::string_view(argv[argc - 2]) == "--profile-json",
          "Usage: qev-vision-probe --projector-only MMPROJ REQUESTS.jsonl IMAGE_ROOT THREADS IMAGE_MAX_TOKENS"
          " [--expand-q8] --profile-json PATH");
  const auto start = Clock::now();
  const auto weights = expand ? QevVisionWeights::expand_q8_to_f16 : QevVisionWeights::stored;
  QevVisionSidecar projector(argv[2], std::stoi(argv[5]), std::stoi(argv[6]), weights);
  const auto load_ms = elapsed_ms(start);
  std::ifstream input(argv[3]);
  require(bool(input), "Could not open requests file");
  auto samples = Json::array();
  double first_image_ms = 0;
  for (std::string line; std::getline(input, line);) {
    if (line.empty()) continue;
    const auto row = Json::parse(line);
    const auto bytes = read_image(std::filesystem::path(argv[4]) / row.at("image").get<std::string>());
    if (samples.empty()) {
      const auto first = Clock::now();
      projector.encode(bytes);
      first_image_ms = elapsed_ms(first);
    }
    const auto begin = Clock::now();
    const auto image = projector.encode(bytes);
    samples.push_back(Json{{"id", row.at("id")}, {"encode_ms", elapsed_ms(begin)},
                           {"image_grid", {image.width, image.height}}, {"image_tokens", image.width * image.height}});
  }
  require(!input.bad() && !samples.empty(), "Could not read benchmark images");
  std::ofstream profile(argv[argc - 1]);
  profile << Json{{"sidecar_load_ms", load_ms}, {"first_image_ms", first_image_ms},
                  {"images", samples.size()}, {"peak_rss_bytes", peak_rss_bytes()},
                  {"samples", samples}}.dump() << '\n';
  require(bool(profile), "Could not write projector profile");
  return 0;
}

} // namespace

int main(int argc, char **argv) try {
  using namespace qwen35x;
  if (argc > 1 && std::string_view(argv[1]) == "--projector-only") return benchmark(argc, argv);
  const bool expand = argc > 1 && std::string_view(argv[argc - 1]) == "--expand-q8";
  if (expand) --argc;
  require(argc >= 6 && argc <= 8,
          "Usage: qev-vision-probe MODEL_DIR MMPROJ REQUESTS.jsonl IMAGE_ROOT THREADS"
          " [PREFILL_CHUNK [IMAGE_MAX_TOKENS]] [--expand-q8]");
  const std::string directory = argv[1];
  const auto threads = std::stoi(argv[5]);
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
  if (argc >= 7) settings.prefill_chunk_size = std::stoul(argv[6]);
  auto engine = CpuEngine::create(model, settings, error);
  require(bool(engine), error);
  const auto cap = argc == 8 ? std::stoi(argv[7]) : QevVisionSidecar::max_supported_image_tokens;
  const auto weights = expand ? QevVisionWeights::expand_q8_to_f16 : QevVisionWeights::stored;
  QevVisionSidecar projector(argv[2], threads, cap, weights);
  const auto vision_tokens = systemone::VisionTokens::load(tokenizer);
  std::ifstream input(argv[3]);
  require(bool(input), "Could not open requests file");
  for (std::string line; std::getline(input, line);) {
    if (line.empty()) continue;
    auto row = Json::parse(line);
    auto request = systemone::parse(row.at("request").dump(), "per_question");
    systemone::place_image(request, true);
    systemone::prepare(request, tokenizer, *protocol, settings.max_context);
    const auto path = std::filesystem::path(argv[4]) / row.at("image").get<std::string>();
    const auto projected = projector.encode(read_image(path));
    auto image = projected.grid();
    const auto count = image.width * image.height;
    image.token_offset = systemone::expand_image_rows(request, vision_tokens, count, settings.max_context);
    for (std::size_t i = 0; i < request.rows.size(); ++i) {
      const auto &tokens = request.rows[i];
      const auto &question = request.questions[i];
      const auto selected = std::span(protocol->ids).first(question.options.size());
      std::vector<float> logits;
      if (!engine->prefill_image_logits(tokens, image, selected, logits, error)) throw std::runtime_error(error);
      request.answers[question.id] = systemone::answer(question, logits, *protocol);
    }
    std::cout << Json{{"id", row.at("id")}, {"answers", request.answers}, {"image_tokens", count},
                     {"image_grid", {image.width, image.height}}, {"input_tokens", request.input_tokens}}.dump() << '\n';
  }
  if (input.bad() || !std::cout) throw std::runtime_error("Image probe input or output failed");
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
