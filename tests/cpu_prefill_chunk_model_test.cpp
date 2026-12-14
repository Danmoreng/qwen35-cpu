#include "qwen35x/compiler/compiler.h"
#include "qwen35x/runtime/cpu_engine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace qwen35x;
namespace {
bool capture(void *context, std::size_t, std::int32_t, const float *values,
             std::size_t count, std::string &error) {
  if (!std::all_of(values, values + count, [](float x) { return std::isfinite(x); })) {
    error = "Non-finite logit";
    return false;
  }
  auto &logits = *static_cast<std::vector<float> *>(context);
  logits.insert(logits.end(), values, values + count);
  return true;
}
std::vector<float> evaluate(CpuEngine &engine,
    const std::vector<std::int32_t> &tokens,
    std::shared_ptr<const CpuPrefix> prefix = {}, std::size_t outputs = 1) {
  std::vector<float> logits;
  CpuRequestSpec spec;
  spec.prompt_tokens = tokens;
  spec.max_new_tokens = outputs;
  spec.forced_output_tokens.assign(outputs, 19);
  spec.logits_callback = capture;
  spec.logits_callback_context = &logits;
  spec.trust_namespace = "chunk-regression";
  spec.prefix = std::move(prefix);
  std::string error;
  auto id = engine.submit(std::move(spec), error);
  if (!id) throw std::runtime_error(error);
  CpuRequestResult result;
  for (;;) {
    if (!engine.result(id, result)) throw std::runtime_error("Missing result");
    if (result.status == CpuRequestStatus::complete) break;
    if (result.status == CpuRequestStatus::failed) throw std::runtime_error(result.error);
    if (!engine.advance(id, error)) throw std::runtime_error(error);
  }
  if (!engine.release(id)) throw std::runtime_error("Could not release request");
  return logits;
}
void equal(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.empty() || a.size() != b.size() ||
      std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
    throw std::runtime_error("Large-chunk/prefix logits differ from chunk 128");
}
}

int main(int argc, char **argv) try {
  if (argc < 3 || argc > 5)
    throw std::runtime_error("Usage: cpu_prefill_chunk_model_test MODEL_DIR WEIGHTS [--pages] [--avx2]");
  bool pages = false, avx2 = false;
  for (int i = 3; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--pages") pages = true;
    else if (flag == "--avx2") avx2 = true;
    else throw std::runtime_error("Unknown option");
  }
  std::string error;
  auto profile = ProfileLoader::load_from_hf_directory(argv[1], error);
  if (!profile) throw std::runtime_error(error);
  CpuLoadOptions load;
  load.model_dir = argv[1];
  load.cpu_q4_h128_path = argv[2];
  if (avx2) {
    load.cpu_q8_backend = cpu::Q8_0Backend::avx2;
    if (!cpu::q8_0_backend_available(load.cpu_q8_backend))
      throw std::runtime_error("AVX2 unavailable");
  }
  auto model = CpuModel::load(*profile, load, error);
  if (!model) throw std::runtime_error(error);
  CpuEngineConfig config;
  config.threads = 2;
  config.executor_spin_count = 0;
  config.max_context = 1024;
  config.shared_kv_pages = pages;
  config.prefill_chunk_size = 128;
  auto reference = CpuEngine::create(model, config, error);
  if (!reference) throw std::runtime_error(error);
  std::vector<std::int32_t> tokens(579);
  for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = 1 + (i * 17) % 1024;
  const auto expected = evaluate(*reference, tokens);
  {
    // Ten workers used to split 6,144 convolution channels into 614/615
    // channel spans, giving each worker a different scalar SiLU tail.
    auto uneven = config;
    uneven.threads = 10;
    auto candidate = CpuEngine::create(model, uneven, error);
    if (!candidate) throw std::runtime_error(error);
    if (expected != evaluate(*candidate, tokens))
      throw std::runtime_error("Prefill logits changed between two and ten workers");
    std::cout << "Uneven convolution partition matches the two-thread reference\n";
  }
  {
    // Cover a full convolution ring wrap, Q8 gate tails and uneven key-head
    // partitions. Compare every logit after each step with serial decode.
    auto decode = config;
    decode.threads = 1;
    auto serial = CpuEngine::create(model, decode, error);
    if (!serial) throw std::runtime_error(error);
    const auto rows = evaluate(*serial, tokens, {}, 5);
    if (rows.size() != 5U * profile->text.vocab_size)
      throw std::runtime_error("Missing decode logits");
    for (const int threads : {6, 10}) {
      decode.threads = threads;
      auto parallel = CpuEngine::create(model, decode, error);
      if (!parallel) throw std::runtime_error(error);
      const auto actual = evaluate(*parallel, tokens, {}, 5);
      if (rows.size() != actual.size() || std::memcmp(rows.data(), actual.data(), rows.size() * sizeof(float)))
        throw std::runtime_error("Decode logits changed at " + std::to_string(threads) + " threads");
    }
    std::cout << "Serial and uneven parallel decode logits match bitwise\n";
  }
  for (std::size_t chunk : {32U, 64U, 512U, 1024U}) {
    config.prefill_chunk_size = chunk;
    auto candidate = CpuEngine::create(model, config, error);
    if (!candidate) throw std::runtime_error(error);
    equal(expected, evaluate(*candidate, tokens));
    for (std::size_t length : {127U, 221U, 511U}) {
      auto prefix = candidate->register_prefix(std::span(tokens).first(length),
                                               "chunk-regression", error);
      if (!prefix) throw std::runtime_error(error);
      equal(expected, evaluate(*candidate, tokens, prefix));
    }
    std::cout << "Chunk " << chunk << ": cold and prefix-restored logits match bitwise\n";
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
