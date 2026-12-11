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
struct Logits {
  std::vector<float> values;
  std::size_t compared = 0;
  std::size_t row = 0;
};
bool capture(void *context, std::size_t, std::int32_t, const float *values,
             std::size_t count, std::string &error) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) {
      error = "Non-finite reference logit";
      return false;
    }
  }
  auto &logits = *static_cast<Logits *>(context);
  logits.values.insert(logits.values.end(), values, values + count);
  return true;
}
bool compare(void *context, std::size_t step, std::int32_t, const float *values,
             std::size_t count, std::string &error) {
  auto &logits = *static_cast<Logits *>(context);
  if (logits.compared + count > logits.values.size()) {
    error = "Unexpected extra batch logits";
    return false;
  }
  const float *expected = logits.values.data() + logits.compared;
  if (std::memcmp(values, expected, count * sizeof(float)) != 0) {
    std::size_t first = 0;
    float max_delta = 0;
    while (first < count && std::memcmp(values + first, expected + first, sizeof(float)) == 0)
      ++first;
    for (std::size_t i = first; i < count; ++i)
      max_delta = std::max(max_delta, std::abs(values[i] - expected[i]));
    error = "Batched logits differ from single-request logits at row " +
            std::to_string(logits.row) + ", step " + std::to_string(step) +
            ", first differing ID " + std::to_string(first) +
            ", max absolute error " + std::to_string(max_delta);
    return false;
  }
  logits.compared += count;
  return true;
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--avx2"))
    throw std::runtime_error("Usage: cpu_batch_model_test <HF directory> <Q4 artifact> [--avx2]");
  std::string error;
  auto check = [&](bool ok) {
    if (!ok) throw std::runtime_error("Batch model check failed: " + error);
  };
  auto profile = ProfileLoader::load_from_hf_directory(argv[1], error);
  check(bool(profile));
  CpuLoadOptions options;
  options.model_dir = argv[1];
  options.cpu_q4_h128_path = argv[2];
  if (argc == 4) {
    options.cpu_q8_backend = cpu::Q8_0Backend::avx2;
    if (!cpu::q8_0_backend_available(options.cpu_q8_backend))
      throw std::runtime_error("AVX2 unavailable");
  }
  auto model = CpuModel::load(*profile, options, error);
  check(bool(model));
  CpuEngineConfig config;
  config.threads = 6; // Include uneven row partitions and eight-row tails.
  config.max_resident_requests = 32;
  config.max_context = 256;
  config.batch_greedy = false;
  auto reference_config = config;
  reference_config.mlp_prepare_min_tokens = 0;
  auto engine = CpuEngine::create(model, reference_config, error);
  check(bool(engine));
  std::vector<Logits> reference(32);
  std::vector<CpuRequestSpec> specs(32);
  const std::size_t lengths[] = {7, 31, 65, 127, 128, 129};
  for (std::size_t r = 0; r < specs.size(); ++r) {
    reference[r].row = r;
    auto &spec = specs[r];
    spec.prompt_tokens.assign(lengths[r % 6], 1 + static_cast<int>(r));
    spec.forced_output_tokens = {19, 13, 198, 18};
    spec.max_new_tokens = spec.forced_output_tokens.size();
    spec.logits_callback = capture;
    spec.logits_callback_context = &reference[r];
    const auto id = engine->submit(spec, error);
    check(id != 0);
    CpuRequestResult result;
    do {
      check(engine->advance(id, error));
      check(engine->result(id, result));
      check(result.status != CpuRequestStatus::failed);
    } while (result.status != CpuRequestStatus::complete);
    check(reference[r].values.size() == spec.max_new_tokens * profile->text.vocab_size);
    check(engine->release(id));
    spec.logits_callback = compare;
  }
  engine.reset();
  engine = CpuEngine::create(model, config, error);
  check(bool(engine));
  for (std::size_t count : {4U, 8U, 9U, 12U, 16U, 17U, 20U, 32U}) {
    std::vector<CpuRequestId> ids;
    for (std::size_t r = 0; r < count; ++r) {
      reference[r].compared = 0;
      const auto id = engine->submit(specs[r], error);
      check(id != 0);
      ids.push_back(id);
      CpuRequestResult result;
      do {
        check(engine->advance(id, error));
        check(engine->result(id, result));
      } while (result.status == CpuRequestStatus::prefill);
      check(result.status == CpuRequestStatus::decode);
    }
    for (std::size_t token = 1; token < specs[0].max_new_tokens; ++token)
      check(engine->advance_batch(ids, error));
    for (std::size_t r = 0; r < count; ++r) {
      CpuRequestResult result;
      check(engine->result(ids[r], result));
      check(result.status == CpuRequestStatus::complete);
      check(reference[r].compared == reference[r].values.size());
      check(engine->release(ids[r]));
    }
    std::cout << "B=" << count << ": full-vocabulary logits match bitwise\n";
  }
  // Mixed rows must consume only their own scores and RNG. Compare both raw
  // callbacks and selected tokens, including unbounded top-p and the heap cutoff.
  std::vector<CpuRequestId> ids;
  std::vector<std::vector<std::int32_t>> expected;
  for (int k : {0, 20, 64, 65, 1}) {
    const auto r = ids.size();
    auto req = specs[r];
    req.forced_output_tokens.clear();
    req.sampling.top_k = k;
    req.sampling.temperature = k == 1 ? 0.0f : 0.7f;
    req.sampling.repetition_penalty = r % 2 ? 1.0f : 1.15f;
    req.sampling.seed = 123 + r;
    reference[r] = {};
    reference[r].row = r;
    req.logits_callback = capture;
    auto id = engine->submit(req, error);
    check(id != 0);
    CpuRequestResult result;
    do {
      check(engine->advance(id, error) && engine->result(id, result));
    } while (result.status != CpuRequestStatus::complete);
    expected.push_back(result.output_tokens);
    check(engine->release(id));
    req.logits_callback = compare;
    id = engine->submit(req, error);
    check(id != 0);
    do {
      check(engine->advance(id, error) && engine->result(id, result));
    } while (result.status == CpuRequestStatus::prefill);
    check(result.status == CpuRequestStatus::decode);
    ids.push_back(id);
  }
  for (std::size_t step = 1; step < expected.front().size(); ++step)
    check(engine->advance_batch(ids, error));
  for (std::size_t r = 0; r < ids.size(); ++r) {
    CpuRequestResult result;
    check(engine->result(ids[r], result));
    check(result.status == CpuRequestStatus::complete && result.output_tokens == expected[r]);
    check(reference[r].compared == reference[r].values.size());
    check(engine->release(ids[r]));
  }
  std::cout << "Mixed sampling rows match single-request logits and outputs\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
