// SPDX-License-Identifier: MIT
// Browser benchmark entry points for unconstrained, batch-one text generation.
#include "qwen35x/compiler/compiler.h"
#include "qwen35x/runtime/cpu_engine.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <stdexcept>
using namespace qwen35x;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static std::unique_ptr<CpuEngine> engine;
static std::string response;
static const char *reply(const Json &json) {
  response = json.dump();
  return response.c_str();
}

extern "C" const char *load_text_model() try {
  std::string error;
  auto profile = ProfileLoader::load_from_hf_directory("/model", error);
  if (!profile) throw std::runtime_error(error);
  CpuLoadOptions load;
  load.model_dir = "/model";
  load.cpu_q4_h128_path = "/model/model.q35h";
  auto model = CpuModel::load(*profile, load, error);
  if (!model) throw std::runtime_error(error);
  CpuEngineConfig config;
  config.threads = 6;
  config.max_context = 512;
  config.prefill_chunk_size = 32;
  engine = CpuEngine::create(model, config, error);
  if (!engine) throw std::runtime_error(error);
  return reply({{"format", model->weight_format()}, {"head", model->head_weight_format()}});
} catch (const std::exception &e) { return reply({{"error", e.what()}}); }

extern "C" const char *generate(const char *prompt_json) try {
  CpuRequestSpec spec;
  spec.prompt_tokens = Json::parse(prompt_json).get<std::vector<std::int32_t>>();
  spec.max_new_tokens = 33;
  spec.sampling.temperature = 0;
  spec.sampling.repetition_penalty = 1;
  std::string error;
  const auto start = Clock::now();
  const auto id = engine->submit(std::move(spec), error);
  if (!id) throw std::runtime_error(error);
  CpuRequestResult result;
  Clock::time_point first;
  do {
    if (!engine->advance(id, error) || !engine->result(id, result)) throw std::runtime_error(error);
    if (first == Clock::time_point{} && !result.output_tokens.empty()) first = Clock::now();
  } while (result.status == CpuRequestStatus::prefill || result.status == CpuRequestStatus::decode);
  const auto end = Clock::now();
  engine->release(id);
  if (result.status != CpuRequestStatus::complete || result.decode_forwards != 32)
    throw std::runtime_error("Incomplete greedy decode");
  using Ms = std::chrono::duration<double, std::milli>;
  return reply({{"first_ms", Ms(first - start).count()}, {"decode_ms", Ms(end - first).count()},
    {"decode_forwards", result.decode_forwards}, {"token_ids", result.output_tokens}});
} catch (const std::exception &e) { return reply({{"error", e.what()}}); }
