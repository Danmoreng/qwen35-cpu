#include "qwen35x/compiler/compiler.h"
#include "qwen35x/runtime/cpu_engine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace qwen35x;
namespace {
bool capture(void *context, std::size_t, std::int32_t, const float *v,
             std::size_t n, std::string &) {
  auto &out = *static_cast<std::vector<float> *>(context);
  out.insert(out.end(), v, v + n);
  return true;
}
bool terminal(CpuRequestStatus status) {
  return status == CpuRequestStatus::complete ||
         status == CpuRequestStatus::cancelled ||
         status == CpuRequestStatus::failed;
}
struct TokenConstraint final : CpuSamplingConstraint {
  std::vector<std::int32_t> tokens;
  std::size_t next = 0;
  bool apply(float *logits, std::size_t count, std::string &error) override {
    if (next >= tokens.size() || std::size_t(tokens[next]) >= count) { error = "Constraint index"; return false; }
    const auto value = logits[tokens[next]];
    std::fill(logits, logits + count, -std::numeric_limits<float>::infinity());
    logits[tokens[next]] = value; return true;
  }
  bool accept(std::int32_t token, std::string &error) override {
    if (next >= tokens.size() || token != tokens[next]) { error = "Unmasked token selected"; return false; }
    ++next; return true;
  }
};
} // namespace
int main(int argc, char **argv) try {
  if (argc != 3 && argc != 4)
    throw std::runtime_error(
        "Usage: cpu_scheduler_model_test <HF directory> <Q4 artifact>");
  std::string error;
  auto check = [&](bool ok) {
    if (!ok)
      throw std::runtime_error("Scheduler check failed: " + error);
  };
  auto profile = ProfileLoader::load_from_hf_directory(argv[1], error);
  check(bool(profile));
  CpuLoadOptions options;
  options.model_dir = argv[1];
  options.cpu_q4_h128_path = argv[2];
  auto model = CpuModel::load(*profile, options, error);
  check(bool(model));
  CpuEngineConfig config;
  config.threads = 2;
  config.max_resident_requests = 2;
  config.max_context = 2048;
  auto reference = CpuEngine::create(model, config, error);
  check(bool(reference));
  if(argc==4) {
    check(std::string(argv[3])=="--pages");
    config.shared_kv_pages=true;
  }
  config.max_queued_requests = 8;
  config.max_decode_batch_size = 2;
  config.max_buffered_tokens = 2;
  // With two resident slots, a stream of short requests used to keep the ID
  // cursor moving forward forever. Exercise both prefill and single-row decode.
  for (bool decode : {false, true}) {
    auto cfg = config;
    cfg.prefill_chunk_size = 4;
    cfg.max_decode_batch_size = 1;
    cfg.max_buffered_tokens = 4;
    auto fair = CpuEngine::create(model, cfg, error);
    check(bool(fair));
    CpuRequestSpec request;
    request.prompt_tokens.assign(decode ? 1 : 16, 1);
    request.max_new_tokens = decode ? 4 : 1;
    request.sampling.temperature = 0;
    const auto first = fair->submit(request, error);
    bool progressed;
    check(first != 0 && fair->step(progressed, error) && progressed);
    request.prompt_tokens = {2};
    request.max_new_tokens = decode ? 2 : 1;
    for (int i = 0; i < 6; ++i) {
      check(fair->submit(request, error) != 0);
      check(fair->step(progressed, error) && progressed);
      if (decode) check(fair->step(progressed, error) && progressed);
    }
    CpuRequestResult result;
    check(fair->result(first, result));
    if (result.status != CpuRequestStatus::complete)
      throw std::runtime_error(decode ? "Decode starved by arrivals" : "Prefill starved by arrivals");
  }
  // Ragged prompts, interrupted chunks and one complete private prefix. Compare
  // unrounded logits before the HTTP layer applies a softmax and rounds them.
  if (model->supports_selected_logits()) {
    // One cold builder and two exact hits share the hidden vector, but each
    // request must project its own ordered IDs and invoke its own callback.
    {
      auto cached = CpuEngine::create(model, config, error);
      check(bool(cached));
      CpuRequestSpec request;
      request.prompt_tokens.assign(37, 1234);
      request.trust_namespace = "selected-exact";
      request.register_prefix_tokens = request.prompt_tokens.size();
      request.max_new_tokens = 1;
      request.selected_logits_callback = capture;
      std::array<std::vector<float>, 3> logits;
      std::array<CpuRequestId, 3> ids;
      const std::array<std::vector<std::int32_t>, 3> selected{{
          {123, 456, 789}, {789, 123, 789}, {456, 123}}};
      for (std::size_t i = 0; i < ids.size(); ++i) {
        request.selected_logit_tokens = selected[i];
        request.forced_output_tokens = {selected[i].front()};
        request.selected_logits_callback_context = &logits[i];
        ids[i] = cached->submit(request, error);
        check(ids[i] != 0);
      }
      for (std::size_t i = 0; i < ids.size(); ++i) {
        bool progressed;
        check(cached->step(progressed, error) && progressed);
        CpuRequestResult result;
        check(cached->result(ids[i], result) && result.status == CpuRequestStatus::complete);
        check(result.output_tokens == std::vector<std::int32_t>{selected[i].front()});
        check(result.committed_tokens == 37 && result.decode_forwards == 0);
        check(result.prefill_tokens == (i ? 0U : 37U) && result.cached_prefix_tokens == (i ? 37U : 0U));
        check(result.prefix_restore_ms == 0 && result.prefix_written_tokens == (i ? 0U : 37U));
        check(logits[i].size() == selected[i].size());
        check(cached->release(ids[i]));
      }
      check(logits[1] == std::vector<float>{logits[0][2], logits[0][0], logits[0][2]});
      check(logits[2] == std::vector<float>{logits[0][1], logits[0][0]});
      const auto stats = cached->stats();
      check(stats.prefix_builds == 1 && stats.prefix_hits == 2 && stats.prefix_cached_tokens == 74);
      check(stats.prefix_entries == 1 && stats.resident_requests == 0 && stats.queued_requests == 0);
    }
    auto run = [&](int width, std::size_t chunk, const std::array<std::size_t, 4> &lengths) {
      auto cfg = config;
      cfg.max_prefill_requests = width;
      cfg.max_resident_requests = 4;
      cfg.prefill_chunk_size = chunk;
      auto test = CpuEngine::create(model, cfg, error);
      check(bool(test));
      std::array<std::vector<float>, 4> logits;
      std::vector<CpuRequestId> pending;
      for (std::size_t i = 0; i < logits.size(); ++i) {
        CpuRequestSpec req;
        req.prompt_tokens.assign(lengths[i], 1234 + static_cast<int>(i));
        req.trust_namespace = "classifier-test";
        req.selected_logit_tokens = {123, 456, 789};
        req.forced_output_tokens = {123};
        req.max_new_tokens = 1;
        req.selected_logits_callback = capture;
        req.selected_logits_callback_context = &logits[i];
        if (i == 0) {
          req.prefix = test->register_prefix(req.prompt_tokens, req.trust_namespace, error);
          check(bool(req.prefix));
        }
        if (i == 1) req.register_prefix_tokens = 3;
        pending.push_back(test->submit(req, error));
        check(pending.back() != 0);
      }
      for (int tick = 0; tick < 32; ++tick) {
        bool advanced;
        check(test->step(advanced, error));
        if (!advanced) break;
      }
      for (auto id : pending) {
        CpuRequestResult result;
        check(test->result(id, result) && result.status == CpuRequestStatus::complete);
      }
      check((test->stats().shared_prefill_ticks > 0) == (width > 1));
      return logits;
    };
    auto compare = [&](std::size_t chunk, const std::array<std::size_t, 4> &lengths) {
      const auto single = run(1, chunk, lengths), shared = run(4, chunk, lengths);
      for (std::size_t row = 0; row < single.size(); ++row) {
        check(single[row].size() == 3 && shared[row].size() == 3);
        for (std::size_t col = 0; col < 3; ++col)
          check(std::abs(single[row][col] - shared[row][col]) < 0.001F);
      }
    };
    compare(8, {5, 8, 11, 14});
    compare(128, {5, 67, 128, 193});
    if (profile->text.hidden_size == 1024 && profile->text.interleaved_rope_sections[0] > 0) {
      auto image_run = [&](std::size_t width) {
        auto cfg = config;
        cfg.max_resident_requests = 3;
        cfg.max_prefill_requests = width;
        auto test = CpuEngine::create(model, cfg, error);
        check(bool(test));
        std::array<std::vector<float>, 3> logits;
        std::array<CpuRequestSpec, 3> requests;
        std::vector<CpuRequestId> pending;
        constexpr std::size_t image_offset = 7;
        for (std::size_t i = 0; i < requests.size(); ++i) {
          auto &req = requests[i];
          req.prompt_tokens.assign(23 + i * 6, 1234 + static_cast<int>(i));
          req.trust_namespace = "image-suffix-test";
          req.selected_logit_tokens = {123, 456, 789};
          req.forced_output_tokens = {123};
          req.max_new_tokens = 1;
          req.selected_logits_callback = capture;
          req.selected_logits_callback_context = &logits[i];
          if (i < 2) {
            const std::size_t grid_width = 2 + i, grid_height = 2;
            auto projected = std::make_shared<std::vector<float>>(grid_width * grid_height * 1024);
            for (std::size_t k = 0; k < projected->size(); ++k)
              (*projected)[k] = (static_cast<int>(k % (13 + i * 2)) - 6) * 0.01F;
            req.image = CpuImagePrompt{image_offset, grid_width, grid_height, std::move(projected)};
            req.register_prefix_tokens = image_offset + grid_width * grid_height;
            const auto builder = test->submit(req, error);
            check(builder != 0);
            for (;;) {
              CpuRequestResult result;
              check(test->result(builder, result));
              if (result.status == CpuRequestStatus::complete) break;
              bool advanced;
              check(test->step(advanced, error) && advanced);
            }
            req.prefix = test->find_prefix(std::span(req.prompt_tokens).first(req.register_prefix_tokens),
                                           req.trust_namespace);
            check(bool(req.prefix));
            req.register_prefix_tokens = 0;
            check(test->release(builder));
            logits[i].clear();
          }
        }
        const auto initial_ticks = test->stats().shared_prefill_ticks;
        for (auto &req : requests) {
          pending.push_back(test->submit(req, error));
          check(pending.back() != 0);
        }
        for (int tick = 0; tick < 32; ++tick) {
          bool advanced;
          check(test->step(advanced, error));
          if (!advanced) break;
        }
        for (auto id : pending) {
          CpuRequestResult result;
          check(test->result(id, result) && result.status == CpuRequestStatus::complete);
        }
        check((test->stats().shared_prefill_ticks > initial_ticks) == (width > 1));
        return logits;
      };
      const auto single = image_run(1), shared = image_run(3);
      for (std::size_t i = 0; i < single.size(); ++i)
        check(single[i].size() == 3 && single[i] == shared[i]);
    }
  }
  auto engine = CpuEngine::create(model, config, error);
  check(bool(engine));
  constexpr std::size_t count = 4;
  std::vector<float> expected[count], actual[count];
  std::vector<std::int32_t> delivered[count];
  CpuRequestSpec specs[count];
  CpuRequestId ids[count]{};
  const std::size_t lengths[count] = {65, 257, 129, 1024};
  for (std::size_t r = 0; r < count; ++r) {
    auto &s = specs[r];
    s.prompt_tokens.assign(lengths[r], 1 + static_cast<int>(r));
    s.max_new_tokens = 8;
    s.forced_output_tokens = {19, 13, 198, 18, 20, 21, 22, 23};
    s.logits_callback = capture;
    s.logits_callback_context = &expected[r];
    auto id = reference->submit(s, error);
    check(id != 0);
    CpuRequestResult result;
    do {
      check(reference->advance(id, error));
      check(reference->result(id, result));
    } while (!terminal(result.status));
    check(result.status == CpuRequestStatus::complete);
    reference->release(id);
    s.logits_callback_context = &actual[r];
    if (r < 3) {
      ids[r] = engine->submit(s, error);
      check(ids[r] != 0);
    }
  }
  check(engine->stats().resident_requests == 0 &&
        engine->stats().queued_requests == 3);
  check(!engine->advance(ids[0], error));
  std::size_t tick = 0;
  bool other_progress_while_blocked = false;
  for (; tick < 1000; ++tick) {
    if (tick == 3) {
      ids[3] = engine->submit(specs[3], error);
      check(ids[3] != 0);
    }
    bool progressed = false;
    check(engine->step(progressed, error));
    if (tick < 20 && actual[1].size() > 0)
      other_progress_while_blocked = true;
    bool done = tick >= 3;
    for (std::size_t r = 0; r < count; ++r)
      if (ids[r]) {
        if (r != 0 || tick >= 20)
          check(engine->read_output(ids[r], 1, delivered[r], error));
        CpuRequestResult result;
        check(engine->result(ids[r], result));
        done &= terminal(result.status) && delivered[r].size() == 8;
      }
    check(engine->stats().resident_requests <= 2);
    if (done)
      break;
  }
  check(tick < 1000 && other_progress_while_blocked);
  for (std::size_t r = 0; r < count; ++r) {
    check(delivered[r] == specs[r].forced_output_tokens);
    check(expected[r].size() == actual[r].size());
    check(std::memcmp(expected[r].data(), actual[r].data(),
                      expected[r].size() * sizeof(float)) == 0);
    engine->release(ids[r]);
  }
  check(engine->stats().resident_requests == 0);

  // Withhold possible stop prefixes even when a consumer drains every tick.
  CpuRequestSpec stop;
  stop.prompt_tokens = {1, 2, 3};
  stop.max_new_tokens = 6;
  stop.forced_output_tokens = {2, 3, 4, 5, 6, 7};
  stop.stop_token_sequences = {{3, 4}};
  auto id = engine->submit(stop, error);
  check(id != 0);
  std::vector<std::int32_t> output;
  CpuRequestResult result;
  for (int i = 0; i < 20; ++i) {
    bool progressed;
    check(engine->step(progressed, error));
    check(engine->read_output(id, 2, output, error));
    check(engine->result(id, result));
    if (terminal(result.status))
      break;
  }
  check(result.status == CpuRequestStatus::complete &&
        output == std::vector<std::int32_t>{2} && result.generated_tokens == 3);
  engine->release(id);
  stop.stop_token_sequences = {{3, 4, 5}};
  check(engine->submit(stop, error) == 0);

  // Queue capacity, cancellation before/after admission, and idle backpressure.
  config.max_resident_requests = 1;
  config.max_queued_requests = 1;
  auto bounded = CpuEngine::create(model, config, error);
  check(bool(bounded));
  stop.stop_token_sequences.clear();
  auto a = bounded->submit(stop, error);
  check(a != 0);
  check(bounded->submit(stop, error) == 0);
  bool progressed;
  check(bounded->step(progressed, error));
  auto b = bounded->submit(stop, error);
  check(b != 0);
  check(bounded->submit(stop, error) == 0);
  check(bounded->cancel(b));
  check(bounded->result(b, result));
  check(result.status == CpuRequestStatus::cancelled);
  bounded->release(b);
  b = bounded->submit(stop, error);
  check(b != 0);
  check(bounded->step(progressed, error));
  check(bounded->step(progressed, error));
  check(!progressed);
  check(bounded->cancel(a));
  check(bounded->stats().resident_requests == 0);
  check(bounded->step(progressed, error));
  check(progressed);
  check(bounded->result(b, result));
  check(result.status == CpuRequestStatus::decode);
  // Single-flight followers wait without state; cancellation reelects a leader.
  for (int scenario = 0; scenario < 3; ++scenario) {
    config.max_resident_requests = 3;
    config.max_queued_requests = 8;
    config.max_buffered_tokens = 16;
    config.max_prefix_bytes = scenario == 2 ? 1 : 256 * 1024 * 1024;
    auto shared = CpuEngine::create(model, config, error);
    check(bool(shared));
    CpuRequestId branches[3];
    std::vector<float> cold[3], warm[3];
    for (int r = 0; r < 3; ++r) {
      CpuRequestSpec request;
      request.prompt_tokens.assign(257, 1);
      request.prompt_tokens.push_back(2 + r);
      request.max_new_tokens = 4;
      request.forced_output_tokens = {19, 13, 198, 18};
      request.logits_callback = capture;
      request.logits_callback_context = &cold[r];
      auto reference_id = reference->submit(request, error);
      check(reference_id != 0);
      do {
        check(reference->advance(reference_id, error));
        check(reference->result(reference_id, result));
      } while (!terminal(result.status));
      reference->release(reference_id);
      request.logits_callback_context = &warm[r];
      request.register_prefix_tokens = 257;
      request.trust_namespace = "single-flight";
      branches[r] = shared->submit(request, error);
      check(branches[r] != 0);
    }
    check(shared->step(progressed, error));
    check(shared->stats().resident_requests == 1 &&
          shared->stats().queued_requests == 2);
    if (scenario == 1)
      check(shared->cancel(branches[0]));
    bool done = false;
    for (int i = 0; i < 100 && !done; ++i) {
      check(shared->step(progressed, error));
      done = true;
      for (auto branch : branches) {
        check(shared->result(branch, result));
        done &= terminal(result.status);
      }
    }
    check(done);
    std::size_t cached = 0;
    for (int r = 0; r < 3; ++r) {
      check(shared->result(branches[r], result));
      cached += result.cached_prefix_tokens;
      if (scenario == 1 && r == 0)
        continue;
      check(result.status == CpuRequestStatus::complete);
      check(cold[r].size() == warm[r].size());
      check(std::memcmp(cold[r].data(), warm[r].data(),
                        cold[r].size() * sizeof(float)) == 0);
    }
    check(shared->stats().prefix_builds == (scenario == 2 ? 0U : 1U));
    check(shared->stats().prefix_build_fallbacks == (scenario == 2 ? 1U : 0U));
    check(cached == (scenario == 0 ? 514U : scenario == 1 ? 257U : 0U));
  }
  // Extend an existing snapshot and deduplicate concurrent extension builders.
  config.max_prefix_bytes = 256 * 1024 * 1024;
  auto growing = CpuEngine::create(model, config, error);
  check(bool(growing));
  CpuRequestSpec extension;
  extension.prompt_tokens.assign(258, 1);
  extension.max_new_tokens = 4;
  extension.forced_output_tokens = {19, 13, 198, 18};
  extension.trust_namespace = "growing";
  std::vector<float> extension_cold, extension_warm[2];
  extension.logits_callback = capture;
  extension.logits_callback_context = &extension_cold;
  const auto cold_id = reference->submit(extension, error);
  check(cold_id != 0);
  do {
    check(reference->advance(cold_id, error)); check(reference->result(cold_id, result));
  } while (!terminal(result.status));
  reference->release(cold_id);
  auto initial = growing->register_prefix(std::span(extension.prompt_tokens).first(128), "growing", error);
  check(bool(initial)); initial.reset();
  CpuRequestId extended[2];
  for (int r = 0; r < 2; ++r) {
    extension.prefix = growing->find_prefix(extension.prompt_tokens, "growing");
    check(extension.prefix && extension.prefix->token_count() == 128);
    extension.register_prefix_tokens = 257;
    extension.logits_callback_context = &extension_warm[r];
    extended[r] = growing->submit(extension, error); check(extended[r] != 0);
  }
  extension.prefix.reset();
  for (int tick = 0; tick < 100; ++tick) {
    check(growing->step(progressed, error));
    bool complete = true;
    for (auto id : extended) { check(growing->result(id, result)); complete &= terminal(result.status); }
    if (complete) break;
  }
  for (int r = 0; r < 2; ++r) {
    check(growing->result(extended[r], result) && result.status == CpuRequestStatus::complete);
    check(extension_cold == extension_warm[r]);
    check(result.cached_prefix_tokens == (r == 0 ? 128U : 257U));
    check(result.prefix_written_tokens == (r == 0 ? 129U : 0U));
    growing->release(extended[r]);
  }
  check(growing->stats().prefix_builds == 1);
  check(growing->find_prefix(extension.prompt_tokens, "growing")->token_count() == 257);
  check(!growing->find_prefix(extension.prompt_tokens, "other-tenant"));
  auto changed = extension.prompt_tokens; changed[200] = 2;
  check(growing->find_prefix(changed, "growing")->token_count() == 128);
  changed[0] = 2;
  check(!growing->find_prefix(changed, "growing"));
  // LRU eviction retains the touched entry and respects the configured budget.
  const std::vector<std::int32_t> prefix_a(32, 1), prefix_b(32, 2), prefix_c(32, 3);
  auto sizing = growing->register_prefix(prefix_a, "sizing", error); check(bool(sizing));
  config.max_prefix_bytes = 2 * sizing->size_bytes() + 1024;
  auto lru = CpuEngine::create(model, config, error); check(bool(lru));
  { auto p = lru->register_prefix(prefix_a, "lru", error); check(bool(p)); }
  { auto p = lru->register_prefix(prefix_b, "lru", error); check(bool(p)); }
  { auto p = lru->find_prefix(prefix_a, "lru"); check(bool(p)); }
  { auto p = lru->register_prefix(prefix_c, "lru", error); check(bool(p)); }
  check(lru->stats().prefix_entries == 2 && lru->stats().prefix_evictions == 1);
  check(lru->stats().prefix_bytes <= config.max_prefix_bytes);
  check(!lru->find_prefix(prefix_b, "lru") && lru->find_prefix(prefix_a, "lru"));
  // Sampling restrictions must apply to both the single-row greedy shortcut
  // and the batched projection path, with request-private acceptance state.
  config.max_buffered_tokens = 16;
  auto constrained = CpuEngine::create(model, config, error); check(bool(constrained));
  for (int rows : {1, 2}) {
    std::vector<CpuRequestId> requests;
    std::vector<std::shared_ptr<TokenConstraint>> constraints;
    for (int r = 0; r < rows; ++r) {
      auto filter = std::make_shared<TokenConstraint>();
      filter->tokens = {19 + r, 13 + r, 198 + r};
      CpuRequestSpec spec; spec.prompt_tokens = {1, 2, 3}; spec.max_new_tokens = 3;
      spec.sampling.temperature = 0; spec.sampling_constraint = filter;
      auto id = constrained->submit(spec, error); check(id != 0);
      constraints.push_back(filter); requests.push_back(id);
    }
    for (int tick = 0; tick < 16; ++tick) {
      check(constrained->step(progressed, error));
      bool done = true;
      for (auto id : requests) { check(constrained->result(id, result)); done &= terminal(result.status); }
      if (done) break;
    }
    for (std::size_t r = 0; r < requests.size(); ++r) {
      check(constrained->result(requests[r], result) && result.status == CpuRequestStatus::complete);
      check(result.output_tokens == constraints[r]->tokens && constraints[r]->next == 3);
      constrained->release(requests[r]);
    }
  }
  std::cout << "Single/batched greedy sampling constraints and private state passed\n";
  std::cout << "Longest-prefix lookup, namespace isolation, extension parity and LRU eviction passed\n";
  std::cout << "Single-flight builds, leader cancellation, budget fallback and "
               "exact branch logits passed\n";
  std::cout
      << "Serving queues, delayed arrivals, private logits, fair progress, "
         "backpressure, stop withholding and cancellation passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
