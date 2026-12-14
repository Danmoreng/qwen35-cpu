#include "server_batch_tuning.h"
#include <iostream>

using namespace qwen35x::server;

int main() try {
  require(resolve_profile("auto", false) == "latency" && resolve_profile("auto", true) == "decision",
          "Automatic profile does not match model");
  require(resolve_profile("decode", false) == "decode", "Missing decode profile");
  require(resolve_profile("decode-long", false) == "decode-long", "Missing sustained decode profile");
  bool invalid_long = false;
  try { resolve_profile("decode-long", true); } catch (const std::runtime_error &) { invalid_long = true; }
  require(invalid_long, "Sustained decode profile accepted a decision model");
  require(resolve_profile("prefill", false) == "prefill", "Missing prefill profile");
  bool invalid_prefill = false;
  try { resolve_profile("prefill", true); } catch (const std::runtime_error &) { invalid_prefill = true; }
  require(invalid_prefill, "Prefill profile accepted a decision model");
  bool invalid_decode = false;
  try { resolve_profile("decode", true); } catch (const std::runtime_error &) { invalid_decode = true; }
  require(invalid_decode, "Decode profile accepted a decision model");
  for (const auto *invalid : {"unknown", "decision"}) {
    bool rejected = false;
    try { resolve_profile(invalid, false); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "Invalid profile accepted");
  }
  auto topo = topology::rank(4, "model", {{{0, 1}, 0}, {{2, 3}, 0}}, {});
  const auto choices = thread_choices(topo, 4, 0);
  require(choices.front().placement.cpus == std::vector<unsigned>{0, 2} &&
          choices.back().placement.cpus.size() == 4, "Physical placement must precede SMT");
  const auto manual = thread_choices(topo, 4, 3);
  const auto pinned = thread_choices(topo, 4, 0, true);
  require(pinned.front().placement.name == "physical-pinned" &&
          pinned.front().placement.cpus == std::vector<unsigned>{0, 2} &&
          owner_cpus(pinned.front().placement) == std::vector<unsigned>{0} &&
          owner_cpus(choices.front().placement) == choices.front().placement.cpus &&
          thread_choices(topo, 4, 3, true).front().placement.cpus.empty(),
          "Prompt tuning must reserve the owner CPU only for a pinned choice");
  require(manual.size() == 1 && manual.front().placement.cpus.empty() && manual.front().threads == 3,
          "Explicit thread count must keep OS placement");
  const ProbeWorkload chat{{}, false, 48, 5};
  auto request = chat.request(0, chat.prompt);
  require(request.sampling.temperature == 1 && request.sampling.top_p == 1 && !request.sampling.top_k &&
          request.sampling.seed < 0 && request.sampling.repetition_penalty == 1 &&
          request.prompt_tokens.size() == 48 && request.max_new_tokens == 5, "Incorrect chat workload");
  for (const auto context : {2u, 8u, 16u, 512u}) {
    const auto work = ProbeWorkload::greedy_decode(context);
    request = work.request(0, work.prompt);
    require(work.decode_only && work.prompt && work.outputs > 1 && work.prompt + work.outputs - 1 <= context &&
            request.sampling.temperature == 0 && request.sampling.repetition_penalty == 1 &&
            !request.prefix && !request.register_prefix_tokens && request.forced_output_tokens.empty() &&
            request.draft_mode == qwen35x::CpuDraftMode::off, "Invalid greedy decode workload");
  }
  for (const auto context : {2u, 128u, 512u, 639u, 8192u}) {
    const auto work = ProbeWorkload::greedy_decode(context, true);
    request = work.request(0, work.prompt);
    require(work.decode_only && !work.prefill_only && work.outputs == std::min(context, 128u) &&
            work.prompt == std::min<std::size_t>(512, context - work.outputs + 1) &&
            request.max_new_tokens == work.outputs && request.prompt_tokens.size() == work.prompt &&
            request.sampling.temperature == 0 && request.sampling.repetition_penalty == 1 &&
            !request.prefix && !request.register_prefix_tokens && request.forced_output_tokens.empty() &&
            request.draft_mode == qwen35x::CpuDraftMode::off, "Invalid sustained decode workload");
  }
  for (const auto context : {1u, 128u, 512u, 4096u}) {
    const auto work = ProbeWorkload::prompt_processing(context);
    request = work.request(0, work.prompt);
    require(work.prefill_only && !work.decode_only && work.prompt == std::min(context, 512u) &&
            request.max_new_tokens == 1 && request.sampling.temperature == 0 &&
            !request.prefix && !request.register_prefix_tokens && request.draft_mode == qwen35x::CpuDraftMode::off,
            "Invalid uncached prompt workload");
  }
  const std::int32_t ids[] = {101, 102, 103, 104};
  const ProbeWorkload qev{ids, true, 74, 1};
  request = qev.request(1, qev.prompt);
  require(request.selected_logit_tokens.size() == 3 && request.selected_logits_callback &&
          request.forced_output_tokens.size() == 1 && request.prompt_tokens.size() == 74, "Incorrect Qev workload");

  BatchTuning actual, original;
  require(!actual.cacheable(false), "A skipped sweep has no calibration");
  actual.probes.push_back({{"phase", "width"}});
  require(!actual.cacheable(true) && actual.cacheable(false), "Unmeasured thread choice cached");
  original.choice = choices.front();
  original.width = 2;
  original.prefill_requests = 2;
  original.prefill_chunk = 128;
  original.probes.push_back({{"phase", "threads"}});
  require(original.cacheable(true), "Completed thread calibration was discarded");
  auto saved = original.selection();
  require(restore_selection(actual, saved, choices, 4, 0, true, true) &&
          original.selection() == actual.selection(), "Valid cache was rejected");
  require(!restore_selection(actual, saved, choices, 1, 0, true, true), "Exceeded current memory budget");
  require(!restore_selection(actual, saved, manual, 4, 0, true, true), "Changed thread override");
  require(!restore_selection(actual, saved, choices, 4, 1, true, true), "Changed width override");
  actual = BatchTuning{};
  require(!restore_selection(actual, saved, choices, 4, 0, false, false), "Changed prefill override");
  saved["placement"]["cpus"] = {0, 8};
  require(!restore_selection(actual, saved, choices, 4, 0, true, true), "Disallowed CPU in cache");
  for (const auto &bad : {Json(3), Json(1.5), Json("two"), Json(-1), Json(nullptr)}) {
    saved = original.selection();
    saved["batch_width"] = bad;
    require(!restore_selection(actual, saved, choices, 4, 0, true, true), "Invalid cached batch width");
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
