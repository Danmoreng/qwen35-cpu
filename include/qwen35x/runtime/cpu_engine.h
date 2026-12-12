#pragma once

#include "qwen35x/runtime/options.h"
#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <stdexcept>

namespace qwen35x {

// Immutable CPU weights shared by engines. Loading does not create a thread
// pool.
class CpuModel final {
public:
  static std::shared_ptr<const CpuModel>
  load(const ModelProfile &profile, const CpuLoadOptions &options,
       std::string &error);
  ~CpuModel();
  // Read-only sizing inputs for admission planning after weights are loaded.
  const ModelProfile &profile() const noexcept;
  cpu::Q8_0Backend backend() const noexcept;
  bool has_mtp_weights() const noexcept;
  const char* weight_format() const noexcept;
  const char* head_weight_format() const noexcept;
  // Whether the loaded output matrix supports the restricted option readout.
  bool supports_selected_logits() const noexcept;

private:
  struct Impl;
  explicit CpuModel(std::shared_ptr<const Impl> impl);
  std::shared_ptr<const Impl> impl_;
  friend class CpuEngine;
};

using CpuRequestId = std::uint64_t;
// Immutable in-process hybrid snapshot. Handles pin storage until released.
// Compatibility is bound to the actual loaded CpuModel object, not filenames.
class CpuPrefix final {
public:
  ~CpuPrefix();
  std::size_t token_count() const;
  std::size_t size_bytes() const;

private:
  struct Impl;
  explicit CpuPrefix(std::shared_ptr<const Impl> impl);
  std::shared_ptr<const Impl> impl_;
  friend class CpuEngine;
};
enum class CpuRequestStatus { prefill, decode, complete, cancelled, failed, queued };
struct CpuEngineConfig {
  // Optional serial diagnostic sink. Caller owns it for the engine lifetime.
  // Timed release comparisons must leave this null.
  std::vector<CpuDecodeStage> *operation_profile = nullptr;
  std::vector<CpuPrefillStage> *prefill_profile = nullptr;
  int threads = 8;
  std::size_t max_resident_requests = 32;
  std::size_t max_context = 8192;
  std::size_t prefill_chunk_size = 0;
  // Independently tunable preparation thresholds. The MLP producer is used
  // only by eligible multithreaded WASM H128/DOT4 execution.
  std::size_t linear_prepare_min_tokens = 128;
  std::size_t mlp_prepare_min_tokens = 8;
  std::size_t gqa4_min_tokens = 8;
  bool balance_attention_rows = false, merge_tail_jobs = false;
  // Zero keeps backend selection; explicit 16/32 override contiguous KV storage.
  std::size_t kv_cache_bits = 0;
  std::size_t executor_spin_count = 1024U * 128U * 50U;
  // Shared vocabulary-tile reduction for all-greedy batches. False preserves
  // the full-logits reference. General sampling/callbacks always use logits.
  bool batch_greedy = true;
  // Experimental eight-row greedy head tile on native AVX512 VNNI.
  bool greedy_head_t8 = false;
  // Dispatch private state rows jointly when B >= executor thread count.
  bool parallel_state_batches = true;
  std::size_t max_prefix_bytes = 256 * 1024 * 1024;
  // Nonzero enables bounded serving mode. Drive it through step/read_output.
  // The record limit is max_resident_requests + max_queued_requests, including
  // terminal results until release. Queued requests have no allocated KV state.
  std::size_t max_queued_requests = 0;
  std::size_t max_decode_batch_size = 32;
  std::size_t max_prefill_requests = 1; // Opt-in short selected-readout requests, 1..8.
  std::size_t max_buffered_tokens = 256;
  // Opt-in FP16 shared prefix pages; contiguous caches remain the reference.
  bool shared_kv_pages = false;
  std::size_t mtp_max_tokens = 1;
};
// Request-local sampling restriction. Called only by the engine owner, never
// concurrently. apply masks disallowed logits; accept advances after selection.
// Implementations must return an error if no finite candidate remains.
class CpuSamplingConstraint {
public:
  virtual ~CpuSamplingConstraint() = default;
  virtual bool apply(float *logits, std::size_t count, std::string &error) = 0;
  virtual bool accept(std::int32_t token, std::string &error) = 0;
  // Optional private state for greedy drafting. The input scores already
  // include the draft repetition penalty.
  virtual std::unique_ptr<CpuSamplingConstraint> fork_for_greedy_draft() const { return {}; }
};
inline constexpr std::size_t max_mtp_draft_tokens = 4;
enum class CpuDraftMode { off, ngram, input, mtp };
inline CpuDraftMode parse_cpu_draft_mode(std::string_view value) {
  if (value == "off") return CpuDraftMode::off;
  if (value == "ngram") return CpuDraftMode::ngram;
  if (value == "input") return CpuDraftMode::input;
  if (value == "mtp") return CpuDraftMode::mtp;
  throw std::invalid_argument("draft mode must be off, ngram, input or mtp");
}

// Projected rows in the Qwen3.5 text embedding space, in row-major patch order.
// The token offset points to the first placeholder after the vision start token.
struct CpuImagePatchGrid {
  std::size_t token_offset = 0;
  std::size_t width = 0;
  std::size_t height = 0;
  std::span<const float> embeddings;
};

// Shared, immutable rows keep an image alive across queued prefill steps.
struct CpuImagePrompt {
  std::size_t token_offset = 0;
  std::size_t width = 0;
  std::size_t height = 0;
  std::shared_ptr<const std::vector<float>> embeddings;

  CpuImagePatchGrid grid() const {
    return {token_offset, width, height, embeddings ? std::span<const float>(*embeddings) : std::span<const float>{}};
  }
};

struct CpuRequestSpec {
  std::vector<std::int32_t> prompt_tokens;
  std::vector<std::int32_t> forced_output_tokens;
  std::size_t max_new_tokens = 128;
  SamplingOptions sampling;
  std::vector<std::int32_t> stop_token_ids;
  std::vector<std::vector<std::int32_t>> stop_token_sequences;
  // Invoked synchronously, with raw logits before penalties/sampling. It must
  // not reenter this engine. The callback context must outlive the request.
  ReferenceLogitsCallback logits_callback = nullptr;
  void *logits_callback_context = nullptr;
  std::shared_ptr<CpuSamplingConstraint> sampling_constraint;
  // Optional restricted H128/DOT4 readout. Values follow these token IDs,
  // including duplicates, rather than vocabulary indexing. Requires its own
  // callback, no full callback, and exactly one forced output token.
  std::vector<std::int32_t> selected_logit_tokens;
  ReferenceLogitsCallback selected_logits_callback = nullptr;
  void *selected_logits_callback_context = nullptr;
  std::shared_ptr<const CpuPrefix> prefix;
  std::string trust_namespace;
  // Serving mode only: build these leading tokens once for concurrent requests
  // in the same namespace. May extend an attached shorter prefix. Zero disables
  // automatic single-flight registration.
  std::size_t register_prefix_tokens = 0;
  CpuDraftMode draft_mode = CpuDraftMode::off;
  std::vector<std::int32_t> draft_source_tokens;
  // Single-image selected readout with fresh prefill state.
  std::optional<CpuImagePrompt> image;
};
struct CpuRequestResult {
  CpuRequestStatus status = CpuRequestStatus::prefill;
  std::vector<std::int32_t> output_tokens;
  // Sampled/forced tokens, including EOS or stop tokens withheld from output.
  std::size_t generated_tokens = 0;
  std::size_t committed_tokens = 0;
  std::size_t prefill_tokens = 0, decode_forwards = 0;
  std::size_t cached_prefix_tokens = 0;
  // Newly computed tokens successfully published in a prefix snapshot.
  std::size_t prefix_written_tokens = 0;
  double prefix_restore_ms = 0;
  double queue_ms = 0;
  // Forward-call time only; aggregate serving timing must also include sampling
  // and scheduling.
  double prefill_ms = 0, decode_ms = 0;
  std::string error;
};

struct CpuEngineStats {
  std::size_t draft_rounds = 0, proposed_tokens = 0, accepted_draft_tokens = 0;
  std::size_t replayed_tokens = 0;
  std::uint64_t batch_ticks = 0, batch_rows = 0;
  std::uint64_t projection_batches = 0, lm_head_batches = 0;
  std::uint64_t greedy_lm_head_batches = 0, greedy_t8_head_batches = 0;
  std::uint64_t state_batches = 0;
  std::uint64_t shared_prefill_ticks = 0, shared_prefill_requests = 0;
  std::size_t queued_requests = 0, resident_requests = 0;
  std::uint64_t prefix_builds = 0, prefix_build_fallbacks = 0;
  std::uint64_t prefix_hits = 0, prefix_cached_tokens = 0, prefix_evictions = 0;
  std::size_t prefix_entries = 0, prefix_bytes = 0;
  std::size_t physical_kv_bytes = 0;
  std::size_t draft_cooldowns = 0;
  double mtp_prefill_ms = 0, mtp_draft_ms = 0, mtp_verify_ms = 0, mtp_repair_ms = 0;
  // Index zero counts one proposal plus the pending token, and so on.
  std::array<std::size_t, max_mtp_draft_tokens> mtp_batches_by_proposals{};
};

// One owner calls these methods serially. Each engine owns one executor and
// scratch workspace; independent engines can share CpuModel read-only.
// Request IDs are monotonic within an engine and are never reused.
class CpuEngine final {
public:
  static std::unique_ptr<CpuEngine>
  create(std::shared_ptr<const CpuModel> model, const CpuEngineConfig &config,
         std::string &error);
  ~CpuEngine();
  CpuEngine(const CpuEngine &) = delete;
  CpuEngine &operator=(const CpuEngine &) = delete;
  // Synchronously initialize each persistent executor worker once, excluding
  // the calling thread. Discard the engine if any worker fails initialization.
  bool initialize_workers(bool (*initialize)(const void *) noexcept, const void *context);
  // Synchronous Qwen3.5-0.8B image prefill probe with fresh KV and recurrent
  // state. The prompt includes one placeholder per projected row. Returns the
  // selected vocabulary logits at the final prompt position.
  bool prefill_image_logits(std::span<const std::int32_t> tokens, const CpuImagePatchGrid &image,
                            std::span<const std::int32_t> selected_tokens,
                            std::vector<float> &logits, std::string &error);
  CpuRequestId submit(CpuRequestSpec spec, std::string &error);
  // Explicit synchronous build, deduplicated by exact tokens, namespace and
  // snapshot kind. Pass mtp to include the sidecar's committed attention KV.
  std::shared_ptr<const CpuPrefix>
  register_prefix(std::span<const std::int32_t> tokens,
                  std::string trust_namespace, std::string &error,
                  CpuDraftMode draft_mode = CpuDraftMode::off);
  // Longest retained exact match in this engine/namespace; updates LRU order.
  // Does not build state or run inference. The returned handle pins its storage.
  std::shared_ptr<const CpuPrefix>
  find_prefix(std::span<const std::int32_t> tokens, const std::string &trust_namespace,
              CpuDraftMode draft_mode = CpuDraftMode::off);
  // One prefill chunk or decode step. Opt-in drafting may deliver up to five tokens.
  bool advance(CpuRequestId id, std::string &error);
  // One decode row per distinct active request, in the supplied row order.
  // Prompts must be initialized first. Empty batches are a no-op; B=1 keeps
  // the existing fast path. Validation errors leave every request untouched.
  bool advance_batch(std::span<const CpuRequestId> ids, std::string &error);
  // At most one admission and one prefill chunk or decode batch. No waiting for
  // a full batch. Returns success separately from whether any work progressed.
  bool step(bool &progressed, std::string &error);
  // Append up to max_tokens confirmed tokens; incomplete stop sequences are
  // withheld until resolved. Drain to unblock a slow request independently.
  bool read_output(CpuRequestId id, std::size_t max_tokens,
                   std::vector<std::int32_t> &output, std::string &error);
  CpuEngineStats stats() const;
  bool cancel(CpuRequestId id);
  bool release(CpuRequestId id);
  bool result(CpuRequestId id, CpuRequestResult &out) const;

private:
  struct Impl;
  explicit CpuEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

} // namespace qwen35x
