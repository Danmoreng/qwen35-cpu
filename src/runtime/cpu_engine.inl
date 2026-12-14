// Included after the reference implementation's internal CPU helpers.
struct CpuModel::Impl {
  ModelProfile profile;
  RuntimeDims dims;
  ModelWeights weights;
  std::unique_ptr<MtpWeights> mtp;
  cpu::Q8_0Backend backend;
  bool gguf=false;
};
CpuModel::CpuModel(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
CpuModel::~CpuModel() = default;
const ModelProfile &CpuModel::profile() const noexcept { return impl_->profile; }
cpu::Q8_0Backend CpuModel::backend() const noexcept { return impl_->backend; }
bool CpuModel::has_mtp_weights() const noexcept { return impl_->mtp != nullptr; }
bool CpuModel::supports_selected_logits() const noexcept {
  const auto &head = impl_->weights.embed_tokens;
  return head.is_q4_0() && head.q4_dot4 && !head.packed_q4_0_blocks.empty() &&
      !head.q8_gate_rows && head.g16_tiles.empty() && head.gguf_parts.empty();
}
const char* CpuModel::head_weight_format() const noexcept {
  const auto& head=impl_->weights.embed_tokens;
  if(!head.g16_tiles.empty()) return head.uses_q4_h128_transform?"h128-q4-g16-dot4":"identity-q4-g16-dot4";
  if(!head.gguf_parts.empty()) return "gguf-k-quant";
  if(head.is_q8_0()) return "identity-q8-g32";
  return head.uses_q4_h128_transform?"h128-q4-g32-dot4":"identity-q4-g32-dot4";
}
const char* CpuModel::weight_format() const noexcept {
  if (impl_->gguf) return impl_->weights.embed_tokens.is_q4_0()?"gguf-q4_0-dot4":"gguf-k-quants";
  const bool gates = std::any_of(impl_->weights.layers.begin(), impl_->weights.layers.end(),
      [](const auto &layer) { return layer.linear.in_proj_all_cpu.q8_gate_rows != 0; });
  if (impl_->weights.embed_tokens.is_q8_0()) return gates?"h128-q4-dot4-q8-gates-head":"h128-q4-dot4-q8-head";
  return gates?"h128-q4-dot4-q8-gates":"h128-q4-dot4";
}
std::shared_ptr<const CpuModel>
CpuModel::load(const ModelProfile &profile,
               const CpuLoadOptions &options, std::string &error) {
  error.clear();
  if (profile.family != "qwen3.5" ||
      options.cpu_q4_h128_path.empty()) {
    error = "CpuModel requires an H128 artifact or a supported Qwen3.5-0.8B GGUF.";
    return nullptr;
  }
  auto model = std::make_shared<Impl>();
  model->profile = profile;
  model->backend = cpu::q8_0_resolve_backend(options.cpu_q8_backend);
  if (!build_runtime_dims(profile, model->dims, error)) return nullptr;
  const auto architecture = text_architecture(profile);
  if (architecture == TextArchitecture::unsupported) {
    error = "Expected the Qwen3.5-0.8B, Qwen3.5-2B or Qwen3.5-4B text architecture.";
    return nullptr;
  }
  model->gguf = is_gguf_file(options.cpu_q4_h128_path);
  if (model->gguf && architecture != TextArchitecture::qwen35_0_8b) {
    error = "Native GGUF execution requires the Qwen3.5-0.8B text profile.";
    return nullptr;
  }
  if (!options.mtp_weights_path.empty() && architecture != TextArchitecture::qwen35_4b) {
    error = "An MTP sidecar requires the native Qwen3.5-4B text profile.";
    return nullptr;
  }
  if (
      !(model->gguf ? load_model_weights_from_quantized_gguf : load_model_weights_from_q4_h128)(options.cpu_q4_h128_path,
                          model->dims, profile, model->backend, 0,
                          model->weights, error))
    return nullptr;
  if (!options.mtp_weights_path.empty()) {
    model->mtp = std::make_unique<MtpWeights>();
    if (!load_mtp_weights(options.mtp_weights_path, model->backend, *model->mtp, error))
      return nullptr;
  }
  return std::shared_ptr<const CpuModel>(new CpuModel(std::move(model)));
}

struct CpuPrefix::Impl {
  std::shared_ptr<const CpuModel> model;
  CpuPrefixCacheSnapshot snapshot;
  std::vector<float> final_hidden;
  std::vector<std::uint16_t> mtp_keys, mtp_values;
  std::string trust_namespace;
  std::size_t prefill_chunk_size = 0, bytes = 0;
  bool paged_kv = false;
  bool has_image = false;
  std::size_t image_token_offset = 0, image_width = 0, image_height = 0;
  bool has_mtp() const noexcept { return !mtp_keys.empty(); }
};

namespace {
bool image_profile(const ModelProfile &profile, const RuntimeDims &dims) {
  return text_architecture(profile) == TextArchitecture::qwen35_0_8b &&
         dims.rope_dim == 64 && profile.text.interleaved_rope_sections == std::array<int, 3>{11, 11, 10};
}

using detail::ImageChunk;
using detail::image_chunk;
using detail::valid_image_grid;

void set_image_rope(ModelState &state, const CpuImagePatchGrid &image, std::size_t tokens,
                    const std::array<int, 3> &sections) {
  detail::set_image_rope(state.rope_inverse_frequency, state.rope_cosine,
                         state.rope_sine, image, tokens, sections);
}
} // namespace

struct CpuEngine::Impl {
  struct Sequence {
    CpuRequestSpec spec;
    CpuRequestResult result;
    ModelState state;
    std::vector<int> counts;
    std::mt19937 rng;
    std::vector<float> logits;
    detail::TokenDraft draft;
    std::unique_ptr<MtpState> mtp;
    int pending_token = -1;
    bool resident = false;
    std::uint64_t turn = 0;
    std::size_t consumed = 0;
    std::chrono::steady_clock::time_point arrival = std::chrono::steady_clock::now();
  };
  std::shared_ptr<const CpuModel> model;
  CpuEngineConfig config;
  std::unique_ptr<CpuExecutionContext> context;
  std::unordered_map<CpuRequestId, std::unique_ptr<Sequence>> requests;
  CpuRequestId next_id = 1;
  std::string attention_kernel;
  CpuEngineStats stats;
  bool scheduling = false, prefer_decode = true;
  std::uint64_t next_turn = 0;
  std::vector<std::shared_ptr<const CpuPrefix>> prefixes;
  std::size_t prefix_bytes = 0;
  bool supports_mtp() const noexcept {
    return model->impl_->mtp && model->supports_selected_logits() &&
           cpu::q8_0_backend_uses_avx2(model->impl_->backend);
  }
  bool prefix_room(std::size_t bytes, std::string &error) {
    if (bytes > config.max_prefix_bytes) {
      error = "Prefix exceeds the hybrid snapshot budget.";
      return false;
    }
    for (auto it = prefixes.begin();
         prefix_bytes > config.max_prefix_bytes - bytes &&
         it != prefixes.end();) {
      if (it->use_count() == 1) {
        prefix_bytes -= (*it)->size_bytes();
        ++stats.prefix_evictions;
        it = prefixes.erase(it);
      } else
        ++it;
    }
    if (prefix_bytes > config.max_prefix_bytes - bytes) {
      error = "Prefix store is full; active handles pin its snapshots.";
      return false;
    }
    return true;
  }
  bool adopt_prefix(const std::shared_ptr<const CpuPrefix> &prefix,
                    std::string &error) {
    if (const auto it = std::find(prefixes.begin(), prefixes.end(), prefix); it != prefixes.end()) {
      std::rotate(it, it + 1, prefixes.end());
      return true;
    }
    if (!prefix_room(prefix->size_bytes(), error))
      return false;
    prefixes.push_back(prefix);
    prefix_bytes += prefix->size_bytes();
    return true;
  }
  struct BatchScratch {
    std::vector<float> x, normed, projected, core, row, attention, residual;
    std::vector<float> post_norm, gate_up, mlp_hidden, mlp_output, final_hidden;
    std::vector<float> logits, verify_queries, verify_gates, verify_scores;
    std::vector<cpu::Q4_0ArgmaxResult> greedy_results;
    std::vector<int> greedy_tokens;
  } batch;
  MtpWorkspace mtp_scratch;
  std::vector<float> mtp_prefill_hidden, mtp_logits;

#include "cpu_engine_greedy.inl"
#include "cpu_engine_state_batch.inl"

  // For causal verification all lanes refer to one sequence. Keep only the
  // recurrent state after the pending token; suffix KV rows can be overwritten.
  std::vector<LinearAttentionState> draft_checkpoint;
  std::vector<std::vector<float>> draft_linear_inputs;
  bool full_attention_verify5(Sequence &s, const LayerWeights &layer,
                              FullAttentionState &state, std::string &error) {
    const auto &d = model->impl_->dims;
    const auto query_width = static_cast<std::size_t>(d.n_heads * d.head_dim);
    const auto kv_width = static_cast<std::size_t>(d.n_kv_heads * d.head_dim);
    const auto start = s.result.committed_tokens;
    auto &scratch = context->decode.full;
    batch.verify_queries.resize(5 * query_width);
    batch.verify_gates.resize(5 * query_width);
    batch.verify_scores.resize(5 * d.n_heads * (start + 5));
    for (std::size_t t = 0; t < 5; ++t) {
      const auto *q = batch.projected.data() + t * 2 * (query_width + kv_width);
      const auto *k = q + 2 * query_width;
      const auto rope = (start + t) * (d.rope_dim / 2);
      if (!prepare_full_attention_row(layer, d, state, static_cast<int>(start + t),
            s.state.rope_cosine.data() + rope, s.state.rope_sine.data() + rope,
            q, k, k + kv_width, scratch, error))
        return false;
      std::copy_n(scratch.q_normed.data(), query_width, batch.verify_queries.data() + t * query_width);
      std::copy_n(scratch.gate.data(), query_width, batch.verify_gates.data() + t * query_width);
    }
    const cpu::AttentionKvRows pages{state.pages.keys(), state.pages.values()};
    struct Job {
      cpu::VerifyAttention5 args;
      cpu::Q8_0Backend backend;
    } job{{batch.verify_queries.data(), batch.verify_gates.data(), state.k_cache_f16.data(),
           state.v_cache_f16.data(), state.pages.width() ? &pages : nullptr, batch.verify_scores.data(),
           batch.core.data(), static_cast<int>(start), d.n_heads, d.n_kv_heads,
           1.0F / std::sqrt(static_cast<float>(d.head_dim))}, layer.full.o_proj.q8_0_backend};
    const auto status = context->executor->parallel_for_rows(d.n_heads,
      [](void *opaque, std::size_t begin, std::size_t end) noexcept {
        auto &job = *static_cast<Job *>(opaque);
        cpu::causal_attention_verify5(job.args, begin, end, job.backend);
      }, &job);
    if (status == cpu::CpuExecutorStatus::ok) return true;
    error = std::string("Five-row attention executor failed: ") + cpu::cpu_executor_status_name(status);
    return false;
  }

  bool forward_batch(std::span<Sequence *> rows, std::string &error,
                     std::span<const std::int32_t> causal_inputs = {}) {
    const auto &d = model->impl_->dims;
    const auto &w = model->impl_->weights;
    const std::size_t count = rows.size(), hidden = d.hidden;
    const std::size_t intermediate = d.intermediate;
    auto &b = batch;
    b.x.resize(count * hidden);
    b.residual.resize(count * hidden);
    for (std::size_t r = 0; r < count; ++r)
      dequantize_embedding_row(w.embed_tokens, causal_inputs.empty() ? rows[r]->pending_token : causal_inputs[r],
                               b.x.data()+r*hidden, hidden);
    std::size_t linear_index = 0, full_index = 0;
    auto project = [&](const TensorData &weight,
                       const std::vector<float> &input,
                       std::vector<float> &output) {
      if (!matmul_2d_quantized_batch(context.get(), weight, input, count,
                                     output, error))
        return false;
      ++stats.projection_batches;
      return true;
    };
    for (const auto &layer : w.layers) {
      rms_norm_qwen3next_batch(b.x, count, hidden, layer.input_layernorm,
                               d.rms_eps, b.normed);
      const auto &input_weight = layer.is_linear ? layer.linear.in_proj_all_cpu
                                                 : layer.full.qkv_proj_cpu;
      if (!project(input_weight, b.normed, b.projected))
        return false;
      const std::size_t width = b.projected.size() / count;
      // A partial match can commit any row except the final speculative row.
      // Keep just the middle rows needed to advance the recurrent checkpoint.
      if (!causal_inputs.empty() && layer.is_linear && count > 2)
        draft_linear_inputs[linear_index].assign(b.projected.begin() + width,
                                                  b.projected.end() - width);
      const std::size_t core_width =
          layer.is_linear ? d.linear_v_dim : d.n_heads * d.head_dim;
      b.core.resize(count * core_width);
      // Each stateful kernel sees one request's state and absolute position;
      // no padded row can mutate state or access another request's scratch.
      if (causal_inputs.size() == 5 && !layer.is_linear && d.head_dim == 256 &&
          cpu::q8_0_backend_uses_avx2(layer.full.o_proj.q8_0_backend) &&
          (!rows[0]->state.full_states[full_index].k_cache_f16.empty() ||
           rows[0]->state.full_states[full_index].pages.width())) {
        if (!full_attention_verify5(*rows[0], layer, rows[0]->state.full_states[full_index], error))
          return false;
      } else if (causal_inputs.empty() && config.parallel_state_batches &&
          count >= context->executor->thread_count()) {
        if (!state_batch(layer, rows, linear_index, full_index, width,
                         core_width, error))
          return false;
      } else {
        for (std::size_t r = 0; r < count; ++r) {
          auto &s = *rows[r];
          const std::span<const float> projected(b.projected.data() + r * width,
                                                 width);
          bool ok;
          if (layer.is_linear)
            ok = run_linear_attention_step(
                context.get(), layer, d, s.state.linear_states[linear_index],
                b.normed, b.row, error, projected, true);
          else {
            const auto position = s.result.committed_tokens + (causal_inputs.empty() ? 0 : r);
            const auto rope_offset = position * (d.rope_dim / 2);
            ok = run_full_attention_step(
                context.get(), layer, d, s.state.full_states[full_index],
                b.normed, static_cast<int>(position),
                s.state.rope_cosine.data() + rope_offset,
                s.state.rope_sine.data() + rope_offset, b.row, error, projected, true);
          }
          if (!ok)
            return false;
          if (!causal_inputs.empty() && !r && layer.is_linear)
            draft_checkpoint[linear_index] = s.state.linear_states[linear_index];
          std::copy(b.row.begin(), b.row.end(),
                    b.core.begin() + r * core_width);
        }
      }
      if (layer.is_linear)
        ++linear_index;
      else
        ++full_index;
      if (!project(layer.is_linear ? layer.linear.out_proj : layer.full.o_proj,
                   b.core, b.attention))
        return false;
      cpu::add_f32(b.x.data(), b.attention.data(), b.residual.data(),
                   b.x.size());
      rms_norm_qwen3next_batch(b.residual, count, hidden,
                               layer.post_attention_layernorm, d.rms_eps,
                               b.post_norm);
      if (!project(layer.mlp_gate_up_cpu, b.post_norm, b.gate_up))
        return false;
      if (!matmul_mlp_down_batch(context.get(), layer.mlp_down, b.gate_up, count,
            intermediate, b.mlp_hidden, b.mlp_output, error))
        return false;
      ++stats.projection_batches;
      cpu::add_f32(b.residual.data(), b.mlp_output.data(), b.x.data(),
                   b.x.size());
    }
    rms_norm_qwen3next_batch(b.x, count, hidden, w.final_norm, d.rms_eps,
                             b.final_hidden);
    const bool greedy =
        config.batch_greedy && w.embed_tokens.is_q4_0() &&
        (causal_inputs.empty() || rows.front()->spec.sampling.repetition_penalty == 1) &&
        std::all_of(rows.begin(), rows.end(), [](const auto *s) {
          return s->spec.sampling.temperature <= 1e-6F &&
                 s->spec.forced_output_tokens.empty() &&
                 !s->spec.logits_callback && !s->spec.sampling_constraint;
        });
    b.greedy_tokens.clear();
    if (greedy) {
      if (!greedy_batch(rows, error))
        return false;
      ++stats.projection_batches;
      ++stats.greedy_lm_head_batches;
    } else if (!project(w.embed_tokens, b.final_hidden, b.logits))
      return false;
    ++stats.lm_head_batches;
    return true;
  }

  bool initialize(Sequence &s, std::string &error) {
    const auto &d = model->impl_->dims;
    const auto capacity =
        s.spec.prompt_tokens.size() + s.spec.max_new_tokens - 1;
    if (s.spec.draft_mode == CpuDraftMode::mtp &&
        (s.spec.max_new_tokens > 2 || s.spec.prefix || s.spec.register_prefix_tokens)) {
      s.mtp = std::make_unique<MtpState>();
      s.mtp->target_hidden.resize(d.hidden);
      const auto values = capacity * static_cast<std::size_t>(d.n_kv_heads) * d.head_dim;
      s.mtp->attention.k_cache_f16.resize(values);
      s.mtp->attention.v_cache_f16.resize(values);
    }
    const auto half = static_cast<std::size_t>(d.rope_dim / 2);
    s.state.rope_inverse_frequency.resize(half);
    for (std::size_t i = 0; i < half; ++i)
      s.state.rope_inverse_frequency[i] =
          std::pow(d.rope_theta, -static_cast<float>(2 * i) / d.rope_dim);
    s.state.rope_cosine.resize(capacity * half);
    s.state.rope_sine.resize(capacity * half);
    for (std::size_t p = 0; p < capacity; ++p)
      for (std::size_t i = 0; i < half; ++i) {
        const float angle =
            static_cast<float>(p) * s.state.rope_inverse_frequency[i];
        s.state.rope_cosine[p * half + i] = std::cos(angle);
        s.state.rope_sine[p * half + i] = std::sin(angle);
      }
    if (s.spec.image)
      set_image_rope(s.state, s.spec.image->grid(), capacity,
                     model->impl_->profile.text.interleaved_rope_sections);
    for (const auto &layer : model->impl_->weights.layers) {
      if (layer.is_linear) {
        auto &state = s.state.linear_states.emplace_back();
        // A prefix provides both buffers in full. Only cold starts need zeros.
        if (s.spec.prefix) continue;
        state.conv_state.resize(d.conv_state_size());
        state.recurrent_state.resize(d.recurrent_state_size());
      } else {
        auto &state = s.state.full_states.emplace_back();
        const auto values =
            capacity * static_cast<std::size_t>(d.n_kv_heads) * d.head_dim;
        if (config.shared_kv_pages) {
          state.pages=cpu::KvPagesF16(static_cast<std::size_t>(d.n_kv_heads)*d.head_dim,capacity);
        } else if (prefix_uses_fp16()) {
          state.k_cache_f16.resize(values);
          state.v_cache_f16.resize(values);
        } else {
          state.k_cache.resize(values);
          state.v_cache.resize(values);
        }
      }
    }
    if (s.spec.sampling.repetition_penalty > 1.0F && s.spec.selected_logit_tokens.empty()) {
      s.counts.resize(d.vocab_size);
      for (auto token : s.spec.prompt_tokens)
        ++s.counts[token];
    }
    s.rng.seed(s.spec.sampling.seed < 0
                   ? std::random_device{}()
                   : static_cast<std::uint32_t>(s.spec.sampling.seed));
    return true;
  }
  bool activate(Sequence &s, std::string &error) {
    const auto count = s.spec.prefix ? s.spec.prefix->token_count() : 0;
    // A selected readout ends after one forced token. On an exact hit advance()
    // projects the saved hidden vector without appending to KV or DeltaNet.
    const bool cached_readout = count && count == s.spec.prompt_tokens.size() &&
                                !s.spec.selected_logit_tokens.empty() && s.spec.max_new_tokens == 1;
    if (!cached_readout && !initialize(s, error)) return false;
    if (s.spec.prefix && !cached_readout) {
      const auto start = std::chrono::steady_clock::now();
      const auto &d = model->impl_->dims;
      const auto &prefix = *s.spec.prefix->impl_;
      if (!restore_cpu_prefix_state(prefix.snapshot, s.state, count, d)) {
        error = "Invalid complete hybrid prefix snapshot.";
        return false;
      }
      if (s.mtp) {
        auto &attention = s.mtp->attention;
        std::copy(prefix.mtp_keys.begin(), prefix.mtp_keys.end(), attention.k_cache_f16.begin());
        std::copy(prefix.mtp_values.begin(), prefix.mtp_values.end(), attention.v_cache_f16.begin());
        s.mtp->target_hidden = prefix.final_hidden;
      }
      s.result.prefix_restore_ms = elapsed_ms(start);
    }
    if (s.spec.prefix) {
      s.result.cached_prefix_tokens = count;
      ++stats.prefix_hits;
      stats.prefix_cached_tokens += count;
      s.result.committed_tokens = count;
      if (!adopt_prefix(s.spec.prefix, error)) return false;
    }
    s.resident = true;
    s.result.status = CpuRequestStatus::prefill;
    return true;
  }
  #include "cpu_engine_singleflight.inl"
  static bool terminal(const Sequence &s) {
    return s.result.status == CpuRequestStatus::complete ||
           s.result.status == CpuRequestStatus::cancelled ||
           s.result.status == CpuRequestStatus::failed;
  }
  static std::size_t confirmed(const Sequence &s) {
    const auto &tokens = s.result.output_tokens;
    if (terminal(s)) return tokens.size();
    std::size_t held = 0;
    for (const auto &stop : s.spec.stop_token_sequences)
      for (std::size_t n=1; n<stop.size() && n<=tokens.size(); ++n)
        if (std::equal(stop.begin(), stop.begin()+n, tokens.end()-n))
          held = std::max(held, n);
    return tokens.size()-held;
  }
  bool output_ready(const Sequence &s) const {
    return s.result.output_tokens.size()-s.consumed < config.max_buffered_tokens;
  }
  void retire(Sequence &s) {
    if (!config.max_queued_requests || !s.resident || !terminal(s)) return;
    s.state = ModelState{};
    s.mtp.reset();
    std::vector<int>().swap(s.counts);
    std::vector<float>().swap(s.logits);
    s.spec.prefix.reset();
    s.resident = false;
  }
  bool select(Sequence &s, int greedy_token, std::span<float> logits, std::string &error) {
    const auto index = s.result.output_tokens.size();
    if(s.spec.selected_logits_callback &&
       !s.spec.selected_logits_callback(s.spec.selected_logits_callback_context,index,
         s.spec.forced_output_tokens[index],logits.data(),logits.size(),error))return false;
    if (s.spec.logits_callback &&
        !s.spec.logits_callback(s.spec.logits_callback_context, index,
                                s.spec.forced_output_tokens.empty()
                                    ? -1
                                    : s.spec.forced_output_tokens[index],
                                logits.data(), logits.size(), error))
      return false;
    if (s.spec.sampling_constraint &&
        !s.spec.sampling_constraint->apply(logits.data(), logits.size(), error)) return false;
    int token = greedy_token;
    if (!s.spec.forced_output_tokens.empty())
      token = s.spec.forced_output_tokens[index];
    else if (token < 0 &&
             !sample_token_from_logits(logits, s.spec.sampling, s.counts,
                                       s.rng, token, error))
      return false;
    if (token < 0 || token >= model->impl_->dims.vocab_size) {
      error = "Invalid sampled token.";
      return false;
    }
    if (s.spec.sampling_constraint && !s.spec.sampling_constraint->accept(token, error)) return false;
    ++s.result.generated_tokens;
    s.result.output_tokens.push_back(token);
    if (!s.counts.empty()) ++s.counts[token];
    s.pending_token = token;
    std::size_t trim =
        std::find(s.spec.stop_token_ids.begin(), s.spec.stop_token_ids.end(),
                  token) != s.spec.stop_token_ids.end()
            ? 1
            : 0;
    for (const auto &stop : s.spec.stop_token_sequences)
      if (generated_ends_with_sequence(s.result.output_tokens, stop))
        trim = std::max(trim, stop.size());
    if (trim) {
      s.result.output_tokens.resize(s.result.output_tokens.size() - trim);
      s.result.status = CpuRequestStatus::complete;
    } else
      s.result.status = s.result.output_tokens.size() == s.spec.max_new_tokens
                            ? CpuRequestStatus::complete
                            : CpuRequestStatus::decode;
    return true;
  }
  bool select_batch_row(Sequence &s, std::size_t row, std::string &error) {
    if (!batch.greedy_tokens.empty())
      return select(s, batch.greedy_tokens[row], {}, error);
    // Each verification or decode row is consumed exactly once, in order.
    const auto vocab = static_cast<std::size_t>(model->impl_->dims.vocab_size);
    return select(s, -1, std::span(batch.logits).subspan(row * vocab, vocab), error);
  }
  bool draft_mtp(Sequence &s, std::size_t room, detail::DraftProposal &proposal,
                 std::string &error) {
    const auto start = std::chrono::steady_clock::now();
    const auto &m = *model->impl_;
    const auto position = s.result.committed_tokens;
    auto previous = std::span<const float>(s.mtp->target_hidden);
    std::int32_t token = s.pending_token;
    const auto limit = std::min({room, config.mtp_max_tokens, proposal.tokens.size()});
    auto constraint = s.spec.sampling_constraint
        ? s.spec.sampling_constraint->fork_for_greedy_draft() : nullptr;
    for (std::size_t row = 0; row < limit; ++row) {
      if (!mtp_forward(context.get(), *m.mtp, m.weights.embed_tokens, m.dims, s.state,
            *s.mtp, mtp_scratch, position + row, token, previous, error))
        return false;
      if (constraint) {
        if (!compute_next_logits_from_embedding(context.get(), m.weights.embed_tokens,
                                                 mtp_scratch.head_hidden, mtp_logits, error))
          return false;
        const float penalty = s.spec.sampling.repetition_penalty;
        if (penalty > 1.0F) {
          const auto penalize = [penalty](float &value) {
            value = value > 0 ? value / penalty : value * penalty;
          };
          for (std::size_t i = 0; i < mtp_logits.size(); ++i)
            if (s.counts[i] > 0) penalize(mtp_logits[i]);
          for (std::size_t i = 0; i < row; ++i) {
            const auto prior = proposal.tokens[i];
            const auto end = proposal.tokens.begin() + i;
            if (!s.counts[prior] && std::find(proposal.tokens.begin(), end, prior) == end)
              penalize(mtp_logits[prior]);
          }
        }
        // A proposal may fail to extend its private grammar. The target can
        // still continue from its live grammar by verifying the shorter prefix.
        std::string draft_error;
        if (!constraint->apply(mtp_logits.data(), mtp_logits.size(), draft_error)) break;
        const auto best = std::max_element(mtp_logits.begin(), mtp_logits.end());
        token = static_cast<std::int32_t>(best - mtp_logits.begin());
        if (!std::isfinite(*best) || !constraint->accept(token, draft_error)) break;
      } else if (!greedy_q4_token(context.get(), m.weights.embed_tokens, mtp_scratch.head_hidden,
                                 s.counts, s.spec.sampling.repetition_penalty, token, error)) {
        return false;
      }
      proposal.tokens[proposal.count++] = token;
      if (constraint && std::find(s.spec.stop_token_ids.begin(), s.spec.stop_token_ids.end(), token) !=
                            s.spec.stop_token_ids.end()) break;
      previous = mtp_scratch.head_hidden;
    }
    stats.mtp_draft_ms += elapsed_ms(start);
    return true;
  }

  bool advance_mtp_cache(Sequence &s, std::size_t position,
                         std::span<const std::int32_t> tokens, std::span<const float> result_hidden,
                         double &timer, std::string &error) {
    const auto start = std::chrono::steady_clock::now();
    const auto &m = *model->impl_;
    if (!mtp_store_kv(context.get(), *m.mtp, m.weights.embed_tokens, m.dims, s.state,
          *s.mtp, mtp_scratch, position, tokens, s.mtp->target_hidden, result_hidden, error))
      return false;
    s.mtp->target_hidden.assign(result_hidden.end() - m.dims.hidden, result_hidden.end());
    timer += elapsed_ms(start);
    return true;
  }

  bool verify_draft(Sequence &s, const detail::DraftProposal &proposal, std::string &error) {
    const auto started = s.mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::array<Sequence *, max_mtp_draft_tokens + 1> rows;
    rows.fill(&s);
    std::array<std::int32_t, max_mtp_draft_tokens + 1> input{s.pending_token};
    std::copy_n(proposal.tokens.begin(), proposal.count, input.begin()+1);
    const auto width = proposal.count + 1;
    draft_checkpoint.resize(s.state.linear_states.size());
    draft_linear_inputs.resize(s.state.linear_states.size());
    if (!forward_batch(std::span(rows).first(width), error, std::span(input).first(width)))
      return false;
    const auto position = s.result.committed_tokens;
    ++stats.draft_rounds;
    stats.proposed_tokens += proposal.count;
    std::size_t accepted = 0, used = 0;
    while (used < width) {
      if (!select_batch_row(s, used, error)) return false;
      ++used;
      if (used == width || s.pending_token != input[used]) break;
      ++accepted;
      if (terminal(s)) break;
    }
    stats.accepted_draft_tokens += accepted;
    if (!s.mtp && !terminal(s) && s.draft.record_verification(proposal, accepted, s.result.generated_tokens))
      ++stats.draft_cooldowns;
    if (used < width && !terminal(s)) {
      s.state.linear_states.swap(draft_checkpoint);
      for (auto &full : s.state.full_states)
        if (full.pages.width()) full.pages.truncate(position + used);
      if (used > 1) {
        const auto &m = *model->impl_;
        std::size_t linear = 0;
        for (const auto &layer : m.weights.layers) {
          if (!layer.is_linear) continue;
          const auto inputs = std::span<const float>(draft_linear_inputs[linear]);
          const auto stride = inputs.size() / (width - 2);
          for (std::size_t row = 1; row < used; ++row) {
            if (!run_linear_attention_step(context.get(), layer, m.dims, s.state.linear_states[linear],
                  batch.normed, batch.row, error, inputs.subspan((row - 1) * stride, stride), true))
              return false;
          }
          ++linear;
        }
        stats.replayed_tokens += used - 1;
      }
    }
    if (s.mtp) {
      ++stats.mtp_batches_by_proposals[proposal.count - 1];
      stats.mtp_verify_ms += elapsed_ms(started);
      if (!terminal(s)) {
        // The first draft KV row used the actual target hidden state. Any
        // further committed rows need their true target inputs after verification.
        const auto &m = *model->impl_;
        const auto hidden = static_cast<std::size_t>(m.dims.hidden);
        const auto target_rows = std::span<const float>(batch.final_hidden).first(used * hidden);
        const auto repair = std::chrono::steady_clock::now();
        if (!mtp_store_kv(context.get(), *m.mtp, m.weights.embed_tokens, m.dims, s.state,
              *s.mtp, mtp_scratch, position + 1, std::span(input).subspan(1, used - 1),
              target_rows.first(hidden), target_rows.subspan(hidden), error))
          return false;
        s.mtp->target_hidden.assign(target_rows.end() - hidden, target_rows.end());
        stats.mtp_repair_ms += elapsed_ms(repair);
      }
    }
    s.result.committed_tokens += used;
    s.result.decode_forwards += used;
    return true;
  }

  std::size_t prefill_chunk_size(std::size_t tokens) const noexcept {
    const auto &loaded = *model->impl_;
    const bool native_vnni = !loaded.gguf && loaded.backend == cpu::Q8_0Backend::avx512_vnni;
    return detail::native_prefill_chunk_size(config.prefill_chunk_size, tokens,
                                              loaded.dims.hidden, native_vnni);
  }

  bool short_readout(const Sequence &s) const {
    auto remaining = s.spec.prompt_tokens.size() - s.result.committed_tokens;
    if (s.spec.selected_logit_tokens.empty() || !remaining || remaining > 128)
      return false;
    if (!s.spec.image) return true;
    const auto &image = *s.spec.image;
    // Prefill segments use their own RoPE tables and KV state. Share the
    // projection only once every image embedding is already in that state.
    return s.result.committed_tokens >= image.token_offset + image.width * image.height;
  }

  bool shared_prefill(const std::vector<CpuRequestId> &ids, std::string &error) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<PrefillSegment> segments;
    std::vector<std::int32_t> tokens;
    for (auto id : ids) {
      auto &s = *requests.at(id);
      const auto pos = s.result.committed_tokens;
      const auto chunk = prefill_chunk_size(s.spec.prompt_tokens.size());
      auto count = detail::prefill_chunk_token_count(pos, s.spec.prompt_tokens.size() - pos, chunk);
      if (s.spec.register_prefix_tokens > pos) count = std::min(count, s.spec.register_prefix_tokens - pos);
      segments.push_back({&s.state, static_cast<int>(pos), count, {}});
      tokens.insert(tokens.end(), s.spec.prompt_tokens.begin() + pos, s.spec.prompt_tokens.begin() + pos + count);
    }
    const auto &weights = model->impl_->weights;
    std::vector<float> unused;
    if (!run_forward_cpu_q8_batch(context.get(), weights, model->impl_->dims, *segments.front().state,
        tokens.data(), tokens.size(), 0, false, unused, nullptr, nullptr, error, nullptr, segments)) return false;
    ++stats.shared_prefill_ticks;
    stats.shared_prefill_requests += ids.size();
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto &s = *requests.at(ids[i]);
      auto &part = segments[i];
      s.result.committed_tokens += part.count;
      s.result.prefill_tokens += part.count;
      if (s.result.committed_tokens == s.spec.prompt_tokens.size()) {
        if (!compute_selected_logits_from_embedding(context.get(), weights.embed_tokens, part.hidden,
              s.spec.selected_logit_tokens, s.logits, error) || !select(s, -1, s.logits, error)) return false;
      }
      if (s.result.committed_tokens == s.spec.register_prefix_tokens) publish_prefix(s, std::move(part.hidden));
      s.result.prefill_ms += elapsed_ms(start) / ids.size();
    }
    return true;
  }

  bool advance(Sequence &s, std::string &error) {
    if (s.result.status != CpuRequestStatus::prefill &&
        s.result.status != CpuRequestStatus::decode)
      return true;
    const auto &d = model->impl_->dims;
    const auto &w = model->impl_->weights;
    const bool prefill = s.result.status == CpuRequestStatus::prefill;
    const bool selected=!s.spec.selected_logit_tokens.empty();
    const bool greedy = s.spec.sampling.temperature <= 1e-6F &&
                        s.spec.forced_output_tokens.empty() &&
                        !s.spec.logits_callback && !s.spec.sampling_constraint;
    CpuGreedySamplingState sampling{
        &s.counts, s.spec.sampling.repetition_penalty, -1, greedy};
    bool predict = true, ok;
    const auto start = std::chrono::steady_clock::now();
    const bool lookup_draft = s.spec.draft_mode == CpuDraftMode::ngram ||
                             s.spec.draft_mode == CpuDraftMode::input;
    if (!prefill && (s.mtp || (lookup_draft && !s.spec.sampling_constraint &&
                             s.draft.ready(s.result.generated_tokens))) &&
        s.spec.forced_output_tokens.empty() && !s.spec.logits_callback &&
        !model->impl_->gguf && model->supports_selected_logits() &&
        cpu::q8_0_backend_uses_avx2(model->impl_->backend)) {
      auto room = s.spec.max_new_tokens - s.result.generated_tokens;
      if (config.max_queued_requests)
        room = std::min(room, config.max_buffered_tokens - (s.result.output_tokens.size() - s.consumed));
      if (room > 1) {
        try {
          detail::DraftProposal proposal;
          ok = true;
          if (s.mtp) ok = draft_mtp(s, room - 1, proposal, error);
          else proposal = s.draft.propose(s.spec, s.result.output_tokens, room - 1);
          if (!ok || proposal.count) {
            if (ok) ok = verify_draft(s, proposal, error);
            s.result.decode_ms += elapsed_ms(start);
            if (!ok) { s.result.status = CpuRequestStatus::failed; s.result.error = error; }
            return ok;
          }
        } catch (const std::bad_alloc &) {
          s.result.status = CpuRequestStatus::failed;
          s.result.error = error = "Could not allocate draft verification workspace.";
          return false;
        }
      }
    }
    if (prefill && s.result.committed_tokens == s.spec.prompt_tokens.size()) {
      // A complete hit still performs private head selection; a cached sample
      // must never substitute for this request's penalties or RNG state.
      const auto &hidden = s.spec.prefix->impl_->final_hidden;
      if(selected)
        ok=compute_selected_logits_from_embedding(context.get(),w.embed_tokens,hidden,
          s.spec.selected_logit_tokens,s.logits,error);
      else if (greedy)
        ok = greedy_q4_token(context.get(), w.embed_tokens, hidden, s.counts,
                             s.spec.sampling.repetition_penalty,
                             sampling.next_token, error);
      else
        ok = compute_next_logits_from_embedding(context.get(), w.embed_tokens,
                                                hidden, s.logits, error);
      s.result.prefill_ms += elapsed_ms(start);
    } else if (prefill) {
      const auto chunk = prefill_chunk_size(s.spec.prompt_tokens.size());
      // Restores can stop inside a canonical chunk. Finish that chunk first,
      // so row/tiled attention dispatch does not shift at the prefix boundary.
      auto count =
          detail::prefill_chunk_token_count(s.result.committed_tokens,
              s.spec.prompt_tokens.size() - s.result.committed_tokens, chunk);
      const auto boundary = s.spec.register_prefix_tokens;
      const bool building = boundary && s.result.committed_tokens < boundary;
      if (building) count = std::min(count, boundary - s.result.committed_tokens);
      const bool publish = building && s.result.committed_tokens + count == boundary;
      std::vector<float> prefix_hidden;
      predict =
          s.result.committed_tokens + count == s.spec.prompt_tokens.size();
      const auto position = s.result.committed_tokens;
      const auto *tokens = s.spec.prompt_tokens.data() + position;
      const auto image = s.spec.image ? image_chunk(s.spec.image->grid(), position, count, d.hidden) : ImageChunk{};
      ok = run_forward_cpu_q8_batch(
          context.get(), w, d, s.state,
          tokens, count, static_cast<int>(position), predict && !selected, s.logits,
          greedy ? &sampling : nullptr, nullptr, error,
          (publish || (selected && predict)) ? &prefix_hidden : nullptr, {},
          s.mtp ? &mtp_prefill_hidden : nullptr, image.rows, image.offset);
      if (ok && s.mtp)
        ok = advance_mtp_cache(s, position, {tokens, count}, mtp_prefill_hidden, stats.mtp_prefill_ms, error);
      if(ok && selected && predict)
        ok=compute_selected_logits_from_embedding(context.get(),w.embed_tokens,prefix_hidden,
          s.spec.selected_logit_tokens,s.logits,error);
      if (ok) {
        s.result.committed_tokens += count;
        s.result.prefill_tokens += count;
        if (publish) publish_prefix(s, std::move(prefix_hidden));
      }
      s.result.prefill_ms += elapsed_ms(start);
    } else {
      // Streaming one projection changes cache residency for the next.
      // Compare whole greedy steps, giving each policy a token to settle.
      const auto threads = context->executor->thread_count();
      const bool tune = greedy && !s.mtp && w.embed_tokens.q4_dot4 && threads > 1 &&
                        w.embed_tokens.shape[0] / cpu::q4_0_packed_rows / threads >= 64;
      context->stream_decode = tune && context->greedy_choice.alternate();
      ok = run_forward_single_token(
          context.get(), w, d, s.state, s.pending_token,
          static_cast<int>(s.result.committed_tokens), s.logits, greedy ? &sampling : nullptr, error);
      context->stream_decode = false;
      if (ok && s.mtp && s.result.generated_tokens + 1 < s.spec.max_new_tokens)
        ok = advance_mtp_cache(s, s.result.committed_tokens, {&s.pending_token, 1},
            context->decode.forward.final_hidden, stats.mtp_repair_ms, error);
      if (ok) {
        ++s.result.committed_tokens;
        ++s.result.decode_forwards;
      }
      const auto ms = elapsed_ms(start);
      s.result.decode_ms += ms;
      if (ok && tune) context->observe_greedy_step(ms);
    }
    if (ok && predict)
      ok = select(s, sampling.next_token, s.logits, error);
    if (!ok) {
      s.result.status = CpuRequestStatus::failed;
      s.result.error = error;
    }
    return ok;
  }
};

CpuEngine::CpuEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CpuEngine::~CpuEngine() = default;
bool CpuEngine::initialize_workers(bool (*initialize)(const void *) noexcept, const void *context) {
  if (!initialize) return false;
  struct Init {
    bool (*apply)(const void *) noexcept;
    const void *context;
    std::atomic<bool> ok{true};
  } init{initialize, context};
  auto &executor = *impl_->context->executor;
  // The execution context uses a one-row threshold and static partitions.
  // Exactly one row per participant, with row zero on the owner thread.
  const auto status = executor.parallel_for_rows(executor.thread_count(),
      [](void *p, std::size_t first, std::size_t) noexcept {
        auto &job = *static_cast<Init *>(p);
        if (first && !job.apply(job.context)) job.ok.store(false, std::memory_order_relaxed);
      }, &init);
  return status == cpu::CpuExecutorStatus::ok && init.ok.load(std::memory_order_relaxed);
}
std::unique_ptr<CpuEngine>
CpuEngine::create(std::shared_ptr<const CpuModel> model,
                  const CpuEngineConfig &config, std::string &error) {
  error.clear();
  if (!model || config.threads < 0 || !config.max_resident_requests ||
      !config.max_context ||
      config.max_context >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      !config.max_prefill_requests || config.max_prefill_requests > 8 ||
      config.prefill_chunk_size > 2048 ||
      !config.mtp_max_tokens || config.mtp_max_tokens > max_mtp_draft_tokens ||
      (config.kv_cache_bits != 0 && config.kv_cache_bits != 16 && config.kv_cache_bits != 32) ||
      (config.shared_kv_pages && config.kv_cache_bits == 32) ||
      (model && config.shared_kv_pages && !cpu::q8_0_backend_uses_avx2(model->impl_->backend)) ||
      config.max_queued_requests > std::numeric_limits<std::size_t>::max() - config.max_resident_requests ||
      (config.max_queued_requests && (!config.max_decode_batch_size || !config.max_buffered_tokens))) {
    error = "Invalid CPU engine configuration.";
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->model = std::move(model);
  impl->config = config;
  impl->context = make_cpu_execution_context(config.threads, error, config.executor_spin_count);
  if (!impl->context)
    return nullptr;
  auto &rt = *impl->context;
  rt.decode_stages = config.operation_profile;
  rt.stages = config.prefill_profile;
  rt.linear_prepare_min_tokens = config.linear_prepare_min_tokens;
  rt.mlp_prepare_min_tokens = config.mlp_prepare_min_tokens;
  rt.gqa4_min_tokens = config.gqa4_min_tokens;
  rt.balance_attention_rows = config.balance_attention_rows;
  rt.merge_tail_jobs = config.merge_tail_jobs;
  rt.automatic_attention = true;
  rt.attention_gqa = true;
  rt.attention_backend = impl->model->impl_->backend;
  const auto &d = impl->model->impl_->dims;
  rt.tiled_attention = d.head_dim == 256 && d.n_heads / d.n_kv_heads <= 4 &&
                       cpu::q8_0_backend_uses_avx2(rt.attention_backend);
  rt.query_tile = cpu::q8_0_backend_uses_avx512(rt.attention_backend) ? 16 : 8;
  rt.kv_tile = 32;
  rt.attention_kernel_result = &impl->attention_kernel;
  return std::unique_ptr<CpuEngine>(new CpuEngine(std::move(impl)));
}
CpuRequestId CpuEngine::submit(CpuRequestSpec spec, std::string &error) {
  error.clear();
  const auto &d = impl_->model->impl_->dims;
  auto valid_token = [&](std::int32_t t) { return t >= 0 && t < d.vocab_size; };
  if (impl_->requests.size() >= impl_->config.max_resident_requests + impl_->config.max_queued_requests ||
      !impl_->next_id || spec.prompt_tokens.empty() || !spec.max_new_tokens ||
      spec.prompt_tokens.size() > impl_->config.max_context ||
      spec.max_new_tokens - 1 >
          impl_->config.max_context - spec.prompt_tokens.size() ||
      (!spec.forced_output_tokens.empty() &&
       spec.forced_output_tokens.size() != spec.max_new_tokens) ||
      !std::all_of(spec.prompt_tokens.begin(), spec.prompt_tokens.end(),
                   valid_token) ||
      !std::all_of(spec.forced_output_tokens.begin(),
                   spec.forced_output_tokens.end(), valid_token) ||
      (!spec.draft_source_tokens.empty() && spec.draft_mode != CpuDraftMode::input) ||
      spec.draft_source_tokens.size() > impl_->config.max_context ||
      !std::all_of(spec.draft_source_tokens.begin(), spec.draft_source_tokens.end(), valid_token) ||
      !std::isfinite(spec.sampling.temperature) ||
      spec.sampling.temperature < 0 || !std::isfinite(spec.sampling.top_p) ||
      spec.sampling.top_p <= 0 || spec.sampling.top_p > 1 ||
      spec.sampling.top_k < 0 ||
      !std::isfinite(spec.sampling.repetition_penalty) ||
      spec.sampling.repetition_penalty < 1) {
    error = "Invalid request or resident/context limit reached.";
    return 0;
  }
  const bool selected=!spec.selected_logit_tokens.empty() || spec.selected_logits_callback;
  if (spec.draft_mode == CpuDraftMode::mtp &&
      (!impl_->supports_mtp() || spec.logits_callback || selected ||
       !spec.forced_output_tokens.empty())) {
    error = "MTP requires a 4B sidecar and AVX2-capable Q4 DOT4 generation without forced readout.";
    return 0;
  }
  if (spec.sampling_constraint && (selected || !spec.forced_output_tokens.empty())) {
    error = "Sampling constraints cannot be combined with forced or selected readout.";
    return 0;
  }
  if(selected && (spec.selected_logit_tokens.empty() || !spec.selected_logits_callback ||
      spec.logits_callback || spec.max_new_tokens!=1 || spec.forced_output_tokens.size()!=1 ||
      !std::all_of(spec.selected_logit_tokens.begin(),spec.selected_logit_tokens.end(),valid_token) ||
      !impl_->model->supports_selected_logits())) {
    error="Selected readout requires a Q4 DOT4 head, valid token IDs, its own callback and one forced token.";
    return 0;
  }
  if (spec.image) {
    if (!selected || spec.draft_mode != CpuDraftMode::off ||
        !image_profile(impl_->model->impl_->profile, d)) {
      error = "Image prompts require Qwen3.5-0.8B selected-logit prefill without speculative drafting.";
      return 0;
    }
    if (!valid_image_grid(spec.image->grid(), spec.prompt_tokens.size(), d.hidden, error)) return 0;
  }
  if (impl_->config.max_queued_requests) {
    const auto queued = std::count_if(impl_->requests.begin(), impl_->requests.end(),
      [](const auto &entry) { return entry.second->result.status == CpuRequestStatus::queued; });
    if (static_cast<std::size_t>(queued) >= impl_->config.max_queued_requests ||
        std::any_of(spec.stop_token_sequences.begin(), spec.stop_token_sequences.end(),
          [&](const auto &stop) { return stop.size() > impl_->config.max_buffered_tokens; })) {
      error = "Queue full or stop sequence exceeds output buffer capacity.";
      return 0;
    }
  }
  if (spec.register_prefix_tokens &&
      (!impl_->config.max_queued_requests ||
       (spec.prefix && spec.prefix->token_count() >= spec.register_prefix_tokens) || spec.trust_namespace.empty() ||
       spec.register_prefix_tokens > spec.prompt_tokens.size())) {
    error = "Automatic prefix builds require serving mode, a namespace and a valid prefix length.";
    return 0;
  }
  try {
    if (spec.prefix) {
      const auto &prefix = *spec.prefix->impl_;
      if (prefix.model != impl_->model ||
          prefix.trust_namespace != spec.trust_namespace ||
          prefix.prefill_chunk_size != impl_->config.prefill_chunk_size ||
          prefix.paged_kv != impl_->config.shared_kv_pages ||
          prefix.snapshot.use_f16_cache != impl_->prefix_uses_fp16() ||
          prefix.has_mtp() != (spec.draft_mode == CpuDraftMode::mtp) ||
          prefix.has_image != spec.image.has_value() ||
          (spec.image && (prefix.image_token_offset != spec.image->token_offset ||
                          prefix.image_width != spec.image->width ||
                          prefix.image_height != spec.image->height)) ||
          prefix.snapshot.prefix_tokens.size() > spec.prompt_tokens.size() ||
          !std::equal(prefix.snapshot.prefix_tokens.begin(),
                      prefix.snapshot.prefix_tokens.end(),
                      spec.prompt_tokens.begin())) {
        error = "Prefix model, configuration, draft kind, namespace or token identity "
                "mismatch.";
        return 0;
      }
    }
    auto sequence = std::make_unique<Impl::Sequence>();
    sequence->spec = std::move(spec);
    if (impl_->config.max_queued_requests)
      sequence->result.status = CpuRequestStatus::queued;
    else if (!impl_->activate(*sequence, error)) return 0;
    const auto id = impl_->next_id;
    impl_->requests.emplace(id, std::move(sequence));
    ++impl_->next_id;
    return id;
  } catch (const std::bad_alloc &) {
    error = "Could not allocate request state.";
    return 0;
  }
}
bool CpuEngine::advance(CpuRequestId id, std::string &error) {
  error.clear();
  if (impl_->config.max_queued_requests && !impl_->scheduling) {
    error = "Serving mode must be driven through step.";
    return false;
  }
  auto it = impl_->requests.find(id);
  if (it == impl_->requests.end()) {
    error = "Unknown request ID.";
    return false;
  }
  return impl_->advance(*it->second, error);
}
bool CpuEngine::advance_batch(std::span<const CpuRequestId> ids,
                              std::string &error) {
  error.clear();
  if (impl_->config.max_queued_requests && !impl_->scheduling) {
    error = "Serving mode must be driven through step.";
    return false;
  }
  std::vector<Impl::Sequence *> rows;
  rows.reserve(ids.size());
  std::unordered_set<CpuRequestId> seen;
  for (auto id : ids) {
    auto it = impl_->requests.find(id);
    if (it == impl_->requests.end() || !seen.insert(id).second ||
        it->second->result.status != CpuRequestStatus::decode) {
      error = "Decode batch requires distinct active decode requests.";
      return false;
    }
    rows.push_back(it->second.get());
  }
  if (rows.empty())
    return true;
  if (rows.size() == 1)
    return impl_->advance(*rows[0], error);
  const auto start = std::chrono::steady_clock::now();
  bool ok = false;
  try {
    ok = impl_->forward_batch(rows, error);
  } catch (const std::bad_alloc &) {
    error = "Could not allocate decode batch workspace.";
  }
  const double ms = elapsed_ms(start);
  if (!ok) {
    // A failed forward may have updated state. Never silently retry it.
    for (auto *s : rows) {
      s->result.status = CpuRequestStatus::failed;
      s->result.error = error;
    }
    return false;
  }
  ++impl_->stats.batch_ticks;
  impl_->stats.batch_rows += rows.size();
  for (std::size_t r = 0; r < rows.size(); ++r) {
    auto &s = *rows[r];
    std::string local_error;
    if (s.mtp && s.result.generated_tokens + 1 < s.spec.max_new_tokens) {
      const auto width = static_cast<std::size_t>(impl_->model->impl_->dims.hidden);
      const auto hidden = std::span<const float>(impl_->batch.final_hidden).subspan(r * width, width);
      const auto mtp_start = std::chrono::steady_clock::now();
      if (!impl_->advance_mtp_cache(s, s.result.committed_tokens, {&s.pending_token, 1},
                                   hidden, impl_->stats.mtp_repair_ms, local_error)) {
        s.result.status = CpuRequestStatus::failed;
        s.result.error = local_error;
        if (error.empty()) error = local_error;
        ok = false;
        continue;
      }
      s.result.decode_ms += elapsed_ms(mtp_start);
    }
    ++s.result.committed_tokens;
    ++s.result.decode_forwards;
    // Attribution only, not a substitute for common wall-clock throughput.
    s.result.decode_ms += ms / rows.size();
    if (!impl_->select_batch_row(s, r, local_error)) {
      s.result.status = CpuRequestStatus::failed;
      s.result.error = local_error;
      if (error.empty())
        error = local_error;
      ok = false;
    }
  }
  return ok;
}
CpuEngineStats CpuEngine::stats() const {
  auto stats = impl_->stats;
  stats.prefix_entries = impl_->prefixes.size();
  stats.prefix_bytes = impl_->prefix_bytes;
  std::unordered_set<const void*> pages;
  auto count_state=[&](const auto &state) {
    stats.physical_kv_bytes+=(state.k_cache.size()+state.v_cache.size())*sizeof(float)+
      (state.k_cache_f16.size()+state.v_cache_f16.size())*sizeof(std::uint16_t);
    for(const auto &page:state.pages.pages())
      if(pages.insert(page.get()).second)
        stats.physical_kv_bytes+=(page->keys.size()+page->values.size())*sizeof(std::uint16_t);
  };
  for (const auto &[id,s] : impl_->requests) {
    stats.queued_requests += s->result.status == CpuRequestStatus::queued;
    stats.resident_requests += s->resident;
    for(const auto &state:s->state.full_states)count_state(state);
    if (s->mtp) count_state(s->mtp->attention);
  }
  for (const auto &prefix : impl_->prefixes) {
    for(const auto &state:prefix->impl_->snapshot.full_states)count_state(state);
    stats.physical_kv_bytes += (prefix->impl_->mtp_keys.size() + prefix->impl_->mtp_values.size()) *
                               sizeof(std::uint16_t);
  }
  return stats;
}

bool CpuEngine::cancel(CpuRequestId id) {
  auto it = impl_->requests.find(id);
  if (it == impl_->requests.end())
    return false;
  if (it->second->result.status == CpuRequestStatus::queued ||
      it->second->result.status == CpuRequestStatus::prefill ||
      it->second->result.status == CpuRequestStatus::decode)
    it->second->result.status = CpuRequestStatus::cancelled;
  impl_->retire(*it->second);
  return true;
}
bool CpuEngine::release(CpuRequestId id) {
  return impl_->requests.erase(id) != 0;
}
bool CpuEngine::result(CpuRequestId id, CpuRequestResult &out) const {
  auto it = impl_->requests.find(id);
  if (it == impl_->requests.end())
    return false;
  out = it->second->result;
  return true;
}

#include "cpu_engine_prefix.inl"
#include "cpu_engine_scheduler.inl"
#include "cpu_engine_vision.inl"
