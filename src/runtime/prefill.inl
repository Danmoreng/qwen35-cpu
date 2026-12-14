namespace {

void rms_norm_qwen3next_batch(
  const std::vector<float> & input,
  const std::size_t batch_size,
  const std::size_t width,
  const TensorData & weight,
  const float eps,
  std::vector<float> & output) {
  output.resize(input.size());
  cpu::rms_norm_f32(
    input.data(), weight.data.data(), output.data(), batch_size, width,
    eps, 1.0F);
}

bool project_prefill_norm(CpuExecutionContext *context, const TensorData &projection,
    const std::vector<float> &input, const TensorData &weight, float eps,
    std::size_t count, std::size_t width, std::vector<float> &normalized,
    std::vector<float> &out, std::string &error,
    const std::vector<float> *addend = nullptr, std::vector<float> *residual = nullptr) {
  const auto vectors = cpu::q8_0_packed_vectors;
  // The mixed 0.8B input projection uses the same normalized activations
  // for its H128 body and its four-token row-major VNNI gate kernel.
  const bool mixed_gate = projection.q8_gate_rows == 32 && width == fused_q8_gate_columns &&
    count >= 32 && cpu::q8_0_backend_uses_avx_vnni(projection.q8_0_backend);
  const bool packed_h128 = projection.uses_q4_h128_transform && projection.q4_dot4 &&
    !projection.packed_q4_0_blocks.empty() && (!projection.q8_gate_rows || mixed_gate);
  const bool packed_q8 = projection.is_packed_q8_0() && !projection.q8_gate_rows &&
    width == 1024 && count >= 32 && cpu::q8_0_backend_uses_avx512(projection.q8_0_backend);
  const bool fuse = context->executor && context->executor->thread_count() > 1 &&
    count >= 2 * vectors && width <= NormPrepareInput::max_columns &&
    projection.g16_tiles.empty() && projection.gguf_parts.empty() && (packed_h128 || packed_q8);
  if (fuse) {
    const NormPrepareInput norm{weight.data.data(), eps,
      addend ? addend->data() : nullptr, residual ? residual->data() : nullptr};
    return matmul_2d_quantized_batch(context, projection, input, count, out, error,
                                    nullptr, nullptr, &norm);
  }
  const auto *rows = &input;
  if (addend) {
    cpu::add_f32(input.data(), addend->data(), residual->data(), residual->size());
    rows = residual;
  }
  rms_norm_qwen3next_batch(*rows, count, width, weight, eps, normalized);
  return matmul_2d_quantized_batch(context, projection, normalized, count, out, error);
}

bool matmul_mlp_down_batch(CpuExecutionContext * context,
  const TensorData & weight, const std::vector<float> & gate_up,
  const std::size_t count, const std::size_t width, std::vector<float> & hidden,
  std::vector<float> & output, std::string & error) {
  const bool fused = context->executor && context->executor->thread_count() > 1 &&
    context->mlp_prepare_min_tokens && count >= context->mlp_prepare_min_tokens &&
    count >= cpu::q8_0_packed_vectors && weight.uses_q4_h128_transform &&
    weight.q4_dot4 && !weight.packed_q4_0_blocks.empty() && !weight.q8_gate_rows &&
    weight.g16_tiles.empty() && weight.gguf_parts.empty() &&
    (cpu::q8_0_backend_uses_avx2(weight.q8_0_backend) ||
      weight.q8_0_backend == cpu::Q8_0Backend::wasm_simd);
  const auto start = context->stages ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
  if (!fused) {
    hidden.resize(count * width);
    for (std::size_t token = 0; token < count; ++token) {
      const float * gate = gate_up.data() + token * 2 * width;
      cpu::silu_mul_f32(gate, gate + width, hidden.data() + token * width,
                        width, weight.q8_0_backend);
    }
  }
  if (context->stages) {
    CpuPrefillStage stage;
    stage.kind = "mlp-activation";
    stage.tokens = count;
    stage.activation_ms = elapsed_ms(start);
    context->stages->push_back(stage);
  }
  return matmul_2d_quantized_batch(context, weight, hidden, count, output, error,
                                   fused ? gate_up.data() : nullptr);
}

struct LinearPrefillPrepareJob;
void run_linear_prefill_prepare(void *, std::size_t, std::size_t) noexcept;
void run_linear_prefill_gate(const LinearPrefillPrepareJob &, std::size_t, std::size_t) noexcept;

struct GatedDeltaNetBatchCpuJob {
  float * state = nullptr;
  const float * q = nullptr;
  const float * k = nullptr;
  const float * v = nullptr;
  const float * alpha = nullptr;
  const float * beta = nullptr;
  float * output = nullptr;
  std::size_t batch_size = 0;
  std::size_t head_count = 0;
  std::size_t key_dim = 0;
  std::size_t value_dim = 0;
  cpu::Q8_0Backend backend = cpu::Q8_0Backend::auto_select;
  LinearPrefillPrepareJob *prepare = nullptr;
  const LinearPrefillPrepareJob *gate = nullptr;
  std::size_t values_per_key = 1;
};

struct CausalConvBatchCpuJob {
  float * state = nullptr;
  std::size_t ring_index = 0;
  const float * input = nullptr;
  const float * weights = nullptr;
  float * output = nullptr;
  std::size_t batch_size = 0;
  std::size_t input_stride = 0;
  std::size_t channel_count = 0;
  std::size_t kernel_size = 0;
  cpu::Q8_0Backend backend = cpu::Q8_0Backend::auto_select;
};

// Keep SIMD groups intact across workers. A scalar SiLU tail at each worker
// boundary changes rounding and can change downstream quantized activations.
constexpr std::size_t conv_channel_tile = 16;

void run_causal_conv_batch_cpu_tiles(
  void * opaque_context,
  const std::size_t tile_begin,
  const std::size_t tile_end) noexcept {
  auto & job = *static_cast<CausalConvBatchCpuJob *>(opaque_context);
  cpu::causal_conv1d_silu_f32(
    job.state, job.ring_index, job.input, job.input_stride, job.weights,
    job.output, job.batch_size, job.channel_count, job.kernel_size,
    tile_begin * conv_channel_tile, std::min(tile_end * conv_channel_tile, job.channel_count),
    job.backend);
}

void run_gated_delta_net_batch_cpu_rows(
  void * opaque_context,
  const std::size_t row_begin,
  const std::size_t row_end) noexcept {
  auto & job = *static_cast<GatedDeltaNetBatchCpuJob *>(opaque_context);
  const auto begin = row_begin * job.values_per_key;
  const auto end = row_end * job.values_per_key;
  if (job.prepare) run_linear_prefill_prepare(job.prepare, begin, end);
  cpu::gated_delta_net_update_batch_rows(
    job.state,
    job.q,
    job.k,
    job.v,
    job.alpha,
    job.beta,
    job.output,
    job.batch_size,
    job.head_count,
    job.key_dim,
    job.value_dim,
    begin,
    end,
    job.backend, job.values_per_key);
  if (job.gate) run_linear_prefill_gate(*job.gate, begin, end);
}

struct LinearPrefillPrepareJob {
  CpuPrefillWorkspace::Linear &scratch;
  std::span<const float> projected;
  const LayerWeights &layer;
  const RuntimeDims &dims;
  std::size_t batch_size, projection_width, conv_channels, q_width, value_width;
  std::size_t head_count, key_dim, value_dim;
  float q_scale;
  const CausalConvBatchCpuJob *conv = nullptr;
};

// Convolve one complete head directly into the recurrent scan's layout.
// Only the short history and coefficients need a contiguous local copy.
void convolve_prefill_head(const CausalConvBatchCpuJob &job, std::size_t offset,
                           float *out) noexcept {
  constexpr std::size_t width = 128;
  alignas(64) float history[3 * width], weights[4 * width];
  for (std::size_t i = 0; i < 4; ++i) {
    std::copy_n(job.weights + i * job.channel_count + offset, width, weights + i * width);
    if (i < 3)
      std::copy_n(job.state + i * job.channel_count + offset, width, history + i * width);
  }
  cpu::causal_conv1d_silu_f32(history, job.ring_index, job.input + offset, job.input_stride,
    weights, out, job.batch_size, width, 4, 0, width, job.backend);
  for (std::size_t i = 0; i < 3; ++i)
    std::copy_n(history + i * width, width, job.state + i * job.channel_count + offset);
}

void run_linear_prefill_gate(const LinearPrefillPrepareJob & job,
                            std::size_t begin, std::size_t end) noexcept {
  const auto backend = job.layer.linear.out_proj.q8_0_backend;
  const auto head_offset = begin * job.value_dim;
  for (std::size_t token = 0; token < job.batch_size; ++token) {
    const float * gate = job.projected.data() + token * job.projection_width +
                        job.conv_channels + head_offset;
    float * core = job.scratch.core_batch.data() + token * job.value_width + head_offset;
    cpu::rms_norm_f32(core, job.layer.linear.norm.data.data(), core, end - begin,
                      job.value_dim, job.dims.rms_eps, 0.0F, backend);
    cpu::silu_mul_f32(gate, core, core, (end - begin) * job.value_dim, backend);
  }
}
void run_linear_prefill_prepare(void *opaque, std::size_t begin, std::size_t end) noexcept {
  auto &job = *static_cast<LinearPrefillPrepareJob *>(opaque);
  auto &[scratch, projected, layer, dims, batch_size, projection_width, conv_channels,
         q_width, value_width, head_count, key_dim, value_dim, q_scale, conv] = job;
  auto &conv_batch = scratch.conv_batch;
  auto &q_batch = scratch.q_batch;
  auto &k_batch = scratch.k_batch;
  auto &v_batch = scratch.v_batch;
  auto &alpha_batch = scratch.alpha_batch;
  auto &beta_batch = scratch.beta_batch;
  const auto values_per_key = head_count / static_cast<std::size_t>(dims.linear_num_k_heads);
  if (conv) {
    for (auto h = begin / values_per_key; h < end / values_per_key; ++h) {
      auto *q = q_batch.data() + h * batch_size * key_dim;
      auto *k = k_batch.data() + h * batch_size * key_dim;
      convolve_prefill_head(*conv, h * key_dim, q);
      convolve_prefill_head(*conv, q_width + h * key_dim, k);
      cpu::l2_normalize_f32(q, batch_size, key_dim, 1.0e-6F, q_scale);
      cpu::l2_normalize_f32(k, batch_size, key_dim, 1.0e-6F, 1.0F);
    }
    for (auto h = begin; h < end; ++h)
      convolve_prefill_head(*conv, 2 * q_width + h * value_dim, v_batch.data() + h * batch_size * value_dim);
  }
  for (std::size_t token = 0; token < batch_size; ++token) {
    const float * projection = projected.data() + token * projection_width;
    const float * mixed_qkv = projection;
    const float * z = mixed_qkv + conv_channels;
    const float * b = z + value_width;
    const float * a = b + head_count;

    for (std::size_t head = begin; head < end; ++head) {
      beta_batch[head * batch_size + token] = sigmoidf_stable(b[head]);
      const float pre_gate = softplusf_stable(a[head] + layer.linear.dt_bias.data[head]);
      alpha_batch[head * batch_size + token] = std::exp(pre_gate * layer.linear.ssm_a[head]);
    }

    if (conv) continue;
    float * conv_out = conv_batch.data() + token * conv_channels;
    const float * v = conv_out + 2 * q_width;
    const auto key_begin = begin / values_per_key;
    const auto key_end = end / values_per_key;
    const auto shared_heads = static_cast<int>(key_end - key_begin);
    std::span<float> queries(conv_out + key_begin * key_dim, (key_end - key_begin) * key_dim);
    std::span<float> keys(conv_out + q_width + key_begin * key_dim, queries.size());
    l2_norm_per_head(queries, shared_heads, dims.linear_head_k_dim, 1.0e-6F, q_scale);
    l2_norm_per_head(keys, shared_heads, dims.linear_head_k_dim);
    for (std::size_t head = key_begin; head < key_end; ++head) {
      const auto target = (head * batch_size + token) * key_dim;
      std::memcpy(q_batch.data() + target, conv_out + head * key_dim, key_dim * sizeof(float));
      std::memcpy(k_batch.data() + target, conv_out + q_width + head * key_dim, key_dim * sizeof(float));
    }
    for (std::size_t head = begin; head < end; ++head) {
      const auto head_token = head * batch_size + token;
      std::memcpy(
        v_batch.data() + head_token * value_dim,
        v + head * value_dim,
        value_dim * sizeof(float));
    }
  }
}

bool run_linear_attention_batch_cpu_q8(CpuExecutionContext *cpu_context,
  const LayerWeights & layer,
  const RuntimeDims & dims,
  LinearAttentionState & state,
  std::span<const float> projected,
  double projection_ms,
  const std::size_t batch_size,
  const int position_start,
  std::vector<float> & output,
  std::string & error_message) {
  if (!layer.linear.in_proj_all_cpu.is_cpu_quantized() || !layer.linear.out_proj.is_cpu_quantized()) {
    error_message = "Batched CPU linear attention requires packed Q8_0 projections.";
    return false;
  }

  const std::size_t conv_channels = static_cast<std::size_t>(dims.linear_conv_channels);
  const std::size_t value_width = static_cast<std::size_t>(dims.linear_v_dim);
  const std::size_t head_count = static_cast<std::size_t>(dims.linear_num_v_heads);
  const std::size_t key_dim = static_cast<std::size_t>(dims.linear_head_k_dim);
  const std::size_t value_dim = static_cast<std::size_t>(dims.linear_head_v_dim);
  const std::size_t q_width = static_cast<std::size_t>(dims.linear_q_dim);
  const std::size_t projection_width = conv_channels + value_width + 2 * head_count;
  const std::size_t expected_state = head_count * value_dim * key_dim;
  if (key_dim != value_dim ||
      state.recurrent_state.size() != expected_state ||
      state.conv_state.size() !=
        static_cast<std::size_t>(dims.linear_kernel - 1) * conv_channels ||
      layer.linear.conv1d_kernel_major.size() !=
        static_cast<std::size_t>(dims.linear_kernel) * conv_channels) {
    error_message = "Batched CPU DeltaNet state dimensions are unsupported or inconsistent.";
    return false;
  }

  CpuExecutionContext * const runtime = cpu_context;
  CpuPrefillWorkspace::Linear fallback;
  auto & scratch = runtime != nullptr ? runtime->prefill.linear : fallback;
  const bool fine = runtime && runtime->stages;
  CpuPrefillStage stage;
  std::chrono::steady_clock::time_point mark;
  if (fine) {
    stage.kind = "linear";
    stage.position = position_start;
    stage.tokens = batch_size;
    stage.projection_ms = projection_ms;
    mark = std::chrono::steady_clock::now();
  }
  if (projected.size() != batch_size * projection_width) {
    error_message = "Batched linear-attention projection output size mismatch.";
    return false;
  }

  const bool fused_prepare = runtime && runtime->executor && runtime->executor->thread_count() > 1 &&
    batch_size >= runtime->linear_prepare_min_tokens;
  const bool by_head = fused_prepare && key_dim == 128 && dims.linear_kernel == 4;
  auto & conv_batch = scratch.conv_batch;
  if (!by_head) conv_batch.resize(batch_size * conv_channels);
  const auto key_heads = static_cast<std::size_t>(dims.linear_num_k_heads);
  const auto values_per_key = head_count / key_heads;
  auto & q_batch = scratch.q_batch;
  q_batch.resize(batch_size * key_heads * key_dim);
  auto & k_batch = scratch.k_batch;
  k_batch.resize(batch_size * key_heads * key_dim);
  auto & v_batch = scratch.v_batch;
  v_batch.resize(batch_size * value_width);
  auto & alpha_batch = scratch.alpha_batch;
  alpha_batch.resize(batch_size * head_count);
  auto & beta_batch = scratch.beta_batch;
  beta_batch.resize(batch_size * head_count);
  auto & core_batch = scratch.core_batch;
  core_batch.resize(batch_size * value_width);
  const float q_scale = 1.0F / std::sqrt(static_cast<float>(dims.linear_head_k_dim));
  CausalConvBatchCpuJob conv_job{
    state.conv_state.data(),
    state.conv_ring_index,
    projected.data(),
    layer.linear.conv1d_kernel_major.data(),
    conv_batch.data(),
    batch_size,
    projection_width,
    conv_channels,
    static_cast<std::size_t>(dims.linear_kernel),
    layer.linear.out_proj.q8_0_backend,
  };
  const auto conv_tiles = (conv_channels + conv_channel_tile - 1) / conv_channel_tile;
  if (!by_head && runtime != nullptr && runtime->executor != nullptr) {
    const cpu::CpuExecutorStatus status = runtime->executor->parallel_for_rows(
      conv_tiles, run_causal_conv_batch_cpu_tiles, &conv_job);
    if (status != cpu::CpuExecutorStatus::ok) {
      error_message = std::string("Batched causal-conv CPU executor failed: ") +
        cpu::cpu_executor_status_name(status) + ".";
      return false;
    }
  } else if (!by_head) {
    run_causal_conv_batch_cpu_tiles(&conv_job, 0, conv_tiles);
  }
  const std::size_t conv_history = static_cast<std::size_t>(dims.linear_kernel - 1);
  if (conv_history != 0) {
    state.conv_ring_index =
      (state.conv_ring_index + batch_size % conv_history) % conv_history;
  }

  LinearPrefillPrepareJob prepare_job{scratch, projected, layer, dims, batch_size,
    projection_width, conv_channels, q_width, value_width, head_count,
    key_dim, value_dim, q_scale, by_head ? &conv_job : nullptr};
  if(fine) {stage.conv_ms=elapsed_ms(mark);mark=std::chrono::steady_clock::now();}
  // Prepare each worker's heads immediately before its recurrent scan, using
  // the existing dispatch. Short chunks preserve the serial preparation path.
  const auto & out_proj = layer.linear.out_proj;
  const bool avx512 = cpu::q8_0_backend_uses_avx512(out_proj.q8_0_backend);
  // Full 0.8B AVX2 chunks benefit from packing the gate in local scratch.
  const bool pack_gate = dims.hidden == 1024 &&
    runtime && runtime->executor && runtime->executor->thread_count() > 1 &&
    batch_size >= 128 && batch_size % cpu::q8_0_packed_vectors == 0 &&
    value_dim == cpu::q4_h128_transform_size && out_proj.uses_q4_h128_transform &&
    out_proj.q4_dot4 && !out_proj.q4_h128_signs.empty() && !out_proj.packed_q4_0_blocks.empty() &&
    !out_proj.q8_gate_rows && out_proj.g16_tiles.empty() && out_proj.gguf_parts.empty() &&
    cpu::q8_0_resolve_backend(out_proj.q8_0_backend) == cpu::Q8_0Backend::avx2;
  // Long AVX-512 chunks can gate the completed head range without another
  // dispatch. Short chunks keep the contiguous serial pass.
  const bool fused_gate = fused_prepare && avx512 && batch_size >= 128 && value_dim % 16 == 0;
  if (!fused_prepare) run_linear_prefill_prepare(&prepare_job, 0, head_count);

  if(fine) {stage.head_prepare_ms=elapsed_ms(mark);stage.prepare_ms=stage.conv_ms+stage.head_prepare_ms;mark=std::chrono::steady_clock::now();stage.kernel=fused_prepare ? "deltanet+prepare" : "deltanet";stage.participants=runtime->executor ? std::min(key_heads,runtime->executor->thread_count()) : 1;}
  if (fine && fused_gate) stage.kernel += "+gate";
  if (fine && pack_gate) stage.kernel += "+pack-gate";
  if (runtime != nullptr && runtime->executor != nullptr) {
    GatedDeltaNetBatchCpuJob job{
      state.recurrent_state.data(),
      q_batch.data(),
      k_batch.data(),
      v_batch.data(),
      alpha_batch.data(),
      beta_batch.data(),
      core_batch.data(),
      batch_size,
      head_count,
      key_dim,
      value_dim,
      layer.linear.out_proj.q8_0_backend,
      fused_prepare ? &prepare_job : nullptr,
      fused_gate ? &prepare_job : nullptr,
      values_per_key,
    };
    const cpu::CpuExecutorStatus status = runtime->executor->parallel_for_rows(
      key_heads, run_gated_delta_net_batch_cpu_rows, &job);
    if (status != cpu::CpuExecutorStatus::ok) {
      error_message = std::string("Batched DeltaNet CPU executor failed: ") +
        cpu::cpu_executor_status_name(status) + ".";
      return false;
    }
  } else {
    cpu::gated_delta_net_update_batch_rows(
      state.recurrent_state.data(),
      q_batch.data(),
      k_batch.data(),
      v_batch.data(),
      alpha_batch.data(),
      beta_batch.data(),
      core_batch.data(),
      batch_size,
      head_count,
      key_dim,
      value_dim,
      0,
      head_count,
      layer.linear.out_proj.q8_0_backend, values_per_key);
  }

  if(fine) {stage.attention_wall_ms=elapsed_ms(mark);mark=std::chrono::steady_clock::now();}
  if (!fused_gate && !pack_gate) run_linear_prefill_gate(prepare_job, 0, head_count);

  if(fine) stage.post_ms=elapsed_ms(mark);
  const DeltaGateInput delta{projected.data() + conv_channels, layer.linear.norm.data.data(),
                             projection_width, dims.rms_eps};
  const bool ok = matmul_2d_quantized_batch(cpu_context,
    out_proj, core_batch, batch_size, output, error_message, nullptr, pack_gate ? &delta : nullptr);
  if(fine) {stage.output_ms=elapsed_ms(mark);runtime->stages->push_back(stage);}
  return ok;
}

struct FullPrefillPrepareJob {
  FullAttentionState &state;
  const LayerWeights &layer;
  const RuntimeDims &dims;
  const float *projected, *rope_cosine, *rope_sine;
  float *queries, *gates, *normalized_keys;
  std::size_t position_start;
  cpu::KvPagesF16::AppendedRows pages;
};

void run_full_prefill_prepare(void *opaque, std::size_t begin, std::size_t end) noexcept {
  const auto &job = *static_cast<const FullPrefillPrepareJob *>(opaque);
  const auto &dims = job.dims;
  const auto head_width = static_cast<std::size_t>(dims.head_dim);
  const auto query_width = dims.n_heads * head_width;
  const auto kv_width = dims.n_kv_heads * head_width;
  const auto projection_width = 2 * (query_width + kv_width);
  const auto rope_half = static_cast<std::size_t>(dims.rope_dim / 2);
  const auto backend = job.layer.full.o_proj.q8_0_backend;
  for (auto token = begin; token < end; ++token) {
    const auto position = job.position_start + token;
    const auto *q_full = job.projected + token * projection_width;
    const auto *k_source = q_full + 2 * query_width;
    const auto *value = k_source + kv_width;
    float *query = job.queries + token * query_width;
    float *gate = job.gates + token * query_width;
    float *key = job.normalized_keys + token * kv_width;
    for (std::size_t row = 0; row < query_width; row += head_width) {
      cpu::rms_norm_f32(q_full + 2 * row, job.layer.full.q_norm.data.data(), query + row,
                        1, head_width, dims.rms_eps, 1.0F);
      std::memcpy(gate + row, q_full + 2 * row + head_width, head_width * sizeof(float));
    }
    cpu::rms_norm_f32(k_source, job.layer.full.k_norm.data.data(), key,
                      dims.n_kv_heads, head_width, dims.rms_eps, 1.0F);
    const auto *cosine = job.rope_cosine + token * rope_half;
    const auto *sine = job.rope_sine + token * rope_half;
    cpu::rope_f32(query, dims.n_heads, head_width, dims.rope_dim, cosine, sine, backend);
    cpu::rope_f32(key, dims.n_kv_heads, head_width, dims.rope_dim, cosine, sine, backend);
    if (job.pages.width) job.pages.store(token, key, value, backend);
    if (!job.state.k_cache.empty()) {
      std::memcpy(job.state.k_cache.data() + position * kv_width, key, kv_width * sizeof(float));
      std::memcpy(job.state.v_cache.data() + position * kv_width, value, kv_width * sizeof(float));
    }
    if (!job.state.k_cache_f16.empty() && !job.state.v_cache_f16.empty()) {
      cpu::attention_cache_store_f16(key, job.state.k_cache_f16.data() + position * kv_width,
                                    kv_width, backend);
      cpu::attention_cache_store_f16(value, job.state.v_cache_f16.data() + position * kv_width,
                                    kv_width, backend);
    }
  }
}

bool run_full_attention_batch_cpu_q8(CpuExecutionContext *cpu_context,
  const LayerWeights & layer,
  const RuntimeDims & dims,
  FullAttentionState & state,
  std::span<const float> projected,
  double projection_ms,
  const std::size_t batch_size,
  const int position_start,
  const float * rope_cosine,
  const float * rope_sine,
  std::vector<float> & output,
  std::string & error_message) {
  if (!layer.full.qkv_proj_cpu.is_cpu_quantized() || !layer.full.o_proj.is_cpu_quantized()) {
    error_message = "Batched CPU full attention requires packed Q8_0 projections.";
    return false;
  }
  const std::size_t query_width = static_cast<std::size_t>(dims.n_heads * dims.head_dim);
  const std::size_t q_full_width = 2 * query_width;
  const std::size_t kv_width = static_cast<std::size_t>(dims.n_kv_heads * dims.head_dim);
  const std::size_t projection_width = q_full_width + 2 * kv_width;
  CpuExecutionContext * const runtime = cpu_context;
  CpuPrefillWorkspace::Full fallback;
  auto & scratch = runtime != nullptr ? runtime->prefill.full : fallback;
  const bool fine = runtime && runtime->stages;
  CpuPrefillStage stage;
  std::chrono::steady_clock::time_point mark;
  if (fine) {
    stage.kind = "full";
    stage.tokens = batch_size;
    stage.projection_ms = projection_ms;
    mark = std::chrono::steady_clock::now();
  }
  if (projected.size() != batch_size * projection_width) {
    error_message = "Batched full-attention projection output size mismatch.";
    return false;
  }

  auto & attention = scratch.attention;
  attention.resize(batch_size * query_width);
  auto & query_batch = scratch.query_batch;
  query_batch.resize(batch_size * query_width);
  auto & gate_batch = scratch.gate_batch;
  gate_batch.resize(batch_size * query_width);
  auto &normalized_keys = scratch.k_normed;
  normalized_keys.resize(batch_size * kv_width);
  const float attention_scale = 1.0F / std::sqrt(static_cast<float>(dims.head_dim));
  cpu::KvPagesF16::AppendedRows appended;
  if (state.pages.width()) {
    if (state.pages.size() != static_cast<std::size_t>(position_start)) {
      error_message = "Paged KV append position mismatch.";
      return false;
    }
    appended = state.pages.reserve_append_rows(batch_size);
  }
  FullPrefillPrepareJob prepare{state, layer, dims, projected.data(), rope_cosine, rope_sine,
    query_batch.data(), gate_batch.data(), normalized_keys.data(),
    static_cast<std::size_t>(position_start), appended};
  if (runtime && runtime->executor && runtime->executor->thread_count() > 1 && batch_size >= 16) {
    if (runtime->executor->parallel_for_rows(batch_size, run_full_prefill_prepare, &prepare)
        != cpu::CpuExecutorStatus::ok) {
      error_message = "Full-attention prefill preparation executor failed.";
      return false;
    }
  } else {
    run_full_prefill_prepare(&prepare, 0, batch_size);
  }

  const cpu::AttentionKvRows page_rows{state.pages.keys(),state.pages.values()};
  // A short suffix after prefix restore must retain the same arithmetic as
  // those token positions in a larger cold-prefill tile.
  const bool tiled = runtime && runtime->tiled_attention &&
    (!runtime->automatic_attention || position_start + batch_size > detail::prefill_attention_row_limit);
  const bool gqa4=runtime && runtime->gqa4_min_tokens &&
    batch_size>=runtime->gqa4_min_tokens && batch_size>=4 && dims.head_dim==256 &&
    dims.n_heads==4*dims.n_kv_heads && !state.k_cache.empty() && !state.pages.width() &&
    runtime->attention_backend==cpu::Q8_0Backend::wasm_simd;
  if(runtime && runtime->attention_kernel_result) {
    const bool rows=!tiled&&!gqa4;
    const bool changed=(rows&&!runtime->attention_rows_used) ||
      (tiled&&!runtime->attention_tiles_used) || (gqa4&&!runtime->attention_gqa4_used);
    runtime->attention_rows_used|=rows;runtime->attention_tiles_used|=tiled;
    runtime->attention_gqa4_used|=gqa4;
    if(changed) {
      std::string kernels;
      if(runtime->attention_rows_used)kernels="rows";
      if(runtime->attention_tiles_used) {
        if(!kernels.empty())kernels+="+";
        kernels+=cpu::tiled_attention_kernel(runtime->attention_backend);
      }
      if(runtime->attention_gqa4_used) {
        if(!kernels.empty())kernels+="+";
        kernels+="wasm-gqa4-f32";
      }
      *runtime->attention_kernel_result=(kernels.find('+')!=std::string::npos?"mixed:":"")+kernels;
    }
  }
  if(fine) {
    stage.prepare_ms=elapsed_ms(mark);mark=std::chrono::steady_clock::now();
    stage.position=position_start;
    stage.query_key_pairs=static_cast<std::uint64_t>(dims.n_heads)*batch_size*(2ULL*position_start+batch_size+1)/2;
    stage.kernel=gqa4?"wasm-gqa4-f32":tiled ? cpu::tiled_attention_kernel(runtime->attention_backend) : "rows";
  }
  if(gqa4) {
    const auto groups=batch_size*static_cast<std::size_t>(dims.n_kv_heads);
    const auto partitions=runtime->executor?std::min(groups,runtime->executor->thread_count()):1;
    const auto stride=static_cast<std::size_t>(position_start)+batch_size;
    scratch.scores.resize(partitions*4*stride);
    if(fine)scratch.gqa_times.assign(partitions,{});
    Gqa4AttentionCpuJob job{{query_batch.data(),gate_batch.data(),state.k_cache.data(),
      state.v_cache.data(),scratch.scores.data(),attention.data(),batch_size,
      static_cast<std::size_t>(dims.n_kv_heads),static_cast<std::size_t>(position_start),
      stride,attention_scale},partitions,groups,runtime->attention_backend,
      fine?scratch.gqa_times.data():nullptr};
    if(runtime->executor) {
      if(runtime->executor->parallel_for_rows(partitions,run_gqa4_attention_cpu,&job)!=cpu::CpuExecutorStatus::ok) {
        error_message="GQA4 attention executor failed.";return false;
      }
    } else run_gqa4_attention_cpu(&job,0,partitions);
    if(job.failed.load(std::memory_order_relaxed)) {
      error_message="GQA4 attention geometry or backend rejected.";return false;
    }
    if(fine) {
      stage.participants=partitions;stage.shared_gqa=true;stage.query_tile=1;
      for(const auto &t:scratch.gqa_times) {
        stage.pack_worker_ms+=t.pack_ms;stage.qk_worker_ms+=t.qk_ms;
        stage.softmax_worker_ms+=t.softmax_ms;stage.pv_worker_ms+=t.pv_ms;stage.post_ms+=t.gate_ms;
      }
    }
  } else if (tiled) {
    cpu::TiledAttention args{
      query_batch.data(), gate_batch.data(), state.k_cache.data(), state.v_cache.data(),
      state.k_cache_f16.empty() ? nullptr : state.k_cache_f16.data(),
      state.v_cache_f16.empty() ? nullptr : state.v_cache_f16.data(), attention.data(),
      batch_size, static_cast<std::size_t>(position_start), query_width, kv_width,
      dims.n_heads, dims.n_kv_heads, dims.head_dim, attention_scale,
      runtime->query_tile, runtime->kv_tile, runtime->attention_gqa};
    args.pages=state.pages.width()?&page_rows:nullptr;
    if(runtime->automatic_attention && runtime->executor && args.share_gqa) {
      // Amortize FP16 KV unpacking over more queries once the history is long.
      if (runtime->attention_backend == cpu::Q8_0Backend::avx2 && args.keys_f16 &&
          args.position >= 1024 && args.tokens >= 128) {
        args.query_tile = 16;
      }
      // Keep enough independent tasks for the actual pool, including short tails.
      while(args.query_tile>4 && cpu::tiled_attention_tasks(args)<runtime->executor->thread_count()) args.query_tile/=2;
      if(cpu::tiled_attention_tasks(args)<runtime->executor->thread_count()) args.share_gqa=false;
    }
    const auto tasks=cpu::tiled_attention_tasks(args);
    const auto partitions=runtime->executor ? std::min(tasks,runtime->executor->thread_count()) : 1;
    const auto stride=cpu::tiled_attention_scratch_floats(args);
    scratch.tiled_scratch.resize(partitions*stride);
    TiledAttentionCpuJob job{args,scratch.tiled_scratch.data(),partitions,tasks,stride,runtime->attention_backend};
    if(fine) {
      stage.query_tile=args.query_tile; stage.kv_tile=args.kv_tile; stage.shared_gqa=args.share_gqa;
      stage.participants=partitions;
      scratch.tile_times.assign(partitions,{});job.times=scratch.tile_times.data();
    }
    if(runtime->executor) {
      if(runtime->executor->parallel_for_rows(partitions,run_tiled_attention_cpu,&job)!=cpu::CpuExecutorStatus::ok) {
        error_message="Tiled attention executor failed."; return false;
      }
    } else run_tiled_attention_cpu(&job,0,partitions);
    if(fine) for(const auto &t:scratch.tile_times) {
      stage.pack_worker_ms+=t.pack_ms; stage.qk_worker_ms+=t.qk_ms;
      stage.softmax_worker_ms+=t.softmax_ms; stage.pv_worker_ms+=t.pv_ms;
    }
  } else {
  const std::size_t attention_rows =
    batch_size * static_cast<std::size_t>(dims.n_heads);
  const std::size_t context_stride =
    static_cast<std::size_t>(position_start) + batch_size;
  auto & scores = scratch.scores;
  const std::size_t score_partitions = runtime != nullptr && runtime->executor != nullptr
    ? std::min(attention_rows, runtime->executor->thread_count()) : 1;
  if(fine) stage.participants=score_partitions;
  scores.resize(score_partitions * context_stride);
  FullAttentionBatchCpuJob job{
    query_batch.data(),
    gate_batch.data(),
    state.k_cache.data(),
    state.v_cache.data(),
    state.k_cache_f16.empty() ? nullptr : state.k_cache_f16.data(),
    state.v_cache_f16.empty() ? nullptr : state.v_cache_f16.data(),
    scores.data(),
    attention.data(),
    context_stride,
    query_width,
    kv_width,
    position_start,
    dims.n_heads,
    dims.n_kv_heads,
    dims.head_dim,
    attention_scale,
    layer.full.o_proj.q8_0_backend,
    score_partitions,
    attention_rows,
    state.pages.width()?&page_rows:nullptr,
    runtime && runtime->balance_attention_rows,
  };
  if (runtime != nullptr && runtime->executor != nullptr) {
    const cpu::CpuExecutorStatus status = runtime->executor->parallel_for_rows(
      score_partitions, run_full_attention_batch_cpu_rows, &job);
    if (status != cpu::CpuExecutorStatus::ok) {
      error_message = std::string("Batched full-attention CPU executor failed: ") +
        cpu::cpu_executor_status_name(status) + ".";
      return false;
    }
  } else {
    run_full_attention_batch_cpu_rows(&job, 0, score_partitions);
  }
  }

  if(fine) {stage.attention_wall_ms=elapsed_ms(mark);mark=std::chrono::steady_clock::now();}
  const bool ok = matmul_2d_quantized_batch(cpu_context,
    layer.full.o_proj, attention, batch_size, output, error_message);
  if(fine) {stage.output_ms=elapsed_ms(mark);runtime->stages->push_back(stage);}
  return ok;
}

struct PrefillSegment {
  ModelState *state;
  int position;
  std::size_t count;
  std::vector<float> hidden;
};

bool run_forward_cpu_q8_batch(CpuExecutionContext *cpu_context,
  const ModelWeights & weights,
  const RuntimeDims & dims,
  ModelState & state,
  const std::int32_t * token_ids,
  const std::size_t batch_size,
  const int position_start,
  const bool compute_next_logits,
  std::vector<float> & next_logits,
  CpuGreedySamplingState * greedy_sampling,
  DecodeProfilingAccumulator * profiling,
  std::string & error_message,
  std::vector<float> * normalized_output = nullptr,
  std::span<PrefillSegment> segments = {},
  std::vector<float> * normalized_rows = nullptr,
  std::span<const float> projected_image = {},
  std::size_t image_offset = 0) {
  if (cpu_context == nullptr || token_ids == nullptr || batch_size == 0) {
    error_message = "Batched CPU Q8_0 forward received an invalid runtime or empty batch.";
    return false;
  }
  const std::size_t hidden = static_cast<std::size_t>(dims.hidden);
  const std::size_t intermediate = static_cast<std::size_t>(dims.intermediate);
  const std::size_t embedding_blocks = hidden / cpu::q8_0_values_per_block;
  if (!weights.embed_tokens.is_cpu_quantized() || (hidden % cpu::q8_0_values_per_block) != 0) {
    error_message = "Batched CPU quantized forward requires Q4_0/Q8_0 embeddings aligned to 32 values.";
    return false;
  }
  if (profiling != nullptr) {
    profiling->forward_pass_tokens += static_cast<int>(batch_size);
  }

  const auto embedding_start = std::chrono::steady_clock::now();
  auto & scratch = cpu_context->prefill.forward;
  auto & x = scratch.x;
  x.resize(batch_size * hidden);
  for (std::size_t token = 0; token < batch_size; ++token) {
    const int token_id = token_ids[token];
    if (token_id < 0 || token_id >= dims.vocab_size) {
      error_message = "Batched CPU prefill token id is outside the vocabulary.";
      return false;
    }
    dequantize_embedding_row(weights.embed_tokens,token_id,x.data()+token*hidden,hidden);
  }
  if (!projected_image.empty()) {
    std::copy(projected_image.begin(), projected_image.end(), x.data() + image_offset * hidden);
  }
  if (profiling != nullptr) {
    profiling->embedding_ms += elapsed_ms(embedding_start);
  }

  auto & normed = scratch.normed;
  auto & attention = scratch.attention;
  auto & residual = scratch.residual;
  residual.resize(batch_size * hidden);
  auto & post_norm = scratch.post_norm;
  auto & gate_up = scratch.gate_up;
  auto & mlp_hidden = scratch.mlp_hidden;
  auto & mlp_output = scratch.mlp_output;
  std::vector<float> segment_output;
  int full_index = 0;
  int linear_index = 0;

  // Add the previous MLP output when packing the next layer's normalized input.
  // x still holds the rounded residual needed after that layer's attention.
  const bool fuse_next_residual = hidden == 1024 && weights.embed_tokens.q4_nl &&
    cpu::q8_0_backend_uses_avx512(weights.embed_tokens.q8_0_backend) && batch_size >= 32 &&
    cpu_context->executor && cpu_context->executor->thread_count() > 1;
  for (int layer_index = 0; layer_index < dims.n_layers; ++layer_index) {
    const LayerWeights & layer = weights.layers[static_cast<std::size_t>(layer_index)];
    const auto attention_start = std::chrono::steady_clock::now();
    // Project all rows together. Each attention scan consumes only its own
    // contiguous rows and updates its own recurrent state and KV cache.
    const auto &projection = layer.is_linear ? layer.linear.in_proj_all_cpu : layer.full.qkv_proj_cpu;
    auto &projected = layer.is_linear ? cpu_context->prefill.linear.projected
                                      : cpu_context->prefill.full.projected;
    const bool add_previous = fuse_next_residual && layer_index != 0;
    if (!project_prefill_norm(cpu_context, projection, add_previous ? residual : x,
          layer.input_layernorm, dims.rms_eps, batch_size, hidden, normed, projected, error_message,
          add_previous ? &mlp_output : nullptr, add_previous ? &x : nullptr))
      return false;
    // Attribute a shared projection to profiling records in proportion to rows.
    const double projection_ms_per_row = cpu_context->stages ? elapsed_ms(attention_start) / batch_size : 0.0;
    auto attend = [&](ModelState &owner, int position, std::size_t count,
                      std::span<const float> input, std::vector<float> &output) {
      const double share_ms = projection_ms_per_row * count;
      if (layer.is_linear)
        return run_linear_attention_batch_cpu_q8(cpu_context, layer, dims,
          owner.linear_states[linear_index], input, share_ms, count, position, output, error_message);
      const auto offset = static_cast<std::size_t>(position) * (dims.rope_dim / 2);
      return run_full_attention_batch_cpu_q8(cpu_context, layer, dims,
        owner.full_states[full_index], input, share_ms, count, position, owner.rope_cosine.data() + offset,
        owner.rope_sine.data() + offset, output, error_message);
    };
    if (segments.empty()) {
      if (!attend(state, position_start, batch_size, projected, attention)) return false;
    } else {
      attention.resize(batch_size * hidden);
      const auto projection_width = projected.size() / batch_size;
      std::size_t row = 0;
      for (const auto &part : segments) {
        const auto input = std::span<const float>(projected).subspan(
            row * projection_width, part.count * projection_width);
        if (!attend(*part.state, part.position, part.count, input, segment_output)) return false;
        std::copy(segment_output.begin(), segment_output.end(), attention.begin() + row * hidden);
        row += part.count;
      }
    }
    if (layer.is_linear) ++linear_index; else ++full_index;
    if (profiling != nullptr) {
      profiling->attention_ms += elapsed_ms(attention_start);
    }

    const auto mlp_start = std::chrono::steady_clock::now();
    if (!layer.mlp_gate_up_cpu.is_cpu_quantized() ||
        !project_prefill_norm(cpu_context, layer.mlp_gate_up_cpu, x,
          layer.post_attention_layernorm, dims.rms_eps, batch_size, hidden, post_norm,
          gate_up, error_message, &attention, &residual)) {
      if (error_message.empty()) {
        error_message = "Batched CPU MLP requires packed Q4_0/Q8_0 gate/up weights.";
      }
      return false;
    }
    if (!matmul_mlp_down_batch(cpu_context, layer.mlp_down, gate_up, batch_size,
          intermediate, mlp_hidden, mlp_output, error_message)) {
      return false;
    }
    if (!fuse_next_residual || layer_index + 1 == dims.n_layers) {
      cpu::add_f32(residual.data(), mlp_output.data(), x.data(), x.size());
    }
    if (profiling != nullptr) {
      profiling->mlp_ms += elapsed_ms(mlp_start);
    }
  }

  if (!segments.empty()) {
    std::size_t end = 0;
    for (auto &part : segments) {
      end += part.count;
      part.hidden.resize(hidden);
      cpu::rms_norm_f32(x.data() + (end - 1) * hidden, weights.final_norm.data.data(),
                        part.hidden.data(), 1, hidden, dims.rms_eps, 1.0F);
    }
    return true;
  }
  if (normalized_rows) {
    normalized_rows->resize(batch_size * hidden);
    cpu::rms_norm_f32(x.data(), weights.final_norm.data.data(), normalized_rows->data(),
                      batch_size, hidden, dims.rms_eps, 1.0F);
  }
  if (!compute_next_logits && normalized_output == nullptr) {
    return true;
  }
  const auto logits_start = std::chrono::steady_clock::now();
  const float * last_hidden = x.data() + (batch_size - 1) * hidden;
  auto & final_hidden = scratch.final_hidden;
  final_hidden.resize(hidden);
  cpu::rms_norm_f32(last_hidden, weights.final_norm.data.data(), final_hidden.data(),
    1, hidden, dims.rms_eps, 1.0F);
  if (normalized_output != nullptr) *normalized_output = final_hidden;
  if (!compute_next_logits) return true;
  bool ok = false;
  if (greedy_sampling != nullptr && greedy_sampling->enabled &&
      greedy_sampling->token_counts != nullptr) {
    ok = greedy_q4_token(cpu_context,
      weights.embed_tokens, final_hidden, *greedy_sampling->token_counts,
      greedy_sampling->repetition_penalty, greedy_sampling->next_token,
      error_message);
    next_logits.clear();
  } else {
    ok = compute_next_logits_from_embedding(cpu_context,
      weights.embed_tokens, final_hidden, next_logits, error_message);
  }
  if (profiling != nullptr) {
    profiling->logits_ms += elapsed_ms(logits_start);
  }
  return ok;
}

} // namespace
