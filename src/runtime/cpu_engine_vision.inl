bool CpuEngine::prefill_image_logits(std::span<const std::int32_t> tokens, const CpuImagePatchGrid &image,
                                    std::span<const std::int32_t> selected_tokens,
                                    std::vector<float> &logits, std::string &error) {
  error.clear();
  logits.clear();
  const auto &model = *impl_->model->impl_;
  const auto &dims = model.dims;
  if (!image_profile(model.profile, dims) || !impl_->model->supports_selected_logits()) {
    error = "Image prefill requires the native Qwen3.5-0.8B interleaved RoPE profile and selected logits.";
    return false;
  }
  const auto valid_token = [&](std::int32_t token) { return token >= 0 && token < dims.vocab_size; };
  if (tokens.empty() || tokens.size() > impl_->config.max_context ||
      selected_tokens.empty() || !std::all_of(tokens.begin(), tokens.end(), valid_token) ||
      !std::all_of(selected_tokens.begin(), selected_tokens.end(), valid_token)) {
    error = "Invalid image prompt or selected output token IDs.";
    return false;
  }
  if (!valid_image_grid(image, tokens.size(), dims.hidden, error)) return false;

  try {
    Impl::Sequence sequence;
    sequence.spec.prompt_tokens.assign(tokens.begin(), tokens.end());
    sequence.spec.max_new_tokens = 1;
    sequence.spec.sampling.seed = 0;
    if (!impl_->initialize(sequence, error)) return false;
    auto &state = sequence.state;
    set_image_rope(state, image, tokens.size(), model.profile.text.interleaved_rope_sections);

    const auto chunk = impl_->config.prefill_chunk_size ? impl_->config.prefill_chunk_size :
                       (tokens.size() <= 128 ? 64U : 128U);
    std::vector<float> hidden;
    for (std::size_t position = 0; position < tokens.size();) {
      const auto count = detail::prefill_chunk_token_count(position, tokens.size() - position, chunk);
      const auto end = position + count;
      const auto projected = image_chunk(image, position, count, dims.hidden);
      if (!run_forward_cpu_q8_batch(impl_->context.get(), model.weights, dims, state,
              tokens.data() + position, count, static_cast<int>(position), false, sequence.logits,
              nullptr, nullptr, error, end == tokens.size() ? &hidden : nullptr, {}, nullptr, projected.rows, projected.offset))
        return false;
      position = end;
    }
    return compute_selected_logits_from_embedding(impl_->context.get(), model.weights.embed_tokens,
                                                   hidden, selected_tokens, logits, error);
  } catch (const std::bad_alloc &) {
    error = "Could not allocate image prefill workspace.";
    return false;
  }
}
