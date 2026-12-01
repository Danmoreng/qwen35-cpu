bool CpuEngine::prefill_image_logits(std::span<const std::int32_t> tokens, const CpuImagePatchGrid &image,
                                    std::span<const std::int32_t> selected_tokens,
                                    std::vector<float> &logits, std::string &error) {
  error.clear();
  logits.clear();
  const auto &model = *impl_->model->impl_;
  const auto &dims = model.dims;
  const auto &sections = model.profile.text.interleaved_rope_sections;
  const auto rotary_pairs = static_cast<std::size_t>(dims.rope_dim / 2);
  if (text_architecture(model.profile) != TextArchitecture::qwen35_0_8b ||
      !impl_->model->supports_selected_logits() || rotary_pairs != 32 ||
      sections != std::array<int, 3>{11, 11, 10}) {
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
  if (image.width == 0 || image.height == 0 || image.token_offset == 0 || image.token_offset >= tokens.size() ||
      image.width > (tokens.size() - image.token_offset - 1) / image.height) {
    error = "Image grid must fit between text tokens in the prompt.";
    return false;
  }
  const auto image_rows = image.width * image.height;
  const auto hidden_size = static_cast<std::size_t>(dims.hidden);
  if (image.embeddings.size() % hidden_size != 0 || image.embeddings.size() / hidden_size != image_rows ||
      !std::all_of(image.embeddings.begin(), image.embeddings.end(), [](float v) { return std::isfinite(v); })) {
    error = "Image embeddings must contain one finite model-width row per image patch.";
    return false;
  }

  try {
    Impl::Sequence sequence;
    sequence.spec.prompt_tokens.assign(tokens.begin(), tokens.end());
    sequence.spec.max_new_tokens = 1;
    sequence.spec.sampling.seed = 0;
    if (!impl_->initialize(sequence, error)) return false;
    auto &state = sequence.state;
    const auto image_end = image.token_offset + image_rows;
    const auto text_after_image = image.token_offset + std::max(image.width, image.height);
    // The KV and recurrent cursors advance by row count. The rotary text
    // position resumes after the largest side of the merged image grid.
    for (auto position = image.token_offset; position < tokens.size(); ++position) {
      std::array<std::size_t, 3> coordinates;
      if (position < image_end) {
        const auto patch = position - image.token_offset;
        coordinates = {image.token_offset, image.token_offset + patch / image.width,
                       image.token_offset + patch % image.width};
      } else {
        const auto suffix_position = text_after_image + (position - image_end);
        coordinates.fill(suffix_position);
      }
      for (std::size_t pair = 0; pair < rotary_pairs; ++pair) {
        const auto axis = pair % 3;
        const auto coordinate = coordinates[pair / 3 < static_cast<std::size_t>(sections[axis]) ? axis : 0];
        const auto angle = static_cast<float>(coordinate) * state.rope_inverse_frequency[pair];
        state.rope_cosine[position * rotary_pairs + pair] = std::cos(angle);
        state.rope_sine[position * rotary_pairs + pair] = std::sin(angle);
      }
    }

    const auto chunk = impl_->config.prefill_chunk_size ? impl_->config.prefill_chunk_size :
                       (tokens.size() <= 128 ? 64U : 128U);
    std::vector<float> hidden;
    for (std::size_t position = 0; position < tokens.size();) {
      const auto count = detail::prefill_chunk_token_count(position, tokens.size() - position, chunk);
      const auto end = position + count;
      const auto first_patch = std::max(position, image.token_offset);
      const auto last_patch = std::min(end, image_end);
      std::span<const float> rows;
      std::size_t offset = 0;
      if (first_patch < last_patch) {
        offset = first_patch - position;
        rows = image.embeddings.subspan((first_patch - image.token_offset) * hidden_size,
                                         (last_patch - first_patch) * hidden_size);
      }
      if (!run_forward_cpu_q8_batch(impl_->context.get(), model.weights, dims, state,
              tokens.data() + position, count, static_cast<int>(position), false, sequence.logits,
              nullptr, nullptr, error, end == tokens.size() ? &hidden : nullptr, {}, nullptr, rows, offset))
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
