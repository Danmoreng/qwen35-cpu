#pragma once

#include "systemone.h"

namespace qwen35x::systemone {

struct VisionTokens {
  std::int32_t start, pad, end;

  static VisionTokens load(const QwenTokenizer &tokenizer) {
    auto single = [&](const char *marker) {
      const auto tokens = encode(tokenizer, marker);
      require(tokens.size() == 1, std::string("Expected one Qwen token for ") + marker);
      return tokens.front();
    };
    return {single("<|vision_start|>"), single("<|image_pad|>"), single("<|vision_end|>")};
  }
};

inline void place_image(Request &request, bool marker_required = false) {
  require(request.encoding == "per_question", "Image Decisions require per_question encoding");
  auto rendered = state_text(request.state);
  constexpr std::string_view marker = "<image:";
  constexpr std::string_view slot = "<|vision_start|><|image_pad|><|vision_end|>";
  const auto pos = rendered.find(marker);
  if (pos == std::string::npos) {
    require(!marker_required, "Expected an <image:name> marker in the state");
    if (!rendered.empty()) rendered += '\n';
    rendered += slot;
  } else {
    const auto end = rendered.find('>', pos + marker.size());
    require(end != std::string::npos && end > pos + marker.size() &&
                rendered.find(marker, pos + marker.size()) == std::string::npos,
            "Expected one complete <image:name> marker in the state");
    rendered.replace(pos, end + 1 - pos, slot);
  }
  request.state = std::move(rendered);
}

inline std::size_t expand_image_rows(Request &request, const VisionTokens &vision,
                                     std::size_t rows, std::size_t max_context) {
  require(rows > 0 && !request.rows.empty(), "Expected a prepared image Decision");
  std::size_t offset = 0, total = 0;
  for (auto &tokens : request.rows) {
    const auto pad = std::find(tokens.begin(), tokens.end(), vision.pad);
    require(pad != tokens.end() && pad != tokens.begin() && pad + 1 != tokens.end() &&
                *(pad - 1) == vision.start && *(pad + 1) == vision.end &&
                std::find(pad + 1, tokens.end(), vision.pad) == tokens.end(),
            "Invalid Qwen image marker layout");
    const auto pos = static_cast<std::size_t>(pad - tokens.begin());
    require(offset == 0 || offset == pos, "Image offset differs across questions");
    offset = pos;
    require(tokens.size() < max_context && rows - 1 < max_context - tokens.size(),
            "Decision prompt with image exceeds context");
    tokens.insert(pad + 1, rows - 1, vision.pad);
    total += tokens.size();
    require(total <= 131072, "Decision request exceeds 131072 evaluated input tokens");
  }
  if (request.context_tokens > 0) request.context_tokens += rows - 1;
  request.input_tokens = total;
  return offset;
}

} // namespace qwen35x::systemone
