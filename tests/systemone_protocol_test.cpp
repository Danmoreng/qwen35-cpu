#include "server_vision.h"
#include "systemone.h"
#include <iostream>
using namespace qwen35x;
using namespace qwen35x::systemone;
namespace {
template <typename Fn>
void expect_throw(Fn &&fn, const char *message) {
  bool threw = false;
  try { fn(); } catch (const std::exception &) { threw = true; }
  require(threw, message);
}

std::string b64_encode(std::span<const unsigned char> data) {
  constexpr std::string_view alpha =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  for (std::size_t i = 0; i < data.size(); i += 3) {
    const unsigned a = data[i];
    const unsigned b = i + 1 < data.size() ? data[i + 1] : 0;
    const unsigned c = i + 2 < data.size() ? data[i + 2] : 0;
    out.push_back(alpha[(a >> 2) & 63]);
    out.push_back(alpha[((a & 3) << 4) | (b >> 4)]);
    out.push_back(i + 1 < data.size() ? alpha[((b & 15) << 2) | (c >> 6)] : '=');
    out.push_back(i + 2 < data.size() ? alpha[c & 63] : '=');
  }
  return out;
}

void test_vision_protocol() {
  // place_image: explicit marker, auto-append, empty state, and error rejections.
  Request req;
  req.encoding = "per_question";
  req.state = "Look here: <image:photo> done.";
  place_image(req, true);
  require(req.state == "Look here: <|vision_start|><|image_pad|><|vision_end|> done.",
          "Explicit <image:name> placement failed");

  req.state = "No marker";
  place_image(req, false);
  require(req.state == "No marker\n<|vision_start|><|image_pad|><|vision_end|>",
          "Implicit image append failed");

  req.state = "";
  place_image(req, false);
  require(req.state == "<|vision_start|><|image_pad|><|vision_end|>",
          "Empty state image append failed");

  req.state = "Missing marker";
  expect_throw([&] { place_image(req, true); }, "Missing required image marker was accepted");

  req.state = "<image:a> and <image:b>";
  expect_throw([&] { place_image(req, false); }, "Duplicate image markers were accepted");

  req.state = "<image:unclosed";
  expect_throw([&] { place_image(req, false); }, "Unclosed image marker was accepted");

  req.state = "<image:>";
  expect_throw([&] { place_image(req, false); }, "Empty image marker name was accepted");

  req.encoding = "joint";
  req.state = "<image:a>";
  expect_throw([&] { place_image(req, false); }, "Joint image encoding was accepted");

  // expand_image_rows: multi-question expansion and error rejections.
  const VisionTokens vt{100, 101, 102};
  Request exp;
  exp.context_tokens = 6;
  exp.rows = {{1, 2, 100, 101, 102, 7, 8}, {1, 2, 100, 101, 102, 9}};
  const auto offset = expand_image_rows(exp, vt, 4, 32);
  require(offset == 3, "Unexpected image offset");
  require(exp.context_tokens == 9, "Expanded context_tokens mismatch");
  require(exp.rows[0] == std::vector<std::int32_t>({1, 2, 100, 101, 101, 101, 101, 102, 7, 8}),
          "Row 0 image pad expansion mismatch");
  require(exp.rows[1] == std::vector<std::int32_t>({1, 2, 100, 101, 101, 101, 101, 102, 9}),
          "Row 1 image pad expansion mismatch");
  require(exp.input_tokens == 19, "Expanded input_tokens mismatch");

  Request bad_offset;
  bad_offset.rows = {{1, 100, 101, 102, 7}, {1, 2, 100, 101, 102, 7}};
  expect_throw([&] { expand_image_rows(bad_offset, vt, 2, 32); },
               "Mismatched image offset across questions was accepted");

  Request dup_pad;
  dup_pad.rows = {{1, 100, 101, 102, 101, 7}};
  expect_throw([&] { expand_image_rows(dup_pad, vt, 2, 32); },
               "Injected duplicate image_pad token was accepted");

  Request overflow;
  overflow.rows = {{1, 100, 101, 102, 7}};
  expect_throw([&] { expand_image_rows(overflow, vt, 10, 12); },
               "Image expansion exceeding max_context was accepted");

  // parse_image_data_url: PNG and JPEG with 0, 1, 2 padding bytes + invalid cases.
  const std::vector<unsigned char> png9{137, 80, 78, 71, 13, 10, 26, 10, 0};     // 9 bytes (0 '=')
  const std::vector<unsigned char> png10{137, 80, 78, 71, 13, 10, 26, 10, 1, 2}; // 10 bytes (2 '=')
  const std::vector<unsigned char> png11{137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3}; // 11 bytes (1 '=')
  const std::vector<unsigned char> jpg5{255, 216, 255, 224, 0};
  require(server::parse_image_data_url("data:image/png;base64," + b64_encode(png9)) == png9,
          "PNG (0 pad) data URL decode failed");
  require(server::parse_image_data_url("data:image/png;base64," + b64_encode(png10)) == png10,
          "PNG (2 pad) data URL decode failed");
  require(server::parse_image_data_url("data:image/png;base64," + b64_encode(png11)) == png11,
          "PNG (1 pad) data URL decode failed");
  require(server::parse_image_data_url("data:image/jpeg;base64," + b64_encode(jpg5)) == jpg5,
          "JPEG data URL decode failed");

  expect_throw([&] { server::parse_image_data_url("https://example.com/a.png"); },
               "Non-data URL was accepted");
  expect_throw([&] { server::parse_image_data_url("data:image/webp;base64," + b64_encode(png9)); },
               "Unsupported MIME type was accepted");
  expect_throw([&] { server::parse_image_data_url("data:image/png;base64," + b64_encode(jpg5)); },
               "JPEG bytes labeled as PNG were accepted");
  expect_throw([&] { server::parse_image_data_url("data:image/jpeg;base64," + b64_encode(png9)); },
               "PNG bytes labeled as JPEG were accepted");
  expect_throw([&] { server::parse_image_data_url("data:image/png;base64,ABC"); },
               "Non-multiple-of-4 base64 length was accepted");
  // Non-canonical padding bits (low 4 bits of 'D' != 0 before "==").
  expect_throw([&] { server::parse_image_data_url("data:image/png;base64,BD=="); },
               "Non-canonical base64 padding bits were accepted");
  // Embedded '=' before the final quartet.
  expect_throw([&] { server::parse_image_data_url("data:image/png;base64," + b64_encode(png10) + "AAAA"); },
               "Embedded '=' before end of base64 stream was accepted");
  // Oversized upload (> 3 MiB) throws VisionUploadTooLarge.
  bool too_large = false;
  try {
    std::string huge = "data:image/png;base64,";
    huge.append(4 * (server::vision_upload_bytes / 3) + 4, 'A');
    (void)server::parse_image_data_url(huge);
  } catch (const server::VisionUploadTooLarge &) {
    too_large = true;
  }
  require(too_large, "Oversized image data URL did not throw VisionUploadTooLarge");
}
} // namespace
int main(int argc, char **argv) try {
  if (argc == 1) {
    require(common_prefix_tokens({}) == 0 && common_prefix_tokens({{3, 4}}) == 2 &&
            common_prefix_tokens({{3, 4}, {3, 4, 5}, {3}}) == 1 &&
            common_prefix_tokens({{3, 4}, {5, 4}}) == 0, "Incorrect shared token prefix");
    auto q = question("z", {{"type", "choice"}, {"instructions", "Pick"}, {"criteria", {{"z", nullptr}, {"a", "A"}}}});
    require(q.names == std::vector<std::string>{"z", "a"}, "Option order changed");
    auto result = answer(q, {0, 0}, Config{});
    require(result["choice"] == "z" && result["confidence"] == 0 && result["certainty"] == 0, "Uniform choice or tie handling failed");
    auto score = question("s", {{"type", "score"}, {"instructions", "Rate"}, {"criteria", {"bad", "okay", "good"}}});
    result = answer(score, {0, 0, 0}, Config{});
    require(result["score"] == 1.0 && result["legend"]["2"] == "good", "Score readout failed");
    auto yes = question("b", {{"type", "bool"}, {"criteria", {{"true", "allowed"}}}});
    require(yes.instruction == "Which answer fits the context?" && yes.options[1] == "yes: allowed", "Implicit noul question failed");
    Json array = Json::array(); for (int i = 0; i < 8; ++i) array.push_back(i);
    require(annotate(array)[7] == Json({{"_index", 7}, {"value", 7}}), "Array annotation failed");
    require(json_text(Json{{"text", "a,b:c\\\""}, {"array", {1, 2}}}) == "{\"text\": \"a,b:c\\\\\\\"\", \"array\": [1, 2]}", "JSON whitespace/escaping failed");
    bool rejected = false; try { question("bad", {{"type", "noul"}}); } catch (...) { rejected = true; }
    require(rejected, "Invalid noul question was accepted");
    test_vision_protocol();
    std::cout << "System One protocol checks passed\n"; return 0;
  }
  require(argc == 2, "Usage: systemone_protocol_test [MODEL_DIR]");
  QwenTokenizer tok; std::string error;
  require(QwenTokenizer::load_from_hf_directory(argv[1], tok, error), error);
  auto cfg = Config::load(argv[1], tok); require(cfg.has_value(), "Missing qev configuration");
  std::string line;
  while (std::getline(std::cin, line)) {
    auto r = parse(line, "joint"); prepare(r, tok, *cfg, 32768);
    for (const auto &q : r.questions) {
      std::vector<float> logits;
      for (std::size_t i = 0; i < q.names.size(); ++i) logits.push_back(float(int(i * 7 % 17) - 8) * .125f);
      r.answers[q.id] = answer(q, logits, *cfg);
    }
    std::cout << Json{{"rows", r.rows}, {"answers", r.answers}, {"state", state_text(r.state)}}.dump() << '\n';
  }
  return 0;
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
