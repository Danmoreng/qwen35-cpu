#include "server_constraint.h"
#include "server_structured.h"
#include "server_anthropic.h"
#include <fstream>
#include <iostream>
using namespace qwen35x::server;
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
template<class F> void rejects(F f) {
  bool rejected = false; try { f(); } catch (const std::exception &) { rejected = true; }
  check(rejected, "Invalid schema/request accepted");
}
bool accepts(const ByteGrammar &grammar, std::string_view value) {
  auto state = grammar.initial();
  return grammar.consume(state, value) && grammar.complete(state);
}
void check_ranges() {
  for (auto [lo, hi] : std::vector<std::pair<int, int>>{
           {-100, 100}, {0, 100}, {12, 12}, {-212, -9}, {38, 201}, {-1, 0}, {0, 0}}) {
    auto grammar = JsonGrammarBuilder().build({{"type", "integer"}, {"minimum", lo}, {"maximum", hi}});
    for (int x = -230; x <= 230; ++x)
      check(accepts(grammar, std::to_string(x)) == (x >= lo && x <= hi), "Integer interval mismatch");
    check(!accepts(grammar, "01") && !accepts(grammar, "1.5"), "Invalid integer encoding");
  }
  auto large = JsonGrammarBuilder().build({{"type", "integer"}, {"minimum", 0}});
  check(accepts(large, "999999999999999999") && !accepts(large, "-1"), "One-sided minimum lost");
  auto fractional = JsonGrammarBuilder().build({{"type", "integer"}, {"minimum", -1.5}, {"maximum", 2.8}});
  check(accepts(fractional, "-1") && accepts(fractional, "2") && !accepts(fractional, "3") &&
        !accepts(fractional, "-2"), "Fractional integer bounds rounded incorrectly");
  auto limited = JsonGrammarBuilder().build({{"type", "integer"}, {"enum", {-1, 0, 3}}, {"maximum", 0}});
  check(accepts(limited, "0") && !accepts(limited, "3"), "Enum bypassed numeric bound");
  rejects([] { JsonGrammarBuilder().build({{"type", "integer"}, {"minimum", 1.1}, {"maximum", 1.9}}); });
  const auto floats = Json::parse(R"({"type":"array","items":{"type":"number","minimum":0,"maximum":1}})");
  check(tool_value("[1e-1,1]", floats).size() == 2, "Valid numeric range rejected");
  rejects([&] { tool_value("[1.01]", floats); });
  const auto params = object_schema({{"levels", floats}}, {"levels"});
  const auto tools = Json::array({{{"function", {{"name", "bounded"}, {"parameters", params}}}}});
  auto reply = completion(Api::chat, "test", 1, 1, "", "stop", 1, 1);
  try {
    apply_tool_response(reply, Api::chat,
        "<tool_call>\n<function=bounded>\n<parameter=levels>\n[1.2]\n</parameter>\n</function>\n</tool_call>",
        1, true, tools);
    check(false, "Out-of-range decimal escaped");
  } catch (const InvalidToolArguments &) {
    check(!reply["choices"][0]["message"].contains("tool_calls"), "Rejected call escaped");
  }
}

void check_device_tools(const char *file) {
  std::ifstream input(file);
  Json tools;
  input >> tools;
  check(tools.size() == 14, "Expected the full device control fixture");
  Json request = {{"messages", Json::array({{{"role", "user"}, {"content", "Turn on the lamp."}}})},
                  {"tools", tools}, {"user", "private-conversation-id"}};
  auto parse_request = [&] { return parse_openai(request.dump(), 8192, "test", Api::chat); };
  const auto parsed = parse_request();
  check(parsed.prompt.find("private-conversation-id") == std::string::npos, "user leaked into prompt");
  auto parameter = [](std::string key, std::string value) {
    return "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
  };
  auto wire = [](std::string name, std::string body) {
    return "<tool_call>\n<function=" + name + ">\n" + body + "</function>\n</tool_call>";
  };
  auto check_call = [&](std::string name, std::string body, Json args) {
    auto text = wire(name, body);
    check(accepts(*parsed.grammar, text), "Valid device tool rejected");
    auto reply = completion(Api::chat, "test", 1, 1, "", "stop", 1, 1);
    apply_tool_response(reply, Api::chat, text, 1, true, parsed.template_tools);
    const auto &fn = reply["choices"][0]["message"]["tool_calls"][0]["function"];
    check(fn.at("name") == name && Json::parse(fn.at("arguments").get<std::string>()) == args,
          "Device tool arguments changed");
  };
  auto reject_call = [&](std::string name, std::string body) {
    auto text = wire(name, body);
    check(!accepts(*parsed.grammar, text), "Invalid arguments accepted by sampler");
    auto reply = completion(Api::chat, "test", 1, 1, "", "stop", 1, 1);
    rejects([&] { apply_tool_response(reply, Api::chat, text, 1, true, parsed.template_tools); });
    check(!reply["choices"][0]["message"].contains("tool_calls"), "Unsafe tool call escaped");
  };
  check_call("light__HassLightSet", parameter("brightness", "100"), {{"brightness", 100}});
  reject_call("light__HassLightSet", parameter("brightness", "101"));
  check_call("media_player__HassSetVolume", parameter("volume_level", "0"), {{"volume_level", 0}});
  check_call("media_player__HassSetVolumeRelative", parameter("volume_step", "-10"), {{"volume_step", -10}});
  check_call("media_player__HassSetVolumeRelative", parameter("volume_step", "up"), {{"volume_step", "up"}});
  reject_call("media_player__HassSetVolumeRelative", parameter("volume_step", "-101"));
  check_call("media_player__HassMediaPlayerMute", parameter("is_volume_muted", "true"), {{"is_volume_muted", true}});
  check_call("homeassistant__GetLiveContext", parameter("domain", R"(["light"])"), {{"domain", {"light"}}});
  const auto command = parameter("command", "Turn on lamp");
  reject_call("intent__schedule_command", command);
  reject_call("intent__schedule_command", parameter("hours", "1"));
  check_call("intent__schedule_command", command + parameter("minutes", "5") + parameter("seconds", "2"),
             {{"command", "Turn on lamp"}, {"minutes", 5}, {"seconds", 2}});
  request["user"] = Json::object();
  rejects(parse_request);
  request.erase("user");
  auto &first = request["tools"][0]["function"];
  first["parameters"]["properties"]["name"]["x-display-name"] = "Name";
  first["parameters"]["properties"]["name"]["default"] = "Desk";
  check(parse_request().template_tools == parsed.template_tools, "Metadata changed function semantics");
  first["strict"] = true;
  rejects(parse_request);
  first["parameters"] = object_schema({{"flag", {{"description", "Unspecified"}}}}, Json::array());
  rejects(parse_request);
  request["tools"] = Json::array();
  for (int i = 0; i < 128; ++i)
    request["tools"].push_back({{"type", "function"}, {"function", {{"name", "f" + std::to_string(i)}}}});
  request["tool_choice"] = "required";
  auto many = parse_request();
  check(accepts(*many.grammar, wire("f127", "")), "128th function unreachable");
  request["tools"].push_back({{"type", "function"}, {"function", {{"name", "overflow"}}}});
  rejects(parse_request);
}

int main(int argc, char **argv) try {
  check(argc == 2, "Expected device tool fixture");
  check_ranges();
  check_device_tools(argv[1]);
  const Json schema = object_schema({{"name", {{"type", "string"}}},
    {"count", {{"type", "integer"}}}, {"flags", {{"type", "array"}, {"items", {{"type", "boolean"}}},
      {"minItems", 1}, {"maxItems", 2}}}}, {"name", "flags"});
  auto grammar = JsonGrammarBuilder().build(schema);
  for (const auto &text : {R"({"name":"hello","count":-2,"flags":[true,false]})",
      R"( { "name" : "\uD83D\uDC4B", "flags" : [false] } )", R"({"name":"","flags":[true]})"})
    check(accepts(grammar, text), "Valid schema output rejected");
  for (const auto &text : {R"({"name":"x","flags":[]})", R"({"name":"x","flags":[true,true,true]})",
      R"({"name":"x","count":1.5,"flags":[true]})", R"({"flags":[true]})",
      R"({"name":"x","extra":0,"flags":[true]})", R"({"name":"\uD800","flags":[true]})"})
    check(!accepts(grammar, text), "Invalid schema output allowed");
  auto generic = JsonGrammarBuilder().object();
  for (const auto &text : {R"({"a":[1,2.5e-12,null,{"escaped":"\n\"\\"}],"b":true})", "{}", "{\"x\":\"\xc3\xbc\xf0\x9f\x91\x8b\"}"})
    check(accepts(generic, text), "Valid JSON rejected");
  for (const auto &text : {"[]", "{", "{}x", "{\"x\":01}", "{\"x\":NaN}", "{\"x\":\"\xc0\xaf\"}", R"({"x":"\uDC00"})"})
    check(!accepts(generic, text), "Malformed JSON accepted");
  for (const auto &invalid : std::vector<Json>{
      {{"type", "string"}, {"pattern", ".*"}}, {{"type", "integer"}, {"minimum", "0"}},
      {{"type", "object"}, {"properties", Json::object()}},
      {{"type", "array"}, {"items", {{"type", "boolean"}}}, {"maxItems", 65}},
      {{"type", "array"}, {"items", {{"type", "boolean"}}}, {"minItems", nullptr}},
      {{"type", "string"}, {"enum", Json::array({1})}}, {{"$ref", "#/x"}},
      {{"anyOf", Json::array({{{"type", "null"}}})}, {"const", 1}}})
    rejects([&] { JsonGrammarBuilder().build(invalid); });
  auto enum_grammar = std::make_shared<ByteGrammar>(JsonGrammarBuilder().build(
    object_schema({{"x", {{"type", "string"}, {"enum", {"yes", "no"}}}}}, {"x"})));
  auto vocab = std::make_shared<TokenVocabulary>(std::vector<std::string>{"{", "\"x\":", "\"yes\"", "\"no\"", "}", "bad", "", "\"y\":"}, std::vector<std::int32_t>{6});
  for (bool greedy : {false, true}) {
    JsonConstraint constraint(enum_grammar, vocab, greedy); std::string error;
    for (int chosen : {0, 1, 2, 4, 6}) {
      std::vector<float> logits(8, 1); logits[5] = 100; logits[7] = 99; logits[chosen] = 2;
      check(constraint.apply(logits.data(), logits.size(), error), error.c_str());
      check(!std::isfinite(logits[5]) && !std::isfinite(logits[7]) && std::isfinite(logits[chosen]), "Mask permits invalid token");
      check(constraint.accept(chosen, error), error.c_str());
    }
    check(constraint.complete(), "Constraint did not reach complete JSON");
  }
  {
    JsonConstraint greedy(enum_grammar, vocab, true);
    std::string error;
    check(greedy.accept(0, error) && greedy.accept(1, error), "Failed to reach enum choice");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (float invalid : {nan, inf, -inf, 9.0F}) {
      std::vector<float> logits(8, -inf);
      logits[0] = invalid;
      logits[2] = logits[3] = 5.0F;
      check(greedy.apply(logits.data(), logits.size(), error), "No finite enum selected");
      check(logits[2] == 5.0F && std::count(logits.begin(), logits.end(), -inf) == 7,
            "Greedy mask lost stable tie or admitted invalid score");
    }
  }
  JsonConstraint incomplete(enum_grammar, vocab, false); std::string error;
  check(!incomplete.accept(6, error), "EOS accepted before complete output");
  auto speculative = incomplete.fork_for_greedy_draft();
  for (int token : {0, 1, 3, 4, 6})
    check(speculative->accept(token, error), "Draft grammar rejected a valid prefix");
  check(!incomplete.complete(), "Draft grammar advanced live target state");
  for (int token : {0, 1, 2, 4})
    check(incomplete.accept(token, error), "Target grammar could not take a different branch");
  check(incomplete.complete(), "Target grammar could not complete after a draft");
  std::vector<float> empty(8, -std::numeric_limits<float>::infinity());
  check(!incomplete.apply(empty.data(), empty.size(), error), "All-masked logits accepted");
  const Json args = object_schema({{"city", {{"type", "string"}, {"enum", {"Berlin"}}}}}, {"city"});
  const Json tools = Json::array({{{"type", "function"}, {"function", {{"name", "weather"}, {"parameters", args}}}}});
  Json request = {{"model", "test"}, {"messages", Json::array({{{"role", "user"}, {"content", "Weather?"}}})},
    {"tools", tools}, {"tool_choice", "required"}, {"max_tokens", 64}};
  auto parsed = parse_openai(request.dump(), 1024, "test", Api::chat);
  const std::string wire = "<tool_call>\n<function=weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n</tool_call>";
  check(parsed.tool_mode && accepts(*parsed.grammar, wire), "Qwen tool call rejected");
  auto other = wire; other.replace(other.find("weather"), 7, "another");
  auto invalid = wire; invalid.replace(invalid.find("Berlin"), 6, "Paris");
  check(!accepts(*parsed.grammar, other) && !accepts(*parsed.grammar, invalid), "Unoffered tool or enum allowed");
  {
    auto loose = request;
    auto &fn = loose["tools"][0]["function"];
    auto &params = fn["parameters"];
    params.erase("additionalProperties");
    const auto implicit = parse_openai(loose.dump(), 1024, "test", Api::chat);
    check(implicit.template_tools == tools && accepts(*implicit.grammar, wire) &&
          !accepts(*implicit.grammar, invalid), "Implicitly closed tool changed the declared arguments");
    fn["strict"] = true;
    rejects([&] { parse_openai(loose.dump(), 1024, "test", Api::chat); });
    fn["strict"] = false;
    auto &nested = fn["parameters"];
    nested = Json::parse(R"({"type":"object","properties":{"city":{"type":"array","items":{"anyOf":[
      {"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]},{"type":"null"}]}}}})");
    const auto normalized = parse_openai(loose.dump(), 1024, "test", Api::chat);
    auto nested_wire = wire;
    nested_wire.replace(nested_wire.find("Berlin"), 6, R"([{"id":1},null])");
    check(accepts(*normalized.grammar, nested_wire), "Nested non-strict tool object rejected");
    nested_wire.replace(nested_wire.find("id"), 2, "undeclared");
    check(!accepts(*normalized.grammar, nested_wire), "Undeclared nested argument allowed");
    nested["additionalProperties"] = true;
    rejects([&] { parse_openai(loose.dump(), 1024, "test", Api::chat); });
    nested.erase("additionalProperties");
    for (int i = 0; i < 32; ++i) nested["properties"][std::to_string(i)] = {{"type", "integer"}};
    rejects([&] { parse_openai(loose.dump(), 1024, "test", Api::chat); });
  }
  auto bool_tool = request;
  bool_tool["tools"][0]["function"]["parameters"]["properties"]["city"] = {{"type", "boolean"}, {"const", true}};
  const auto bool_request = parse_openai(bool_tool.dump(), 1024, "test", Api::chat);
  auto bool_wire = wire;
  bool_wire.replace(bool_wire.find("Berlin"), 6, "True");
  check(accepts(*bool_request.grammar, bool_wire) && tool_value("True", {{"type", "boolean"}}) == true,
        "Qwen boolean formatting lost");
  bool_wire.replace(bool_wire.find("True"), 4, "False");
  check(!accepts(*bool_request.grammar, bool_wire), "Qwen boolean constant was not enforced");
  check(!accepts(*parsed.grammar, "No"), "Required tool choice allowed text");
  auto auto_request = request; auto_request["tool_choice"] = "auto";
  const auto automatic = parse_openai(auto_request.dump(), 1024, "test", Api::chat);
  check(accepts(*automatic.grammar, "Hello") && accepts(*automatic.grammar, "One moment.\n" + wire)
    && !accepts(*automatic.grammar, "One moment.\n" + other), "Automatic tool choice lost its boundary");
  auto malformed = request; malformed["stop"] = "x";
  rejects([&] { parse_openai(malformed.dump(), 1024, "test", Api::chat); });
  Json reply = completion(Api::chat, "test", 7, 1, "", "stop", 100, 20);
  apply_tool_response(reply, Api::chat, wire, 7, true, tools);
  const auto assistant = reply["choices"][0]["message"];
  check(reply["choices"][0]["finish_reason"] == "tool_calls" && assistant["tool_calls"][0]["function"]["arguments"] == R"({"city":"Berlin"})", "OpenAI tool response malformed");
  auto text_reply = completion(Api::chat, "test", 8, 1, "", "stop", 10, 2);
  apply_tool_response(text_reply, Api::chat, "Hello", 8, true, tools);
  check(text_reply["choices"][0]["message"]["content"] == "Hello", "Tool text envelope leaked");
  auto anthropic_text = message_response("test", 8, "", "end_turn", nullptr, messages_usage(10, 2));
  apply_tool_response(anthropic_text, Api::messages, "Hello", 8, true, tools);
  check(anthropic_text["content"][0]["text"] == "Hello" && message_tool_events(anthropic_text).find("text_delta") != std::string::npos,
        "Messages automatic text adapter differs");
  request["messages"].push_back(assistant);
  request["messages"].push_back({{"role", "tool"}, {"tool_call_id", "call_7"}, {"content", "Sunny"}});
  parsed = parse_openai(request.dump(), 1024, "test", Api::chat);
  check(parsed.prompt.find("<tool_response>") != std::string::npos, "Tool result not formatted");
  check(parsed.prefix_prompt.ends_with("</tool_response><|im_end|>\n"), "Tool result missing from checkpoint");
  auto next_exchange = request;
  next_exchange["messages"].push_back(assistant);
  next_exchange["messages"].back()["tool_calls"][0]["id"] = "call_8";
  next_exchange["messages"].push_back(request["messages"].back());
  next_exchange["messages"].back()["tool_call_id"] = "call_8";
  const auto next_tool = parse_openai(next_exchange.dump(), 1024, "test", Api::chat);
  check(next_tool.prefix_prompt.size() > parsed.prefix_prompt.size() &&
        next_tool.prefix_prompt.starts_with(parsed.prefix_prompt), "Tool loop checkpoint failed to grow");

  malformed = request; malformed["messages"].back()["tool_call_id"] = "unknown";
  rejects([&] { parse_openai(malformed.dump(), 1024, "test", Api::chat); });
  const auto messages = parse_messages(Json({{"model", "test"}, {"max_tokens", 64},
    {"messages", Json::array({{{"role", "user"}, {"content", "Weather?"}}})},
    {"tools", Json::array({{{"name", "weather"}, {"input_schema", args}}})},
    {"tool_choice", {{"type", "any"}}}}).dump(), 1024, "test");
  check(messages.prompt == parse_openai(Json({{"model", "test"}, {"max_tokens", 64},
    {"messages", Json::array({{{"role", "user"}, {"content", "Weather?"}}})},
    {"tools", tools}, {"tool_choice", "required"}}).dump(), 1024, "test", Api::chat).prompt,
    "Tool adapters diverge before inference");
  std::cout << "JSON grammar, Unicode, schema bounds, token masks and tool adapters passed\n";
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
