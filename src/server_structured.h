#pragma once
#include "server_grammar.h"
#include <map>

namespace qwen35x::server {
inline bool tool_name(const std::string &name) {
  return !name.empty() && name.size() <= 64 && std::all_of(name.begin(), name.end(), [](unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
  });
}
inline Json object_schema(const Json &properties, const Json &required) {
  return {{"type", "object"}, {"properties", properties}, {"required", required}, {"additionalProperties", false}};
}
// Non-strict clients often omit additionalProperties. Keep the template,
// constrained decoder and tool argument validator on the same closed schema.
inline void normalize_tool_schema(Json &schema, unsigned depth = 0) {
  require(depth <= JsonGrammarBuilder::max_depth, "Schema exceeds depth/node limit");
  if (!schema.is_object()) return;
  // Annotations do not assert validity. Keep unknown validation keywords
  // visible to the compiler so they cannot silently weaken a constraint.
  for (auto key : {"default", "examples", "example", "deprecated", "readOnly", "writeOnly", "$comment", "format"})
    schema.erase(key);
  for (auto it = schema.begin(); it != schema.end(); ) {
    if (it.key().starts_with("x-")) it = schema.erase(it);
    else ++it;
  }
  if (schema.contains("type") && schema["type"] == "object" && !schema.contains("additionalProperties"))
    schema["additionalProperties"] = false;
  if (schema.contains("properties") && schema["properties"].is_object())
    for (auto &child : schema["properties"]) normalize_tool_schema(child, depth + 1);
  if (schema.contains("items")) normalize_tool_schema(schema["items"], depth + 1);
  if (schema.contains("anyOf") && schema["anyOf"].is_array())
    for (auto &child : schema["anyOf"]) normalize_tool_schema(child, depth + 1);
}
inline void add_instruction(Json &messages, const std::string &instruction) {
  if (!messages.empty() && (messages[0].at("role") == "system" || messages[0].at("role") == "developer"))
    messages[0]["content"] = instruction + "\n\n" + content(messages[0].at("content"));
  else messages.insert(messages.begin(), Json({{"role", "system"}, {"content", instruction}}));
}
inline Json tool_history(const Json &messages) {
  require(messages.is_array(), "messages must be an array");
  Json normalized = Json::array();
  std::map<std::string, std::string> pending;
  std::set<std::string> used;
  for (const auto &message : messages) {
    const auto role = message.at("role").get<std::string>();
    if (role == "tool") {
      fields(message, {"role", "content", "tool_call_id"});
      const auto id = message.at("tool_call_id").get<std::string>();
      require(pending.contains(id), "Tool result must reference an unanswered tool call");
      (void)content(message.at("content"));
      normalized.push_back(message);
      pending.erase(id);
    } else {
      require(pending.empty(), "Supply a result for each tool call before the next turn");
      if (message.contains("tool_calls")) {
        fields(message, {"role", "content", "tool_calls", "reasoning_content"});
        require(role == "assistant" && message["tool_calls"].is_array() && message["tool_calls"].size() == 1,
                "Only one assistant tool call per turn is supported");
        const auto &call = message["tool_calls"][0];
        fields(call, {"id", "type", "function"}); fields(call.at("function"), {"name", "arguments"});
        const auto id = call.at("id").get<std::string>(), name = call["function"].at("name").get<std::string>();
        require(!id.empty() && id.size() <= 128 && used.insert(id).second && call.at("type") == "function" && tool_name(name),
                "Invalid/duplicate tool call identity");
        const auto arguments = Json::parse(call["function"].at("arguments").get<std::string>());
        require(arguments.is_object(), "Tool arguments must be a JSON object");
        auto row = message;
        if (!row.contains("content")) row["content"] = nullptr;
        row["tool_calls"][0]["function"]["arguments"] = arguments;
        normalized.push_back(std::move(row)); pending.emplace(id, name);
      } else normalized.push_back(message);
    }
  }
  require(pending.empty(), "Tool calls require corresponding results");
  return normalized;
}
inline Request parse_openai(const std::string &body, std::size_t context, const std::string &model, Api api,
                            Json *formatted_messages = nullptr) {
  auto j = Json::parse(body);
  require(j.is_object(), "Expected JSON object");
  std::shared_ptr<const ByteGrammar> grammar;
  bool tool_mode = false;
  std::string instruction;
  Json offered = Json::array();
  if (j.contains("response_format")) {
    const auto format = j["response_format"]; j.erase("response_format");
    fields(format, {"type", "json_schema"});
    const auto type = format.at("type").get<std::string>();
    if (type == "json_object") {
      fields(format, {"type"});
      grammar = std::make_shared<ByteGrammar>(JsonGrammarBuilder().object());
      instruction = "Reply with one valid JSON object only. Do not use Markdown fences.";
    } else if (type == "json_schema") {
      const auto &spec = format.at("json_schema"); fields(spec, {"name", "description", "schema", "strict"});
      require(tool_name(spec.at("name").get<std::string>()), "Invalid output schema name");
      if (spec.contains("strict")) require(spec["strict"].is_boolean(), "strict must be boolean");
      if (spec.contains("description")) require(spec["description"].is_string(), "description must be text");
      grammar = std::make_shared<ByteGrammar>(JsonGrammarBuilder().build(spec.at("schema")));
      instruction = "Reply with JSON only, matching this schema: " + spec["schema"].dump();
    } else {
      fields(format, {"type"}); require(type == "text", "Unsupported response_format");
    }
  }
  if (api == Api::chat) j["messages"] = tool_history(j.at("messages"));
  if (j.contains("tools")) {
    require(api == Api::chat && j["tools"].is_array() && j["tools"].size() <= 128,
            "Chat tools must be an array of at most 128 functions");
    Json definitions = Json::object();
    for (auto &tool : j["tools"]) {
      fields(tool, {"type", "function"}); require(tool.at("type") == "function", "Only function tools are supported");
      auto &fn = tool.at("function"); fields(fn, {"name", "description", "parameters", "strict"});
      const auto name = fn.at("name").get<std::string>();
      require(tool_name(name) && !definitions.contains(name), "Invalid/duplicate tool name");
      if (fn.contains("description")) require(fn["description"].is_string(), "Tool description must be text");
      if (fn.contains("strict")) require(fn["strict"].is_boolean(), "strict must be boolean");
      try {
        const bool strict = fn.value("strict", false);
        if (!fn.contains("parameters")) fn["parameters"] = object_schema(Json::object(), Json::array());
        auto &params = fn.at("parameters");
        require(params.at("type") == "object", "Tool parameters require an object schema");
        if (!strict) normalize_tool_schema(params);
        using Mode = JsonGrammarBuilder::Mode;
        (void)JsonGrammarBuilder(strict ? Mode::strict_tool : Mode::tool).build(params);
      } catch (const std::exception &e) {
        throw std::runtime_error("tools[" + std::to_string(definitions.size()) + "].function.parameters (" +
                                 name + "): " + e.what());
      }
      definitions[name] = fn["parameters"];
    }
    std::string choice = "auto", named;
    if (j.contains("tool_choice")) {
      const auto &c = j["tool_choice"];
      if (c.is_string()) choice = c.get<std::string>();
      else {
        fields(c, {"type", "function"}); fields(c.at("function"), {"name"});
        require(c.at("type") == "function", "Invalid tool choice");
        choice = "required"; named = c["function"].at("name").get<std::string>();
        require(definitions.contains(named), "Named tool was not offered");
      }
    }
    require(choice == "auto" || choice == "none" || choice == "required", "Unsupported tool_choice");
    require(choice != "required" || !definitions.empty(), "Required tool choice needs tools");
    tool_mode = choice != "none" && !definitions.empty();
    if (tool_mode) {
      require(!grammar, "Tools and response_format cannot be combined");
      offered = j.at("tools");
      if (!named.empty()) definitions = Json::object({{named, definitions.at(named)}});
      grammar = std::make_shared<ByteGrammar>(
          JsonGrammarBuilder(JsonGrammarBuilder::Mode::tool).tool_calls(definitions, choice == "auto"));
    }
    j.erase("tools"); j.erase("tool_choice");
  } else require(!j.contains("tool_choice"), "tool_choice requires tools");
  if (j.contains("parallel_tool_calls")) {
    require(j["parallel_tool_calls"].is_boolean() && j["parallel_tool_calls"] == false,
            "Only parallel_tool_calls=false is supported");
    j.erase("parallel_tool_calls");
  }
  if (!instruction.empty() && api == Api::chat) add_instruction(j["messages"], instruction);
  auto request = parse(j.dump(), context, model, api, offered);
  if (formatted_messages) *formatted_messages = std::move(j.at("messages"));
  require(!grammar || request.stops.empty(), "Text stop sequences cannot be combined with constrained output");
  request.grammar = std::move(grammar); request.tool_mode = tool_mode;
  return request;
}
// Recheck the decoded arguments before emitting a callable result. In
// particular, decimal/exponent spellings of "number" share one byte grammar.
inline bool matches_tool_schema(const Json &v, const Json &s) {
  if (s.contains("anyOf")) {
    const auto &branches = s.at("anyOf");
    if (std::none_of(branches.begin(), branches.end(),
                     [&](const Json &branch) { return matches_tool_schema(v, branch); })) return false;
  }
  if (s.contains("required"))
    for (const auto &key : s.at("required"))
      if (!v.contains(key.get<std::string>())) return false;
  if (!s.contains("type")) return true;
  if (s.contains("const") && s.at("const") != v) return false;
  if (s.contains("enum") && std::find(s["enum"].begin(), s["enum"].end(), v) == s["enum"].end()) return false;
  const auto &type = s.at("type");
  if (type == "object") {
    if (!v.is_object()) return false;
    const auto &props = s.at("properties");
    for (const auto &[name, value] : v.items())
      if (!props.contains(name) || !matches_tool_schema(value, props.at(name))) return false;
    return true;
  }
  if (type == "array") {
    if (!v.is_array() || v.size() < s.value("minItems", 0u) || v.size() > s.value("maxItems", 64u)) return false;
    return std::all_of(v.begin(), v.end(), [&](const Json &item) { return matches_tool_schema(item, s.at("items")); });
  }
  if (type == "string") return v.is_string();
  if (type == "boolean") return v.is_boolean();
  if (type == "null") return v.is_null();
  return (type == "integer" ? v.is_number_integer() : type == "number" && v.is_number()) &&
         (!s.contains("minimum") || v >= s.at("minimum")) &&
         (!s.contains("maximum") || v <= s.at("maximum"));
}

struct InvalidToolArguments : std::runtime_error { using std::runtime_error::runtime_error; };

inline Json tool_value(const std::string &text, const Json &schema) {
  if (schema.contains("anyOf") && !schema.contains("type")) {
    // Qwen emits strings without quotes. Prefer a typed JSON value such as
    // an array over interpreting its serialized form as a plain string.
    for (const bool string_branch : {false, true}) {
      for (const auto &option : schema.at("anyOf")) {
        if ((option.value("type", "") == "string") != string_branch) continue;
        try { return tool_value(text, option); } catch (const InvalidToolArguments &) {}
      }
    }
    throw InvalidToolArguments("Unexpected tool parameter type");
  }
  const auto type = schema.value("type", "");
  Json value;
  if (type == "string") value = text;
  else if (type == "boolean" && (text == "True" || text == "False")) value = text == "True";
  else if (type == "null" && text == "None") value = nullptr;
  else value = Json::parse(text, nullptr, false);
  if (value.is_discarded() || !matches_tool_schema(value, schema))
    throw InvalidToolArguments("Generated tool argument does not match its schema");
  return value;
}
inline void apply_tool_response(Json &reply, Api api, const std::string &text, CpuRequestId id, bool complete, const Json &tools) {
  // Never expose partial, invalid tool arguments as a callable tool. A client
  // can retry a length-limited response with a larger output budget.
  if (!complete) {
    if (api == Api::messages) reply["content"] = Json::array();
    else reply["choices"][0]["message"]["content"] = nullptr;
    return;
  }
  constexpr std::string_view marker = "<tool_call>";
  auto pos = text.find(marker);
  if (pos == std::string::npos) {
    if (api == Api::messages) reply["content"][0]["text"] = text;
    else reply["choices"][0]["message"]["content"] = text;
    return;
  }
  const auto preamble = text.substr(0, pos);
  auto consume = [&](std::string_view literal) {
    require(std::string_view(text).substr(pos).starts_with(literal), "Incomplete Qwen tool call");
    pos += literal.size();
  };
  auto through = [&](std::string_view delimiter) {
    auto end = text.find(delimiter, pos);
    require(end != std::string::npos, "Unterminated Qwen tool call");
    auto value = text.substr(pos, end - pos); pos = end + delimiter.size(); return value;
  };
  consume("<tool_call>\n<function=");
  const auto name = through(">\n");
  const auto definition = std::find_if(tools.begin(), tools.end(),
    [&](const Json &tool) { return tool.at("function").at("name") == name; });
  require(definition != tools.end(), "Unknown Qwen tool call");
  Json arguments = Json::object();
  const auto &params = definition->at("function").at("parameters");
  const auto &properties = params.at("properties");
  while (std::string_view(text).substr(pos).starts_with("<parameter=")) {
    consume("<parameter=");
    const auto key = through(">\n");
    if (!properties.contains(key) || arguments.contains(key))
      throw InvalidToolArguments("Unknown or duplicate tool argument for " + name);
    try {
      arguments[key] = tool_value(through("\n</parameter>\n"), properties.at(key));
    } catch (const InvalidToolArguments &e) {
      throw InvalidToolArguments(name + "." + key + ": " + e.what());
    }
  }
  consume("</function>\n</tool_call>");
  require(pos == text.size(), "Unexpected suffix after tool call");
  if (!matches_tool_schema(arguments, params)) throw InvalidToolArguments("Invalid arguments for " + name);
  const auto call_id = "call_" + std::to_string(id);
  if (api == Api::messages) {
    reply["stop_reason"] = "tool_use";
    reply["content"] = Json::array();
    if (!preamble.empty()) reply["content"].push_back({{"type", "text"}, {"text", preamble}});
    reply["content"].push_back({{"type", "tool_use"}, {"id", call_id},
      {"name", name}, {"input", arguments}});
  } else {
    auto &choice = reply["choices"][0]; choice["finish_reason"] = "tool_calls";
    choice["message"] = {{"role", "assistant"}, {"content", preamble.empty() ? Json(nullptr) : Json(preamble)},
      {"tool_calls", Json::array({{{"id", call_id}, {"type", "function"},
        {"function", {{"name", name}, {"arguments", arguments.dump()}}}}})}};
  }
}
} // namespace qwen35x::server
