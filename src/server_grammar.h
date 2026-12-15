#pragma once
#include "server_protocol.h"
#include <bitset>
#include <map>
#include <set>

namespace qwen35x::server {
// Small byte grammar with persistent pushdown states. Grammar construction is
// bounded and contains no left recursion or nullable cycles. UTF-8 and JSON
// escapes are recognized before a token can reach the sampler.
class ByteGrammar {
public:
  using Stack = std::vector<int>;
  using State = std::vector<Stack>;
  using Alternatives = std::vector<Stack>;
  std::vector<Alternatives> rules;
  std::vector<std::bitset<256>> terminals;
  int start = 0;
  int rule(Alternatives alternatives = {}) {
    require(rules.size() < 8192, "Schema grammar exceeds rule budget");
    rules.push_back(std::move(alternatives)); return int(rules.size() - 1);
  }
  int bytes(unsigned lo, unsigned hi) {
    std::bitset<256> set;
    for (unsigned i = lo; i <= hi; ++i) set.set(i);
    return charset(set);
  }
  int charset(std::bitset<256> set) {
    for (std::size_t i = 0; i < terminals.size(); ++i)
      if (terminals[i] == set) return -int(i) - 1;
    terminals.push_back(set); return -int(terminals.size());
  }
  int literal(const std::string &text) {
    Stack symbols;
    for (unsigned char c : text) symbols.push_back(bytes(c, c));
    return rule({symbols});
  }
  State expand(State pending) const {
    State result;
    std::size_t steps = 0;
    while (!pending.empty()) {
      require(++steps <= 32768 && pending.size() + result.size() <= 4096,
              "Schema grammar exceeds state budget");
      auto stack = std::move(pending.back()); pending.pop_back();
      require(stack.size() <= 512, "JSON nesting exceeds grammar budget");
      if (stack.empty() || stack.back() < 0) { result.push_back(std::move(stack)); continue; }
      const int id = stack.back(); stack.pop_back();
      for (const auto &alternative : rules.at(id)) {
        auto next = stack;
        next.insert(next.end(), alternative.rbegin(), alternative.rend());
        pending.push_back(std::move(next));
      }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
  }
  State initial() const { return expand({{start}}); }
  State advance(const State &state, unsigned char byte) const {
    State next;
    for (const auto &stack : state)
      if (!stack.empty() && terminals[-stack.back() - 1].test(byte)) {
        next.push_back(stack); next.back().pop_back();
      }
    return expand(std::move(next));
  }
  bool complete(const State &state) const {
    return std::any_of(state.begin(), state.end(), [](const auto &stack) { return stack.empty(); });
  }
  bool consume(State &state, std::string_view text) const {
    for (unsigned char byte : text) {
      state = advance(state, byte);
      if (state.empty()) return false;
    }
    return true;
  }
};

class JsonGrammarBuilder {
public:
  static constexpr unsigned max_depth = 12;
  enum class Mode { response, strict_tool, tool };
private:
  ByteGrammar g_;
  int ws_, string_, number_, integer_, boolean_, null_;
  Mode mode_;
  int generic_value_ = -1;
  std::size_t nodes_ = 0;
  int ch(unsigned c) { return g_.bytes(c, c); }
  int sequence(ByteGrammar::Stack symbols) { return g_.rule({std::move(symbols)}); }
  int optional(int rule) { return g_.rule({{}, {rule}}); }
  int many(int value) {
    const auto r = g_.rule(); g_.rules[r] = {{}, {value, r}}; return r;
  }
  // Split a fixed-width decimal interval at the first differing digit.
  // Only the two boundary prefixes need recursion, even for large ranges.
  int decimal_interval(std::string lo, std::string hi) {
    const auto i = lo.find_first_not_of('0');
    const auto j = hi.find_first_not_of('9');
    if (i == std::string::npos && j == std::string::npos)
      return sequence(ByteGrammar::Stack(lo.size(), g_.bytes('0', '9')));
    if (lo == hi) return g_.literal(lo);
    if (lo[0] == hi[0]) return sequence({ch(lo[0]), decimal_interval(lo.substr(1), hi.substr(1))});
    const auto n = lo.size() - 1;
    ByteGrammar::Alternatives rows;
    char first = lo[0], last = hi[0];
    if (lo.find_first_not_of('0', 1) != std::string::npos)
      rows.push_back({ch(first++), decimal_interval(lo.substr(1), std::string(n, '9'))});
    if (hi.find_first_not_of('9', 1) != std::string::npos)
      rows.push_back({ch(last--), decimal_interval(std::string(n, '0'), hi.substr(1))});
    if (first <= last) {
      ByteGrammar::Stack row(n + 1, g_.bytes('0', '9'));
      row[0] = g_.bytes(first, last);
      rows.push_back(std::move(row));
    }
    return g_.rule(std::move(rows));
  }
  int bounded_integer(const Json &s) {
    constexpr std::int64_t cap = 999999999999999999LL;
    auto bound = [&](const char *key, bool lower) -> std::int64_t {
      if (!s.contains(key)) return lower ? -cap : cap;
      const auto &v = s.at(key);
      if (v.is_number_unsigned() && v.get<std::uint64_t>() > std::uint64_t(cap))
        return lower ? cap + 1 : cap;
      if (v.is_number_integer()) return std::clamp(v.get<std::int64_t>(), -cap - 1, cap + 1);
      const double x = v.get<double>();
      if (x >= 1e18) return lower ? cap + 1 : cap;
      if (x <= -1e18) return lower ? -cap : -cap - 1;
      return static_cast<std::int64_t>(lower ? std::ceil(x) : std::floor(x));
    };
    const auto lo = std::max(-cap, bound("minimum", true)), hi = std::min(cap, bound("maximum", false));
    require(lo <= hi, "No representable integer in range");
    ByteGrammar::Alternatives parts;
    auto add = [&](std::int64_t a, std::int64_t b, bool negative) {
      if (a > b) return;
      for (std::int64_t power = 10; ; power *= 10) {
        const auto end = std::min(b, power - 1);
        if (a <= end) {
          ByteGrammar::Stack row;
          if (negative) row.push_back(ch('-'));
          row.push_back(decimal_interval(std::to_string(a), std::to_string(end)));
          parts.push_back(std::move(row));
          a = end + 1;
        }
        if (end == b) break;
      }
    };
    add(std::max<std::int64_t>(0, lo), hi, false);
    add(std::max<std::int64_t>(1, -hi), -lo, true);
    return g_.rule(std::move(parts));
  }
  using Required = std::set<std::string>;
  static std::vector<Required> required_sets(const Json &s) {
    auto names = [&](const Json &part) {
      Required result;
      if (part.contains("required")) {
        require(part["required"].is_array(), "required must be an array");
        for (const auto &v : part["required"]) {
          auto name = v.get<std::string>();
          require(s.at("properties").contains(name) && result.insert(name).second,
                  "Unknown/duplicate required property: " + name);
        }
      }
      return result;
    };
    auto base = names(s);
    if (!s.contains("anyOf")) return {base};
    const auto &options = s.at("anyOf");
    require(options.is_array() && !options.empty() && options.size() <= 16, "Invalid object anyOf");
    std::vector<Required> sets;
    for (const auto &part : options) {
      fields(part, {"required"});
      require(part.contains("required"), "Object anyOf branches require required");
      auto merged = names(part);
      merged.insert(base.begin(), base.end());
      sets.push_back(std::move(merged));
    }
    return sets;
  }
  int schema(const Json &s, unsigned depth, const std::string &path = "$") try {
    return compile(s, depth);
  } catch (const std::exception &e) {
    throw std::runtime_error(path + ": " + e.what());
  }
  int compile(const Json &s, unsigned depth) {
    require(depth <= max_depth && ++nodes_ <= 256, "Schema exceeds depth/node limit");
    fields(s, {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
               "enum", "const", "anyOf", "description", "title", "minimum", "maximum"});
    for (auto key : {"description", "title"})
      if (s.contains(key)) require(s[key].is_string(), std::string(key) + " must be text");
    if (s.contains("anyOf") && !s.contains("type")) {
      fields(s, {"anyOf", "description", "title"});
      require(!s.contains("type") && s.size() <= 3 && s["anyOf"].is_array() &&
              !s["anyOf"].empty() && s["anyOf"].size() <= 16, "Invalid anyOf");
      ByteGrammar::Alternatives choices;
      for (const auto &[index, part] : s["anyOf"].items())
        choices.push_back({schema(part, depth + 1, "anyOf[" + index + "]")});
      return g_.rule(std::move(choices));
    }
    if (mode_ == Mode::tool && !s.contains("type")) {
      fields(s, {"description", "title"});
      if (generic_value_ < 0) generic_value_ = json_containers().second;
      return generic_value_;
    }
    const auto type = s.at("type").get<std::string>();
    require(!s.contains("anyOf") || type == "object", "Only objects can combine type and anyOf");
    for (auto key : {"minimum", "maximum"}) if (s.contains(key)) {
      require((type == "integer" || (mode_ != Mode::response && type == "number")) && s[key].is_number(),
              std::string(key) + " requires a numeric bound on a supported numeric schema");
    }
    if (s.contains("minimum") && s.contains("maximum"))
      require(s["minimum"] <= s["maximum"], "minimum exceeds maximum");
    require(type == "object" || type == "array" || type == "string" || type == "number" ||
            type == "integer" || type == "boolean" || type == "null", "Unsupported schema type");
    for (auto key : {"properties", "required", "additionalProperties"})
      require(type == "object" || !s.contains(key), std::string(key) + " requires object type");
    for (auto key : {"items", "minItems", "maxItems"})
      require(type == "array" || !s.contains(key), std::string(key) + " requires array type");
    if (s.contains("enum") || s.contains("const")) {
      require(!(s.contains("enum") && s.contains("const")), "Specify enum or const, not both");
      require(type != "object" && type != "array", "Enums support scalar types only");
      const auto values = s.contains("enum") ? s["enum"] : Json::array({s["const"]});
      require(values.is_array() && !values.empty() && values.size() <= 64, "enum must contain 1..64 scalar values");
      ByteGrammar::Alternatives choices;
      for (const auto &v : values) {
        require((type == "string" && v.is_string()) || (type == "number" && v.is_number()) ||
                (type == "integer" && v.is_number_integer()) || (type == "boolean" && v.is_boolean()) ||
                (type == "null" && v.is_null()), "Enum value differs from declared type");
        require(v.dump().size() <= 1024, "Enum value exceeds byte limit");
        if ((!s.contains("minimum") || v >= s["minimum"]) && (!s.contains("maximum") || v <= s["maximum"]))
          choices.push_back({g_.literal(v.dump())});
      }
      require(!choices.empty(), "No enum values in range");
      return g_.rule(std::move(choices));
    }
    if (type == "string") return string_;
    if (type == "number") return number_;
    if (type == "integer") return s.contains("minimum") || s.contains("maximum") ? bounded_integer(s) : integer_;
    if (type == "boolean") return boolean_;
    if (type == "null") return null_;
    if (type == "array") {
      require(s.contains("items"), "Array schemas require items");
      for (const auto *key : {"minItems", "maxItems"})
        if (s.contains(key)) require(s[key].is_number_integer(), std::string(key) + " must be an integer");
      const auto min = integer(s, "minItems", 0), max = integer(s, "maxItems", 64);
      require(min >= 0 && max >= min && max <= 64, "Array bounds must be within 0..64");
      const auto item = schema(s["items"], depth + 1, "items");
      int tail = g_.rule({{}});
      for (int n = int(max) - 1; n >= 0; --n) {
        ByteGrammar::Stack row;
        if (n) row = {ch(','), ws_};
        row.insert(row.end(), {item, ws_, tail});
        ByteGrammar::Alternatives choices = {row};
        if (n >= min) choices.push_back({});
        tail = g_.rule(std::move(choices));
      }
      return sequence({ch('['), ws_, tail, ch(']')});
    }
    require(s.contains("properties") && s["properties"].is_object(), "Object schemas require a properties object");
    require(s["properties"].size() <= 32, "Object schemas support at most 32 properties");
    require(s.contains("additionalProperties") && s["additionalProperties"] == false,
            "Object schemas require additionalProperties=false");
    const auto sets = required_sets(s);
    struct Field { std::string name; int key, value; };
    std::vector<Field> rows;
    for (const auto &[name, value] : s["properties"].items()) {
      require(name.size() <= 128, "Property name exceeds 128 bytes");
      rows.push_back({name, g_.literal(Json(name).dump()), schema(value, depth + 1, "properties." + name)});
    }
    // Compile child schemas once. Each required set only needs its own
    // comma/optional continuations, in the original property order.
    ByteGrammar::Alternatives branches;
    for (const auto &required : sets) {
      int empty = g_.rule({{}}), nonempty = empty;
      for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
        ByteGrammar::Alternatives first = {{it->key, ws_, ch(':'), ws_, it->value, ws_, nonempty}};
        ByteGrammar::Alternatives rest = {{ch(','), ws_, it->key, ws_, ch(':'), ws_, it->value, ws_, nonempty}};
        if (!required.contains(it->name)) { first.push_back({empty}); rest.push_back({nonempty}); }
        empty = g_.rule(std::move(first)); nonempty = g_.rule(std::move(rest));
      }
      branches.push_back({empty});
    }
    return sequence({ch('{'), ws_, g_.rule(std::move(branches)), ch('}')});
  }
public:
  explicit JsonGrammarBuilder(Mode mode = Mode::response) : mode_(mode) {
    std::bitset<256> space;
    for (auto c : {' ', '\t', '\r', '\n'}) space.set(c);
    ws_ = many(g_.charset(space));
    const auto digit = g_.bytes('0', '9');
    // Keep generated numeric literals representable by ordinary JSON clients.
    int digits = g_.rule({{}});
    for (int i = 0; i < 17; ++i) digits = g_.rule({{}, {digit, digits}});
    const auto magnitude = g_.rule({{ch('0')}, {g_.bytes('1', '9'), digits}});
    integer_ = sequence({optional(ch('-')), magnitude});
    const auto fraction = sequence({ch('.'), digit, digits});
    const auto exponent = sequence({g_.rule({{ch('e')}, {ch('E')}}),
      optional(g_.rule({{ch('+')}, {ch('-')}})), digit, optional(digit)});
    number_ = sequence({integer_, optional(fraction), optional(exponent)});
    boolean_ = g_.rule({{g_.literal("true")}, {g_.literal("false")}});
    null_ = g_.literal("null");
    const auto hex = g_.rule({{digit}, {g_.bytes('a','f')}, {g_.bytes('A','F')}});
    const auto d = g_.rule({{ch('d')}, {ch('D')}});
    const auto non_surrogate = g_.rule({{g_.bytes('0','9')}, {g_.bytes('a','c')},
      {g_.bytes('A','C')}, {g_.bytes('e','f')}, {g_.bytes('E','F')}});
    const auto codepoint = g_.rule({{non_surrogate, hex, hex, hex},
      {d, g_.bytes('0','7'), hex, hex},
      {d, g_.rule({{g_.bytes('8','9')}, {g_.bytes('a','b')}, {g_.bytes('A','B')}}), hex, hex,
       ch('\\'), ch('u'), d, g_.rule({{g_.bytes('c','f')}, {g_.bytes('C','F')}}), hex, hex}});
    const auto escape = g_.rule({{g_.literal("\\\"")}, {g_.literal("\\\\")}, {g_.literal("\\/")},
      {g_.literal("\\b")}, {g_.literal("\\f")}, {g_.literal("\\n")}, {g_.literal("\\r")},
      {g_.literal("\\t")}, {ch('\\'), ch('u'), codepoint}});
    std::bitset<256> ascii;
    for (unsigned c = 32; c < 128; ++c) if (c != '"' && c != '\\') ascii.set(c);
    const auto cont = g_.bytes(0x80, 0xbf);
    const auto character = g_.rule({{g_.charset(ascii)}, {escape},
      {g_.bytes(0xc2,0xdf),cont}, {ch(0xe0),g_.bytes(0xa0,0xbf),cont},
      {g_.bytes(0xe1,0xec),cont,cont}, {ch(0xed),g_.bytes(0x80,0x9f),cont},
      {g_.bytes(0xee,0xef),cont,cont}, {ch(0xf0),g_.bytes(0x90,0xbf),cont,cont},
      {g_.bytes(0xf1,0xf3),cont,cont,cont}, {ch(0xf4),g_.bytes(0x80,0x8f),cont,cont}});
    string_ = sequence({ch('"'), many(character), ch('"')});
  }
  ByteGrammar build(const Json &s) {
    require(s.dump().size() <= 32768, "Schema exceeds 32768 bytes");
    const int root = schema(s, 0);
    g_.start = sequence({ws_, root, ws_});
    (void)g_.initial(); return std::move(g_);
  }
  // Consume arbitrary text up to the first complete delimiter. Prefix states
  // retain overlapping matches, including a newline in a multiline value.
  int until(const std::string &delimiter, int continuation, bool allow_text_end) {
    std::vector<int> states(delimiter.size());
    for (auto &id : states) id = g_.rule();
    for (std::size_t i = 0; i < states.size(); ++i) {
      std::map<std::size_t, std::bitset<256>> transitions;
      for (unsigned byte = 0; byte < 256; ++byte) {
        auto prefix = delimiter.substr(0, i) + static_cast<char>(byte);
        std::size_t n = std::min(prefix.size(), delimiter.size());
        while (n && !prefix.ends_with(std::string_view(delimiter).substr(0, n))) --n;
        transitions[n].set(byte);
      }
      ByteGrammar::Alternatives choices;
      if (allow_text_end) choices.push_back({});
      for (const auto &[n, bytes] : transitions)
        choices.push_back({g_.charset(bytes), n == states.size() ? continuation : states[n]});
      g_.rules[states[i]] = std::move(choices);
    }
    return states.front();
  }
  int tool_parameter(const Json &s, int string_body, int close) {
    if (s.contains("anyOf") && !s.contains("type")) {
      ByteGrammar::Alternatives choices;
      for (const auto &option : s.at("anyOf"))
        choices.push_back({tool_parameter(option, string_body, close)});
      return g_.rule(std::move(choices));
    }
    if (!s.contains("type")) return sequence({schema(s, 0), close});
    const auto &type = s.at("type");
    if (type == "boolean" || type == "null") {
      // Qwen prints scalar arguments through Jinja's string filter; models
      // also emit JSON spellings. Constrain both forms to the offered schema.
      ByteGrammar::Alternatives choices = {{schema(s, 0), close}};
      const Json values = s.contains("const") ? Json::array({s.at("const")}) :
                          s.contains("enum") ? s.at("enum") :
                          type == "null" ? Json::array({nullptr}) : Json::array({true, false});
      for (const auto &v : values)
        choices.push_back({g_.literal(v.is_null() ? "None" : v.get<bool>() ? "True" : "False"), close});
      return g_.rule(std::move(choices));
    }
    if (type != "string") return sequence({schema(s, 0), close});
    if (!s.contains("const") && !s.contains("enum")) return string_body;
    ByteGrammar::Alternatives choices;
    for (const auto &v : s.contains("const") ? Json::array({s.at("const")}) : s.at("enum"))
      choices.push_back({g_.literal(v.get<std::string>()), close});
    return g_.rule(std::move(choices));
  }
  ByteGrammar tool_calls(const Json &definitions, bool automatic) {
    constexpr auto marker = "<tool_call>";
    constexpr auto end_value = "\n</parameter>\n";
    const int close = g_.literal(end_value);
    const int string_body = until(end_value, sequence({}), false);
    ByteGrammar::Alternatives functions;
    for (const auto &[name, params] : definitions.items()) {
      // Validation already counted nodes per function. The shared rule and
      // active state budgets still cover the whole request.
      nodes_ = 0;
      const auto open = g_.literal("\n<function=" + name + ">\n");
      const auto end = g_.literal("</function>\n</tool_call>");
      std::vector<std::pair<std::string, int>> fields;
      for (const auto &[key, value] : params.at("properties").items()) {
        require(!key.empty() && key.find_first_of(">\r\n") == std::string::npos,
                "Invalid Qwen tool parameter name: " + name + "." + key);
        const auto field = sequence({g_.literal("<parameter=" + key + ">\n"), tool_parameter(value, string_body, close)});
        fields.emplace_back(key, field);
      }
      for (const auto &required : required_sets(params)) {
        ByteGrammar::Stack call{open};
        for (const auto &[key, field] : fields)
          call.push_back(required.contains(key) ? field : optional(field));
        call.push_back(end);
        functions.push_back(std::move(call));
      }
    }
    const int call = g_.rule(std::move(functions));
    g_.start = automatic ? until(marker, call, true) : sequence({g_.literal(marker), call});
    return std::move(g_);
  }
  std::pair<int, int> json_containers() {
    // General JSON objects; nested containers are capped at eight levels.
    int value = g_.rule({{string_}, {number_}, {boolean_}, {null_}}), object = 0;
    for (unsigned depth = 0; depth < 8; ++depth) {
      const auto member = sequence({string_, ws_, ch(':'), ws_, value, ws_});
      object = sequence({ch('{'), ws_, optional(sequence({member, many(sequence({ch(','), ws_, member}))})), ch('}')});
      const auto item = sequence({value, ws_});
      const auto array = sequence({ch('['), ws_, optional(sequence({item, many(sequence({ch(','), ws_, item}))})), ch(']')});
      value = g_.rule({{string_}, {number_}, {boolean_}, {null_}, {object}, {array}});
    }
    return {object, value};
  }
  ByteGrammar object() {
    g_.start = sequence({ws_, json_containers().first, ws_}); return std::move(g_);
  }
};
} // namespace qwen35x::server
