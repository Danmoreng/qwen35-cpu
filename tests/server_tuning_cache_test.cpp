#include "server_tuning_cache.h"
#include <iostream>

namespace fs = std::filesystem;
using namespace qwen35x::server;

struct TestDir {
  fs::path path = fs::current_path() / ("tuning-test-" + std::to_string(std::random_device{}()));
  TestDir() { require(fs::create_directory(path), "Cannot create test directory"); }
  ~TestDir() { std::error_code ec; fs::remove_all(path, ec); }
};

int main() try {
  const TestDir scratch;
  const auto dir = scratch.path / "cache";
  const auto weights = scratch.path / "model.q35h";
  require(tuning_file_identity(weights).is_null() && tuning_file_identity(scratch.path).is_null(),
          "Unknown files must disable reuse");
  std::ofstream(weights, std::ios::binary) << std::string(65536, 'a');
  const auto mtime = fs::last_write_time(weights);
  const auto first = tuning_file_identity(weights);
  require(first.is_object() && first == tuning_file_identity(scratch.path / "." / weights.filename()),
          "Unstable file identity");
  std::fstream(weights, std::ios::in | std::ios::out | std::ios::binary).seekp(32768).put('b');
  fs::last_write_time(weights, mtime);
  require(tuning_file_identity(weights).at("sample") != first.at("sample"),
          "Missed a change in the middle of a file with identical size and timestamp");
#if defined(_WIN32) || defined(__linux__)
  require(tuning_file_identity(tuning_executable_path()).is_object(), "Cannot identify test executable");
#endif
  const Json key{{"model", first}, {"profile", "latency"}};
  const Json config{{"threads", 8}, {"probes", Json::array({12.5, 11.1})}};
  require(!read_tuning_cache(dir, key) && !fs::exists(dir), "Cache miss created a directory");
  require(!write_tuning_cache({}, key, config) && !write_tuning_cache(dir, nullptr, config),
          "Disabled cache wrote a file");
  require(!write_tuning_cache(weights, key, config), "Used a file as a directory");
  require(write_tuning_cache(dir, key, config) && read_tuning_cache(dir, key).value() == config,
          "Cache round trip failed");
  auto other = key;
  other["profile"] = "throughput";
  require(!read_tuning_cache(dir, other), "Different profile reused a result");
  const Json replacement{{"threads", 4}};
  require(write_tuning_cache(dir, key, replacement) && read_tuning_cache(dir, key).value() == replacement,
          "Replacing an existing record failed");
  const auto file = tuning_cache::file(dir, key);
  fs::copy_file(file, tuning_cache::file(dir, other));
  require(!read_tuning_cache(dir, other), "Mismatched embedded key accepted");
  auto rejected = [&](const std::string &bytes) {
    std::ofstream(file, std::ios::binary) << bytes;
    require(!read_tuning_cache(dir, key), "Invalid record accepted");
  };
  rejected("{");
  rejected(Json{{"version", 0}, {"key", key}, {"value", config}}.dump());
  rejected(Json{{"version", 1}, {"key", key}, {"value", false}}.dump());
  rejected("{\"version\":1,\"key\":" + key.dump() + ",\"value\":{\"nested\":" +
           std::string(40, '[') + std::string(40, ']') + "}}");
  rejected(std::string(tuning_cache::max_bytes, ' ') +
           Json{{"version", 1}, {"key", key}, {"value", config}}.dump());
  require(write_tuning_cache(dir, key, config) &&
          !write_tuning_cache(dir, key, Json{{"data", std::string(tuning_cache::max_bytes, 'x')}}) &&
          read_tuning_cache(dir, key).value() == config, "Oversized write destroyed a valid entry");
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
