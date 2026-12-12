#pragma once
#include "server_protocol.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qwen35x::server {
inline std::filesystem::path default_tuning_cache_dir() noexcept try {
  std::filesystem::path base;
#ifdef _WIN32
  std::wstring name(32768, L'\0');
  const auto n = GetEnvironmentVariableW(L"LOCALAPPDATA", name.data(), static_cast<DWORD>(name.size()));
  if (!n || n >= name.size()) return {};
  name.resize(n);
  base = name;
#else
  if (const char *xdg = std::getenv("XDG_CACHE_HOME")) base = xdg;
  if (!base.is_absolute())
    if (const char *home = std::getenv("HOME")) base = std::filesystem::path(home) / ".cache";
#endif
  if (!base.is_absolute()) return {};
  return base / "qwen35-cpu" / "tuning";
} catch (...) { return {}; }

inline std::filesystem::path tuning_executable_path() noexcept try {
#ifdef _WIN32
  std::wstring name(32768, L'\0');
  const auto n = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
  if (!n || n >= name.size()) return {};
  name.resize(n);
  return name;
#elif defined(__linux__)
  return std::filesystem::read_symlink("/proc/self/exe");
#else
  return {};
#endif
} catch (...) { return {}; }

namespace tuning_cache {
inline constexpr std::size_t max_bytes = 64 * 1024;
// FNV-1a is a lookup hint. Every hit also requires the exact original key.
inline std::uint64_t hash(std::string_view bytes, std::uint64_t h = 14695981039346656037ULL) {
  for (const unsigned char c : bytes) h = (h ^ c) * 1099511628211ULL;
  return h;
}
inline std::filesystem::path file(const std::filesystem::path &dir, const Json &key) {
  return dir / ("v1-" + std::to_string(hash(key.dump())) + ".json");
}
} // namespace tuning_cache

// Sample the beginning, middle and end to avoid rescanning large weights on
// startup. This identifies tuning inputs, not the integrity of a checkpoint.
inline Json tuning_file_identity(const std::filesystem::path &path) noexcept try {
  namespace fs = std::filesystem;
  const auto file = fs::canonical(path);
  if (!fs::is_regular_file(file)) return nullptr;
  const auto size = fs::file_size(file);
  const auto modified = fs::last_write_time(file);
  if (!size) return nullptr;
  std::ifstream input(file, std::ios::binary);
  std::array<char, 16384> bytes;
  const auto length = std::min<std::uintmax_t>(size, bytes.size());
  const auto last = size - length;
  auto digest = tuning_cache::hash({});
  for (auto offset : {std::uintmax_t{0}, last / 2, last}) {
    if (!input.seekg(static_cast<std::streamoff>(offset)).read(bytes.data(), static_cast<std::streamsize>(length)))
      return nullptr;
    digest = tuning_cache::hash({bytes.data(), static_cast<std::size_t>(length)}, digest);
    if (!last) break;
  }
  if (size != fs::file_size(file) || modified != fs::last_write_time(file)) return nullptr;
  const auto utf8 = file.generic_u8string();
  return Json{{"path", std::string(utf8.begin(), utf8.end())}, {"bytes", size},
              {"mtime", modified.time_since_epoch().count()}, {"sample", digest}};
} catch (...) { return nullptr; }

inline std::optional<Json> read_tuning_cache(const std::filesystem::path &dir, const Json &key) noexcept try {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto file = tuning_cache::file(dir, key);
  if (!std::filesystem::is_regular_file(file)) return std::nullopt;
  const auto size = std::filesystem::file_size(file);
  if (!size || size > tuning_cache::max_bytes) return std::nullopt;
  std::ifstream input(file, std::ios::binary);
  std::string bytes(static_cast<std::size_t>(size), '\0');
  if (!input.read(bytes.data(), static_cast<std::streamsize>(size)) || input.peek() != EOF)
    return std::nullopt;
  auto record = Json::parse(bytes, [](int depth, Json::parse_event_t, Json &) {
    if (depth > 32) throw std::runtime_error("Tuning cache nesting limit exceeded");
    return true;
  });
  if (record.at("version") != 1 || record.at("key").dump() != key.dump() || !record.at("value").is_object())
    return std::nullopt;
  return std::move(record.at("value"));
} catch (...) { return std::nullopt; }

// A competing server may publish first. Readers see only complete records.
inline bool write_tuning_cache(const std::filesystem::path &dir, const Json &key, const Json &value) noexcept try {
  if (dir.empty() || key.empty() || !value.is_object()) return false;
  const auto bytes = Json{{"version", 1}, {"key", key}, {"value", value}}.dump();
  if (bytes.size() > tuning_cache::max_bytes) return false;
  const auto file = tuning_cache::file(dir, key);
  auto temp = file;
  temp += "." + std::to_string(std::random_device{}()) + ".tmp";
  std::filesystem::create_directories(dir);
#ifdef _WIN32
  HANDLE out = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (out == INVALID_HANDLE_VALUE) return false;
  DWORD written = 0;
  const bool ok = WriteFile(out, bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr);
  if (CloseHandle(out) && ok && written == bytes.size() && MoveFileExW(temp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING))
    return true;
  DeleteFileW(temp.c_str());
#else
  auto *out = std::fopen(temp.c_str(), "wbx");
  if (!out) return false;
  const auto written = std::fwrite(bytes.data(), 1, bytes.size(), out);
  if (std::fclose(out) == 0 && written == bytes.size() && std::rename(temp.c_str(), file.c_str()) == 0)
    return true;
  std::remove(temp.c_str());
#endif
  return false;
} catch (...) { return false; }
} // namespace qwen35x::server
