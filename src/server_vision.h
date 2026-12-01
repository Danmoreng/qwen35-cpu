#pragma once

#include "runtime/qev_vision_sidecar.h"
#include "systemone_vision.h"
#include <list>

namespace qwen35x::server {

struct VisionOptions {
  std::filesystem::path sidecar;
  int threads = 4;
  QevVisionWeights weights = QevVisionWeights::expand_q8_to_f16;
};

struct VisionUploadTooLarge : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct VisionRequest {
  std::vector<unsigned char> bytes;
  std::string digest;
  std::shared_ptr<const QevImageEmbeddings> image;
  std::size_t offset = 0;
  bool cached = false;
  int error_status = 0;
  std::string error;
};

inline constexpr std::size_t vision_upload_bytes = 3 * 1024 * 1024;
inline constexpr std::size_t vision_request_slots = 8;

inline std::vector<unsigned char> parse_image_data_url(std::string_view url) {
  constexpr std::string_view png = "data:image/png;base64,";
  constexpr std::string_view jpeg = "data:image/jpeg;base64,";
  const bool is_png = url.starts_with(png);
  systemone::require(is_png || url.starts_with(jpeg), "Expected a PNG or JPEG base64 data URL");
  url.remove_prefix(is_png ? png.size() : jpeg.size());
  if (url.size() > 4 * (vision_upload_bytes / 3))
    throw VisionUploadTooLarge("Image exceeds 3 MiB");
  systemone::require(!url.empty() && url.size() % 4 == 0, "Invalid image base64 length");
  constexpr auto digits = [] {
    std::array<int, 256> table;
    table.fill(-1);
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) table[static_cast<unsigned char>(alphabet[i])] = int(i);
    return table;
  }();
  std::vector<unsigned char> bytes;
  bytes.reserve(url.size() / 4 * 3);
  for (std::size_t i = 0; i < url.size(); i += 4) {
    const int a = digits[static_cast<unsigned char>(url[i])], b = digits[static_cast<unsigned char>(url[i + 1])];
    const int c = digits[static_cast<unsigned char>(url[i + 2])], d = digits[static_cast<unsigned char>(url[i + 3])];
    constexpr const char *invalid = "Invalid image base64 data";
    if (a < 0 || b < 0) throw std::invalid_argument(invalid);
    bytes.push_back(static_cast<unsigned char>((a << 2) | (b >> 4)));
    if (c >= 0 && d >= 0) {
      bytes.push_back(static_cast<unsigned char>((b << 4) | (c >> 2)));
      bytes.push_back(static_cast<unsigned char>((c << 6) | d));
      continue;
    }
    if (i + 4 != url.size() || url[i + 3] != '=') throw std::invalid_argument(invalid);
    if (c >= 0 && (c & 3) == 0) bytes.push_back(static_cast<unsigned char>((b << 4) | (c >> 2)));
    else if (url[i + 2] != '=' || (b & 15) != 0) throw std::invalid_argument(invalid);
  }
  constexpr std::array<unsigned char, 8> png_magic{137, 80, 78, 71, 13, 10, 26, 10};
  constexpr std::array<unsigned char, 3> jpeg_magic{255, 216, 255};
  const auto magic = is_png ? std::span<const unsigned char>(png_magic) : std::span<const unsigned char>(jpeg_magic);
  systemone::require(bytes.size() >= magic.size() &&
                     std::equal(magic.begin(), magic.end(), bytes.begin()), "Expected image bytes matching the data URL");
  return bytes;
}

class VisionCache {
public:
  void encode(VisionRequest &request, QevVisionSidecar &encoder) {
    auto bytes = std::move(request.bytes);
    auto digest = qev_image_digest(bytes);
    request.digest = digest;
    const auto hit = std::find_if(entries_.begin(), entries_.end(), [&](const Entry &entry) {
      return entry.digest == digest;
    });
    if (hit != entries_.end()) {
      request.image = hit->image;
      request.cached = true;
      entries_.splice(entries_.begin(), entries_, hit);
      return;
    }
    request.image = std::make_shared<QevImageEmbeddings>(encoder.encode(bytes));
    entries_.push_front({std::move(digest), request.image});
    if (entries_.size() > 32) entries_.pop_back();
  }

private:
  struct Entry {
    std::string digest;
    std::shared_ptr<const QevImageEmbeddings> image;
  };
  // The encoder and its preprocessing options are fixed for the cache lifetime.
  std::list<Entry> entries_;
};

} // namespace qwen35x::server
