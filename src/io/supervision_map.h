#pragma once

#include "core/image.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace geosun {

inline constexpr const char* kSupervisionDepthExt = ".gsd";
inline constexpr const char* kSupervisionNormalExt = ".gsn";

inline constexpr std::array<uint8_t, 8> kSupervisionMapMagic{
    'G', 'S', 'S', 'U', 'P', '0', '1', '\0'};
inline constexpr size_t kSupervisionMapHeaderBytes = 32;

inline constexpr uint8_t kNormalOct16MaxValid = 254u;
inline constexpr uint8_t kNormalOct16Invalid = 255u;

enum class SupervisionMapFormat : uint8_t {
  DepthU16 = 1,
  NormalOct16 = 2,
};

struct SupervisionMapHeader {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t valid_pixels = 0;
  uint32_t uncompressed_bytes = 0;
  uint32_t payload_bytes = 0;
  SupervisionMapFormat format = SupervisionMapFormat::DepthU16;
};

// Full-sphere octahedron normal quantization for OpenCV camera space (+Z forward).
// Front-facing normals have nz <= 0 (~95%+ of pixels), so negating z places the entire
// front hemisphere continuously inside the central diamond |x| + |y| <= 1 with (0, 0, -1)
// at exact center (127, 127), avoiding 4-corner fold jumps on front-facing surfaces.
// Valid codes live in [0, 254] x [0, 254]; (255, 255) is the "no normal" sentinel.
inline void EncodeNormalOct16(float nx, float ny, float nz, uint8_t& out_u,
                              uint8_t& out_v) noexcept {
  const float fz = -nz;
  const float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(fz);
  if (!std::isfinite(l1) || !(l1 > 0.0f)) {
    out_u = kNormalOct16Invalid;
    out_v = kNormalOct16Invalid;
    return;
  }
  float x = nx / l1;
  float y = ny / l1;
  if (fz < 0.0f) {
    const float sx = (x >= 0.0f) ? 1.0f : -1.0f;
    const float sy = (y >= 0.0f) ? 1.0f : -1.0f;
    const float tx = (1.0f - std::fabs(y)) * sx;
    const float ty = (1.0f - std::fabs(x)) * sy;
    x = tx;
    y = ty;
  }
  const int iu = static_cast<int>(std::floor((x + 1.0f) * 127.0f + 0.5f));
  const int iv = static_cast<int>(std::floor((y + 1.0f) * 127.0f + 0.5f));
  out_u = static_cast<uint8_t>(std::clamp(iu, 0, int(kNormalOct16MaxValid)));
  out_v = static_cast<uint8_t>(std::clamp(iv, 0, int(kNormalOct16MaxValid)));
}

inline void DecodeNormalOct16(uint8_t u8, uint8_t v8, float& nx, float& ny, float& nz) noexcept {
  if (u8 > kNormalOct16MaxValid || v8 > kNormalOct16MaxValid) {
    nx = 0.0f;
    ny = 0.0f;
    nz = 0.0f;
    return;
  }
  float x = static_cast<float>(u8) * (1.0f / 127.0f) - 1.0f;
  float y = static_cast<float>(v8) * (1.0f / 127.0f) - 1.0f;
  const float fz = 1.0f - std::fabs(x) - std::fabs(y);
  if (fz < 0.0f) {
    const float sx = (x >= 0.0f) ? 1.0f : -1.0f;
    const float sy = (y >= 0.0f) ? 1.0f : -1.0f;
    const float tx = (1.0f - std::fabs(y)) * sx;
    const float ty = (1.0f - std::fabs(x)) * sy;
    x = tx;
    y = ty;
  }
  const float inv = 1.0f / std::sqrt(x * x + y * y + fz * fz);
  nx = x * inv;
  ny = y * inv;
  nz = -fz * inv;
}

std::vector<uint8_t> EncodeSupervisionDepthGsd(ImageView depth_u16, int zstd_level = 1);
std::vector<uint8_t> EncodeSupervisionNormalGsn(ImageView normal_oct16, int zstd_level = 1);

SupervisionMapHeader ParseSupervisionMapHeader(const uint8_t* data, size_t size);
SupervisionMapHeader ProbeSupervisionMap(const std::filesystem::path& path);

Image DecodeSupervisionDepthGsd(const uint8_t* data, size_t size,
                                SupervisionMapHeader* out_header = nullptr);
Image DecodeSupervisionNormalGsn(const uint8_t* data, size_t size,
                                 SupervisionMapHeader* out_header = nullptr);

void WriteSupervisionDepthGsd(const std::filesystem::path& path, ImageView depth_u16,
                              int zstd_level = 1);
void WriteSupervisionNormalGsn(const std::filesystem::path& path, ImageView normal_oct16,
                               int zstd_level = 1);

Image ReadSupervisionDepthGsd(const std::filesystem::path& path,
                              SupervisionMapHeader* out_header = nullptr);
Image ReadSupervisionNormalGsn(const std::filesystem::path& path,
                               SupervisionMapHeader* out_header = nullptr);

}  // namespace geosun
