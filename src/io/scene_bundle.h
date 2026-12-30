#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace geosun {

#ifdef GEOSUN_DELIVERY_MODE
inline constexpr const char* kBundleMaskDir = ".gs/c0";
inline constexpr const char* kBundleDepthDir = ".gs/c1";
inline constexpr const char* kBundleNormalDir = ".gs/c2";
#else
inline constexpr const char* kBundleMaskDir = "masks";
inline constexpr const char* kBundleDepthDir = "depths";
inline constexpr const char* kBundleNormalDir = "normals";
#endif
inline constexpr const char* kBundleMaskExt = ".gsmk";
inline constexpr const char* kBundleMaskFormat = "gsmk_rle_v1";

struct SceneBundle {
  static constexpr uint32_t kMagic = 0x31425347u;  // "GSB1"
  static constexpr uint32_t kVersion = 3u;

  enum Flags : uint32_t {
    kFlagHasCropbox = 1u << 0,
    kFlagHasCropboxRotation = 1u << 1,
    kFlagHasSsiDepth = 1u << 2,
    kFlagHasRayDistance = 1u << 3,
    kFlagHasNormalsCameraOpenCV = 1u << 4,
    kFlagHasMetricDepthRanges = 1u << 5,
    kFlagHasRollingShutter = 1u << 6,
    kFlagRsReadoutRows = 1u << 7,
    kFlagHasBlurWeights = 1u << 8,
    kFlagHasMasks = 1u << 9,
    kFlagHasDepths = 1u << 10,
    kFlagHasNormals = 1u << 11,
    kFlagHasSupervision = 1u << 12,
    kFlagHasSolidMaskBand = 1u << 13,
    kFlagHasInitShards = 1u << 14,
    kFlagHasPhotometricInfo = 1u << 15,
    kFlagActiveLight = 1u << 16,
  };

  struct RsCamera {
    int32_t camera_id = 0;
    double readout_s = 0.0;
  };

  struct ImageRecord {
    std::string name;
    int32_t camera_id = 0;
    uint32_t image_id = 0;
    float blur_weight = 1.0f;
    float depth_min_m = 0.0f;
    float depth_max_m = 0.0f;
    // Per-frame residual EV relative to canonical reference_ev (NaN when exposure_valid == false).
    float residual_ev = std::numeric_limits<float>::quiet_NaN();
    std::array<double, 3> rs_rotation{};
    std::array<double, 3> rs_velocity{};
    std::array<double, 3> rs_translation{};
  };

  uint32_t flags = 0;
  uint32_t registered_images = 0;
  uint32_t selected_images = 0;
  uint64_t init_point_count = 0;
  uint64_t geom_point_count = 0;
  std::array<double, 6> cropbox{};
  std::array<double, 3> cropbox_rotation{};
  std::vector<RsCamera> rs_cameras;
  std::vector<ImageRecord> images;
};

namespace detail {

inline uint64_t SceneBundleFnv1a64(const uint8_t* data, size_t size) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < size; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template <class T>
inline void AppendPodLe(std::vector<uint8_t>& buf, const T& value) {
  const size_t offset = buf.size();
  buf.resize(offset + sizeof(T));
  std::memcpy(buf.data() + offset, &value, sizeof(T));
}

template <class T>
inline bool ReadPodLe(const std::vector<uint8_t>& buf, size_t& offset, size_t limit, T& out) noexcept {
  if (offset > limit || sizeof(T) > limit - offset)
    return false;
  std::memcpy(&out, buf.data() + offset, sizeof(T));
  offset += sizeof(T);
  return true;
}

inline std::string NormalizeBundleName(std::string s) {
  std::replace(s.begin(), s.end(), '\\', '/');
  return s;
}

}  // namespace detail

inline bool TryReadSceneBundle(const std::filesystem::path& path,
                                 SceneBundle& out,
                                 std::string& out_error) {
  out = SceneBundle{};
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    out_error = "Missing dataset metadata";
    return false;
  }
  const uint64_t file_bytes = std::filesystem::file_size(path, ec);
  if (ec || file_bytes < 124 || file_bytes > (256ULL << 20)) {
    out_error = "Invalid dataset metadata size";
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    out_error = "Cannot open dataset metadata";
    return false;
  }
  std::vector<uint8_t> buf(static_cast<size_t>(file_bytes));
  if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
    out_error = "Truncated dataset metadata";
    return false;
  }

  const size_t payload_size = buf.size() - sizeof(uint64_t);
  uint64_t stored_hash = 0;
  std::memcpy(&stored_hash, buf.data() + payload_size, sizeof(uint64_t));
  if (detail::SceneBundleFnv1a64(buf.data(), payload_size) != stored_hash) {
    out_error = "Dataset metadata checksum mismatch";
    return false;
  }

  size_t off = 0;
  uint32_t magic = 0;
  uint32_t version = 0;
  uint32_t rs_camera_count = 0;
  uint32_t image_count = 0;
  if (!detail::ReadPodLe(buf, off, payload_size, magic) || magic != SceneBundle::kMagic ||
      !detail::ReadPodLe(buf, off, payload_size, version) || version != SceneBundle::kVersion ||
      !detail::ReadPodLe(buf, off, payload_size, out.flags) ||
      !detail::ReadPodLe(buf, off, payload_size, out.registered_images) ||
      !detail::ReadPodLe(buf, off, payload_size, out.selected_images) ||
      !detail::ReadPodLe(buf, off, payload_size, out.init_point_count) ||
      !detail::ReadPodLe(buf, off, payload_size, out.geom_point_count)) {
    out_error = "Corrupt dataset metadata header";
    return false;
  }
  for (double& v : out.cropbox) {
    if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
      out_error = "Invalid dataset metadata bounds";
      return false;
    }
  }
  for (double& v : out.cropbox_rotation) {
    if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
      out_error = "Invalid dataset metadata rotation";
      return false;
    }
  }
  if (!detail::ReadPodLe(buf, off, payload_size, rs_camera_count) ||
      !detail::ReadPodLe(buf, off, payload_size, image_count) ||
      rs_camera_count > 1024u || image_count > 1000000u) {
    out_error = "Invalid dataset metadata counts";
    return false;
  }
  if (static_cast<uint64_t>(rs_camera_count) * 12ULL > static_cast<uint64_t>(payload_size - off)) {
    out_error = "Invalid dataset metadata camera table size";
    return false;
  }

  out.rs_cameras.resize(rs_camera_count);
  for (uint32_t i = 0; i < rs_camera_count; ++i) {
    if (!detail::ReadPodLe(buf, off, payload_size, out.rs_cameras[i].camera_id) ||
        !detail::ReadPodLe(buf, off, payload_size, out.rs_cameras[i].readout_s) ||
        !std::isfinite(out.rs_cameras[i].readout_s)) {
      out_error = "Invalid dataset metadata camera table";
      return false;
    }
  }

  if (static_cast<uint64_t>(image_count) * 99ULL > static_cast<uint64_t>(payload_size - off)) {
    out_error = "Invalid dataset metadata image table size";
    return false;
  }
  out.images.resize(image_count);
  for (uint32_t i = 0; i < image_count; ++i) {
    uint16_t name_len = 0;
    if (!detail::ReadPodLe(buf, off, payload_size, name_len) || name_len == 0 || name_len > 4096u ||
        name_len > payload_size - off) {
      out_error = "Invalid dataset metadata image entry";
      return false;
    }
    auto& rec = out.images[i];
    rec.name.assign(reinterpret_cast<const char*>(buf.data() + off), name_len);
    off += name_len;
    if (!detail::ReadPodLe(buf, off, payload_size, rec.camera_id) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.image_id) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.blur_weight) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.depth_min_m) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.depth_max_m) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.residual_ev) ||
        !std::isfinite(rec.blur_weight) || !std::isfinite(rec.depth_min_m) ||
        !std::isfinite(rec.depth_max_m) || std::isinf(rec.residual_ev)) {
      out_error = "Invalid dataset metadata image scalars";
      return false;
    }
    for (double& v : rec.rs_rotation) {
      if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    for (double& v : rec.rs_velocity) {
      if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    for (double& v : rec.rs_translation) {
      if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
  }

  if (off != payload_size) {
    out_error = "Dataset metadata size mismatch";
    return false;
  }
  return true;
}

inline SceneBundle ReadSceneBundle(const std::filesystem::path& path) {
  SceneBundle bundle;
  std::string err;
  if (!TryReadSceneBundle(path, bundle, err))
    throw std::runtime_error(err);
  return bundle;
}

inline void WriteSceneBundle(const std::filesystem::path& path, const SceneBundle& bundle) {
  if (bundle.rs_cameras.size() > 1024u || bundle.images.size() > 1000000u)
    throw std::runtime_error("Dataset metadata exceeds limits");
  std::vector<uint8_t> buf;
  buf.reserve(128 + bundle.rs_cameras.size() * 12 + bundle.images.size() * 128);

  const uint32_t magic = SceneBundle::kMagic;
  const uint32_t version = SceneBundle::kVersion;
  const uint32_t rs_count = static_cast<uint32_t>(bundle.rs_cameras.size());
  const uint32_t img_count = static_cast<uint32_t>(bundle.images.size());
  detail::AppendPodLe(buf, magic);
  detail::AppendPodLe(buf, version);
  detail::AppendPodLe(buf, bundle.flags);
  detail::AppendPodLe(buf, bundle.registered_images);
  detail::AppendPodLe(buf, bundle.selected_images);
  detail::AppendPodLe(buf, bundle.init_point_count);
  detail::AppendPodLe(buf, bundle.geom_point_count);
  for (double v : bundle.cropbox)
    detail::AppendPodLe(buf, v);
  for (double v : bundle.cropbox_rotation)
    detail::AppendPodLe(buf, v);
  detail::AppendPodLe(buf, rs_count);
  detail::AppendPodLe(buf, img_count);

  for (const auto& cam : bundle.rs_cameras) {
    detail::AppendPodLe(buf, cam.camera_id);
    detail::AppendPodLe(buf, cam.readout_s);
  }

  for (const auto& rec : bundle.images) {
    const std::string name = detail::NormalizeBundleName(rec.name);
    if (name.empty() || name.size() > 4096u)
      throw std::runtime_error("Invalid image name for dataset metadata");
    const uint16_t name_len = static_cast<uint16_t>(name.size());
    detail::AppendPodLe(buf, name_len);
    const size_t off = buf.size();
    buf.resize(off + name_len);
    std::memcpy(buf.data() + off, name.data(), name_len);
    if (std::isinf(rec.residual_ev))
      throw std::runtime_error("Invalid dataset metadata residual_ev");
    detail::AppendPodLe(buf, rec.camera_id);
    detail::AppendPodLe(buf, rec.image_id);
    detail::AppendPodLe(buf, rec.blur_weight);
    detail::AppendPodLe(buf, rec.depth_min_m);
    detail::AppendPodLe(buf, rec.depth_max_m);
    detail::AppendPodLe(buf, rec.residual_ev);
    for (double v : rec.rs_rotation)
      detail::AppendPodLe(buf, v);
    for (double v : rec.rs_velocity)
      detail::AppendPodLe(buf, v);
    for (double v : rec.rs_translation)
      detail::AppendPodLe(buf, v);
  }

  const uint64_t hash = detail::SceneBundleFnv1a64(buf.data(), buf.size());
  detail::AppendPodLe(buf, hash);

  if (const auto parent = path.parent_path(); !parent.empty())
    std::filesystem::create_directories(parent);
  std::filesystem::path tmp = path;
  tmp += ".writing";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("Cannot create dataset metadata");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out)
      throw std::runtime_error("Failed writing dataset metadata");
  }
#ifdef _WIN32
  bool moved = false;
  for (int attempt = 0; attempt < 50; ++attempt) {
    if (MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
      moved = true;
      break;
    }
    const DWORD err = GetLastError();
    if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION &&
        err != ERROR_LOCK_VIOLATION) {
      break;
    }
    Sleep(100);
  }
  if (!moved)
    throw std::runtime_error("Cannot finalize dataset metadata");
#else
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(path, ec);
    std::filesystem::rename(tmp, path, ec);
    if (ec)
      throw std::runtime_error("Cannot finalize dataset metadata");
  }
#endif
}

}  // namespace geosun
