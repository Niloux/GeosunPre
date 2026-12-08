#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun {

struct SceneBundle {
  static constexpr uint32_t kMagic = 0x31425347u;  // "GSB1"
  static constexpr uint32_t kVersion = 1u;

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
    std::array<double, 3> rs_rotation{};
    std::array<double, 3> rs_velocity{};
    std::array<double, 3> rs_translation{};
  };

  uint32_t flags = 0;
  uint32_t recommended_iterations = 0;
  uint32_t recommended_max_cap = 0;
  uint32_t registered_images = 0;
  uint32_t selected_images = 0;
  uint64_t init_point_count = 0;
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
inline bool ReadPodLe(const std::vector<uint8_t>& buf, size_t& offset, T& out) noexcept {
  if (offset + sizeof(T) > buf.size())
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
  if (ec || file_bytes < 132 || file_bytes > (256ULL << 20)) {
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
  if (!detail::ReadPodLe(buf, off, magic) || magic != SceneBundle::kMagic ||
      !detail::ReadPodLe(buf, off, version) || version != SceneBundle::kVersion ||
      !detail::ReadPodLe(buf, off, out.flags) ||
      !detail::ReadPodLe(buf, off, out.recommended_iterations) ||
      !detail::ReadPodLe(buf, off, out.recommended_max_cap) ||
      !detail::ReadPodLe(buf, off, out.registered_images) ||
      !detail::ReadPodLe(buf, off, out.selected_images) ||
      !detail::ReadPodLe(buf, off, out.init_point_count)) {
    out_error = "Corrupt dataset metadata header";
    return false;
  }
  for (double& v : out.cropbox) {
    if (!detail::ReadPodLe(buf, off, v) || !std::isfinite(v)) {
      out_error = "Invalid dataset metadata bounds";
      return false;
    }
  }
  for (double& v : out.cropbox_rotation) {
    if (!detail::ReadPodLe(buf, off, v) || !std::isfinite(v)) {
      out_error = "Invalid dataset metadata rotation";
      return false;
    }
  }
  if (!detail::ReadPodLe(buf, off, rs_camera_count) ||
      !detail::ReadPodLe(buf, off, image_count) ||
      rs_camera_count > 1024u || image_count > 1000000u) {
    out_error = "Invalid dataset metadata counts";
    return false;
  }

  out.rs_cameras.resize(rs_camera_count);
  for (uint32_t i = 0; i < rs_camera_count; ++i) {
    if (!detail::ReadPodLe(buf, off, out.rs_cameras[i].camera_id) ||
        !detail::ReadPodLe(buf, off, out.rs_cameras[i].readout_s) ||
        !std::isfinite(out.rs_cameras[i].readout_s)) {
      out_error = "Invalid dataset metadata camera table";
      return false;
    }
  }

  out.images.resize(image_count);
  for (uint32_t i = 0; i < image_count; ++i) {
    uint16_t name_len = 0;
    if (!detail::ReadPodLe(buf, off, name_len) || name_len == 0 || name_len > 4096u ||
        off + name_len > payload_size) {
      out_error = "Invalid dataset metadata image entry";
      return false;
    }
    auto& rec = out.images[i];
    rec.name.assign(reinterpret_cast<const char*>(buf.data() + off), name_len);
    off += name_len;
    if (!detail::ReadPodLe(buf, off, rec.camera_id) ||
        !detail::ReadPodLe(buf, off, rec.image_id) ||
        !detail::ReadPodLe(buf, off, rec.blur_weight) ||
        !detail::ReadPodLe(buf, off, rec.depth_min_m) ||
        !detail::ReadPodLe(buf, off, rec.depth_max_m) ||
        !std::isfinite(rec.blur_weight) || !std::isfinite(rec.depth_min_m) ||
        !std::isfinite(rec.depth_max_m)) {
      out_error = "Invalid dataset metadata image scalars";
      return false;
    }
    for (double& v : rec.rs_rotation) {
      if (!detail::ReadPodLe(buf, off, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    for (double& v : rec.rs_velocity) {
      if (!detail::ReadPodLe(buf, off, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    for (double& v : rec.rs_translation) {
      if (!detail::ReadPodLe(buf, off, v) || !std::isfinite(v)) {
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
  detail::AppendPodLe(buf, bundle.recommended_iterations);
  detail::AppendPodLe(buf, bundle.recommended_max_cap);
  detail::AppendPodLe(buf, bundle.registered_images);
  detail::AppendPodLe(buf, bundle.selected_images);
  detail::AppendPodLe(buf, bundle.init_point_count);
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
    detail::AppendPodLe(buf, rec.camera_id);
    detail::AppendPodLe(buf, rec.image_id);
    detail::AppendPodLe(buf, rec.blur_weight);
    detail::AppendPodLe(buf, rec.depth_min_m);
    detail::AppendPodLe(buf, rec.depth_max_m);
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
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(path, ec);
    std::filesystem::rename(tmp, path, ec);
    if (ec)
      throw std::runtime_error("Cannot finalize dataset metadata");
  }
}

}  // namespace geosun
