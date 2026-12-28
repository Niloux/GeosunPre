#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "io/scene_bundle.h"

namespace geosun {

inline constexpr size_t kInitShardRecordBytes = 15u;

struct InitShardTileMeta {
  int32_t gx = 0;
  int32_t gy = 0;
  float z_min = 0.0f;
  float z_max = 0.0f;
  uint64_t point_count = 0;
};

struct InitShardIndex {
  static constexpr std::array<char, 8> kMagic = {'G', 'S', 'I', 'S', '0', '0', '0', '1'};
  static constexpr uint32_t kVersion = 1u;

  enum Flags : uint32_t {
    kFlagDiffuseRecolored = 1u << 0,
  };

  double tile_size_m = 50.0;
  std::array<double, 3> world_min{0.0, 0.0, 0.0};
  std::array<double, 3> world_max{0.0, 0.0, 0.0};
  uint64_t total_points = 0;
  uint32_t flags = 0;
  std::vector<InitShardTileMeta> tiles;
};

inline std::string InitShardTileFilename(int32_t gx, int32_t gy) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "t_%+05d_%+05d.bin", gx, gy);
  return std::string(buf);
}

inline void WriteInitShardIndex(const std::filesystem::path& index_path,
                                const InitShardIndex& idx) {
  if (!std::isfinite(idx.tile_size_m) || idx.tile_size_m <= 0.0)
    throw std::invalid_argument("InitShardIndex tile_size_m must be finite and positive");
  if (idx.tiles.size() > 1000000u)
    throw std::invalid_argument("InitShardIndex tile count exceeds limit");

  std::vector<uint8_t> buf;
  buf.reserve(84u + idx.tiles.size() * 24u + 8u);
  buf.insert(buf.end(), InitShardIndex::kMagic.begin(), InitShardIndex::kMagic.end());
  detail::AppendPodLe(buf, InitShardIndex::kVersion);
  detail::AppendPodLe(buf, idx.flags);
  detail::AppendPodLe(buf, idx.tile_size_m);
  for (double v : idx.world_min)
    detail::AppendPodLe(buf, v);
  for (double v : idx.world_max)
    detail::AppendPodLe(buf, v);
  detail::AppendPodLe(buf, idx.total_points);
  const uint32_t tile_count = static_cast<uint32_t>(idx.tiles.size());
  detail::AppendPodLe(buf, tile_count);
  std::unordered_set<uint64_t> seen_tiles;
  seen_tiles.reserve(idx.tiles.size());
  uint64_t sum_points = 0;
  for (const auto& t : idx.tiles) {
    if (!std::isfinite(t.z_min) || !std::isfinite(t.z_max) || t.z_min > t.z_max ||
        t.point_count == 0)
      throw std::invalid_argument("InitShardIndex tile metadata invalid");
    if (t.point_count > std::numeric_limits<uint64_t>::max() / kInitShardRecordBytes ||
        t.point_count > std::numeric_limits<uint64_t>::max() - sum_points)
      throw std::invalid_argument("InitShardIndex point_count overflow");
    const uint64_t tile_key =
        (static_cast<uint64_t>(static_cast<uint32_t>(t.gx)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(t.gy));
    if (!seen_tiles.insert(tile_key).second)
      throw std::invalid_argument("InitShardIndex contains duplicate tile coordinates");
    sum_points += t.point_count;
    detail::AppendPodLe(buf, t.gx);
    detail::AppendPodLe(buf, t.gy);
    detail::AppendPodLe(buf, t.z_min);
    detail::AppendPodLe(buf, t.z_max);
    detail::AppendPodLe(buf, t.point_count);
  }
  if (sum_points != idx.total_points)
    throw std::invalid_argument("InitShardIndex total_points mismatch");
  const uint64_t hash = detail::SceneBundleFnv1a64(buf.data(), buf.size());
  detail::AppendPodLe(buf, hash);

  if (const auto parent = index_path.parent_path(); !parent.empty())
    std::filesystem::create_directories(parent);
  std::filesystem::path tmp = index_path;
  tmp += ".writing";
  struct TmpFileCleanup {
    std::filesystem::path path;
    bool active = true;
    ~TmpFileCleanup() {
      if (active) {
        std::error_code rm_ec;
        std::filesystem::remove(path, rm_ec);
      }
    }
  } tmp_cleanup{tmp, true};
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("Cannot create init shards index");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out)
      throw std::runtime_error("Failed writing init shards index");
  }
#ifdef _WIN32
  bool moved = false;
  for (int attempt = 0; attempt < 50; ++attempt) {
    if (MoveFileExW(tmp.c_str(), index_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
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
    throw std::runtime_error("Cannot finalize init shards index");
  tmp_cleanup.active = false;
#else
  std::error_code ec;
  std::filesystem::rename(tmp, index_path, ec);
  if (ec) {
    std::filesystem::remove(index_path, ec);
    ec.clear();
    std::filesystem::rename(tmp, index_path, ec);
    if (ec)
      throw std::runtime_error("Cannot finalize init shards index");
  }
  tmp_cleanup.active = false;
#endif
}

inline bool TryReadInitShardIndex(const std::filesystem::path& index_path, InitShardIndex& out,
                                  std::string& out_error) {
  out = InitShardIndex{};
  std::ifstream in(index_path, std::ios::binary | std::ios::ate);
  if (!in) {
    out_error = "Cannot open init shards index";
    return false;
  }
  const std::streamoff sz = in.tellg();
  if (sz < 92 || sz > 64 * 1024 * 1024) {
    out_error = "Invalid init shards index size";
    return false;
  }
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
    out_error = "Failed reading init shards index";
    return false;
  }
  const size_t payload_end = buf.size() - sizeof(uint64_t);
  uint64_t stored_hash = 0;
  std::memcpy(&stored_hash, buf.data() + payload_end, sizeof(uint64_t));
  if (stored_hash != detail::SceneBundleFnv1a64(buf.data(), payload_end)) {
    out_error = "Init shards index checksum mismatch";
    return false;
  }
  if (std::memcmp(buf.data(), InitShardIndex::kMagic.data(), InitShardIndex::kMagic.size()) != 0) {
    out_error = "Invalid init shards index magic";
    return false;
  }
  size_t off = InitShardIndex::kMagic.size();
  uint32_t version = 0;
  uint32_t tile_count = 0;
  if (!detail::ReadPodLe(buf, off, payload_end, version) || version != InitShardIndex::kVersion) {
    out_error = "Unsupported init shards index version";
    return false;
  }
  if (!detail::ReadPodLe(buf, off, payload_end, out.flags) ||
      !detail::ReadPodLe(buf, off, payload_end, out.tile_size_m)) {
    out_error = "Truncated init shards index header";
    return false;
  }
  for (double& v : out.world_min) {
    if (!detail::ReadPodLe(buf, off, payload_end, v) || !std::isfinite(v)) {
      out_error = "Invalid init shards world_min";
      return false;
    }
  }
  for (double& v : out.world_max) {
    if (!detail::ReadPodLe(buf, off, payload_end, v) || !std::isfinite(v)) {
      out_error = "Invalid init shards world_max";
      return false;
    }
  }
  if (!detail::ReadPodLe(buf, off, payload_end, out.total_points) ||
      !detail::ReadPodLe(buf, off, payload_end, tile_count)) {
    out_error = "Truncated init shards counts";
    return false;
  }
  if (!std::isfinite(out.tile_size_m) || out.tile_size_m <= 0.0 || tile_count > 1000000u) {
    out_error = "Invalid init shards header bounds";
    return false;
  }
  for (size_t axis = 0; axis < 3u; ++axis) {
    if (out.world_min[axis] > out.world_max[axis]) {
      out_error = "Invalid init shards world bounds ordering";
      return false;
    }
  }
  if (static_cast<uint64_t>(tile_count) * 24ULL != static_cast<uint64_t>(payload_end - off)) {
    out_error = "Init shards index payload size mismatch";
    return false;
  }
  out.tiles.resize(tile_count);
  std::unordered_set<uint64_t> seen_tiles;
  seen_tiles.reserve(tile_count);
  uint64_t sum_points = 0;
  for (uint32_t i = 0; i < tile_count; ++i) {
    auto& t = out.tiles[i];
    if (!detail::ReadPodLe(buf, off, payload_end, t.gx) ||
        !detail::ReadPodLe(buf, off, payload_end, t.gy) ||
        !detail::ReadPodLe(buf, off, payload_end, t.z_min) ||
        !detail::ReadPodLe(buf, off, payload_end, t.z_max) ||
        !detail::ReadPodLe(buf, off, payload_end, t.point_count)) {
      out_error = "Truncated init shards tile record";
      return false;
    }
    if (!std::isfinite(t.z_min) || !std::isfinite(t.z_max) || t.z_min > t.z_max ||
        t.point_count == 0) {
      out_error = "Invalid init shards tile metadata";
      return false;
    }
    if (t.point_count > std::numeric_limits<uint64_t>::max() / kInitShardRecordBytes) {
      out_error = "Init shards tile point count exceeds byte size bounds";
      return false;
    }
    if (t.point_count > std::numeric_limits<uint64_t>::max() - sum_points) {
      out_error = "Init shards total point count overflow";
      return false;
    }
    const uint64_t tile_key =
        (static_cast<uint64_t>(static_cast<uint32_t>(t.gx)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(t.gy));
    if (!seen_tiles.insert(tile_key).second) {
      out_error = "Duplicate tile coordinates in init shards index";
      return false;
    }
    sum_points += t.point_count;
  }
  if (off != payload_end || sum_points != out.total_points) {
    out_error = "Init shards index payload size or point sum mismatch";
    return false;
  }
  return true;
}

inline InitShardIndex VerifyInitShards(const std::filesystem::path& shards_dir) {
  InitShardIndex idx;
  std::string err;
  if (!TryReadInitShardIndex(shards_dir / "index.bin", idx, err))
    throw std::runtime_error(err);
  if (idx.tiles.empty() || idx.total_points == 0)
    throw std::runtime_error("Init shards index contains no tiles");
  std::vector<uint8_t> buf(65536u * kInitShardRecordBytes);
  for (const auto& t : idx.tiles) {
    const auto tile_path = shards_dir / InitShardTileFilename(t.gx, t.gy);
    if (!std::filesystem::is_regular_file(tile_path))
      throw std::runtime_error("Missing init shard tile: " + tile_path.u8string());
    if (t.point_count > std::numeric_limits<uint64_t>::max() / kInitShardRecordBytes)
      throw std::runtime_error("Init shard tile point count overflow: " + tile_path.u8string());
    const uint64_t expected_bytes = t.point_count * kInitShardRecordBytes;
    if (std::filesystem::file_size(tile_path) != expected_bytes)
      throw std::runtime_error("Init shard tile size mismatch: " + tile_path.u8string());
    std::ifstream in(tile_path, std::ios::binary);
    uint64_t remaining = t.point_count;
    while (remaining > 0) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(remaining, 65536u));
      if (!in.read(reinterpret_cast<char*>(buf.data()),
                   static_cast<std::streamsize>(n * kInitShardRecordBytes)))
        throw std::runtime_error("Truncated init shard tile: " + tile_path.u8string());
      for (size_t i = 0; i < n; ++i) {
        float xyz[3];
        std::memcpy(xyz, buf.data() + i * kInitShardRecordBytes, sizeof(xyz));
        if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
          throw std::runtime_error("Nonfinite coordinates in init shard tile");
      }
      remaining -= n;
    }
  }
  return idx;
}

}  // namespace geosun
