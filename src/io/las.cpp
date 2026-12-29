#include "io/las.h"
#include "core/hardware_profile.h"
#include "io/cache.h"
#include "io/init_shards.h"
#include "geometry/model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace geosun {
bool KeepLasPoint(const LasPoint& p) {
  return !(p.classification & 128) && (p.classification & 31) != 7;
}
Eigen::Vector3d LasCoordinates(const LasHeader& h, const LasPoint& p) {
  Eigen::Vector3d point =
      Eigen::Vector3d(p.raw[0], p.raw[1], p.raw[2]).cwiseProduct(h.scale) + h.origin;
  if (h.converted)
    point = h.frame.Apply(point);
  if (!point.allFinite())
    throw std::runtime_error("Nonfinite LAS coordinates");
  return point;
}
namespace {
template <typename T>
T Read(const uint8_t* data, size_t offset) {
  T value;
  std::memcpy(&value, data + offset, sizeof(T));
  return value;
}
struct Aggregate {
  uint64_t key, count;
  int64_t xyz[3];
  uint64_t rgb[3];
  uint16_t min_lum, max_lum, corridor, pad1;
};
static_assert(sizeof(Aggregate) == 72);
struct ScoredVertex {
  uint8_t vertex[27];
  uint8_t level;
  uint16_t score_q;
  uint16_t flags_raw_count;  // bit 0: is_corridor; bits 1..15: saturated raw voxel point count
};
static_assert(sizeof(ScoredVertex) == 32);

struct StrayCellEntry {
  int32_t cx, cy, cz;
  uint32_t count;  // 0 = empty slot
};

class StrayCellGrid {
 public:
  explicit StrayCellGrid(size_t initial_pow2 = 1024) {
    size_t cap = 1024;
    while (cap < initial_pow2)
      cap <<= 1;
    table_.assign(cap, StrayCellEntry{0, 0, 0, 0});
    mask_ = cap - 1;
  }

  void Increment(int32_t cx, int32_t cy, int32_t cz) {
    if ((used_ + 1) * 2 >= table_.size())
      Rehash(table_.size() * 2);
    size_t slot = Hash(cx, cy, cz) & mask_;
    for (;;) {
      auto& e = table_[slot];
      if (e.count == 0) {
        e = StrayCellEntry{cx, cy, cz, 1u};
        ++used_;
        return;
      }
      if (e.cx == cx && e.cy == cy && e.cz == cz) {
        ++e.count;
        return;
      }
      slot = (slot + 1) & mask_;
    }
  }

  uint32_t Count(int32_t cx, int32_t cy, int32_t cz) const {
    size_t slot = Hash(cx, cy, cz) & mask_;
    for (;;) {
      const auto& e = table_[slot];
      if (e.count == 0)
        return 0u;
      if (e.cx == cx && e.cy == cy && e.cz == cz)
        return e.count;
      slot = (slot + 1) & mask_;
    }
  }

 private:
  static uint64_t Hash(int32_t cx, int32_t cy, int32_t cz) {
    uint64_t h = uint64_t(uint32_t(cx)) * 0x9E3779B185EBCA87ULL;
    h ^= uint64_t(uint32_t(cy)) * 0xC2B2AE3D27D4EB4FULL;
    h ^= uint64_t(uint32_t(cz)) * 0x165667B19E3779F9ULL;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h;
  }

  void Rehash(size_t new_cap) {
    std::vector<StrayCellEntry> next(new_cap, StrayCellEntry{0, 0, 0, 0});
    const size_t next_mask = new_cap - 1;
    for (const auto& e : table_) {
      if (e.count == 0)
        continue;
      size_t slot = Hash(e.cx, e.cy, e.cz) & next_mask;
      while (next[slot].count != 0)
        slot = (slot + 1) & next_mask;
      next[slot] = e;
    }
    table_ = std::move(next);
    mask_ = next_mask;
  }

  std::vector<StrayCellEntry> table_;
  size_t mask_ = 0;
  size_t used_ = 0;
};

// Removes isolated floating vertices (raw_count <= 2 and < 3 other vertices in 3x3x3 cell
// neighborhood at h = max(0.25, 2.0 * cell_size)) in-place while preserving vertex order.
uint64_t CullIsolatedPlyVertices(std::vector<uint8_t>& buf, std::vector<uint8_t>& meta,
                                 double effective_near_voxel, double voxel) {
  const size_t n = meta.size();
  if (n == 0)
    return 0;
  std::array<double, 4> level_h{};
  for (int lvl = 0; lvl < 4; ++lvl) {
    const double cell = (lvl == 0) ? effective_near_voxel : voxel * double(1ULL << lvl);
    level_h[size_t(lvl)] = std::max(0.25, 2.0 * cell);
  }
  std::vector<double> active_scales;
  active_scales.reserve(4);
  std::array<int, 4> level_to_scale{-1, -1, -1, -1};
  std::array<bool, 4> level_has_candidate{};
  for (size_t i = 0; i < n; ++i) {
    if ((meta[i] & 0x08u) != 0)
      level_has_candidate[meta[i] & 0x03u] = true;
  }
  for (int lvl = 0; lvl < 4; ++lvl) {
    if (!level_has_candidate[size_t(lvl)])
      continue;
    int idx = -1;
    for (size_t s = 0; s < active_scales.size(); ++s) {
      if (std::abs(active_scales[s] - level_h[size_t(lvl)]) <= 1e-9) {
        idx = int(s);
        break;
      }
    }
    if (idx < 0) {
      idx = int(active_scales.size());
      active_scales.push_back(level_h[size_t(lvl)]);
    }
    level_to_scale[size_t(lvl)] = idx;
  }
  if (active_scales.empty())
    return 0;

  std::vector<uint8_t> keep(n, 1u);
  const uint8_t* src = buf.data();
  for (size_t s = 0; s < active_scales.size(); ++s) {
    const double inv_h = 1.0 / active_scales[s];
    StrayCellGrid grid(std::max<size_t>(1024, std::min<size_t>(n / 4, 1ULL << 20)));
    for (size_t i = 0; i < n; ++i) {
      float xyz[3];
      std::memcpy(xyz, src + i * 27ULL, sizeof(xyz));
      grid.Increment(int32_t(std::floor(double(xyz[0]) * inv_h)),
                     int32_t(std::floor(double(xyz[1]) * inv_h)),
                     int32_t(std::floor(double(xyz[2]) * inv_h)));
    }
    for (size_t i = 0; i < n; ++i) {
      if ((meta[i] & 0x08u) == 0)
        continue;
      if (level_to_scale[meta[i] & 0x03u] != int(s))
        continue;
      float xyz[3];
      std::memcpy(xyz, src + i * 27ULL, sizeof(xyz));
      const int32_t cx = int32_t(std::floor(double(xyz[0]) * inv_h));
      const int32_t cy = int32_t(std::floor(double(xyz[1]) * inv_h));
      const int32_t cz = int32_t(std::floor(double(xyz[2]) * inv_h));
      uint32_t total_in_nbhd = 0;
      for (int32_t dz = -1; dz <= 1; ++dz)
        for (int32_t dy = -1; dy <= 1; ++dy)
          for (int32_t dx = -1; dx <= 1; ++dx)
            total_in_nbhd += grid.Count(cx + dx, cy + dy, cz + dz);
      // Subtract self (1); require >= 3 other vertices in 3x3x3 neighborhood.
      if (total_in_nbhd < 4u)
        keep[i] = 0u;
    }
  }

  size_t out_n = 0;
  uint8_t* dst = buf.data();
  for (size_t i = 0; i < n; ++i) {
    if (!keep[i])
      continue;
    if (out_n != i) {
      std::memcpy(dst + out_n * 27ULL, dst + i * 27ULL, 27ULL);
      meta[out_n] = meta[i];
    }
    ++out_n;
  }
  const uint64_t culled = uint64_t(n - out_n);
  if (culled > 0) {
    buf.resize(out_n * 27ULL);
    meta.resize(out_n);
  }
  return culled;
}
void Add(Aggregate& a, const Aggregate& b) {
  a.count += b.count;
  for (int j = 0; j < 3; ++j) {
    a.xyz[j] += b.xyz[j];
    a.rgb[j] += b.rgb[j];
  }
  a.min_lum = std::min(a.min_lum, b.min_lum);
  a.max_lum = std::max(a.max_lum, b.max_lum);
  a.corridor = std::max(a.corridor, b.corridor);
}
std::vector<Aggregate> Reduce(std::vector<Aggregate> records) {
  std::sort(records.begin(), records.end(),
            [](const auto& a, const auto& b) { return a.key < b.key; });
  size_t out = 0;
  for (size_t i = 0; i < records.size(); ++i) {
    if (out && records[out - 1].key == records[i].key)
      Add(records[out - 1], records[i]);
    else
      records[out++] = records[i];
  }
  records.resize(out);
  return records;
}
constexpr unsigned kPlyBuckets = 256;
static_assert((kPlyBuckets & (kPlyBuckets - 1)) == 0, "kPlyBuckets must be power of 2");
unsigned Bucket(uint64_t key) {
  key >>= 3;
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  return unsigned(key & (kPlyBuckets - 1));
}
uint16_t ComputeImportanceScoreQ(const Aggregate& v, uint8_t level, bool is_corridor, bool has_rgb,
                                 double color_scale) {
  constexpr double kTierWeights[5] = {1.10, 1.00, 0.80, 0.55, 0.30};
  const size_t tier_idx =
      level == 0 ? (is_corridor ? 0u : 1u) : std::min<size_t>(size_t(level) + 1u, 4u);
  const double tier_w = kTierWeights[tier_idx];
  const double color_boost =
      has_rgb ? std::clamp((double(v.max_lum - v.min_lum) * color_scale / 255.0 - 0.05) / 0.30,
                           0.0, 1.0)
              : 0.0;
  const double detail = 1.0 + 0.35 * color_boost;
  constexpr double kMaxScore = 1.10 * 1.35;
  const double score = tier_w * detail;
  return uint16_t(std::clamp(std::lround(score / kMaxScore * 65535.0), 1L, 65535L));
}
std::string Header(uint64_t count) {
  return "ply\nformat binary_little_endian 1.0\nelement vertex " + std::to_string(count) +
         "\nproperty float x\nproperty float y\nproperty float z\nproperty "
         "float nx\nproperty float ny\nproperty float nz\nproperty uchar "
         "red\nproperty uchar green\nproperty uchar blue\nend_header\n";
}
std::string Number(unsigned i) {
  std::ostringstream s;
  s << std::setfill('0') << std::setw(3) << i;
  return s.str();
}
void WriteRecords(const fs::path& file, const std::vector<Aggregate>& records) {
  std::vector<char> io_buf(256ULL << 10);
  std::ofstream stream;
  stream.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
  stream.open(file, std::ios::binary);
  stream.write(reinterpret_cast<const char*>(records.data()),
               std::streamsize(records.size() * sizeof(Aggregate)));
  stream.close();
  if (!stream)
    throw std::runtime_error("Cannot write voxel run");
}
void MergeBucket(const fs::path& bucket, const fs::path& workspace,
                 const std::function<void(const Aggregate&)>& emit) {
  // Sorting is capped per worker, even if one disk partition becomes very large.
  constexpr size_t limit = 3000000;
  std::vector<char> in_io(256ULL << 10);
  std::ifstream input;
  input.rdbuf()->pubsetbuf(in_io.data(), std::streamsize(in_io.size()));
  input.open(bucket, std::ios::binary);
  auto remaining = fs::file_size(bucket);
  if (remaining % sizeof(Aggregate))
    throw std::runtime_error("Truncated voxel partition");
  remaining /= sizeof(Aggregate);
  std::vector<fs::path> runs;
  while (remaining) {
    std::vector<Aggregate> records(size_t(std::min<uintmax_t>(limit, remaining)));
    if (!input.read(reinterpret_cast<char*>(records.data()),
                    std::streamsize(records.size() * sizeof(Aggregate))))
      throw std::runtime_error("Cannot read voxel partition");
    remaining -= records.size();
    // A partition that fits in one sort run is emitted directly.
    if (runs.empty() && !remaining) {
      for (const auto& value : Reduce(std::move(records)))
        emit(value);
      return;
    }
    const auto path = workspace / fs::u8path(bucket.stem().u8string() + "-run-" +
                                             std::to_string(runs.size()) + ".bin");
    WriteRecords(path, Reduce(std::move(records)));
    runs.push_back(path);
  }
  struct BufferedRunReader {
    std::ifstream stream;
    std::vector<Aggregate> buf;
    size_t pos = 0;
    size_t count = 0;
    explicit BufferedRunReader(const fs::path& p)
        : stream(p, std::ios::binary), buf(4096) {}
    bool Next(Aggregate& out) {
      if (pos >= count) {
        stream.read(reinterpret_cast<char*>(buf.data()),
                    std::streamsize(buf.size() * sizeof(Aggregate)));
        const std::streamsize got = stream.gcount();
        if (got < 0 || got % std::streamsize(sizeof(Aggregate)) != 0)
          throw std::runtime_error("Truncated voxel sort run");
        count = size_t(got) / sizeof(Aggregate);
        pos = 0;
        if (count == 0)
          return false;
      }
      out = buf[pos++];
      return true;
    }
  };
  struct Item {
    Aggregate value;
    size_t run;
  };
  auto later = [](const Item& a, const Item& b) { return a.value.key > b.value.key; };
  std::priority_queue<Item, std::vector<Item>, decltype(later)> queue(later);
  std::vector<std::unique_ptr<BufferedRunReader>> streams;
  streams.reserve(runs.size());
  for (const auto& run : runs) {
    streams.push_back(std::make_unique<BufferedRunReader>(run));
    Aggregate value;
    if (streams.back()->Next(value))
      queue.push({value, streams.size() - 1});
    else
      throw std::runtime_error("Cannot read voxel sort run");
  }
  Aggregate current{};
  bool have = false;
  while (!queue.empty()) {
    const auto item = queue.top();
    queue.pop();
    if (have && current.key == item.value.key)
      Add(current, item.value);
    else {
      if (have)
        emit(current);
      current = item.value;
      have = true;
    }
    Aggregate next;
    if (streams[item.run]->Next(next))
      queue.push({next, item.run});
  }
  if (have)
    emit(current);
}
}  // namespace
LasHeader ReadLasHeader(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::array<uint8_t, 227> data{};
  if (!stream.read(reinterpret_cast<char*>(data.data()), data.size()) ||
      std::memcmp(data.data(), "LASF", 4))
    throw std::runtime_error("Expected a complete LAS header");
  if (data[24] != 1 || data[25] != 2 || data[104] > 3)
    throw std::runtime_error("Only uncompressed LAS 1.2 point formats 0-3 are supported");
  LasHeader h;
  h.format = data[104];
  h.record_size = Read<uint16_t>(data.data(), 105);
  h.count = Read<uint32_t>(data.data(), 107);
  h.offset = Read<uint32_t>(data.data(), 96);
  const uint16_t sizes[] = {20, 28, 26, 34};
  for (int i = 0; i < 3; ++i) {
    h.scale[i] = Read<double>(data.data(), 131 + 8 * i);
    h.origin[i] = Read<double>(data.data(), 155 + 8 * i);
    h.upper[i] = Read<double>(data.data(), 179 + 16 * i);
    h.lower[i] = Read<double>(data.data(), 187 + 16 * i);
  }
  const auto header_size = Read<uint16_t>(data.data(), 94);
  if (header_size < 227 || h.offset < header_size || h.record_size < sizes[h.format] || !h.count ||
      uint64_t(h.offset) + uint64_t(h.count) * h.record_size > fs::file_size(path) ||
      !h.scale.allFinite() || h.scale.minCoeff() <= 0 || !h.origin.allFinite() ||
      !h.upper.allFinite() || !h.lower.allFinite() || (h.upper - h.lower).minCoeff() < 0)
    throw std::runtime_error("Invalid or truncated LAS records/header");
  auto vector = [](const Eigen::Vector3d& v) { return std::vector<double>{v.x(), v.y(), v.z()}; };
  const auto vlrs = Read<uint32_t>(data.data(), 100);
  h.metadata = {{"version", "1.2"},
                {"point_format", h.format},
                {"point_count", h.count},
                {"record_size", h.record_size},
                {"point_data_offset", h.offset},
                {"global_encoding", Read<uint16_t>(data.data(), 6)},
                {"vlr_count", vlrs},
                {"scales", vector(h.scale)},
                {"offsets", vector(h.origin)},
                {"bounds_min", vector(h.lower)},
                {"bounds_max", vector(h.upper)},
                {"crs", vlrs ? "not_parsed" : "absent"},
                {"coordinate_units", "unverified; registration thresholds assume metres"}};
  h.file_lower = h.lower;
  h.file_upper = h.upper;
  return h;
}
void ConvertLasFrame(LasHeader& h, const Similarity& frame, const std::string& name) {
  if (h.converted || !frame.translation.allFinite() || std::abs(frame.scale - 1) > .001)
    throw std::runtime_error("Invalid LAS frame conversion");
  h.frame = frame;
  h.converted = true;
  h.lower = Eigen::Vector3d::Constant(INFINITY);
  h.upper = Eigen::Vector3d::Constant(-INFINITY);
  for (int corner = 0; corner < 8; ++corner) {
    Eigen::Vector3d p;
    for (int k = 0; k < 3; ++k)
      p[k] = (corner >> k & 1) ? h.file_upper[k] : h.file_lower[k];
    p = frame.Apply(p);
    h.lower = h.lower.cwiseMin(p);
    h.upper = h.upper.cwiseMax(p);
  }
  auto vector = [](const Eigen::Vector3d& v) { return std::vector<double>{v.x(), v.y(), v.z()}; };
  h.metadata["frame"] = name;
  h.metadata["frame_from_input"] = frame.ToJson();
  h.metadata["frame_bounds_min"] = vector(h.lower);
  h.metadata["frame_bounds_max"] = vector(h.upper);
}
void ScanLas(const fs::path& path, const LasHeader& h,
             const std::function<void(uint64_t, const std::vector<LasPoint>&)>& consume) {
  const auto before = FileMetadata(path);
  std::vector<char> io_buf(8ULL << 20);
  std::ifstream stream;
  stream.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
  stream.open(path, std::ios::binary);
  stream.seekg(h.offset);
  constexpr uint64_t chunk = 1000000;
  std::vector<uint8_t> bytes;
  std::vector<LasPoint> points;
  for (uint64_t start = 0; start < h.count; start += chunk) {
    const size_t count = size_t(std::min<uint64_t>(chunk, h.count - start));
    bytes.resize(count * h.record_size);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size())))
      throw std::runtime_error("LAS changed or was truncated while reading");
    points.resize(count);
    for (size_t i = 0; i < count; ++i) {
      const auto* p = bytes.data() + i * h.record_size;
      for (int j = 0; j < 3; ++j)
        points[i].raw[j] = Read<int32_t>(p, 4 * j);
      points[i].classification = p[15];
      points[i].gps_time = (h.format == 1 || h.format == 3) ? Read<double>(p, 20) : 0.0;
      for (int j = 0; j < 3; ++j)
        points[i].rgb[j] = (h.format == 2 || h.format == 3)
                               ? Read<uint16_t>(p, (h.format == 2 ? 20 : 28) + 2 * j)
                               : 127;
    }
    consume(start, points);
  }
  if (before != FileMetadata(path))
    throw std::runtime_error("LAS changed during reading");
}
std::vector<Eigen::Vector3d> SampleLas(const fs::path& path, const LasHeader& h, Json& metadata,
                                       size_t maximum, const fs::path& cache_path) {
  if (maximum < 1 || maximum > 5000000)
    throw std::runtime_error("Expected 1-5000000 LAS sample points");
  const Json identity = {{"las_file", FileMetadata(path)},
                         {"maximum", maximum},
                         {"converted", h.converted},
                         {"frame", h.converted ? h.frame.ToJson() : Json(nullptr)}};
  if (!cache_path.empty() && fs::is_regular_file(cache_path)) {
    try {
      BinaryReader in(cache_path);
      char magic[4]{};
      in.Bytes(magic, 4);
      if (std::memcmp(magic, "GSLS", 4) == 0 && in.Value<uint32_t>() == 1 &&
          Json::parse(in.String()) == identity) {
        Json cached_meta = Json::parse(in.String());
        const uint64_t count = in.Value<uint64_t>();
        static_assert(sizeof(Eigen::Vector3d) == 3 * sizeof(double));
        std::vector<Eigen::Vector3d> xyz;
        xyz.resize(size_t(count));
        if (count)
          in.Bytes(xyz.data(), size_t(count) * sizeof(Eigen::Vector3d));
        in.End();
        metadata = std::move(cached_meta);
        return xyz;
      }
    } catch (...) {
      // Fall through and rebuild stale or incomplete LAS sample cache.
    }
  }
  const uint64_t step = std::max<uint64_t>(1, (uint64_t(h.count) + maximum - 1) / maximum);
  std::mt19937_64 generator(0);
  std::uniform_int_distribution<uint64_t> random(0, step - 1);
  std::vector<uint64_t> indices;
  for (uint64_t i = 0; i < h.count; i += step)
    indices.push_back(std::min<uint64_t>(i + random(generator), h.count - 1));
  std::vector<Eigen::Vector3d> xyz;
  xyz.reserve(indices.size());
  size_t position = 0, rejected = 0;
  ScanLas(path, h, [&](uint64_t start, const std::vector<LasPoint>& points) {
    while (position < indices.size() && indices[position] < start + points.size()) {
      const auto& point = points.at(size_t(indices[position++] - start));
      if (KeepLasPoint(point))
        xyz.push_back(LasCoordinates(h, point));
      else
        ++rejected;
    }
  });
  if (xyz.size() < 30)
    throw std::runtime_error("Too few finite LAS samples");
  metadata = h.metadata;
  metadata.update({{"sampling", "one random record per ordinal stratum; fixed seed"},
                   {"sample_rng", "C++ mt19937_64"},
                   {"sample_seed", 0},
                   {"record_stride", step},
                   {"sampled_records", indices.size()},
                   {"sampled_points", xyz.size()},
                   {"excluded_withheld_or_noise", rejected},
                   {"chunk_points", 500000}});
  if (!cache_path.empty()) {
    fs::create_directories(cache_path.parent_path());
    BinaryWriter out(cache_path);
    out.Bytes("GSLS", 4);
    out.Value(uint32_t(1));
    out.String(identity.dump());
    out.String(metadata.dump());
    out.Value(uint64_t(xyz.size()));
    if (!xyz.empty())
      out.Bytes(xyz.data(), xyz.size() * sizeof(Eigen::Vector3d));
    out.Commit();
  }
  return xyz;
}
void VerifyInitializationPly(const fs::path& path, uint64_t points) {
  if (!points)
    throw std::runtime_error("Initialization PLY must contain points");
  const auto header = Header(points);
  std::ifstream stream(path, std::ios::binary);
  std::string actual(header.size(), '\0');
  stream.read(actual.data(), actual.size());
  if (actual != header || fs::file_size(path) != header.size() + points * 27)
    throw std::runtime_error("Initialization PLY header or vertex count differs");
  std::vector<uint8_t> vertices(500000 * 27);
  for (uint64_t start = 0; start < points; start += 500000) {
    const size_t count = size_t(std::min<uint64_t>(500000, points - start));
    if (!stream.read(reinterpret_cast<char*>(vertices.data()), std::streamsize(count * 27)))
      throw std::runtime_error("Truncated PLY payload");
    for (size_t i = 0; i < count; ++i)
      for (int axis = 0; axis < 6; ++axis) {
        const float v = Read<float>(vertices.data() + i * 27, axis * 4);
        if (axis < 3 ? !std::isfinite(v) : v != 0)
          throw std::runtime_error("Invalid initialization PLY coordinates or normals");
      }
  }
}

namespace {
struct RoiCropBoxEval {
  double area_uv = 0.0;
  double u_lo = 0.0, u_hi = 0.0;
  double v_lo = 0.0, v_hi = 0.0;
  double z_lo = 0.0, z_hi = 0.0;
  double yaw_rad = 0.0;
};

double NormalizeQuarterTurnYaw(double yaw) {
  const double half_pi = 0.5 * Pi;
  while (yaw <= -0.25 * Pi)
    yaw += half_pi;
  while (yaw > 0.25 * Pi)
    yaw -= half_pi;
  return yaw;
}

std::vector<Eigen::Vector2d> ConvexHull2D(std::vector<Eigen::Vector2d> pts) {
  std::sort(pts.begin(), pts.end(), [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y());
  });
  pts.erase(std::unique(pts.begin(), pts.end(),
                        [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
                          return (a - b).squaredNorm() < 1e-12;
                        }),
            pts.end());
  if (pts.size() <= 2)
    return pts;
  auto cross = [](const Eigen::Vector2d& o, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x());
  };
  std::vector<Eigen::Vector2d> hull(2 * pts.size());
  size_t k = 0;
  for (const auto& p : pts) {
    while (k >= 2 && cross(hull[k - 2], hull[k - 1], p) <= 0.0)
      --k;
    hull[k++] = p;
  }
  const size_t t = k + 1;
  for (size_t i = pts.size(); i-- > 0;) {
    while (k >= t && cross(hull[k - 2], hull[k - 1], pts[i]) <= 0.0)
      --k;
    hull[k++] = pts[i];
  }
  hull.resize(k - 1);
  return hull;
}

Json ComputeRoiCropBox(const std::vector<Eigen::Vector3d>& samples,
                       const std::vector<Eigen::Vector3d>& cam_centers,
                       RoiCropBox* out_box = nullptr) {
  if (samples.empty() && cam_centers.empty())
    return nullptr;
  constexpr double PadXY = 6.0;
  constexpr double PadZDown = 2.0;
  constexpr double PadZUp = 6.0;
  constexpr double ObbAreaRatioThreshold = 0.90;

  double z_lo = std::numeric_limits<double>::infinity();
  double z_hi = -std::numeric_limits<double>::infinity();
  if (!samples.empty()) {
    std::vector<double> zs;
    zs.reserve(samples.size());
    for (const auto& p : samples)
      zs.push_back(p.z());
    if (zs.size() >= 1000) {
      const size_t lo_idx = zs.size() / 1000;
      const size_t hi_margin = zs.size() >= 10000 ? zs.size() / 10000 : lo_idx;
      const size_t hi_idx = zs.size() - 1 - hi_margin;
      std::nth_element(zs.begin(), zs.begin() + std::ptrdiff_t(lo_idx), zs.end());
      z_lo = zs[lo_idx];
      std::nth_element(zs.begin() + std::ptrdiff_t(lo_idx + 1), zs.begin() + std::ptrdiff_t(hi_idx),
                       zs.end());
      z_hi = zs[hi_idx];
    } else {
      const auto [mn, mx] = std::minmax_element(zs.begin(), zs.end());
      z_lo = *mn;
      z_hi = *mx;
    }
  }
  for (const auto& c : cam_centers) {
    z_lo = std::min(z_lo, c.z());
    z_hi = std::max(z_hi, c.z());
  }
  z_lo = std::floor((z_lo - PadZDown) * 10.0) / 10.0;
  z_hi = std::ceil((z_hi + PadZUp) * 10.0) / 10.0;

  std::vector<double> us, vs;
  us.reserve(samples.size());
  vs.reserve(samples.size());
  auto eval_yaw = [&](double yaw_rad) -> RoiCropBoxEval {
    const double c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    double u_lo = std::numeric_limits<double>::infinity();
    double u_hi = -std::numeric_limits<double>::infinity();
    double v_lo = std::numeric_limits<double>::infinity();
    double v_hi = -std::numeric_limits<double>::infinity();
    if (!samples.empty()) {
      us.clear();
      vs.clear();
      for (const auto& p : samples) {
        us.push_back(p.x() * c + p.y() * s);
        vs.push_back(-p.x() * s + p.y() * c);
      }
      if (samples.size() >= 1000) {
        const size_t lo_idx = samples.size() / 1000;
        const size_t hi_idx = samples.size() - 1 - lo_idx;
        std::nth_element(us.begin(), us.begin() + std::ptrdiff_t(lo_idx), us.end());
        u_lo = us[lo_idx];
        std::nth_element(us.begin() + std::ptrdiff_t(lo_idx + 1),
                         us.begin() + std::ptrdiff_t(hi_idx), us.end());
        u_hi = us[hi_idx];
        std::nth_element(vs.begin(), vs.begin() + std::ptrdiff_t(lo_idx), vs.end());
        v_lo = vs[lo_idx];
        std::nth_element(vs.begin() + std::ptrdiff_t(lo_idx + 1),
                         vs.begin() + std::ptrdiff_t(hi_idx), vs.end());
        v_hi = vs[hi_idx];
      } else {
        const auto [umn, umx] = std::minmax_element(us.begin(), us.end());
        const auto [vmn, vmx] = std::minmax_element(vs.begin(), vs.end());
        u_lo = *umn;
        u_hi = *umx;
        v_lo = *vmn;
        v_hi = *vmx;
      }
    }
    for (const auto& cam : cam_centers) {
      const double cu = cam.x() * c + cam.y() * s;
      const double cv = -cam.x() * s + cam.y() * c;
      u_lo = std::min(u_lo, cu);
      u_hi = std::max(u_hi, cu);
      v_lo = std::min(v_lo, cv);
      v_hi = std::max(v_hi, cv);
    }
    u_lo = std::floor((u_lo - PadXY) * 10.0) / 10.0;
    u_hi = std::ceil((u_hi + PadXY) * 10.0) / 10.0;
    v_lo = std::floor((v_lo - PadXY) * 10.0) / 10.0;
    v_hi = std::ceil((v_hi + PadXY) * 10.0) / 10.0;
    return {(u_hi - u_lo) * (v_hi - v_lo), u_lo, u_hi, v_lo, v_hi, z_lo, z_hi, yaw_rad};
  };

  const RoiCropBoxEval axis_aligned = eval_yaw(0.0);
  RoiCropBoxEval chosen = axis_aligned;

  // Screen candidate yaw angles from the 2D convex hull before running quantile bounds.
  std::vector<Eigen::Vector2d> xy;
  xy.reserve(samples.size() + cam_centers.size());
  for (const auto& p : samples)
    xy.emplace_back(p.x(), p.y());
  for (const auto& c : cam_centers)
    xy.emplace_back(c.x(), c.y());
  const auto hull = ConvexHull2D(std::move(xy));
  if (hull.size() >= 3) {
    std::vector<std::pair<double, double>> ranked_yaws;
    ranked_yaws.reserve(hull.size());
    for (size_t i = 0; i < hull.size(); ++i) {
      const Eigen::Vector2d edge = hull[(i + 1) % hull.size()] - hull[i];
      if (edge.squaredNorm() < 1e-8)
        continue;
      const double yaw = NormalizeQuarterTurnYaw(std::atan2(edge.y(), edge.x()));
      const double c = std::cos(yaw), s = std::sin(yaw);
      double h_ulo = INFINITY, h_uhi = -INFINITY, h_vlo = INFINITY, h_vhi = -INFINITY;
      for (const auto& vtx : hull) {
        const double u = vtx.x() * c + vtx.y() * s;
        const double v = -vtx.x() * s + vtx.y() * c;
        h_ulo = std::min(h_ulo, u);
        h_uhi = std::max(h_uhi, u);
        h_vlo = std::min(h_vlo, v);
        h_vhi = std::max(h_vhi, v);
      }
      ranked_yaws.emplace_back((h_uhi - h_ulo) * (h_vhi - h_vlo), yaw);
    }
    std::sort(ranked_yaws.begin(), ranked_yaws.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    RoiCropBoxEval best_rot = axis_aligned;
    int tested = 0;
    for (const auto& [area_est, yaw] : ranked_yaws) {
      (void)area_est;
      if (std::abs(yaw) < 1e-4)
        continue;
      const auto cand = eval_yaw(yaw);
      if (cand.area_uv < best_rot.area_uv)
        best_rot = cand;
      if (++tested >= 4)
        break;
    }
    if (best_rot.area_uv < ObbAreaRatioThreshold * axis_aligned.area_uv)
      chosen = best_rot;
  }

  const double c = std::cos(chosen.yaw_rad), s = std::sin(chosen.yaw_rad);
  const double uc = 0.5 * (chosen.u_lo + chosen.u_hi);
  const double vc = 0.5 * (chosen.v_lo + chosen.v_hi);
  const double zc = 0.5 * (chosen.z_lo + chosen.z_hi);
  const double cx = uc * c - vc * s;
  const double cy = uc * s + vc * c;
  const double hx = 0.5 * (chosen.u_hi - chosen.u_lo);
  const double hy = 0.5 * (chosen.v_hi - chosen.v_lo);
  const double hz = 0.5 * (chosen.z_hi - chosen.z_lo);
  const double yaw_deg = std::round((chosen.yaw_rad * 180.0 / Pi) * 100.0) / 100.0;

  auto contains = [&](const Eigen::Vector3d& p) {
    const double u = p.x() * c + p.y() * s;
    const double v = -p.x() * s + p.y() * c;
    return std::abs(u - uc) <= hx + 1e-6 && std::abs(v - vc) <= hy + 1e-6 &&
           p.z() >= chosen.z_lo - 1e-6 && p.z() <= chosen.z_hi + 1e-6;
  };
  size_t pts_inside = 0;
  for (const auto& p : samples)
    pts_inside += contains(p) ? 1 : 0;
  size_t cams_inside = 0;
  for (const auto& cam : cam_centers)
    cams_inside += contains(cam) ? 1 : 0;

  const Eigen::Vector3d box_min(cx - hx, cy - hy, zc - hz);
  const Eigen::Vector3d box_max(cx + hx, cy + hy, zc + hz);
  if (out_box) {
    out_box->min = box_min;
    out_box->max = box_max;
    out_box->yaw_rad = yaw_deg * Pi / 180.0;
    out_box->valid = true;
  }

  return {{"min", {box_min.x(), box_min.y(), box_min.z()}},
          {"max", {box_max.x(), box_max.y(), box_max.z()}},
          {"rotation_deg", {0.0, 0.0, yaw_deg}},
          {"points_inside_ratio", samples.empty() ? 1.0 : double(pts_inside) / double(samples.size())},
          {"cameras_inside", cams_inside},
          {"registered_cameras", cam_centers.size()}};
}
}  // namespace
void RecheckLasSupportDistances(const fs::path& las, const LasHeader& header,
                                const Eigen::Vector3d& origin,
                                const std::vector<Eigen::Vector3d>& local_queries,
                                double cell_size, const std::vector<double>& max_tol,
                                std::vector<double>& out_best_dist,
                                std::vector<uint8_t>& out_resolved) {
  const size_t n = local_queries.size();
  out_best_dist.assign(n, INFINITY);
  out_resolved.assign(n, 0);
  if (n == 0)
    return;
  if (max_tol.size() != n || !(cell_size > 0.0))
    throw std::invalid_argument("Invalid LAS recheck query parameters");
  constexpr int64_t limit = int64_t(1) << 20;
  const double inv_cell = 1.0 / cell_size;
  auto cell = [&](double x, double y, double z, std::array<int64_t, 3>& index) {
    index[0] = int64_t(std::floor(x * inv_cell));
    index[1] = int64_t(std::floor(y * inv_cell));
    index[2] = int64_t(std::floor(z * inv_cell));
    return std::abs(index[0]) < limit - 1 && std::abs(index[1]) < limit - 1 &&
           std::abs(index[2]) < limit - 1;
  };
  auto pack_key = [&](int64_t cx, int64_t cy, int64_t cz) -> uint64_t {
    return uint64_t(cx + limit) << 42 | uint64_t(cy + limit) << 21 | uint64_t(cz + limit);
  };

  // Build flat open-addressed power-of-2 hash map + CSR value list (zero pointer chasing).
  std::vector<std::pair<uint64_t, uint32_t>> pairs;
  pairs.reserve(n * 27);
  Eigen::Vector3d w_lo = Eigen::Vector3d::Constant(INFINITY);
  Eigen::Vector3d w_hi = Eigen::Vector3d::Constant(-INFINITY);
  bool have_valid_query = false;
  for (uint32_t i = 0; i < n; ++i) {
    std::array<int64_t, 3> centre;
    if (!cell(local_queries[i].x(), local_queries[i].y(), local_queries[i].z(), centre))
      continue;
    have_valid_query = true;
    const Eigen::Vector3d w = origin + local_queries[i];
    w_lo = w_lo.cwiseMin(w);
    w_hi = w_hi.cwiseMax(w);
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
          pairs.emplace_back(pack_key(centre[0] + dx, centre[1] + dy, centre[2] + dz), i);
  }
  if (!have_valid_query || pairs.empty())
    return;
  std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first < b.first : a.second < b.second;
  });

  struct CellSpan {
    uint64_t key = 0;
    uint32_t begin = 0;
    uint32_t count = 0;  // 0 = empty slot
  };
  size_t unique_cells = 1;
  for (size_t i = 1; i < pairs.size(); ++i)
    if (pairs[i].first != pairs[i - 1].first)
      ++unique_cells;
  size_t cap = 1024;
  while (cap < unique_cells * 2 + 16)
    cap <<= 1;
  const size_t mask = cap - 1;
  auto hash_u64 = [](uint64_t k) -> size_t {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    return size_t(k ^ (k >> 33));
  };
  std::vector<CellSpan> table(cap);
  std::vector<uint32_t> values(pairs.size());
  for (size_t i = 0; i < pairs.size();) {
    const uint64_t k = pairs[i].first;
    const uint32_t begin = uint32_t(i);
    while (i < pairs.size() && pairs[i].first == k) {
      values[i] = pairs[i].second;
      ++i;
    }
    const uint32_t cnt = uint32_t(i - begin);
    size_t slot = hash_u64(k) & mask;
    while (table[slot].count != 0)
      slot = (slot + 1) & mask;
    table[slot] = {k, begin, cnt};
  }
  std::vector<std::pair<uint64_t, uint32_t>>().swap(pairs);

  // Tight raw int32 AABB enclosing all queries +/- 1.5 * cell_size in file coordinates.
  const double pad = 1.5 * cell_size;
  const Eigen::Vector3d box_lo = w_lo - Eigen::Vector3d::Constant(pad);
  const Eigen::Vector3d box_hi = w_hi + Eigen::Vector3d::Constant(pad);
  Eigen::Vector3d file_lo = Eigen::Vector3d::Constant(INFINITY);
  Eigen::Vector3d file_hi = Eigen::Vector3d::Constant(-INFINITY);
  const Eigen::Quaterniond inv_q = header.frame.rotation.conjugate();
  for (int corner = 0; corner < 8; ++corner) {
    const Eigen::Vector3d c((corner & 1) ? box_hi.x() : box_lo.x(),
                            (corner & 2) ? box_hi.y() : box_lo.y(),
                            (corner & 4) ? box_hi.z() : box_lo.z());
    const Eigen::Vector3d f =
        header.converted ? ((inv_q * (c - header.frame.translation)) / header.frame.scale) : c;
    file_lo = file_lo.cwiseMin(f);
    file_hi = file_hi.cwiseMax(f);
  }
  auto clamp_i32 = [](double v) -> int32_t {
    if (!std::isfinite(v))
      return v < 0 ? std::numeric_limits<int32_t>::lowest() : std::numeric_limits<int32_t>::max();
    return int32_t(std::clamp(v, double(std::numeric_limits<int32_t>::lowest()),
                              double(std::numeric_limits<int32_t>::max())));
  };
  int32_t raw_lo[3], raw_hi[3];
  for (int k = 0; k < 3; ++k) {
    const double a = (file_lo[k] - header.origin[k]) / header.scale[k];
    const double b = (file_hi[k] - header.origin[k]) / header.scale[k];
    raw_lo[k] = clamp_i32(std::floor(std::min(a, b)) - 2.0);
    raw_hi[k] = clamp_i32(std::ceil(std::max(a, b)) + 2.0);
  }

  // Precompute affine map: local_xyz = M * raw + t_local (matches LasCoordinates(header, p) - origin).
  const Eigen::Matrix3d rot =
      header.converted
          ? Eigen::Matrix3d(header.frame.scale * header.frame.rotation.toRotationMatrix())
          : Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d m_scale = rot * header.scale.asDiagonal();
  const Eigen::Vector3d t_local =
      (header.converted ? header.frame.Apply(header.origin) : header.origin) - origin;
  const double m00 = m_scale(0, 0), m01 = m_scale(0, 1), m02 = m_scale(0, 2);
  const double m10 = m_scale(1, 0), m11 = m_scale(1, 1), m12 = m_scale(1, 2);
  const double m20 = m_scale(2, 0), m21 = m_scale(2, 1), m22 = m_scale(2, 2);
  const double tx = t_local.x(), ty = t_local.y(), tz = t_local.z();

  std::vector<double> max_tol_sq(n);
  for (size_t i = 0; i < n; ++i)
    max_tol_sq[i] = max_tol[i] * max_tol[i];
  std::vector<double> best_sq(n, INFINITY);
  size_t remaining_unresolved = n;

  const auto before = FileMetadata(las);
  const int n_workers = std::clamp(ActiveHardwareProfile().AutoWorkers(), 1, 32);
  constexpr uint64_t kChunkRecords = 1000000;
  const uint16_t rec_size = header.record_size;

  // Double-buffered sequential LAS reader overlaps disk I/O with parallel spatial-hash checks.
  struct ChunkSlot {
    std::vector<uint8_t> bytes;
    size_t count = 0;
    bool ready = false;
  };
  std::array<ChunkSlot, 2> slots;
  std::mutex io_mu;
  std::condition_variable cv_io, cv_work;
  std::atomic<bool> stop_io{false};
  bool io_eof = false;
  std::exception_ptr io_err;
  std::thread reader([&] {
    try {
      std::vector<char> io_buf(16ULL << 20);
      std::ifstream stream;
      stream.rdbuf()->pubsetbuf(io_buf.data(), std::streamsize(io_buf.size()));
      stream.open(las, std::ios::binary);
      stream.seekg(header.offset);
      size_t slot_idx = 0;
      for (uint64_t start = 0; start < header.count && !stop_io.load(std::memory_order_relaxed);
           start += kChunkRecords) {
        const size_t cnt = size_t(std::min<uint64_t>(kChunkRecords, header.count - start));
        const size_t nbytes = cnt * size_t(rec_size);
        {
          std::unique_lock<std::mutex> lock(io_mu);
          cv_io.wait(lock, [&] {
            return !slots[slot_idx].ready || stop_io.load(std::memory_order_relaxed);
          });
          if (stop_io.load(std::memory_order_relaxed))
            break;
        }
        slots[slot_idx].bytes.resize(nbytes);
        if (!stream.read(reinterpret_cast<char*>(slots[slot_idx].bytes.data()),
                         std::streamsize(nbytes)))
          throw std::runtime_error("LAS changed or was truncated while reading");
        slots[slot_idx].count = cnt;
        {
          std::lock_guard<std::mutex> lock(io_mu);
          slots[slot_idx].ready = true;
        }
        cv_work.notify_one();
        slot_idx ^= 1;
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(io_mu);
      io_err = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lock(io_mu);
      io_eof = true;
    }
    cv_work.notify_all();
  });
  struct ReaderGuard {
    std::atomic<bool>& stop;
    std::mutex& mu;
    std::condition_variable& cv;
    std::thread& t;
    ~ReaderGuard() {
      stop.store(true, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lock(mu);
      }
      cv.notify_all();
      if (t.joinable())
        t.join();
    }
  } reader_guard{stop_io, io_mu, cv_io, reader};

  const size_t n_slices = size_t(n_workers) * 4;
  std::vector<std::vector<std::pair<uint32_t, double>>> slice_hits(n_slices);
  size_t cur_slot = 0;
  for (;;) {
    size_t count = 0;
    {
      std::unique_lock<std::mutex> lock(io_mu);
      cv_work.wait(lock, [&] { return slots[cur_slot].ready || io_eof || io_err != nullptr; });
      if (io_err)
        std::rethrow_exception(io_err);
      if (!slots[cur_slot].ready)
        break;
      count = slots[cur_slot].count;
    }
    const uint8_t* raw_base = slots[cur_slot].bytes.data();
    const size_t slice_step = (count + n_slices - 1) / n_slices;
    const size_t active_slices = slice_step > 0 ? ((count + slice_step - 1) / slice_step) : 0;
    ParallelFor(active_slices, n_workers, 1, [&](size_t s) {
      auto& hits = slice_hits[s];
      hits.clear();
      const size_t i0 = s * slice_step;
      const size_t i1 = std::min(count, i0 + slice_step);
      for (size_t i = i0; i < i1; ++i) {
        const uint8_t* p = raw_base + i * size_t(rec_size);
        const uint8_t cls = p[15];
        if ((cls & 128u) != 0u || (cls & 31u) == 7u)
          continue;
        int32_t rx = 0, ry = 0, rz = 0;
        std::memcpy(&rx, p, 4);
        if (rx < raw_lo[0] || rx > raw_hi[0])
          continue;
        std::memcpy(&ry, p + 4, 4);
        if (ry < raw_lo[1] || ry > raw_hi[1])
          continue;
        std::memcpy(&rz, p + 8, 4);
        if (rz < raw_lo[2] || rz > raw_hi[2])
          continue;
        const double drx = double(rx), dry = double(ry), drz = double(rz);
        const double x = m00 * drx + m01 * dry + m02 * drz + tx;
        const double y = m10 * drx + m11 * dry + m12 * drz + ty;
        const double z = m20 * drx + m21 * dry + m22 * drz + tz;
        std::array<int64_t, 3> idx;
        if (!cell(x, y, z, idx))
          continue;
        const uint64_t k = pack_key(idx[0], idx[1], idx[2]);
        size_t slot = hash_u64(k) & mask;
        for (;;) {
          const auto& entry = table[slot];
          if (entry.count == 0)
            break;
          if (entry.key == k) {
            const uint32_t end = entry.begin + entry.count;
            for (uint32_t vi = entry.begin; vi < end; ++vi) {
              const uint32_t qi = values[vi];
              if (out_resolved[qi])
                continue;
              const Eigen::Vector3d& q = local_queries[qi];
              const double dx = x - q.x(), dy = y - q.y(), dz = z - q.z();
              const double sq = dx * dx + dy * dy + dz * dz;
              if (sq < best_sq[qi])
                hits.emplace_back(qi, sq);
            }
            break;
          }
          slot = (slot + 1) & mask;
        }
      }
    });
    for (size_t s = 0; s < active_slices; ++s) {
      for (const auto& [qi, sq] : slice_hits[s]) {
        if (sq < best_sq[qi])
          best_sq[qi] = sq;
      }
    }
    remaining_unresolved = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (!out_resolved[i]) {
        if (best_sq[i] <= max_tol_sq[i]) {
          out_best_dist[i] = std::sqrt(best_sq[i]);
          out_resolved[i] = 1;
        } else {
          ++remaining_unresolved;
        }
      }
    }
    {
      std::lock_guard<std::mutex> lock(io_mu);
      slots[cur_slot].ready = false;
      if (remaining_unresolved == 0)
        stop_io.store(true, std::memory_order_relaxed);
    }
    cv_io.notify_all();
    cur_slot ^= 1;
    if (remaining_unresolved == 0)
      break;
  }
  if (reader.joinable())
    reader.join();
  if (io_err)
    std::rethrow_exception(io_err);
  if (before != FileMetadata(las))
    throw std::runtime_error("LAS changed during reading");
  for (uint32_t i = 0; i < n; ++i) {
    if (!out_resolved[i] && std::isfinite(best_sq[i]))
      out_best_dist[i] = std::sqrt(best_sq[i]);
  }
}
Json ExportLasPly(
    const fs::path& las, const LasHeader& h, const fs::path& output, double voxel,
    const Reconstruction* model,
    const std::function<uint64_t(uint64_t voxel_points)>& cap_resolver,
    const std::function<void(const RoiCropBox&)>& on_roi_ready, const LasReachData* reach_cache,
    int workers, std::vector<uint8_t>* out_vertices_buf,
    const std::function<void(const LasHeader&, const std::vector<LasPoint>&,
                             std::vector<uint8_t>&)>& reach_point_filter,
    const fs::path& init_shards_dir, double init_shard_tile_m, bool force_init_shards) {
  if (!std::isfinite(voxel) || voxel <= 0 || fs::absolute(las) == fs::absolute(output))
    throw std::runtime_error("Invalid PLY voxel size or output");
  if (!out_vertices_buf && fs::exists(output))
    throw std::runtime_error("PLY output already exists");
  fs::create_directories(output.parent_path());
  const int n_workers =
      workers > 0 ? workers : std::clamp(ActiveHardwareProfile().AutoWorkers() / 2, 4, 24);
  const auto source = FileMetadata(las);
  const Eigen::Vector3d bounds_lo = (reach_cache && reach_cache->has_bounds)
                                        ? h.lower.cwiseMin(reach_cache->bounds_lower)
                                        : h.lower;
  const Eigen::Vector3d bounds_hi = (reach_cache && reach_cache->has_bounds)
                                        ? h.upper.cwiseMax(reach_cache->bounds_upper)
                                        : h.upper;
  // PLY stores float32 XYZ. Keep its rounding within 1 mm of the working-frame coordinates.
  constexpr double float32_limit_m = 16777.216;
  if (std::max(bounds_lo.cwiseAbs().maxCoeff(), bounds_hi.cwiseAbs().maxCoeff()) > float32_limit_m)
    throw std::runtime_error("LAS coordinates exceed 16777 m; float32 PLY would lose millimetre "
                             "precision. Use local LAS coordinates");
  auto workspace = output;
  workspace += ".voxel-work";
  if (fs::exists(workspace))
    throw std::runtime_error("Unfinished LAS initialization exists: " + workspace.u8string());
  fs::create_directories(workspace);
  struct VoxelWorkspaceGuard {
    fs::path dir;
    bool armed = true;
    ~VoxelWorkspaceGuard() {
      if (armed) {
        std::error_code ec;
        fs::remove_all(dir, ec);
      }
    }
  } workspace_guard{workspace, true};
  constexpr uint64_t MaxLinearGrid = (uint64_t(1) << 57) - 1;
  std::array<int64_t, 3> lower, shape;
  uint64_t grid = 1;
  for (int j = 0; j < 3; ++j) {
    const double lo = std::floor(bounds_lo[j] / voxel) - 1,
                 hi = std::floor(bounds_hi[j] / voxel) + 1;
    if (std::abs(lo) >= double(INT64_MAX) || std::abs(hi) >= double(INT64_MAX) ||
        hi - lo + 1 >= double(INT64_MAX))
      throw std::runtime_error("LAS voxel grid exceeds supported extent");
    lower[j] = int64_t(lo);
    shape[j] = int64_t(hi - lo + 1);
    if (uint64_t(shape[j]) > MaxLinearGrid / grid)
      throw std::runtime_error("LAS voxel grid is too large");
    grid *= uint64_t(shape[j]);
  }
  constexpr double MaxPlyRange = 50.0;
  constexpr uint64_t MaxPlyPoints = 2500000;
  struct View {
    Eigen::Matrix3d rotation;
    Eigen::Vector3d translation;
    Eigen::Vector3d center;
    uint32_t camera = 0;
  };
  struct CamCellKey {
    int64_t x = 0, y = 0, z = 0;
    bool operator==(const CamCellKey& o) const noexcept {
      return x == o.x && y == o.y && z == o.z;
    }
  };
  struct CamCellHash {
    size_t operator()(const CamCellKey& k) const noexcept {
      uint64_t h1 = uint64_t(k.x) * 73856093ULL;
      uint64_t h2 = uint64_t(k.y) * 19349663ULL;
      uint64_t h3 = uint64_t(k.z) * 83492791ULL;
      return size_t(h1 ^ h2 ^ h3);
    }
  };
  std::vector<View> views;
  std::vector<Eigen::Vector3d> cam_centers;
  Eigen::Vector3d vis_lo = Eigen::Vector3d::Zero(), vis_hi = Eigen::Vector3d::Zero();
  bool vis_empty = false;
  double cell_m = 0.5, half_diag = 0, cam_cell_m = MaxPlyRange + 1.0, cam_cell_10 = 11.0,
         cam_cell_20 = 21.0;
  std::array<int64_t, 3> vis_shape{};
  std::unique_ptr<std::atomic<uint8_t>[]> coarse;
  std::unordered_map<CamCellKey, std::vector<size_t>, CamCellHash> cam_grid, cam_grid_10,
      cam_grid_20;
  if (model) {
    if (!model->Registered())
      throw std::runtime_error("Cannot filter initialization PLY without registered cameras");
    views.reserve(model->Registered());
    cam_centers.reserve(model->Registered());
    Eigen::Vector3d cam_min = Eigen::Vector3d::Constant(INFINITY),
                    cam_max = Eigen::Vector3d::Constant(-INFINITY);
    for (const auto& img : model->images) {
      if (!img.registered)
        continue;
      const Eigen::Vector3d center = img.pose.Center();
      cam_min = cam_min.cwiseMin(center);
      cam_max = cam_max.cwiseMax(center);
      cam_centers.push_back(center);
      views.push_back(
          {img.pose.Rotation().toRotationMatrix(), img.pose.Translation(), center, img.camera});
    }
    vis_lo = (cam_min.array() - MaxPlyRange).matrix().cwiseMax(bounds_lo);
    vis_hi = (cam_max.array() + MaxPlyRange).matrix().cwiseMin(bounds_hi);
    if ((vis_hi - vis_lo).minCoeff() < 0)
      vis_empty = true;
    else {
      constexpr uint64_t MaxCoarseCells = 16ULL * 1024 * 1024;
      uint64_t vis_cells = 0;
      while (true) {
        uint64_t total = 1;
        bool fits = true;
        for (int j = 0; j < 3; ++j) {
          const int64_t count =
              std::max<int64_t>(1, int64_t(std::ceil((vis_hi[j] - vis_lo[j]) / cell_m)) + 1);
          vis_shape[j] = count;
          if (uint64_t(count) > MaxCoarseCells / total) {
            fits = false;
            break;
          }
          total *= uint64_t(count);
        }
        if (fits) {
          vis_cells = total;
          break;
        }
        cell_m *= 2.0;
      }
      coarse = std::make_unique<std::atomic<uint8_t>[]>(size_t(vis_cells));
      for (size_t i = 0; i < size_t(vis_cells); ++i)
        coarse[i].store(0xFF, std::memory_order_relaxed);
      half_diag = 0.5 * std::sqrt(3.0) * cell_m;
      cam_cell_10 = 10.0 + half_diag + 1e-6;
      cam_cell_20 = 20.0 + half_diag + 1e-6;
      cam_cell_m = MaxPlyRange + half_diag + 1e-6;
      for (size_t vk = 0; vk < views.size(); ++vk) {
        const auto& c = views[vk].center;
        cam_grid_10[{int64_t(std::floor(c.x() / cam_cell_10)),
                     int64_t(std::floor(c.y() / cam_cell_10)),
                     int64_t(std::floor(c.z() / cam_cell_10))}]
            .push_back(vk);
        cam_grid_20[{int64_t(std::floor(c.x() / cam_cell_20)),
                     int64_t(std::floor(c.y() / cam_cell_20)),
                     int64_t(std::floor(c.z() / cam_cell_20))}]
            .push_back(vk);
        cam_grid[{int64_t(std::floor(c.x() / cam_cell_m)),
                  int64_t(std::floor(c.y() / cam_cell_m)),
                  int64_t(std::floor(c.z() / cam_cell_m))}]
            .push_back(vk);
      }
    }
  }
  constexpr double CorridorNearRangeM = 5.0;
  const double half_fov = FieldOfViewDegrees * Pi / 360.0;
  const double sin_half_fov = std::sin(half_fov), cos_half_fov = std::cos(half_fov);
  // Visit center cell (0,0,0) first, then face/edge/corner neighbors to tighten distance bounds early.
  std::array<std::array<int64_t, 3>, 27> neighbor_offsets{};
  {
    size_t ni = 0;
    for (int64_t dz = -1; dz <= 1; ++dz)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dx = -1; dx <= 1; ++dx)
          neighbor_offsets[ni++] = {dx, dy, dz};
    std::sort(neighbor_offsets.begin(), neighbor_offsets.end(),
              [](const auto& a, const auto& b) {
                const int64_t da = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
                const int64_t db = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                return da < db;
              });
  }
  auto classify = [&](const Eigen::Vector3d& xyz, int& level, uint16_t& corridor) -> bool {
    if (!model) {
      level = 0;
      corridor = 0;
      return true;
    }
    if (vis_empty || (xyz.array() < vis_lo.array()).any() ||
        (xyz.array() > vis_hi.array()).any())
      return false;
    std::array<int64_t, 3> cell{};
    for (int j = 0; j < 3; ++j)
      cell[j] = std::clamp<int64_t>(int64_t(std::floor((xyz[j] - vis_lo[j]) / cell_m)), 0,
                                      vis_shape[j] - 1);
    const size_t idx = size_t((cell[0] * vis_shape[1] + cell[1]) * vis_shape[2] + cell[2]);
    uint8_t state = coarse[idx].load(std::memory_order_relaxed);
    if (state == 0xFF) {
      const Eigen::Vector3d c_world(vis_lo.x() + (cell[0] + .5) * cell_m,
                                    vis_lo.y() + (cell[1] + .5) * cell_m,
                                    vis_lo.z() + (cell[2] + .5) * cell_m);
      double best_dist = MaxPlyRange + 1.0;
      auto search_tier = [&](const auto& grid, double g_cell, double max_tier_dist,
                             double stop_dist) {
        const int64_t gx = int64_t(std::floor(c_world.x() / g_cell));
        const int64_t gy = int64_t(std::floor(c_world.y() / g_cell));
        const int64_t gz = int64_t(std::floor(c_world.z() / g_cell));
        for (const auto& off : neighbor_offsets) {
          if (best_dist <= stop_dist)
            break;
          const auto git = grid.find({gx + off[0], gy + off[1], gz + off[2]});
          if (git == grid.end())
            continue;
          for (const size_t vk : git->second) {
            const auto& view = views[vk];
            const double search_cap =
                (best_dist <= max_tier_dist) ? stop_dist : max_tier_dist;
            const double d_cap = search_cap + half_diag + 1e-6;
            if ((c_world - view.center).squaredNorm() > d_cap * d_cap)
              continue;
            const Eigen::Vector3d v = view.rotation * c_world + view.translation;
            const double dist = v.norm();
            const double eff_dist = std::max(0.0, dist - half_diag);
            if (eff_dist > max_tier_dist || eff_dist >= best_dist)
              continue;
            if (dist > half_diag) {
              const double rho = std::hypot(v.x(), v.y());
              const double theta = std::atan2(rho, v.z());
              const double alpha = std::asin(std::min(1.0, half_diag / dist));
              if (theta - alpha > half_fov)
                continue;
              Eigen::Vector3d probe = v;
              if (theta > half_fov && rho > 1e-12)
                probe = Eigen::Vector3d(v.x() / rho * sin_half_fov, v.y() / rho * sin_half_fov,
                                        cos_half_fov);
              const auto& cam = model->cameras[view.camera];
              const Eigen::Vector2d px = cam.Project(probe);
              const double margin_px =
                  std::max(cam.params[0], cam.params[1]) * half_diag / std::max(0.2, v.z());
              if (px.x() + margin_px < 0 || px.x() - margin_px >= cam.width ||
                  px.y() + margin_px < 0 || px.y() - margin_px >= cam.height)
                continue;
            }
            best_dist = eff_dist;
            if (best_dist <= stop_dist)
              break;
          }
        }
      };
      // Tier 1 (<= 10 m): resolves states 1 (<= 5 m) and 2 (<= 10 m) exactly without scanning far grids.
      search_tier(cam_grid_10, cam_cell_10, 10.0, CorridorNearRangeM);
      if (best_dist > 10.0) {
        // Tier 2 (<= 20 m): any hit resolves state 3 immediately.
        search_tier(cam_grid_20, cam_cell_20, 20.0, 20.0);
      }
      if (best_dist > 20.0) {
        // Tier 3 (<= 50 m): any hit <= 40 m resolves state 4 immediately; else <= 50 m gives state 5.
        search_tier(cam_grid, cam_cell_m, MaxPlyRange, 40.0);
      }
      if (best_dist <= CorridorNearRangeM)
        state = 1;
      else if (best_dist <= 10.0)
        state = 2;
      else if (best_dist <= 20.0)
        state = 3;
      else if (best_dist <= 40.0)
        state = 4;
      else if (best_dist <= MaxPlyRange)
        state = 5;
      else
        state = 0;
      coarse[idx].store(state, std::memory_order_relaxed);
    }
    if (!state)
      return false;
    level = (state <= 2) ? 0 : int(state - 2);
    corridor = (state == 1) ? 1 : 0;
    return true;
  };
  constexpr size_t kBucketIoBytes = 131072;
  std::vector<char> bucket_io_buf(size_t(kPlyBuckets) * kBucketIoBytes);
  std::vector<std::ofstream> buckets(kPlyBuckets);
  for (unsigned i = 0; i < kPlyBuckets; ++i) {
    buckets[i].rdbuf()->pubsetbuf(bucket_io_buf.data() + size_t(i) * kBucketIoBytes,
                                  std::streamsize(kBucketIoBytes));
    buckets[i].open(workspace / (Number(i) + ".bin"), std::ios::binary);
    if (!buckets[i])
      throw std::runtime_error("Cannot open LAS voxel bucket partition");
  }
  uint64_t accepted = 0, rejected = 0, culled = 0, rgb_max = 0, vertices = 0;
  constexpr uint64_t kEmptyAggKey = std::numeric_limits<uint64_t>::max();
  struct LocalAggTable {
    std::vector<Aggregate> slots;
    size_t count = 0;

    static uint64_t HashKey(uint64_t key) noexcept {
      key ^= key >> 33;
      key *= 0xff51afd7ed558ccdULL;
      key ^= key >> 33;
      return key;
    }
    static size_t NextPow2(size_t n) noexcept {
      size_t p = 1024;
      while (p < n)
        p <<= 1;
      return p;
    }
    void Reset(size_t expected_entries) {
      const size_t min_cap = NextPow2(std::max<size_t>(1024, expected_entries));
      if (slots.size() < min_cap)
        slots.resize(min_cap);
      for (auto& s : slots)
        s.key = kEmptyAggKey;
      count = 0;
    }
    void Rehash(size_t new_cap) {
      std::vector<Aggregate> next(new_cap);
      for (auto& s : next)
        s.key = kEmptyAggKey;
      const size_t mask = new_cap - 1;
      for (const auto& s : slots) {
        if (s.key == kEmptyAggKey)
          continue;
        size_t idx = size_t(HashKey(s.key)) & mask;
        while (next[idx].key != kEmptyAggKey)
          idx = (idx + 1) & mask;
        next[idx] = s;
      }
      slots.swap(next);
    }
    void InsertOrAdd(const Aggregate& a) {
      if ((count + 1) * 10 >= slots.size() * 6)
        Rehash(slots.size() * 2);
      const size_t mask = slots.size() - 1;
      size_t idx = size_t(HashKey(a.key)) & mask;
      for (;;) {
        auto& slot = slots[idx];
        if (slot.key == kEmptyAggKey) {
          slot = a;
          ++count;
          return;
        }
        if (slot.key == a.key) {
          Add(slot, a);
          return;
        }
        idx = (idx + 1) & mask;
      }
    }
  };
  struct SliceResult {
    std::array<std::vector<Aggregate>, kPlyBuckets> groups;
    uint64_t accepted = 0, rejected = 0, culled = 0, rgb_max = 0;
  };
  std::vector<LocalAggTable> slice_tables;
  std::vector<SliceResult> results;
  double bucket_write_s = 0.0;
  const auto scan_started = std::chrono::steady_clock::now();
  auto process_chunk = [&](uint64_t start, const std::vector<LasPoint>& block,
                           uint64_t total_records,
                           const std::vector<uint8_t>* drop_mask = nullptr) {
    const size_t total = block.size();
    const size_t slices =
        total >= 4096 ? size_t(std::clamp(n_workers, 1, 16)) : size_t(1);
    if (slice_tables.size() < slices)
      slice_tables.resize(slices);
    if (results.size() < slices)
      results.resize(slices);
    auto run_slice = [&](size_t s) {
      const size_t s_lo = total * s / slices;
      const size_t s_hi = total * (s + 1) / slices;
      auto& sr = results[s];
      sr.accepted = sr.rejected = sr.culled = sr.rgb_max = 0;
      for (auto& g : sr.groups)
        g.clear();
      auto& table = slice_tables[s];
      table.Reset(s_hi - s_lo);
      for (size_t k = s_lo; k < s_hi; ++k) {
        const auto& p = block[k];
        if (!KeepLasPoint(p) || (drop_mask && (*drop_mask)[k])) {
          ++sr.rejected;
          continue;
        }
        const auto xyz = LasCoordinates(h, p);
        int level = 0;
        uint16_t corridor = 0;
        if (!classify(xyz, level, corridor)) {
          ++sr.culled;
          continue;
        }
        ++sr.accepted;
        std::array<int64_t, 3> pcell{};
        for (int j = 0; j < 3; ++j) {
          pcell[j] = int64_t(std::floor(xyz[j] / voxel)) - lower[j];
          if (pcell[j] < 0 || pcell[j] >= shape[j])
            throw std::runtime_error("LAS coordinates exceed declared bounds");
        }
        uint64_t linear_key = 0;
        uint64_t sub = 0;
        if (model && level == 0) {
          const double fine_voxel = 0.5 * voxel;
          for (int j = 0; j < 3; ++j) {
            linear_key = linear_key * uint64_t(shape[j]) + uint64_t(pcell[j]);
            const int64_t fcell = int64_t(std::floor(xyz[j] / fine_voxel));
            const int64_t p_world_cell = pcell[j] + lower[j];
            const int sub_bit = int(std::clamp<int64_t>(fcell - 2 * p_world_cell, 0, 1));
            sub = (sub << 1) | uint64_t(sub_bit);
          }
        } else {
          for (int j = 0; j < 3; ++j)
            linear_key = linear_key * uint64_t(shape[j]) + (uint64_t(pcell[j]) >> level);
        }
        Aggregate a{};
        a.key = (uint64_t(level) << 60) | (linear_key << 3) | sub;
        if (a.key == kEmptyAggKey)
          throw std::runtime_error("LAS voxel key collided with sentinel");
        a.count = 1;
        a.corridor = corridor;
        a.min_lum = a.max_lum =
            uint16_t((77ULL * p.rgb[0] + 150ULL * p.rgb[1] + 29ULL * p.rgb[2]) >> 8);
        for (int j = 0; j < 3; ++j) {
          a.xyz[j] = p.raw[j];
          a.rgb[j] = p.rgb[j];
          sr.rgb_max = std::max<uint64_t>(sr.rgb_max, p.rgb[j]);
        }
        table.InsertOrAdd(a);
      }
      for (const auto& slot : table.slots) {
        if (slot.key != kEmptyAggKey)
          sr.groups[Bucket(slot.key)].push_back(slot);
      }
    };
    if (slices == 1)
      run_slice(0);
    else
      ParallelFor(slices, int(slices), 1, run_slice);

    for (size_t s = 0; s < slices; ++s) {
      const auto& sr = results[s];
      accepted += sr.accepted;
      rejected += sr.rejected;
      culled += sr.culled;
      rgb_max = std::max(rgb_max, sr.rgb_max);
    }
    const auto bw_started = std::chrono::steady_clock::now();
    const int write_threads = std::clamp(n_workers, 1, 16);
    ParallelFor(kPlyBuckets, write_threads, 4, [&](size_t i) {
      auto& stream = buckets[i];
      for (size_t s = 0; s < slices; ++s) {
        const auto& sr = results[s];
        if (sr.groups[i].empty())
          continue;
        stream.write(reinterpret_cast<const char*>(sr.groups[i].data()),
                     std::streamsize(sr.groups[i].size() * sizeof(Aggregate)));
        if (!stream)
          throw std::runtime_error("Cannot write LAS voxel partition");
      }
    });
    bucket_write_s +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - bw_started).count();
    const uint64_t end_pos = start + block.size();
    if (start == 0 || (end_pos / 10000000ULL) > (start / 10000000ULL) ||
        end_pos == total_records)
      Log("Native LAS initialization " + std::to_string(end_pos) + "/" +
          std::to_string(total_records));
  };
  if (reach_cache && model) {
    if (reach_cache->total_records != h.count || reach_cache->source_metadata != source)
      throw std::runtime_error("LAS reach cache does not match source LAS");
    const bool need_rgb = h.format == 2 || h.format == 3;
    if (need_rgb && !reach_cache->has_rgb)
      throw std::runtime_error("LAS reach cache is missing RGB channel data");
    const bool need_gps = bool(reach_point_filter) && reach_cache->has_gps_time &&
                          !reach_cache->gpstime_file.empty();
    rejected = reach_cache->excluded_count;
    culled = reach_cache->out_of_reach_count;
    {
      constexpr size_t kReachChunk = 4000000;
      struct ReachBatch {
        std::vector<LasPoint> points;
        uint64_t start = 0;
        bool ready = false;
      };
      std::array<ReachBatch, 2> slots;
      std::mutex mu;
      std::condition_variable cv_prod, cv_cons;
      bool done = false;
      bool stop = false;
      std::exception_ptr read_err;
      std::thread reader([&] {
        try {
          std::vector<char> coords_io(4ULL << 20);
          std::ifstream coords_in;
          coords_in.rdbuf()->pubsetbuf(coords_io.data(), std::streamsize(coords_io.size()));
          coords_in.open(reach_cache->coordinates_file, std::ios::binary);
          if (!coords_in)
            throw std::runtime_error("Cannot open LAS reach coordinate cache");
          std::vector<char> rgb_io(need_rgb ? (4ULL << 20) : 0);
          std::ifstream rgb_in;
          if (need_rgb) {
            rgb_in.rdbuf()->pubsetbuf(rgb_io.data(), std::streamsize(rgb_io.size()));
            rgb_in.open(reach_cache->rgb_file, std::ios::binary);
            if (!rgb_in)
              throw std::runtime_error("Cannot open LAS reach RGB cache");
          }
          std::vector<char> gps_io(need_gps ? (4ULL << 20) : 0);
          std::ifstream gps_in;
          if (need_gps) {
            gps_in.rdbuf()->pubsetbuf(gps_io.data(), std::streamsize(gps_io.size()));
            gps_in.open(reach_cache->gpstime_file, std::ios::binary);
            if (!gps_in)
              throw std::runtime_error("Cannot open LAS reach GPS time cache");
          }
          std::vector<std::array<int32_t, 3>> raw_buf(kReachChunk);
          std::vector<std::array<uint16_t, 3>> rgb_buf(need_rgb ? kReachChunk : 0);
          std::vector<float> gps_buf(need_gps ? kReachChunk : 0);
          uint64_t offset = 0;
          size_t slot_idx = 0;
          while (offset < reach_cache->kept_count) {
            {
              std::unique_lock<std::mutex> lock(mu);
              cv_prod.wait(lock, [&] { return stop || !slots[slot_idx].ready; });
              if (stop)
                return;
            }
            const size_t n =
                size_t(std::min<uint64_t>(kReachChunk, reach_cache->kept_count - offset));
            if (!coords_in.read(reinterpret_cast<char*>(raw_buf.data()),
                                std::streamsize(n * sizeof(std::array<int32_t, 3>))))
              throw std::runtime_error("Truncated LAS reach coordinate cache");
            if (need_rgb &&
                !rgb_in.read(reinterpret_cast<char*>(rgb_buf.data()),
                             std::streamsize(n * sizeof(std::array<uint16_t, 3>))))
              throw std::runtime_error("Truncated LAS reach RGB cache");
            if (need_gps &&
                !gps_in.read(reinterpret_cast<char*>(gps_buf.data()),
                             std::streamsize(n * sizeof(float))))
              throw std::runtime_error("Truncated LAS reach GPS time cache");
            auto& pts = slots[slot_idx].points;
            pts.resize(n);
            for (size_t i = 0; i < n; ++i) {
              pts[i].raw = raw_buf[i];
              pts[i].rgb = need_rgb ? rgb_buf[i] : std::array<uint16_t, 3>{127, 127, 127};
              pts[i].classification = 0;
              if (need_gps) {
                const float r = gps_buf[i];
                pts[i].gps_time = std::isfinite(r)
                                      ? (reach_cache->gps_t0 + double(r))
                                      : std::numeric_limits<double>::quiet_NaN();
              } else {
                pts[i].gps_time = 0.0;
              }
            }
            slots[slot_idx].start = offset;
            {
              std::lock_guard<std::mutex> lock(mu);
              slots[slot_idx].ready = true;
            }
            cv_cons.notify_one();
            offset += n;
            slot_idx ^= 1;
          }
        } catch (...) {
          std::lock_guard<std::mutex> lock(mu);
          if (!read_err)
            read_err = std::current_exception();
        }
        {
          std::lock_guard<std::mutex> lock(mu);
          done = true;
        }
        cv_cons.notify_all();
      });
      struct ReaderJoinGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& stop;
        std::thread& t;
        ~ReaderJoinGuard() {
          {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
          }
          cv.notify_all();
          if (t.joinable())
            t.join();
        }
      } reader_guard{mu, cv_prod, stop, reader};

      std::vector<uint8_t> reach_drop;
      size_t cons_idx = 0;
      for (;;) {
        {
          std::unique_lock<std::mutex> lock(mu);
          cv_cons.wait(lock, [&] {
            return slots[cons_idx].ready || done || read_err != nullptr;
          });
          if (read_err)
            std::rethrow_exception(read_err);
          if (!slots[cons_idx].ready && done)
            break;
        }
        const std::vector<uint8_t>* drop_ptr = nullptr;
        if (need_gps) {
          reach_point_filter(h, slots[cons_idx].points, reach_drop);
          drop_ptr = &reach_drop;
        }
        process_chunk(slots[cons_idx].start, slots[cons_idx].points, reach_cache->kept_count,
                      drop_ptr);
        {
          std::lock_guard<std::mutex> lock(mu);
          slots[cons_idx].ready = false;
        }
        cv_prod.notify_one();
        cons_idx ^= 1;
      }
      if (reader.joinable())
        reader.join();
      if (read_err)
        std::rethrow_exception(read_err);
    }
  } else {
    ScanLas(las, h, [&](uint64_t start, const std::vector<LasPoint>& block) {
      process_chunk(start, block, h.count);
    });
  }
  for (auto& stream : buckets) {
    stream.close();
    if (!stream)
      throw std::runtime_error("Incomplete voxel partition write");
  }
  const double scan_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - scan_started).count();
  std::vector<SliceResult>().swap(results);
  std::vector<LocalAggTable>().swap(slice_tables);
  if (!accepted)
    throw std::runtime_error("No usable LAS records for initialization");
  const bool rgb = h.format == 2 || h.format == 3;
  const double color_scale = rgb && rgb_max > 255 ? 255. / 65535. : 1.;
  Eigen::Vector3d minimum = Eigen::Vector3d::Constant(INFINITY),
                  maximum = Eigen::Vector3d::Constant(-INFINITY);
  const auto payload = workspace / "vertices.bin";
  enum class StreamKind { CoarseL0 = 0, CoarseRest = 1, FinePrimary = 2, FineExtra = 3 };
  struct BucketStream {
    std::vector<ScoredVertex> mem;
    fs::path disk_path;
    bool spilled = false;
  };
  struct BucketResult {
    std::array<BucketStream, 4> streams;
    uint64_t counts[4]{};
    uint64_t fine_l0 = 0;
    uint64_t fine_corridor = 0;
    std::array<uint64_t, 1024> coarse_hist{}, fine_extra_hist{};
  };
  std::vector<BucketResult> bucket_results(kPlyBuckets);
  std::atomic<uint64_t> mem_scored_total{0};
  constexpr uint64_t kMaxInMemScoredVertices = 64000000ULL;
  uint64_t coarse_l0_count = 0, coarse_rest_count = 0, fine_primary_count = 0,
           fine_extra_count = 0, fine_l0_count = 0, fine_corridor_count = 0;
  std::array<uint64_t, 1024> coarse_hist{}, fine_extra_hist{};
  double merge_s = 0.0;
  if (model) {
    const auto merge_started = std::chrono::steady_clock::now();
    std::atomic<uint64_t> coarse_l0_seen{0};
    const uint64_t fine_budget_limit =
        (model && cap_resolver) ? std::max<uint64_t>(1ULL, cap_resolver(1ULL << 40)) : MaxPlyPoints;
    auto make_scored = [&](const Aggregate& v, uint8_t lvl, bool is_corridor) -> ScoredVertex {
      ScoredVertex sv{};
      Eigen::Vector3d mean;
      for (int j = 0; j < 3; ++j)
        mean[j] = double(v.xyz[j]) / v.count * h.scale[j] + h.origin[j];
      if (h.converted)
        mean = h.frame.Apply(mean);
      for (int j = 0; j < 3; ++j) {
        const float xyz = float(mean[j]);
        std::memcpy(sv.vertex + j * 4, &xyz, 4);
        sv.vertex[24 + j] =
            uint8_t(std::clamp(std::nearbyint(double(v.rgb[j]) / v.count * color_scale), 0., 255.));
      }
      sv.level = lvl;
      sv.score_q = ComputeImportanceScoreQ(v, lvl, is_corridor, rgb, color_scale);
      const uint16_t raw_cnt = uint16_t(std::min<uint64_t>(v.count, 32767ULL));
      sv.flags_raw_count = uint16_t((raw_cnt << 1) | (is_corridor ? 1u : 0u));
      return sv;
    };
    const int merge_workers = std::clamp(n_workers, 1, 16);
    ParallelFor(kPlyBuckets, merge_workers, 1, [&](size_t i) {
      auto& br = bucket_results[i];
      std::array<std::vector<ScoredVertex>, 4> stage_bufs;
      std::array<std::ofstream, 4> spill_outs;
      std::array<std::vector<char>, 4> spill_io;
      auto flush_stage = [&](size_t k, bool force_spill) {
        auto& st = br.streams[k];
        auto& vec = stage_bufs[k];
        if (vec.empty() && !force_spill)
          return;
        if (!st.spilled && !force_spill) {
          const uint64_t cur = mem_scored_total.fetch_add(vec.size(), std::memory_order_relaxed);
          if (cur + vec.size() <= kMaxInMemScoredVertices) {
            st.mem.insert(st.mem.end(), vec.begin(), vec.end());
            vec.clear();
            return;
          }
          mem_scored_total.fetch_sub(vec.size(), std::memory_order_relaxed);
          force_spill = true;
        }
        if (force_spill && !st.spilled) {
          st.spilled = true;
          static constexpr const char* kSuffix[4] = {"cl", "cr", "fp", "fe"};
          st.disk_path =
              workspace / ("b-" + Number(unsigned(i)) + "-" + kSuffix[k] + ".bin");
          spill_io[k].resize(1ULL << 20);
          spill_outs[k].rdbuf()->pubsetbuf(spill_io[k].data(),
                                           std::streamsize(spill_io[k].size()));
          spill_outs[k].open(st.disk_path, std::ios::binary);
          if (!spill_outs[k])
            throw std::runtime_error("Cannot open bucket spill file");
          if (!st.mem.empty()) {
            spill_outs[k].write(reinterpret_cast<const char*>(st.mem.data()),
                                std::streamsize(st.mem.size() * sizeof(ScoredVertex)));
            mem_scored_total.fetch_sub(st.mem.size(), std::memory_order_relaxed);
            std::vector<ScoredVertex>().swap(st.mem);
          }
        }
        if (!vec.empty()) {
          spill_outs[k].write(reinterpret_cast<const char*>(vec.data()),
                              std::streamsize(vec.size() * sizeof(ScoredVertex)));
          if (!spill_outs[k])
            throw std::runtime_error("Cannot write bucket spill file");
          vec.clear();
        }
      };
      auto emit_sv = [&](size_t k, const ScoredVertex& sv) {
        stage_bufs[k].push_back(sv);
        ++br.counts[k];
        if (stage_bufs[k].size() >= 16384)
          flush_stage(k, false);
      };

      bool has_parent = false;
      uint64_t cur_parent = 0;
      Aggregate parent_agg{};
      std::vector<Aggregate> parent_children;
      parent_children.reserve(8);
      auto flush_parent = [&]() {
        if (!has_parent)
          return;
        const bool is_corridor = parent_agg.corridor != 0;
        br.fine_l0 += parent_children.size();
        if (is_corridor)
          br.fine_corridor += parent_children.size();

        const auto sv_coarse = make_scored(parent_agg, 0, is_corridor);
        emit_sv(size_t(StreamKind::CoarseL0), sv_coarse);
        ++br.coarse_hist[sv_coarse.score_q >> 6];

        if (coarse_l0_seen.load(std::memory_order_relaxed) < fine_budget_limit) {
          size_t primary_idx = 0;
          for (size_t c = 1; c < parent_children.size(); ++c) {
            if (parent_children[c].count > parent_children[primary_idx].count)
              primary_idx = c;
          }
          emit_sv(size_t(StreamKind::FinePrimary),
                  make_scored(parent_children[primary_idx], 0, is_corridor));
          for (size_t c = 0; c < parent_children.size(); ++c) {
            if (c == primary_idx)
              continue;
            const auto sv_extra = make_scored(parent_children[c], 0, is_corridor);
            emit_sv(size_t(StreamKind::FineExtra), sv_extra);
            ++br.fine_extra_hist[sv_extra.score_q >> 6];
          }
        }
        if ((br.counts[size_t(StreamKind::CoarseL0)] & 1023ULL) == 0)
          coarse_l0_seen.fetch_add(1024, std::memory_order_relaxed);
        parent_children.clear();
        has_parent = false;
      };
      MergeBucket(workspace / (Number(unsigned(i)) + ".bin"), workspace, [&](const Aggregate& v) {
        const uint8_t lvl = uint8_t(v.key >> 60);
        if (lvl == 0) {
          const uint64_t pkey = v.key >> 3;
          if (!has_parent || pkey != cur_parent) {
            flush_parent();
            cur_parent = pkey;
            parent_agg = v;
            has_parent = true;
          } else {
            Add(parent_agg, v);
          }
          parent_children.push_back(v);
        } else {
          flush_parent();
          const auto sv = make_scored(v, lvl, false);
          emit_sv(size_t(StreamKind::CoarseRest), sv);
          ++br.coarse_hist[sv.score_q >> 6];
        }
      });
      flush_parent();
      for (size_t k = 0; k < 4; ++k) {
        flush_stage(k, false);
        if (spill_outs[k].is_open()) {
          spill_outs[k].close();
          if (!spill_outs[k])
            throw std::runtime_error("Incomplete bucket spill write");
        }
      }
    });
    for (const auto& br : bucket_results) {
      coarse_l0_count += br.counts[size_t(StreamKind::CoarseL0)];
      coarse_rest_count += br.counts[size_t(StreamKind::CoarseRest)];
      fine_primary_count += br.counts[size_t(StreamKind::FinePrimary)];
      fine_extra_count += br.counts[size_t(StreamKind::FineExtra)];
      fine_l0_count += br.fine_l0;
      fine_corridor_count += br.fine_corridor;
      for (size_t b = 0; b < 1024; ++b) {
        coarse_hist[b] += br.coarse_hist[b];
        fine_extra_hist[b] += br.fine_extra_hist[b];
      }
    }
    vertices = coarse_l0_count + coarse_rest_count;
    merge_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - merge_started).count();
  } else {
    std::vector<char> dest_io(4ULL << 20);
    std::ofstream destination;
    destination.rdbuf()->pubsetbuf(dest_io.data(), std::streamsize(dest_io.size()));
    destination.open(payload, std::ios::binary);
    for (unsigned i = 0; i < kPlyBuckets; ++i)
      MergeBucket(workspace / (Number(i) + ".bin"), workspace, [&](const Aggregate& v) {
        std::array<uint8_t, 27> vertex{};
        Eigen::Vector3d mean;
        for (int j = 0; j < 3; ++j)
          mean[j] = double(v.xyz[j]) / v.count * h.scale[j] + h.origin[j];
        if (h.converted)
          mean = h.frame.Apply(mean);
        for (int j = 0; j < 3; ++j) {
          const float xyz = float(mean[j]);
          std::memcpy(vertex.data() + j * 4, &xyz, 4);
          minimum[j] = std::min(minimum[j], double(xyz));
          maximum[j] = std::max(maximum[j], double(xyz));
          vertex[24 + j] = uint8_t(
              std::clamp(std::nearbyint(double(v.rgb[j]) / v.count * color_scale), 0., 255.));
        }
        destination.write(reinterpret_cast<const char*>(vertex.data()), vertex.size());
        ++vertices;
      });
    destination.close();
    if (!destination)
      throw std::runtime_error("Incomplete PLY vertex write");
  }
  if (source != FileMetadata(las))
    throw std::runtime_error("LAS changed during initialization");
  const uint64_t ref_voxel_vertices = vertices;
  const uint64_t fine_voxel_vertices = fine_l0_count + coarse_rest_count;
  uint64_t effective_max_points = MaxPlyPoints;
  if (model && cap_resolver) {
    const uint64_t resolved_cap = cap_resolver(ref_voxel_vertices);
    effective_max_points = std::max<uint64_t>(1ULL, resolved_cap);
  }
  const uint64_t las_cap = effective_max_points;
  const bool fine_streams_complete =
      (fine_primary_count == coarse_l0_count) &&
      (fine_primary_count + fine_extra_count == fine_l0_count);
  const bool use_fine_all = model && (ref_voxel_vertices < las_cap) && fine_streams_complete;
  const uint64_t selected_total =
      model ? (use_fine_all ? fine_voxel_vertices : ref_voxel_vertices) : ref_voxel_vertices;
  uint64_t las_vertices =
      (model && selected_total > las_cap) ? las_cap : selected_total;
  const double effective_near_voxel = use_fine_all ? 0.5 * voxel : voxel;
  const char* subsampling_mode = "all";
  if (model) {
    if (use_fine_all)
      subsampling_mode =
          (fine_voxel_vertices > las_cap) ? "adaptive_near_fine_coverage" : "adaptive_near_fine";
    else
      subsampling_mode = (ref_voxel_vertices > las_cap) ? "importance_tiered" : "all";
  }
  uint64_t stray_points_culled = 0;
  uint64_t total_vertices = las_vertices;
  std::vector<Eigen::Vector3d> roi_samples;
  std::array<uint64_t, 4> tier_points{};
  uint64_t corridor_points = 0;

  Json init_shards_summary = nullptr;
  if (model && !init_shards_dir.empty() && ref_voxel_vertices > 0 &&
      (ref_voxel_vertices > las_cap || force_init_shards)) {
    if (!std::isfinite(init_shard_tile_m) || init_shard_tile_m <= 0.0)
      throw std::invalid_argument("init_shard_tile_m must be finite and positive");
    const fs::path pending_shards = workspace / "init_shards_pending";
    fs::create_directories(pending_shards);
    struct TileKeyHash {
      size_t operator()(uint64_t k) const noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return size_t(k);
      }
    };
    struct TileAcc {
      InitShardTileMeta meta{};
      std::vector<uint8_t> staging;
      bool created = false;
    };
    std::unordered_map<uint64_t, TileAcc, TileKeyHash> tile_map;
    size_t staged_records_total = 0;
    constexpr size_t kPerTileFlushRecords = 4096u;
    constexpr size_t kGlobalFlushRecords = 524288u;  // ~7.5 MiB bounded staging RAM

    auto flush_tile = [&](TileAcc& acc) {
      if (acc.staging.empty())
        return;
      const fs::path tile_file =
          pending_shards / InitShardTileFilename(acc.meta.gx, acc.meta.gy);
      const auto mode = std::ios::binary | (acc.created ? std::ios::app : std::ios::trunc);
      std::ofstream out(tile_file, mode);
      if (!out)
        throw std::runtime_error("Cannot open init shard tile for write: " + tile_file.u8string());
      out.write(reinterpret_cast<const char*>(acc.staging.data()),
                static_cast<std::streamsize>(acc.staging.size()));
      out.close();
      if (!out)
        throw std::runtime_error("Failed writing init shard tile: " + tile_file.u8string());
      acc.created = true;
      staged_records_total -= acc.staging.size() / kInitShardRecordBytes;
      acc.staging.clear();
    };

    Eigen::Vector3d shard_min = Eigen::Vector3d::Constant(INFINITY);
    Eigen::Vector3d shard_max = Eigen::Vector3d::Constant(-INFINITY);
    uint64_t shard_total_points = 0;
    std::vector<ScoredVertex> shard_read_buf(131072u);

    auto append_scored_slice = [&](const ScoredVertex* data, size_t n) {
      for (size_t k = 0; k < n; ++k) {
        const uint8_t* v = data[k].vertex;
        float xyz[3];
        std::memcpy(xyz, v, sizeof(xyz));
        if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
          continue;
        const int32_t gx = static_cast<int32_t>(std::floor(double(xyz[0]) / init_shard_tile_m));
        const int32_t gy = static_cast<int32_t>(std::floor(double(xyz[1]) / init_shard_tile_m));
        const uint64_t key =
            (static_cast<uint64_t>(static_cast<uint32_t>(gx)) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(gy));
        auto it = tile_map.find(key);
        if (it == tile_map.end()) {
          TileAcc acc;
          acc.meta.gx = gx;
          acc.meta.gy = gy;
          acc.meta.z_min = xyz[2];
          acc.meta.z_max = xyz[2];
          acc.meta.point_count = 0;
          it = tile_map.emplace(key, std::move(acc)).first;
        }
        auto& acc = it->second;
        acc.meta.z_min = std::min(acc.meta.z_min, xyz[2]);
        acc.meta.z_max = std::max(acc.meta.z_max, xyz[2]);
        ++acc.meta.point_count;
        const size_t off = acc.staging.size();
        acc.staging.resize(off + kInitShardRecordBytes);
        std::memcpy(acc.staging.data() + off, v, 12u);
        std::memcpy(acc.staging.data() + off + 12u, v + 24u, 3u);
        ++staged_records_total;
        ++shard_total_points;
        for (int axis = 0; axis < 3; ++axis) {
          shard_min[axis] = std::min(shard_min[axis], double(xyz[axis]));
          shard_max[axis] = std::max(shard_max[axis], double(xyz[axis]));
        }
        if (acc.staging.size() >= kPerTileFlushRecords * kInitShardRecordBytes)
          flush_tile(acc);
        if (staged_records_total >= kGlobalFlushRecords) {
          std::vector<TileAcc*> dirty;
          dirty.reserve(tile_map.size());
          for (auto& kv : tile_map) {
            if (!kv.second.staging.empty())
              dirty.push_back(&kv.second);
          }
          std::sort(dirty.begin(), dirty.end(), [](const TileAcc* a, const TileAcc* b) {
            return a->staging.size() > b->staging.size();
          });
          const size_t target_records = kGlobalFlushRecords / 2u;
          for (TileAcc* acc_ptr : dirty) {
            if (staged_records_total <= target_records)
              break;
            flush_tile(*acc_ptr);
          }
        }
      }
    };

    for (const StreamKind sk : {StreamKind::CoarseL0, StreamKind::CoarseRest}) {
      for (size_t i = 0; i < kPlyBuckets; ++i) {
        const auto& st = bucket_results[i].streams[size_t(sk)];
        if (!st.spilled) {
          if (!st.mem.empty())
            append_scored_slice(st.mem.data(), st.mem.size());
        } else {
          const uint64_t bytes = fs::file_size(st.disk_path);
          if (bytes % sizeof(ScoredVertex) != 0)
            throw std::runtime_error("Truncated scored PLY vertex cache during shard export");
          uint64_t remaining = bytes / sizeof(ScoredVertex);
          std::ifstream in(st.disk_path, std::ios::binary);
          while (remaining > 0) {
            const size_t chunk_n = size_t(std::min<uint64_t>(remaining, shard_read_buf.size()));
            if (!in.read(reinterpret_cast<char*>(shard_read_buf.data()),
                         std::streamsize(chunk_n * sizeof(ScoredVertex))))
              throw std::runtime_error("Cannot read scored PLY vertex cache during shard export");
            remaining -= chunk_n;
            append_scored_slice(shard_read_buf.data(), chunk_n);
          }
        }
      }
    }
    InitShardIndex shard_index;
    shard_index.tile_size_m = init_shard_tile_m;
    shard_index.total_points = shard_total_points;
    if (shard_total_points > 0) {
      shard_index.world_min = {shard_min.x(), shard_min.y(), shard_min.z()};
      shard_index.world_max = {shard_max.x(), shard_max.y(), shard_max.z()};
    }
    shard_index.tiles.reserve(tile_map.size());
    for (auto& kv : tile_map) {
      flush_tile(kv.second);
      if (kv.second.meta.point_count > 0)
        shard_index.tiles.push_back(kv.second.meta);
    }
    std::sort(shard_index.tiles.begin(), shard_index.tiles.end(),
              [](const InitShardTileMeta& a, const InitShardTileMeta& b) {
                return a.gx < b.gx || (a.gx == b.gx && a.gy < b.gy);
              });
    if (shard_total_points > 0) {
      WriteInitShardIndex(pending_shards / "index.bin", shard_index);
      if (const auto parent = init_shards_dir.parent_path(); !parent.empty())
        fs::create_directories(parent);
      RemoveAll(init_shards_dir);
      PublishDirectory(pending_shards, init_shards_dir);
      init_shards_summary = {{"format", "gsis_v1"},
                             {"tile_size_m", init_shard_tile_m},
                             {"tiles", shard_index.tiles.size()},
                             {"points", shard_index.total_points},
                             {"diffuse_recolored", false}};
    }
  }

  if (model) {
    // Release unused stream buffers before allocating the output vertex buffer.
    for (auto& br : bucket_results) {
      if (use_fine_all) {
        std::vector<ScoredVertex>().swap(br.streams[size_t(StreamKind::CoarseL0)].mem);
      } else {
        std::vector<ScoredVertex>().swap(br.streams[size_t(StreamKind::FinePrimary)].mem);
        std::vector<ScoredVertex>().swap(br.streams[size_t(StreamKind::FineExtra)].mem);
      }
    }
  }
  std::vector<uint8_t> local_ply_buf;
  std::vector<uint8_t>* target_buf = out_vertices_buf;
  if (model && !target_buf)
    target_buf = &local_ply_buf;
  if (target_buf)
    target_buf->resize(size_t(total_vertices) * 27ULL);
  size_t emit_byte_offset = 0;

  double subsample_s = 0.0;
  double stray_cull_s = 0.0;
  if (model) {
    const auto subsample_started = std::chrono::steady_clock::now();
    minimum = Eigen::Vector3d::Constant(INFINITY);
    maximum = Eigen::Vector3d::Constant(-INFINITY);
    auto compute_bin_targets = [](const std::array<uint64_t, 1024>& hist,
                                  uint64_t cap) -> std::array<uint64_t, 1024> {
      std::array<uint64_t, 1024> target{};
      if (cap == 0)
        return target;
      std::array<double, 1024> weight{};
      for (size_t b = 0; b < 1024; ++b)
        weight[b] = std::max(0.08, (double(b) + 0.5) / 1024.0);
      double lo = 0.0, hi = 64.0;
      for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        double est = 0.0;
        for (size_t b = 0; b < 1024; ++b)
          if (hist[b] > 0)
            est += double(hist[b]) * std::min(1.0, mid * weight[b]);
        if (est < double(cap))
          lo = mid;
        else
          hi = mid;
      }
      const double alpha = 0.5 * (lo + hi);
      std::vector<std::pair<double, size_t>> frac;
      frac.reserve(1024);
      uint64_t assigned = 0;
      for (size_t b = 0; b < 1024; ++b) {
        if (hist[b] == 0)
          continue;
        const double exact = double(hist[b]) * std::min(1.0, alpha * weight[b]);
        const uint64_t base = std::min(hist[b], uint64_t(std::floor(exact)));
        target[b] = base;
        assigned += base;
        if (base < hist[b])
          frac.emplace_back(exact - double(base), b);
      }
      std::sort(frac.begin(), frac.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t k = 0; k < frac.size() && assigned < cap; ++k) {
        const size_t b = frac[k].second;
        if (target[b] < hist[b]) {
          ++target[b];
          ++assigned;
        }
      }
      for (size_t b = 0; b < 1024 && assigned < cap; ++b) {
        const uint64_t add = std::min(hist[b] - target[b], cap - assigned);
        target[b] += add;
        assigned += add;
      }
      for (size_t b = 1024; b > 0 && assigned > cap; --b) {
        const size_t idx = b - 1;
        const uint64_t sub_cnt = std::min(target[idx], assigned - cap);
        target[idx] -= sub_cnt;
        assigned -= sub_cnt;
      }
      return target;
    };

    const bool subsample_fine_extra = use_fine_all && (fine_voxel_vertices > las_cap);
    const bool subsample_coarse = !use_fine_all && (ref_voxel_vertices > las_cap);
    std::array<uint64_t, 1024> target{};
    const std::array<uint64_t, 1024>* active_hist = nullptr;
    if (subsample_fine_extra) {
      active_hist = &fine_extra_hist;
      target = compute_bin_targets(fine_extra_hist, las_cap - ref_voxel_vertices);
    } else if (subsample_coarse) {
      active_hist = &coarse_hist;
      target = compute_bin_targets(coarse_hist, las_cap);
    }
    std::array<uint64_t, 1024> acc{};
    uint64_t emitted = 0;
    std::vector<uint8_t> emitted_meta(size_t(las_vertices), 0u);
    std::vector<ScoredVertex> spill_read_buf(131072);

    auto emit_stream = [&](StreamKind kind, bool apply_subsample) {
      const size_t sk = size_t(kind);
      uint8_t* dst = target_buf->data();
      auto consume_slice = [&](const ScoredVertex* data, size_t n) {
        for (size_t k = 0; k < n; ++k) {
          const auto& sv = data[k];
          if (apply_subsample) {
            const size_t b = sv.score_q >> 6;
            acc[b] += target[b];
            if (acc[b] < (*active_hist)[b])
              continue;
            acc[b] -= (*active_hist)[b];
          }
          std::memcpy(dst + emit_byte_offset, sv.vertex, 27);
          emit_byte_offset += 27;
          const uint8_t lvl = std::min<uint8_t>(sv.level, 3u);
          const uint8_t is_corr = uint8_t(sv.flags_raw_count & 1u);
          const uint8_t low_cnt = uint8_t(((sv.flags_raw_count >> 1) <= 2u) ? 1u : 0u);
          emitted_meta[size_t(emitted)] = uint8_t(lvl | (is_corr << 2) | (low_cnt << 3));
          ++emitted;
        }
      };
      for (size_t i = 0; i < kPlyBuckets; ++i) {
        auto& st = bucket_results[i].streams[sk];
        if (!st.spilled) {
          if (!st.mem.empty()) {
            consume_slice(st.mem.data(), st.mem.size());
            std::vector<ScoredVertex>().swap(st.mem);
          }
        } else {
          const uint64_t bytes = fs::file_size(st.disk_path);
          if (bytes % sizeof(ScoredVertex) != 0)
            throw std::runtime_error("Truncated scored PLY vertex cache");
          uint64_t remaining = bytes / sizeof(ScoredVertex);
          std::ifstream in(st.disk_path, std::ios::binary);
          while (remaining > 0) {
            const size_t chunk_n = size_t(std::min<uint64_t>(remaining, spill_read_buf.size()));
            if (!in.read(reinterpret_cast<char*>(spill_read_buf.data()),
                         std::streamsize(chunk_n * sizeof(ScoredVertex))))
              throw std::runtime_error("Cannot read scored PLY vertex cache");
            remaining -= chunk_n;
            consume_slice(spill_read_buf.data(), chunk_n);
          }
        }
      }
    };

    if (las_vertices > 0) {
      if (use_fine_all) {
        // Coverage-first hierarchy: every 5 cm parent & far voxel is guaranteed its primary
        // representative before surplus budget refines near voxels to 0.5x.
        emit_stream(StreamKind::FinePrimary, false);
        emit_stream(StreamKind::FineExtra, subsample_fine_extra);
        emit_stream(StreamKind::CoarseRest, false);
      } else {
        emit_stream(StreamKind::CoarseL0, subsample_coarse);
        emit_stream(StreamKind::CoarseRest, subsample_coarse);
      }
    }
    if (emitted != las_vertices || emit_byte_offset != target_buf->size())
      throw std::runtime_error("Unexpected PLY subsample count");
    subsample_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - subsample_started).count();

    const auto stray_started = std::chrono::steady_clock::now();
    stray_points_culled =
        CullIsolatedPlyVertices(*target_buf, emitted_meta, effective_near_voxel, voxel);
    las_vertices = uint64_t(emitted_meta.size());
    total_vertices = las_vertices;
    stray_cull_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - stray_started).count();

    const uint64_t roi_stride = std::max<uint64_t>(1ULL, las_vertices / 250000ULL);
    roi_samples.reserve(size_t(std::min<uint64_t>(las_vertices, 255000ULL)));
    const uint8_t* kept_src = target_buf->data();
    for (uint64_t k = 0; k < las_vertices; ++k) {
      float xyz[3];
      std::memcpy(xyz, kept_src + size_t(k) * 27ULL, sizeof(xyz));
      for (int j = 0; j < 3; ++j) {
        minimum[j] = std::min(minimum[j], double(xyz[j]));
        maximum[j] = std::max(maximum[j], double(xyz[j]));
      }
      if (k % roi_stride == 0)
        roi_samples.emplace_back(double(xyz[0]), double(xyz[1]), double(xyz[2]));
      const uint8_t m = emitted_meta[size_t(k)];
      ++tier_points[m & 0x03u];
      if ((m & 0x04u) != 0)
        ++corridor_points;
    }
  }

  RoiCropBox roi_box;
  Json roi = nullptr;
  if (model) {
    const auto roi_started = std::chrono::steady_clock::now();
    roi = ComputeRoiCropBox(roi_samples, cam_centers, &roi_box);
    if (on_roi_ready)
      on_roi_ready(roi_box);
    const double roi_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - roi_started).count();
    (void)scan_s;
    (void)bucket_write_s;
    (void)merge_s;
    (void)subsample_s;
    (void)stray_cull_s;
    (void)roi_s;
    Log("LAS PLY timing: scan=" + std::to_string(scan_s) + "s (bucket_write=" +
        std::to_string(bucket_write_s) + "s), merge=" + std::to_string(merge_s) +
        "s, subsample=" + std::to_string(subsample_s) + "s, stray_cull=" +
        std::to_string(stray_cull_s) + "s (" + std::to_string(stray_points_culled) +
        " culled), roi=" + std::to_string(roi_s) + "s");
  }

  total_vertices = las_vertices;

  uint64_t ply_size_bytes = 0;
  if (!out_vertices_buf) {
    const auto pending = workspace / "points3D.ply";
    {
      std::vector<char> final_io(4ULL << 20);
      std::ofstream final;
      final.rdbuf()->pubsetbuf(final_io.data(), std::streamsize(final_io.size()));
      final.open(pending, std::ios::binary);
      const std::string hdr = Header(total_vertices);
      final.write(hdr.data(), std::streamsize(hdr.size()));
      if (model) {
        if (!local_ply_buf.empty())
          final.write(reinterpret_cast<const char*>(local_ply_buf.data()),
                      std::streamsize(local_ply_buf.size()));
      } else {
        std::ifstream data(payload, std::ios::binary);
        final << data.rdbuf();
      }
      final.close();
      if (!final)
        throw std::runtime_error("Incomplete PLY write");
    }
    VerifyInitializationPly(pending, total_vertices);
    PublishFile(pending, output);
    ply_size_bytes = fs::file_size(output);
  }
  vertices = total_vertices;
  // Only this invocation's newly created scratch directory is removed after publication.
  workspace_guard.armed = false;
  if (fs::weakly_canonical(workspace).parent_path() != fs::weakly_canonical(output.parent_path()))
    throw std::runtime_error("Unexpected voxel workspace location");
  RemoveAll(workspace);
  Json result = {{"source", "las"},
                 {"source_las_file", source},
                 {"source_point_count", h.count},
                 {"accepted_records", accepted},
                 {"excluded_withheld_or_noise", rejected},
                 {"points", vertices},
                 {"stray_points_culled", stray_points_culled},
                 {"voxel_size_m", voxel},
                 {"sampling",
                  model ? ("registered camera frustums (<=50 m), coverage-first distance-tiered "
                           "voxels (adaptive near 0.5x/1x, 2x/4x/8x at 10/20/40/50 m), capped at " +
                           std::to_string(effective_max_points))
                        : "all non-withheld, non-class-7 LAS records; one centroid per voxel"},
                 {"color", "voxel mean of LAS RGB; auto-detect 8/16-bit range; gray if absent"},
                 {"normals", "zero"},
                 {"coordinate_frame", h.converted ? h.metadata.at("frame") : Json("input_las_xyz")},
                 {"rgb_encoding",
                  rgb ? (rgb_max > 255 ? "uint16_0_65535" : "uint16_0_255") : "absent_gray_127"},
                 {"bounds_min", {minimum.x(), minimum.y(), minimum.z()}},
                 {"bounds_max", {maximum.x(), maximum.y(), maximum.z()}},
                 {"ply_size_bytes", ply_size_bytes}};
  if (model) {
    result["culled_out_of_view"] = culled;
    result["voxel_points_before_cap"] = ref_voxel_vertices;
    result["near_voxel_size_m"] = effective_near_voxel;
    result["fine_voxel_points"] = fine_voxel_vertices;
    result["corridor_radius_m"] = CorridorNearRangeM;
    result["corridor_voxel_points"] = fine_corridor_count;
    result["corridor_points"] = corridor_points;
    result["subsampling_mode"] = subsampling_mode;
    result["tier_points"] = {tier_points[0], tier_points[1], tier_points[2], tier_points[3]};
    result["max_range_m"] = MaxPlyRange;
    result["max_points"] = effective_max_points;
    if (!init_shards_summary.is_null())
      result["init_shards"] = std::move(init_shards_summary);
    if (!roi.is_null())
      result["roi_cropbox"] = std::move(roi);
  }
  return result;
}

}  // namespace geosun
