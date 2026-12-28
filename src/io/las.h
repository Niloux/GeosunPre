#pragma once
#include <Eigen/Core>
#include <functional>

#include "core/runtime.h"
#include "geometry/camera.h"
namespace geosun {
struct Reconstruction;

struct LasHeader {
  uint32_t count = 0, offset = 0;
  uint16_t record_size = 0;
  uint8_t format = 0;
  Eigen::Vector3d scale, origin;
  // Declared bounds of the file coordinates, and the bounds after frame in the working frame.
  Eigen::Vector3d file_lower, file_upper, lower, upper;
  // File coordinates to the working frame; identity unless the LAS was converted.
  Similarity frame;
  bool converted = false;
  Json metadata;
};
struct LasPoint {
  std::array<int32_t, 3> raw{};
  std::array<uint16_t, 3> rgb{};
  uint8_t classification = 0;
  double gps_time = 0;
};
struct RoiCropBox {
  Eigen::Vector3d min = Eigen::Vector3d::Zero();
  Eigen::Vector3d max = Eigen::Vector3d::Zero();
  double yaw_rad = 0.0;
  bool valid = false;
};
// Compact kept LAS coordinates (and optional RGB) captured during LasSurfelCache construction so
// ExportLasPly can skip a second full-file LAS read.
struct LasReachData {
  fs::path coordinates_file;
  fs::path rgb_file;
  fs::path gpstime_file;
  fs::path cleanup_dir;
  Json source_metadata;
  uint64_t total_records = 0;
  uint64_t kept_count = 0;
  uint64_t excluded_count = 0;
  uint64_t out_of_reach_count = 0;
  double gps_t0 = 0.0;
  bool has_rgb = false;
  bool has_gps_time = false;
  // Working-frame AABB of kept coordinates (accounts for in-place LasDriftWarp displacements).
  Eigen::Vector3d bounds_lower = Eigen::Vector3d::Zero();
  Eigen::Vector3d bounds_upper = Eigen::Vector3d::Zero();
  bool has_bounds = false;

  LasReachData() = default;
  LasReachData(const LasReachData&) = delete;
  LasReachData& operator=(const LasReachData&) = delete;
  ~LasReachData() {
    std::error_code ec;
    if (!coordinates_file.empty())
      fs::remove(coordinates_file, ec);
    if (!rgb_file.empty())
      fs::remove(rgb_file, ec);
    if (!gpstime_file.empty())
      fs::remove(gpstime_file, ec);
    if (!cleanup_dir.empty())
      fs::remove(cleanup_dir, ec);
  }
};
bool KeepLasPoint(const LasPoint& point);
Eigen::Vector3d LasCoordinates(const LasHeader& header, const LasPoint& point);
LasHeader ReadLasHeader(const fs::path& path);
// Takes the LAS records into the working frame through a rigid (unit-scale) similarity.
void ConvertLasFrame(LasHeader& header, const Similarity& frame, const std::string& name);
void ScanLas(const fs::path& path, const LasHeader& header,
             const std::function<void(uint64_t, const std::vector<LasPoint>&)>& consume);
// Rechecks local query points against the full LAS using a 27-neighbor spatial hash grid of side
// cell_size. For each query i, sets out_resolved[i] = 1 as soon as squared distance <= max_tol[i]^2
// (skipping later chunks for i) and writes sqrt(best_sq[i]) to out_best_dist[i] (INFINITY if none).
void RecheckLasSupportDistances(const fs::path& las, const LasHeader& header,
                                const Eigen::Vector3d& origin,
                                const std::vector<Eigen::Vector3d>& local_queries,
                                double cell_size, const std::vector<double>& max_tol,
                                std::vector<double>& out_best_dist,
                                std::vector<uint8_t>& out_resolved);
std::vector<Eigen::Vector3d> SampleLas(const fs::path& path, const LasHeader& header,
                                       Json& metadata, size_t maximum = 1500000,
                                       const fs::path& cache_path = {});
Json ExportLasPly(
    const fs::path& las, const LasHeader& header, const fs::path& output, double voxel = .05,
    const Reconstruction* model = nullptr,
    const std::function<uint64_t(uint64_t voxel_points)>& cap_resolver = {},
    const std::function<void(const RoiCropBox&)>& on_roi_ready = {},
    const LasReachData* reach_cache = nullptr, int workers = 0,
    std::vector<uint8_t>* out_vertices_buf = nullptr,
    const std::function<void(const LasHeader&, const std::vector<LasPoint>&,
                             std::vector<uint8_t>&)>& reach_point_filter = {},
    const fs::path& init_shards_dir = {}, double init_shard_tile_m = 50.0,
    bool force_init_shards = false);
void VerifyInitializationPly(const fs::path& path, uint64_t points);
}  // namespace geosun
