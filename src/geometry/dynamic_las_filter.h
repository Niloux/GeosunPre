#pragma once
#include "core/image.h"
#include "core/runtime.h"
#include "geometry/model.h"
#include "gpu/device.h"
#include "io/las.h"
#include "io/scene.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace geosun {

struct DynamicLasFilterStats {
  bool enabled = false;
  bool synced_gps_time = false;
  std::string clock_mode = "none";  // "week_seconds" | "adjusted_gps" | "full_gps" | "unsynced" | "none"
  uint64_t culled_near_camera = 0;
  uint64_t culled_sync_mask = 0;
  uint64_t total_tested = 0;
  uint64_t voxel_table_overflow = 0;
  Json ToJson() const;
};

// Filters transient dynamic LAS points (e.g. scanned pedestrians / seated people) and simultaneous
// near-camera self-hits during LAS ingestion using rigid-rig capture invariance, foreground static
// depth-occlusion gating, and 3D spatial voxel multi-episode solid-angle consensus:
//   1) Simultaneous near-camera self-hits (|t_cam - t_P| <= kSyncWindowSec, dist < kNearCameraRadiusM)
//      are always culled first.
//   2) Per-frame coarse static z-buffers (built only from confident 3x3 interior static hits) mask
//      out camera frames whose line of sight to a 3D point is blocked by a closer static wall/pillar,
//      preventing foreground walls from granting false static immunity to dynamic objects behind them.
//   3) When primed globally over the kept in-reach scan (PrimeFromPackedCache),
//      6 cm 3D spatial voxels accumulate unoccluded 1/d^2 solid-angle evidence across temporal
//      episode bins: voxels confirmed static at close/medium range (<= kCloseRangeMaxM) during any
//      dynamic-free episode (e.g. an empty bench before people sit down) are protected as permanent
//      static geometry, while transient dynamic voxels missed by far-range (> kCloseRangeMaxM)
//      segmentation are culled consistently across all passes and voxel-deduped surfels.
class DynamicLasFilter {
 public:
  static constexpr int kVersion = 2;
  static constexpr double kNearCameraRadiusM = 0.30;
  static constexpr double kSyncWindowSec = 0.60;
  static constexpr int kMaskMaxSize = 512;
  static constexpr int kZBufMaxSize = 256;
  static constexpr double kVoxelSizeM = 0.06;
  static constexpr double kCloseRangeMaxM = 8.50;
  static constexpr double kSegReliableRangeM = 5.50;
  static constexpr double kMaxClusterRadiusM = 0.75;
  static constexpr double kMaxOcclusionRangeM = 50.0;
  static constexpr double kMaxEpisodeBridgeSec = 180.0;
  static constexpr double kEpisodePadSec = 3.50;
  static constexpr double kTransientPadSec = 0.75;

  DynamicLasFilter(const Scene& scene, const Reconstruction& uncropped_model,
                   const fs::path& masks_dir, double time_offset_s = 0.0);

  // Evaluates one ScanLas chunk in parallel; writes 1 to out_drop[i] when point i should be culled.
  // On first call for a LAS header, auto-detects GPS clock mode (week_seconds / adjusted_gps /
  // full_gps); if < 10% points overlap camera span or gps_time is absent, disables sync culling.
  void FilterChunk(const LasHeader& header, const std::vector<LasPoint>& chunk,
                   std::vector<uint8_t>& out_drop, int workers = 0);

  // Globally primes clock mode, per-frame foreground static occlusion z-buffers, and the 6 cm 3D
  // multi-episode dynamic voxel set from packed Vec3i coordinates and float relative GPS times
  // (t = gps_t0 + rel_t). Safe to call once before concurrent const filtering.
  void PrimeFromPackedCache(const LasHeader& header, const fs::path& coords_path,
                            const fs::path& gpstime_path, double gps_t0, uint64_t count,
                            int workers = 0);

  bool IsPrimed() const { return voxel_table_primed_; }
  size_t DynamicClusterCount() const noexcept { return dynamic_clusters_.size(); }

  // Projects 3D dynamic voxel clusters that are temporally active at image_id's capture timestamp
  // onto grid_cam (255 = active unoccluded dynamic occluder, 0 = static/inactive), enforcing
  // strict foreground static depth-occlusion shielding from both synchronous FrameEntry::static_zbuf
  // and optional 3x3 static_las_depth so foreground pillars/walls and empty-pass static scenes
  // suffer zero false masking while far-pass 2D segmentation misses are consistently masked.
  Image BuildDynamicOcclusionGrid(uint32_t image_id, const Camera& grid_cam, const Pose& pose,
                                  const Eigen::Vector3d* rs_omega = nullptr, int rs_axis = 1,
                                  const Image* static_las_depth = nullptr,
                                  const Eigen::Vector3d* rs_moved = nullptr) const;

  // Probes relative GPS timestamp intervals {min_t, max_t} (t = gps_t0 + interval.x) to lock
  // clock mode once before concurrent const filtering across ExportLasPly and ApplyDynamicFilter.
  bool ClockChecked() const { return clock_checked_; }
  void FinalizeClockCheckUnsynced() noexcept;
  void PrepareClockModeFromRelIntervals(const LasHeader& header, double gps_t0,
                                        const Vec2f* gps_intervals, size_t count);

  // Thread-safe const filtering over packed Vec3i coordinates + float relative GPS timestamps.
  void FilterPackedPointsConst(const LasHeader& header, const void* raw_base, size_t stride_bytes,
                               double gps_t0, const float* gps_rel, size_t count,
                               std::vector<uint8_t>& out_drop, uint64_t& out_near,
                               uint64_t& out_sync, int workers = 0) const;

  // Thread-safe const filtering over raw coordinates (stride_bytes >= 12) + observed relative GPS
  // intervals {min_t, max_t}. Drops a point only when every observed endpoint (min_t, and max_t
  // if distinct) is dynamically culled — culling standing/slowly-moving dynamic objects spanning
  // arbitrarily long durations while preserving multi-pass static surfaces.
  void FilterRawPointsFromRelIntervals(const LasHeader& header, const void* raw_base,
                                       size_t stride_bytes, double gps_t0,
                                       const Vec2f* gps_intervals, size_t count,
                                       std::vector<uint8_t>& out_drop, uint64_t& out_near,
                                       uint64_t& out_sync, int workers = 0) const;

  // Thread-safe const filtering over LasPoint chunks (clock mode must be prepared beforehand).
  void FilterPointsConst(const LasHeader& header, const std::vector<LasPoint>& chunk,
                         std::vector<uint8_t>& out_drop, uint64_t& out_near, uint64_t& out_sync,
                         int workers = 0) const;

  void AccumulateStats(uint64_t tested, uint64_t near_culled, uint64_t sync_culled);

  DynamicLasFilterStats Stats() const;

 private:
  struct FrameEntry {
    uint32_t image_id = 0;
    uint32_t camera = 0;
    double week_sec = 0.0;
    double full_gps = 0.0;
    double sort_time = 0.0;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    // Quad-state downsampled mask:
    //   0 = confident static interior (3x3 non-dynamic),
    //   1 = dynamic (mask==0 in valid non-rig),
    //   2 = out of valid domain or rig-occluded (unobservable),
    //   3 = static 1-grid-px border adjacent to dynamic state==1.
    // Empty when mask file is absent.
    int width = 0;
    int height = 0;
    std::vector<uint8_t> tri_mask;
    // Coarse foreground static z-buffer in 4 mm units (0xFFFF = empty), populated only by state==0.
    int zbuf_w = 0;
    int zbuf_h = 0;
    std::vector<uint16_t> static_zbuf;
  };

  struct CamParams {
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    double k1 = 0.0, k2 = 0.0, k3 = 0.0, k4 = 0.0;
    double sx = 1.0, sy = 1.0;
    double zsx = 1.0, zsy = 1.0;
    int full_w = 0, full_h = 0;
    int grid_w = 0, grid_h = 0;
    int zbuf_w = 0, zbuf_h = 0;
  };

  struct DynamicVoxelSet {
    std::vector<uint64_t> keys;  // Open-addressed power-of-two table, ~0ULL = empty slot.
    uint64_t mask = 0;
    size_t count = 0;
    void Build(const std::vector<uint64_t>& dyn_keys);
    bool Contains(uint64_t key) const noexcept;
  };

  struct DynamicCluster {
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    double radius = 0.0;
    std::vector<Eigen::Vector3d> voxels;
    std::vector<std::pair<double, double>> active_intervals;
  };

  void DetectClockModeImpl(const LasHeader& header, size_t count,
                           const std::function<double(size_t)>& time_at);
  void DetectClockMode(const LasHeader& header, const std::vector<LasPoint>& chunk);
  void RebuildImageFrameIndex();
  void UpdateStaticZBufFromChunk(const LasHeader& header, const std::vector<LasPoint>& chunk,
                                 int workers);
  bool IsOccludedByStatic(const FrameEntry& fe, double u, double v, double d) const noexcept;
  // Returns 0 = keep, 1 = culled near camera, 2 = culled by synchronous/multi-episode dynamic mask.
  uint8_t ClassifyPoint(const LasHeader& header, const std::array<int32_t, 3>& raw,
                        double tp) const;

  std::array<CamParams, 2> cams_{};
  std::vector<FrameEntry> frames_;
  std::vector<double> frame_times_;
  std::vector<size_t> image_to_frame_;
  DynamicVoxelSet dynamic_voxels_;
  std::vector<DynamicCluster> dynamic_clusters_;
  bool clock_checked_ = false;
  bool voxel_table_primed_ = false;
  DynamicLasFilterStats stats_;
};

}  // namespace geosun
