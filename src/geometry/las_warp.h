#pragma once
#include "core/runtime.h"
#include "geometry/model.h"
#include "io/las.h"
#include "io/scene.h"
#include <Eigen/Core>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun {

struct LasDriftWarpStats {
  bool enabled = false;
  bool active = false;
  std::string reason = "disabled";
  std::string clock_mode = "none";
  size_t rig_frames = 0;
  size_t spatial_anchors = 0;
  double smooth_drift_med_m = 0.0;
  double smooth_drift_p90_m = 0.0;
  double smooth_drift_max_m = 0.0;
  size_t eval_sfm_points = 0;
  size_t planar_valid_before = 0;
  size_t planar_valid_after = 0;
  double p2p_med_before_m = 0.0;
  double p2p_med_after_m = 0.0;
  double p2p_p90_before_m = 0.0;
  double p2p_p90_after_m = 0.0;
  double nn_p90_before_m = 0.0;
  double nn_p90_after_m = 0.0;
  double seconds = 0.0;
  Json ToJson() const;
};

// Non-rigid trajectory-anchored LAS deformation field correcting smooth LiDAR-SLAM bend relative
// to optically-consistent SfM poses. Evaluates a spatial Gaussian RBF at each LAS 3D point p gated
// to the scanner's positive half-space ((c_k - p) . u_hat > 0) so walls keep their millimeter-level
// planarity while opposite faces of thin opaque partitions stay isolated.
class LasDriftWarp {
 public:
  static constexpr int kVersion = 1;
  static constexpr double kTemporalSigmaS = 3.0;
  static constexpr double kTemporalHuberM = 0.03;
  static constexpr double kSpatialSigmaM = 2.0;
  static constexpr double kHalfSpaceRampM = 0.25;
  static constexpr double kAnchorMinSpacingM = 0.75;
  static constexpr double kAnchorMinDriftDeltaM = 0.015;
  static constexpr double kTriggerP90M = 0.035;
  static constexpr double kTriggerMaxM = 0.055;
  static constexpr double kMaxSaneMedDriftM = 2.0;
  static constexpr double kMinP90GainRatio = 0.12;
  static constexpr double kMaxMedRegressM = 0.003;
  static constexpr double kMinPlanarRetention = 0.90;

  struct FrameAnchor {
    double week_sec = 0.0;
    double full_gps = 0.0;
    double sort_time = 0.0;
    Eigen::Vector3d nav_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d drift = Eigen::Vector3d::Zero();
  };

  // Production builder: checks the fast trajectory-drift trigger gate first (zero LAS I/O on
  // well-aligned scenes), then samples the LAS across its full timeline to detect clock mode and
  // verify SfM-to-LAS alignment improvement before activating.
  static LasDriftWarp Build(const Scene& scene, const Reconstruction& uncropped_model,
                            const LasHeader& header, double time_offset_s = 0.0);

  // Direct builder from explicit frame anchors and clock-aligned LAS samples (primarily for
  // deterministic unit tests).
  static LasDriftWarp BuildFromAnchors(std::vector<FrameAnchor> frames,
                                       const std::vector<Eigen::Vector3d>* sample_las_world,
                                       const std::vector<double>* sample_las_time,
                                       const std::vector<Eigen::Vector3d>* eval_sfm_points,
                                       const std::string& clock_mode = "week_seconds");

  bool Active() const noexcept { return stats_.active; }
  const LasDriftWarpStats& Stats() const noexcept { return stats_; }

  // Evaluates the half-space spatial RBF displacement for a world-frame LAS point at gps_time.
  Eigen::Vector3d Displacement(const Eigen::Vector3d& world_point, double gps_time) const noexcept;

  // Warps a chunk of LAS points in-place (rewriting point.raw in file integer coordinates while
  // preserving gps_time, rgb, and classification). No-op when !Active().
  void WarpChunkToRaw(const LasHeader& header, std::vector<LasPoint>& chunk,
                      int workers = 0) const;

 private:
  struct SpatialAnchor {
    Eigen::Vector3d nav_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d drift = Eigen::Vector3d::Zero();
  };
  struct CellKey {
    int32_t x = 0, y = 0, z = 0;
    bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const noexcept {
      uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ULL ^
                   uint64_t(uint32_t(k.y)) * 19349663ULL ^
                   uint64_t(uint32_t(k.z)) * 83492791ULL;
      return size_t(h ^ (h >> 33));
    }
  };
  struct CellSpan {
    uint32_t offset = 0;
    uint32_t count = 0;
  };

  void SmoothAndIndex(std::vector<FrameAnchor>& frames);
  Eigen::Vector3d InterpolateScannerNav(double gps_time) const noexcept;
  bool EvaluateAnchorSlice(const Eigen::Vector3d& p, const Eigen::Vector3d& u_hat, bool has_u,
                           const uint32_t* indices, size_t count,
                           Eigen::Vector3d& out_gated, Eigen::Vector3d& out_iso) const noexcept;

  static constexpr double kGridCellM = 8.0;
  LasDriftWarpStats stats_;
  std::vector<double> frame_times_;
  std::vector<Eigen::Vector3d> frame_nav_centers_;
  std::vector<SpatialAnchor> anchors_;
  std::vector<uint32_t> all_anchor_indices_;
  // Pre-merged 27-neighbor dense lookup grid (O(1) cell lookup, zero hashing per LAS point).
  bool use_dense_grid_ = false;
  int32_t gx0_ = 0, gy0_ = 0, gz0_ = 0;
  int32_t nx_ = 0, ny_ = 0, nz_ = 0;
  std::vector<CellSpan> dense_cells_;
  std::vector<uint32_t> merged_indices_;
};

}  // namespace geosun
