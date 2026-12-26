#pragma once
#include "core/runtime.h"
#include "geometry/model.h"
#include "io/las.h"
#include "io/scene.h"
#include <Eigen/Core>
#include <string>
#include <vector>

namespace geosun {

struct LasDriftWarpStats {
  bool enabled = false;
  bool active = false;
  std::string mode = "none";  // "none", "translation", or "se3"
  std::string reason = "disabled";
  std::string clock_mode = "none";
  bool rotation_available = false;
  bool boresight_chord_refined = false;
  double boresight_refine_deg = 0.0;
  size_t rig_frames = 0;
  size_t spatial_anchors = 0;
  double smooth_drift_med_m = 0.0;
  double smooth_drift_p90_m = 0.0;
  double smooth_drift_max_m = 0.0;
  double smooth_rot_med_deg = 0.0;
  double smooth_rot_p90_deg = 0.0;
  double smooth_rot_max_deg = 0.0;
  size_t eval_sfm_points = 0;
  size_t planar_valid_before = 0;
  size_t planar_valid_after = 0;
  double p2p_med_before_m = 0.0;
  double p2p_med_after_m = 0.0;
  double p2p_p90_before_m = 0.0;
  double p2p_p90_after_m = 0.0;
  double nn_p90_before_m = 0.0;
  double nn_p90_after_m = 0.0;
  bool trans_candidate_passed = false;
  double trans_p2p_p90_after_m = 0.0;
  double trans_nn_p90_after_m = 0.0;
  bool se3_candidate_evaluated = false;
  bool se3_candidate_passed = false;
  double se3_p2p_p90_after_m = 0.0;
  double se3_nn_p90_after_m = 0.0;
  double seconds = 0.0;
  Json ToJson() const;
};

// Non-rigid trajectory-anchored local SE(3) / translation LAS deformation field correcting smooth
// LiDAR-SLAM bend relative to optically-consistent SfM poses. Evaluates a spatial Gaussian RBF at
// each LAS 3D point p gated to the scanner's positive half-space ((c_k - p) . u_hat > 0) so walls
// keep millimeter-level planarity while opposite faces of thin opaque partitions stay isolated.
// When verified 200 Hz IMU attitude reveals smooth world rotation drift delta_R_k, each anchor
// applies local rigid un-bending d_k(p) = drift_k + (delta_R_k - I) * (p - c_nav_k) and selects
// SE(3) over translation-only only when Stage 2 SfM-to-LAS self-verification confirms a net gain.
class LasDriftWarp {
 public:
  static constexpr int kVersion = 2;
  static constexpr double kTemporalSigmaS = 3.0;
  static constexpr double kTemporalHuberM = 0.03;
  static constexpr double kTemporalRotHuberRad = 0.5 * Pi / 180.0;
  static constexpr double kSpatialSigmaM = 2.0;
  static constexpr double kHalfSpaceRampM = 0.25;
  static constexpr double kAnchorMinSpacingM = 0.75;
  static constexpr double kAnchorMinDriftDeltaM = 0.015;
  static constexpr double kAnchorMinRotDeltaRad = 0.25 * Pi / 180.0;
  static constexpr double kTriggerP90M = 0.035;
  static constexpr double kTriggerMaxM = 0.055;
  static constexpr double kTriggerRotP90Rad = 0.40 * Pi / 180.0;
  static constexpr double kSe3MinRotP90Rad = 0.15 * Pi / 180.0;
  static constexpr double kMaxSaneMedDriftM = 2.0;
  static constexpr double kMaxSaneMedRotRad = 12.0 * Pi / 180.0;
  static constexpr double kMinP90GainRatio = 0.12;
  static constexpr double kSe3MinBeatRatio = 0.03;
  static constexpr double kMaxMedRegressM = 0.003;
  static constexpr double kMinPlanarRetention = 0.90;

  struct FrameAnchor {
    double week_sec = 0.0;
    double full_gps = 0.0;
    double sort_time = 0.0;
    Eigen::Vector3d nav_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d drift = Eigen::Vector3d::Zero();
    Eigen::Matrix3d delta_rot = Eigen::Matrix3d::Identity();  // LAS/SLAM world -> SfM world
    bool has_rot = false;
  };

  // Production builder: checks the fast trajectory-drift trigger gate first (zero LAS I/O on
  // well-aligned scenes), then samples the LAS across its full timeline to detect clock mode and
  // verify SfM-to-LAS alignment improvement before activating (auto-selecting se3 vs translation).
  static LasDriftWarp Build(const Scene& scene, const Reconstruction& uncropped_model,
                            const LasHeader& header, double time_offset_s = 0.0);

  // Direct builder from explicit frame anchors and clock-aligned LAS samples (primarily for
  // deterministic unit tests).
  static LasDriftWarp BuildFromAnchors(std::vector<FrameAnchor> frames,
                                       const std::vector<Eigen::Vector3d>* sample_las_world,
                                       const std::vector<double>* sample_las_time,
                                       const std::vector<Eigen::Vector3d>* eval_sfm_points,
                                       const std::string& clock_mode = "week_seconds");

  // Refines a shared 3-DOF body-frame boresight offset delta_R_body from local motion chords
  // (v_body = B_markley^T * R_cam * u_sfm ~= delta_R_body * R_body^T * u_nav) to eliminate
  // asymmetric-bend Markley mean bias. Returns Identity if chords are insufficient or do not gain.
  static Eigen::Matrix3d RefineSharedBoresightFromChords(
      const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& u_body_to_v_body,
      double* out_refine_deg = nullptr, double* out_before_med_deg = nullptr,
      double* out_after_med_deg = nullptr);

  bool Active() const noexcept { return stats_.active; }
  const LasDriftWarpStats& Stats() const noexcept { return stats_; }

  // Conservative upper bound on world displacement within max_range_m of any scanner anchor
  // (accounts for both translation drift and SE(3) rotational lever arm).
  double MaxDisplacementBoundM(double max_range_m = 65.535) const noexcept {
    if (!stats_.active)
      return 0.0;
    const double rot_rad = stats_.smooth_rot_max_deg * Pi / 180.0;
    const double rot_pad =
        use_rotation_ ? max_range_m * 2.0 * std::sin(0.5 * std::min(Pi, rot_rad)) : 0.0;
    return stats_.smooth_drift_max_m + rot_pad;
  }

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
    Eigen::Matrix3d delta_rot_minus_i = Eigen::Matrix3d::Zero();
  };
  struct CellSpan {
    uint32_t offset = 0;
    uint32_t count = 0;
  };

  void SmoothAndIndex(std::vector<FrameAnchor>& frames);
  Eigen::Vector3d InterpolateScannerNav(double gps_time) const noexcept;
  bool EvaluateAnchorSlice(const Eigen::Vector3d& p, const Eigen::Vector3d& u_hat, bool has_u,
                           const uint32_t* indices, size_t count,
                           Eigen::Vector3d& out_gated, Eigen::Vector3d& out_iso,
                           double* out_d2_pos = nullptr,
                           double* out_d2_all = nullptr) const noexcept;

  static constexpr double kGridCellM = 8.0;
  LasDriftWarpStats stats_;
  bool use_rotation_ = false;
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
