#pragma once
#include "alignment/alignment.h"
#include "sfm/shutter.h"
#include "sfm/optimization.h"
#include "sfm/rig.h"
#include "sfm/sfm_internal.h"
#include "geometry/camera.h"
#include "geometry/model.h"
#include "io/scene.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace geosun {

inline constexpr double RotationBound = ShutterRotationBound;
inline constexpr double ReadoutBound = ShutterReadoutBound;
inline constexpr double ShutterPlaneMaxDistance = .10;
inline constexpr double PolishPlaneEnterErrorPx = 3.;
inline constexpr double PolishPlaneExitErrorPx = 4.5;

struct PolishPlaneEntry {
  PlaneConstraint plane;
  double base_noise_sigma = 0.;
};

struct PolishPlaneState {
  std::map<uint64_t, PolishPlaneEntry> active;
  std::set<uint64_t> dropped;
};

struct ShutterInputs {
  Json source_quality;
  ExposureKinematics kinematics;
  std::vector<Eigen::Vector3d> velocity;
  std::vector<Eigen::Vector3d> navigation;
  LasPlaneIndex las_surface;
  double plane_max_distance = ShutterPlaneMaxDistance;
  std::vector<PlaneConstraint> planes, training_planes;
  std::set<uint64_t> training;
  std::vector<uint64_t> validation;
  std::vector<RigFrame> frames;
  bool imu_attitude_verified = false;
  std::array<double, 2> imu_boresight_median_deg{-1., -1.};
  std::vector<Eigen::Vector3d> imu_omega;
  ImuPriorContext imu;
  std::string rig_mode = "none";
};

inline void ApplyShutterPositionPriors(const Scene& scene, const Reconstruction& model,
                                       const ShutterInputs& inputs, OptimizationOptions& opt) {
  if (inputs.navigation.empty())
    return;
  if (inputs.imu.available && (inputs.imu.verified[0] || inputs.imu.verified[1])) {
    opt.body_relative_positions =
        BuildBodyRelativePositionPriors(scene, model, inputs.navigation, inputs.imu);
    const std::array<bool, 2> skip_verified = {inputs.imu.verified[0], inputs.imu.verified[1]};
    opt.relative_positions =
        BuildRelativePositionPriors(scene, model, inputs.navigation, skip_verified);
  } else {
    opt.relative_positions = BuildRelativePositionPriors(scene, model, inputs.navigation);
  }
}

struct EvaluatedAxis {
  ShutterCorrection correction;
  Reconstruction unfinalized;
};

Json ReadoutConsistency(const Scene& scene, const Reconstruction& model,
                        const ShutterMotion& motion,
                        const std::vector<Eigen::Vector3d>& imu_omega, bool& consistent);
Json MergeShutterTracks(const std::filesystem::path& work, Reconstruction& model,
                        const ShutterMotion& motion, int workers);
size_t PolishMinExtraMerges(size_t total_tracks);
bool ShouldRunExtraPolishRound(size_t merged_points, size_t total_tracks, bool plane_improved);
bool PolishPlaneFitImproved(double best_p90, double after_p90);
// Collects all valid rolling-shutter tracks (>=2 observations, positive depth/range under
// motion) and updates each kept point's rolling-shutter reprojection error deterministically.
std::set<uint64_t> CollectPolishTracks(Reconstruction& model, const ShutterMotion& motion,
                                       int workers);
double PerImageValidationLimit(double before_median, double allowance, double scene_before_median,
                               double scene_after_median);
std::set<uint64_t> SelectShutterBaTracks(const Reconstruction& model,
                                         const std::set<uint64_t>& candidate_tracks, int axis,
                                         size_t min_obs_per_image = 48,
                                         size_t min_obs_per_band = 16);
// Transports a pre-BA 3D point seed into updated camera poses (with triangulation fallback if
// needed) so held-out validation and excluded-track refit do not fail at z <= 0 when LAS planes
// shift a near-field camera block during shutter BA.
Eigen::Vector3d SeedPointForUpdatedPoses(const std::vector<Pose>& old_poses,
                                         const Reconstruction& model, const ShutterMotion& motion,
                                         const std::vector<Observation>& track,
                                         const Eigen::Vector3d& old_xyz);
std::vector<PlaneConstraint> UpdatePolishPlanes(const LasPlaneIndex& index,
                                                const Reconstruction& model,
                                                const std::set<uint64_t>& eligible_tracks,
                                                double max_distance, PolishPlaneState& state,
                                                double enter_error_px = PolishPlaneEnterErrorPx,
                                                double exit_error_px = PolishPlaneExitErrorPx);
Reconstruction FinalizeShutterModel(const Reconstruction& model, const ShutterMotion& motion,
                                    int workers, std::vector<double>& shift);
bool MotionStats(const Reconstruction& model, const ShutterMotion& motion,
                 std::vector<double>& rotation, std::vector<double>& translation);
size_t ReanchorRigOutliers(const Scene& scene, Reconstruction& model, const ShutterInputs& inputs,
                           int workers);
void UpdateImageVelocity(const Reconstruction& model, const ShutterInputs& inputs,
                         ShutterMotion& motion, uint32_t id);
std::vector<ShutterVelocityPrior> BuildShutterVelocityPriors(
    const Reconstruction& model, const ExposureKinematics& kinematics, bool imu_attitude_verified);
std::vector<KinematicVelocityPair> BuildKinematicVelocityPairs(const Scene& scene,
                                                               const Reconstruction& model);
void RescueRigFrames(const Scene& scene, const std::filesystem::path& work,
                     const ShutterInputs& inputs, int workers, const AlignmentLimits& limits,
                     int ba_workers, EvaluatedAxis& accepted_axis);

}  // namespace geosun
