#pragma once
#include "sfm/shutter.h"
#include "sfm/optimization.h"
#include "geometry/camera.h"
#include "geometry/model.h"
#include "io/scene.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace geosun {

inline constexpr double RotationBound = ShutterRotationBound;
inline constexpr double ReadoutBound = ShutterReadoutBound;

struct ShutterInputs {
  Json source_quality;
  ExposureKinematics kinematics;
  std::vector<Eigen::Vector3d> velocity;
  std::vector<Eigen::Vector3d> navigation;
  std::vector<PlaneConstraint> planes, training_planes;
  std::set<uint64_t> training;
  std::vector<uint64_t> validation;
  std::vector<RigFrame> frames;
  bool imu_attitude_verified = false;
  std::array<double, 2> imu_boresight_median_deg{-1., -1.};
  std::vector<Eigen::Vector3d> imu_omega;
  std::string rig_mode = "none";
  std::filesystem::path las_sample_cache;
};

struct EvaluatedAxis {
  ShutterCorrection correction;
  Reconstruction unrectified;
};

void RefineShutterPoint(const Reconstruction& model, const ShutterMotion& motion,
                        const std::vector<Observation>& track, Eigen::Vector3d& point);
Json ReadoutConsistency(const Scene& scene, const Reconstruction& model,
                        const ShutterMotion& motion,
                        const std::vector<Eigen::Vector3d>& imu_omega, bool& consistent);
Pose PredictCompanionPose(const Pose& known, const Pose& rig, const RigFrame& f,
                          bool missing_is_right);
Json MergeShutterTracks(const std::filesystem::path& work, Reconstruction& model,
                        const ShutterMotion& motion, int workers);
Reconstruction RectifyModel(const Reconstruction& model, const ShutterMotion& motion, int workers,
                            std::vector<double>& shift);
bool MotionStats(const Reconstruction& model, const ShutterMotion& motion,
                 std::vector<double>& rotation, std::vector<double>& translation);
std::vector<RigFrame> BuildRigFrames(const Scene& scene, const Reconstruction& model,
                                     const ExposureKinematics& kinematics,
                                     const std::vector<Eigen::Vector3d>& navigation,
                                     bool imu_attitude_verified, std::string& rig_mode);
void UpdateImageVelocity(const Reconstruction& model, const ShutterInputs& inputs,
                         ShutterMotion& motion, uint32_t id);
void RescueRigFrames(const Scene& scene, const std::filesystem::path& work,
                     const ShutterInputs& inputs, int workers, const AlignmentLimits& limits,
                     int ba_workers, EvaluatedAxis& accepted_axis);

}  // namespace geosun
