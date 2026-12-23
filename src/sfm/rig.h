#pragma once
#include "geometry/model.h"
#include "io/scene.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <string>
#include <vector>

namespace geosun {

struct RigFrame {
  uint32_t left = 0, right = 0;
  double dt_seconds = 0;
  bool synchronous = true;
  // Async rigid-body motion from t_right to t_left (identity/zero when synchronous):
  //   delta_rotation    = R_b2w(t_left) * R_b2w(t_right)^T
  //   delta_translation = (p_b(t_left) - p_b(t_right)) + (I - delta_rotation^T) * lever_arm_L(t_left)
  // Virtual L pose at t_right is R_L_at_tR = R_L * delta_rotation and
  // c_L_at_tR = c_L - delta_translation, strictly invariant to world origin and local SLAM drift.
  Eigen::Quaterniond delta_rotation = Eigen::Quaterniond::Identity();
  Eigen::Vector3d delta_translation = Eigen::Vector3d::Zero();
};

// Constructs one asynchronous L/R rig pair from exposure kinematics.
RigFrame MakeAsyncRigFrame(uint32_t left, uint32_t right, double dt_seconds,
                           const ExposureKinematics& kinematics);

// Discovers synchronous (|dt| <= 2 ms) or IMU-verified asynchronous (<= 200 ms) stereo rig pairs.
std::vector<RigFrame> BuildRigFrames(const Scene& scene, const ExposureKinematics& kinematics,
                                     bool imu_attitude_verified, std::string& rig_mode);

// Predicts the missing lens pose from its companion lens pose and calibrated rig extrinsic.
Pose PredictCompanionPose(const Pose& known, const Pose& rig, const RigFrame& f,
                          bool missing_is_right);

// Robust mean extrinsic (R from L) of the frames with both exposures registered; false with
// fewer than four such frames.
bool RigExtrinsic(const Reconstruction& model, const std::vector<RigFrame>& frames, Pose& rig);

}  // namespace geosun
