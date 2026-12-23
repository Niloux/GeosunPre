#pragma once
#include "sfm/rig.h"
#include "sfm/sfm_internal.h"
#include <Eigen/Core>
#include <cstdint>
#include <optional>
#include <vector>

namespace geosun {

struct GlobalRotationResult {
  std::vector<Eigen::Matrix3d> rotations;
  std::vector<uint8_t> in_component;
  uint32_t root_image = 0;
  bool in_enh_rot_frame = false;
  std::optional<Eigen::Matrix3d> rig_rotation;
  std::vector<uint8_t> clean_pair_mask;
  Json report;
};

// Stage 1: Chatterjee-Govindu SO(3) L1 -> Geman-McClure IRLS global rotation averaging
// fusing verified visual pairs, verified IMU relative rotations, and soft stereo Rig links.
GlobalRotationResult SolveGlobalRotations(const Scene& scene, const std::vector<Pair>& pairs,
                                          const ImuPriorContext& imu,
                                          const std::vector<RigFrame>& rig_frames);

}  // namespace geosun
