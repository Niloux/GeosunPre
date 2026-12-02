#pragma once
#include "geometry/camera.h"
#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <vector>

namespace geosun {

// Persson & Nordberg (2018) Lambda Twist P3P solver operating directly on unit bearing rays.
std::vector<Pose> SolveP3P(const std::array<Eigen::Vector3d, 3>& world_pts,
                           const std::array<Eigen::Vector3d, 3>& unit_rays);

// Disambiguates the four (R, t) poses compatible with an essential matrix by cheirality.
bool RecoverEssentialPose(const Eigen::Matrix3d& E, const std::vector<Eigen::Vector3d>& rays_a,
                          const std::vector<Eigen::Vector3d>& rays_b,
                          const std::vector<uint8_t>& inlier_mask, Pose& out_pose,
                          std::vector<uint8_t>& out_cheirality_mask,
                          double max_distance = 10000.0);

}  // namespace geosun
