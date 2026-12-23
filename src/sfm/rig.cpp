#include "sfm/rig.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace geosun {

RigFrame MakeAsyncRigFrame(uint32_t l, uint32_t r, double dt_s,
                           const ExposureKinematics& kinematics) {
  if (l >= kinematics.body_rotation.size() || r >= kinematics.body_rotation.size() ||
      l >= kinematics.body_position.size() || r >= kinematics.body_position.size())
    throw std::invalid_argument("Exposure kinematics missing async rig pair entries");
  const Eigen::Quaterniond dR =
      (kinematics.body_rotation[l] * kinematics.body_rotation[r].conjugate()).normalized();
  const Eigen::Vector3d lev_l =
      (l < kinematics.lever_arm.size() && kinematics.lever_arm[l].allFinite())
          ? kinematics.lever_arm[l]
          : Eigen::Vector3d::Zero();
  // World-frame displacement of camera L's optical center from t_R to t_L:
  //   c_L(t_L) - c_L(t_R) = (p_b(t_L) - p_b(t_R)) + (I - dR^T) * lever_arm_L(t_L)
  // Strictly invariant to world origin and arbitrary local SLAM translation drift.
  const Eigen::Vector3d dc_l = (kinematics.body_position[l] - kinematics.body_position[r]) +
                               (lev_l - dR.conjugate() * lev_l);
  return {l, r, dt_s, false, dR, dc_l};
}

std::vector<RigFrame> BuildRigFrames(const Scene& scene, const ExposureKinematics& kinematics,
                                     bool imu_attitude_verified, std::string& rig_mode) {
  rig_mode = "none";
  std::map<int, std::array<uint32_t, 2>> lenses;
  for (uint32_t i = 0; i < scene.images.size(); ++i)
    lenses.try_emplace(scene.images[i].frame, std::array<uint32_t, 2>{UINT32_MAX, UINT32_MAX})
        .first->second[scene.images[i].camera] = i;
  std::vector<std::array<uint32_t, 2>> paired;
  std::vector<double> pair_dts;
  for (const auto& [frame, ids] : lenses) {
    (void)frame;
    if (ids[0] == UINT32_MAX || ids[1] == UINT32_MAX)
      continue;
    const auto& a = scene.images[ids[0]];
    const auto& b = scene.images[ids[1]];
    if (a.week != b.week)
      continue;
    paired.push_back(ids);
    pair_dts.push_back(ExposureTime(a) - ExposureTime(b));
  }
  if (paired.empty())
    return {};
  const double dt_med = Quantile(pair_dts, .5);
  const double dt_iqr = Quantile(pair_dts, .75) - Quantile(pair_dts, .25);
  const bool filter_dt_glitches = pair_dts.size() >= 10 && dt_iqr <= .005;
  std::vector<std::array<uint32_t, 2>> clean_paired;
  std::vector<double> clean_dts;
  clean_paired.reserve(paired.size());
  clean_dts.reserve(paired.size());
  double max_abs_dt = 0.0;
  size_t sync_count = 0;
  for (size_t i = 0; i < paired.size(); ++i) {
    const double dt_s = pair_dts[i];
    if (std::abs(dt_s) <= .002)
      ++sync_count;
    if (filter_dt_glitches && std::abs(dt_s - dt_med) > .005)
      continue;
    clean_paired.push_back(paired[i]);
    clean_dts.push_back(dt_s);
    max_abs_dt = std::max(max_abs_dt, std::abs(dt_s));
  }
  if (clean_paired.empty())
    return {};
  std::vector<RigFrame> frames;
  frames.reserve(clean_paired.size());
  const bool is_sync =
      max_abs_dt <= .002 ||
      (pair_dts.size() >= 10 && std::abs(dt_med) <= .002 && sync_count * 5 >= pair_dts.size() * 4);
  if (is_sync) {
    for (size_t i = 0; i < clean_paired.size(); ++i) {
      if (std::abs(clean_dts[i]) > .002)
        continue;
      frames.push_back({clean_paired[i][0], clean_paired[i][1], clean_dts[i], true,
                        Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()});
    }
    if (frames.empty())
      return {};
    rig_mode = "synchronous";
    return frames;
  }
  if (!imu_attitude_verified || max_abs_dt > .2 ||
      kinematics.body_rotation.size() != scene.images.size() ||
      kinematics.body_position.size() != scene.images.size())
    return {};
  rig_mode = "asynchronous";
  for (size_t i = 0; i < clean_paired.size(); ++i)
    frames.push_back(MakeAsyncRigFrame(clean_paired[i][0], clean_paired[i][1], clean_dts[i],
                                       kinematics));
  return frames;
}

Pose PredictCompanionPose(const Pose& known, const Pose& rig, const RigFrame& f,
                          bool missing_is_right) {
  Pose predicted;
  if (missing_is_right) {
    const Eigen::Quaterniond q_r =
        (rig.Rotation() * known.Rotation() * f.delta_rotation).normalized();
    const Eigen::Vector3d c_lt = known.Center() - f.delta_translation;
    const Eigen::Vector3d c_r = c_lt - q_r.conjugate() * rig.Translation();
    predicted.Set(q_r, -(q_r * c_r));
  } else {
    const Eigen::Quaterniond q_l =
        (rig.Rotation().conjugate() * known.Rotation() * f.delta_rotation.conjugate()).normalized();
    const Eigen::Vector3d c_lt = known.Center() + known.Rotation().conjugate() * rig.Translation();
    const Eigen::Vector3d c_l = c_lt + f.delta_translation;
    predicted.Set(q_l, -(q_l * c_l));
  }
  return predicted;
}

bool RigExtrinsic(const Reconstruction& m, const std::vector<RigFrame>& frames, Pose& rig) {
  std::vector<Eigen::Quaterniond> rotations;
  std::vector<Eigen::Vector3d> translations;
  for (const auto& f : frames) {
    const auto& left = m.images[f.left];
    const auto& right = m.images[f.right];
    if (!left.registered || !right.registered)
      continue;
    const Eigen::Quaterniond dq = f.delta_rotation.normalized();
    const Eigen::Quaterniond q_l_tilde = (left.pose.Rotation() * dq).normalized();
    const Eigen::Quaterniond q = (right.pose.Rotation() * q_l_tilde.conjugate()).normalized();
    const Eigen::Vector3d c_l_tilde = left.pose.Center() - f.delta_translation;
    rotations.push_back(q);
    translations.push_back(right.pose.Rotation() * (c_l_tilde - right.pose.Center()));
  }
  if (rotations.size() < 4)
    return false;
  // Find the highest-consensus sample starting at tight (1.5 deg, 5 cm) so a 25-35% outlier block
  // at 3-5 deg cannot pull the initial Markley mean past the 1 deg inlier gate; fall back to
  // (5 deg, 25 cm) only when no tight consensus exists.
  auto find_consensus = [&](double rot_rad, double pos_m, std::vector<uint8_t>& mask) -> size_t {
    size_t best_support = 0;
    size_t best_idx = 0;
    for (size_t i = 0; i < rotations.size(); ++i) {
      size_t support = 0;
      for (size_t j = 0; j < rotations.size(); ++j)
        if (rotations[j].angularDistance(rotations[i]) <= rot_rad &&
            (translations[j] - translations[i]).norm() <= pos_m)
          ++support;
      if (support > best_support) {
        best_support = support;
        best_idx = i;
      }
    }
    mask.assign(rotations.size(), 0);
    if (best_support >= 4) {
      for (size_t i = 0; i < rotations.size(); ++i)
        mask[i] = rotations[i].angularDistance(rotations[best_idx]) <= rot_rad &&
                  (translations[i] - translations[best_idx]).norm() <= pos_m;
    }
    return best_support;
  };
  std::vector<uint8_t> inlier;
  bool wide_init = false;
  if (find_consensus(1.5 * Pi / 180.0, .05, inlier) < 4) {
    wide_init = true;
    if (find_consensus(5.0 * Pi / 180.0, .25, inlier) < 4)
      inlier.assign(rotations.size(), 1);
  }
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  bool have_valid = false;
  for (int pass = 0; pass < 3; ++pass) {
    Eigen::Matrix4d sum = Eigen::Matrix4d::Zero();
    Eigen::Vector3d total = Eigen::Vector3d::Zero();
    size_t count = 0;
    for (size_t i = 0; i < rotations.size(); ++i)
      if (inlier[i]) {
        sum += rotations[i].coeffs() * rotations[i].coeffs().transpose();
        total += translations[i];
        ++count;
      }
    if (count < 4) {
      if (have_valid)
        break;
      return false;
    }
    const Eigen::Vector4d mean =
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(sum).eigenvectors().col(3);
    q = Eigen::Quaterniond(mean[3], mean[0], mean[1], mean[2]).normalized();
    t = total / double(count);
    have_valid = true;
    const double rot_gate = (wide_init && pass == 0) ? (3.0 * Pi / 180.0) : (Pi / 180.0);
    const double pos_gate = (wide_init && pass == 0) ? 0.12 : 0.05;
    for (size_t i = 0; i < rotations.size(); ++i)
      inlier[i] = rotations[i].angularDistance(q) <= rot_gate &&
                  (translations[i] - t).norm() <= pos_gate;
  }
  rig.Set(q, t);
  return true;
}

}  // namespace geosun
