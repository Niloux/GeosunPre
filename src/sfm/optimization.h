#pragma once
#include "geometry/model.h"
#include <set>

namespace geosun {
struct Scene;
void RefinePose(const Camera& camera, Pose& pose, const std::vector<Eigen::Vector3d>& points,
                const std::vector<Eigen::Vector2d>& pixels);
// Robust cost of a reprojection error, quadratic up to 2 px.
inline double TrackCost(double error) { return error <= 2 ? .5 * error * error : 2 * (error - 1); }
// Point refinement with cameras fixed: up to six reweighted Gauss-Newton steps, each halved up
// to six times until the cost of the track falls. cost(point) is the summed TrackCost or infinity;
// linearize(observation, point, residual, jacobian) gives the pixel residual and its derivative.
template <class Cost, class Linearize>
void RefineTrackPoint(const std::vector<Observation>& track, Eigen::Vector3d& point, Cost cost_of,
                      Linearize linearize, const char* nonfinite) {
  double cost = cost_of(point);
  for (int iteration = 0; iteration < 6; ++iteration) {
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (const auto& o : track) {
      Eigen::Vector2d residual;
      Eigen::Matrix<double, 2, 3> j;
      linearize(o, point, residual, j);
      const double weight = std::min(1., 2 / std::max(residual.norm(), 1e-12));
      normal.noalias() += weight * j.transpose() * j;
      rhs.noalias() -= weight * j.transpose() * residual;
    }
    if (!normal.allFinite())
      break;
    const double max_diag = normal.diagonal().maxCoeff();
    if (!(max_diag > 0.0))
      break;
    normal.diagonal().array() += 1e-6 * std::max(1.0, max_diag);
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(normal);
    if (ldlt.info() != Eigen::Success)
      break;
    const Eigen::Vector3d step = ldlt.solve(rhs);
    if (!step.allFinite())
      throw std::runtime_error(nonfinite);
    bool accepted = false;
    for (int backtrack = 0; backtrack < 6; ++backtrack) {
      const Eigen::Vector3d candidate = point + step * std::pow(.5, backtrack);
      const double next = cost_of(candidate);
      if (std::isfinite(next) && next < cost) {
        point = candidate;
        const double improvement = cost - next;
        cost = next;
        accepted = true;
        if (improvement < 1e-7 * std::max(1., cost))
          return;
        break;
      }
    }
    if (!accepted)
      break;
  }
}
void RefinePoint(const Reconstruction& model, const std::vector<Observation>& track,
                 Eigen::Vector3d& point);
void RefineShutterPoint(const Reconstruction& model, const ShutterMotion& motion,
                        const std::vector<Observation>& track, Eigen::Vector3d& point);
// Global absolute navigation anchor uses redescending Cauchy loss (sigma = 4 cm, gate = 12 cm):
// strong enough in [0, 10 cm] to prevent low-frequency rolling-shutter bow and loop-closure seam
// tears during global-shutter SfM on long forest/corridor loops, while redescending smoothly on
// locally bent or jumped SLAM segments (~37x weaker tail torque than 2 cm Huber at 0.5 m, >70x
// weaker above 1.0 m).
constexpr double NavigationGlobalSigma = .04, NavigationGlobalGate = .12;
// Short-window consecutive same-lens relative navigation displacement prior (sigma = 2 cm, Cauchy
// gate = 8 cm) preserves cm-level local metric scale across drifted segments while redescending on
// isolated SLAM jumps.
constexpr double NavigationRelativeSigma = .02, NavigationRelativeGate = .08;
// Local relative navigation registration gate radius (25 cm).
constexpr double NavigationGate = .25;
// LAS plane constraints match crisp LiDAR surface precision (8 mm floor; noisy surfaces stay at
// their measured local noise) with a redescending Cauchy scale at PlaneGate (2.5 cm): strong pull
// across real 1-4 cm SfM drift while redescending on >10 cm locally bent LAS regions so drifted
// LiDAR cannot rip optically consistent SfM points off their visual rays.
constexpr double PlaneBaseSigma = .008, PlaneGate = .025;
// Synchronous L/R exposures share one body pose: R = extrinsic * L. Independent solutions on 室内
// and 展厅 scatter about the mean extrinsic by 0.03-0.06 degrees and 2 mm (median).
constexpr double RigRotationSigma = Pi / 180 * .01, RigPositionSigma = .001;
constexpr double AsyncRigRotationSigma = Pi / 180 * .08, AsyncRigPositionSigma = .001;
constexpr double RigShutterRotationSigma = Pi / 180 * .02;
constexpr double ImuShutterRotationSigma = Pi / 180 * .15;
constexpr double ImuRelativeRotationSigma = Pi / 180 * .5;
constexpr double EqualReadoutSigma = .0002;
struct RelativeRotationPrior {
  uint32_t a = 0, b = 0;
  // Predicted R_b * R_a^T (world-to-camera rotations: R_b ≈ relative * R_a).
  Eigen::Quaterniond relative = Eigen::Quaterniond::Identity();
  double sigma = ImuRelativeRotationSigma;
};
struct RelativePositionPrior {
  uint32_t a = 0, b = 0;
  // World-frame camera-center displacement prior: C_b - C_a ≈ delta (= nav[b] - nav[a]).
  Eigen::Vector3d delta = Eigen::Vector3d::Zero();
  double sigma = NavigationRelativeSigma;
};
// Builds consecutive same-lens relative navigation displacement priors (dt <= 5 s, ||delta|| <= 8 m)
// over currently registered images.
std::vector<RelativePositionPrior> BuildRelativePositionPriors(
    const Scene& scene, const Reconstruction& model,
    const std::vector<Eigen::Vector3d>& navigation);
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
// Robust mean extrinsic (R from L) of the frames with both exposures registered; false with
// fewer than four such frames.
bool RigExtrinsic(const Reconstruction& model, const std::vector<RigFrame>& frames, Pose& rig);
// Navigation positions give the metric gauge: without them the gauge image is held and the
// gauge baseline kept.
Json Optimize(Reconstruction& model, const std::array<Camera, 2>& initial, const std::string& stage,
              int workers, int iterations, const std::set<uint32_t>& variable_images = {},
              const std::vector<PlaneConstraint>& planes = {},
              const std::vector<Eigen::Vector3d>& navigation = {},
              const std::set<uint64_t>& selected_points = {}, ShutterMotion* shutter = nullptr,
              const std::vector<RigFrame>& frames = {}, const std::set<uint64_t>& fixed_points = {},
              bool fixed_rig_and_readout = false,
              const std::vector<Eigen::Vector3d>& imu_omega = {},
              const std::vector<RelativeRotationPrior>& relative_rotations = {},
              double function_tolerance = 0.,
              std::array<double, 2> imu_shutter_sigma = {ImuShutterRotationSigma,
                                                         ImuShutterRotationSigma},
              const std::vector<RelativePositionPrior>& relative_positions = {});
}  // namespace geosun
