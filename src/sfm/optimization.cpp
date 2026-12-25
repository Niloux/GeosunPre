#include "sfm/optimization.h"
#include "sfm/optimization_internal.h"
#include "gpu/device.h"
#include "io/scene.h"
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <ceres/product_manifold.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <thread>

namespace geosun {
namespace {
Eigen::Matrix<double, 3, 4> RotationJacobian(const Eigen::Quaterniond& unit,
                                             const Eigen::Vector3d& point,
                                             const Eigen::Vector3d& rotated, double norm) {
  const Eigen::Vector3d u = unit.vec();
  Eigen::Matrix3d cross;
  cross << 0, -point.z(), point.y(), point.z(), 0, -point.x(), -point.y(), point.x(), 0;
  Eigen::Matrix<double, 3, 4> j;
  j.leftCols<3>() = 2 * (u.dot(point) * Eigen::Matrix3d::Identity() + u * point.transpose() -
                         point * u.transpose() - unit.w() * cross);
  j.col(3) = 2 * (unit.w() * point + u.cross(point));
  // QuaternionRotatePoint normalizes the ambient quaternion. Account for that
  // normalization before Ceres applies the unit-quaternion manifold.
  j -= 2 * rotated * unit.coeffs().transpose();
  return j / norm;
}
void ProjectAndJacobians(const double* cam, const Eigen::Vector3d& v,
                         Eigen::Map<Eigen::Vector2d>& proj, Eigen::Matrix<double, 2, 3>* dv,
                         Eigen::Matrix<double, 2, 8>* dcam) {
  const double r = std::hypot(v.x(), v.y());
  if (r < 1e-15) {
    proj[0] = cam[2];
    proj[1] = cam[3];
    if (dv) {
      dv->setZero();
      (*dv)(0, 0) = cam[0] / v.z();
      (*dv)(1, 1) = cam[1] / v.z();
    }
    if (dcam) {
      dcam->setZero();
      const double inv_z = 1.0 / v.z();
      (*dcam)(0, 0) = v.x() * inv_z;
      (*dcam)(1, 1) = v.y() * inv_z;
      (*dcam)(0, 2) = 1.0;
      (*dcam)(1, 3) = 1.0;
    }
    return;
  }
  const double theta = std::atan2(r, v.z()), t2 = theta * theta;
  const double radial =
      theta * (1.0 + t2 * (cam[4] + t2 * (cam[5] + t2 * (cam[6] + t2 * cam[7]))));
  const double scale = radial / r;
  proj[0] = cam[0] * v.x() * scale + cam[2];
  proj[1] = cam[1] * v.y() * scale + cam[3];
  if (dv) {
    if (r < 1e-10) {
      dv->setZero();
      (*dv)(0, 0) = cam[0] / v.z();
      (*dv)(1, 1) = cam[1] / v.z();
    } else {
      const double slope =
          1.0 +
          t2 * (3.0 * cam[4] + t2 * (5.0 * cam[5] + t2 * (7.0 * cam[6] + t2 * 9.0 * cam[7])));
      const Eigen::Vector3d dr(v.x() / r, v.y() / r, 0.0);
      const Eigen::Vector3d dt = (v.z() * dr - Eigen::Vector3d(0.0, 0.0, r)) / v.squaredNorm();
      const Eigen::Vector3d ds = (slope * dt - scale * dr) / r;
      dv->row(0) = cam[0] * (v.x() * ds + Eigen::Vector3d(scale, 0.0, 0.0)).transpose();
      dv->row(1) = cam[1] * (v.y() * ds + Eigen::Vector3d(0.0, scale, 0.0)).transpose();
    }
  }
  if (dcam) {
    dcam->setZero();
    (*dcam)(0, 0) = v.x() * scale;
    (*dcam)(1, 1) = v.y() * scale;
    (*dcam)(0, 2) = 1.0;
    (*dcam)(1, 3) = 1.0;
    double power = theta * t2;
    for (int k = 4; k < 8; ++k) {
      const double radial_k = power / r;
      (*dcam)(0, k) = cam[0] * v.x() * radial_k;
      (*dcam)(1, k) = cam[1] * v.y() * radial_k;
      power *= t2;
    }
  }
}
struct Reprojection : ceres::SizedCostFunction<2, 7, 3, 8> {
  Eigen::Vector2d pixel;
  explicit Reprojection(const Eigen::Vector2d& measurement) : pixel(measurement) {}
  bool Evaluate(double const* const* parameters, double* residual,
                double** jacobians) const override {
    const auto* pose = parameters[0];
    const Eigen::Map<const Eigen::Vector3d> point(parameters[1]);
    Eigen::Quaterniond rotation(pose[3], pose[0], pose[1], pose[2]);
    const double norm = rotation.norm();
    rotation.coeffs() /= norm;
    const Eigen::Matrix3d R = rotation.toRotationMatrix();
    const Eigen::Vector3d rotated = R * point;
    const Eigen::Vector3d v = rotated + Eigen::Map<const Eigen::Vector3d>(pose + 4);
    if (v.z() <= 1e-6)
      return false;
    Eigen::Map<Eigen::Vector2d> output(residual);
    if (!jacobians) {
      ProjectAndJacobians(parameters[2], v, output, nullptr, nullptr);
      output -= pixel;
      return true;
    }
    Eigen::Matrix<double, 2, 3> j;
    Eigen::Matrix<double, 2, 8> cam_local;
    ProjectAndJacobians(parameters[2], v, output, (jacobians[0] || jacobians[1]) ? &j : nullptr,
                        jacobians[2] ? &cam_local : nullptr);
    output -= pixel;
    if (jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> pose_j(jacobians[0]);
      pose_j.leftCols<4>() = j * RotationJacobian(rotation, point, rotated, norm);
      pose_j.rightCols<3>() = j;
    }
    if (jacobians[1]) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> point_j(jacobians[1]);
      point_j = j * R;
    }
    if (jacobians[2]) {
      Eigen::Map<Eigen::Matrix<double, 2, 8, Eigen::RowMajor>> cam_j(jacobians[2]);
      cam_j = cam_local;
    }
    return true;
  }
};
// Reprojection of an observation exposed at readout fraction s; see ShutterMotion. The image
// parameter block packs [pose(7), readout_rotation(3), velocity_cam(3)] and the camera block packs
// [intrinsics(8), readout_time(1)].
struct ShutterReprojection : ceres::SizedCostFunction<2, 13, 3, 9> {
  Eigen::Vector2d pixel;
  double s;
  ShutterReprojection(const Eigen::Vector2d& measurement, double fraction)
      : pixel(measurement), s(fraction) {}
  bool Evaluate(double const* const* parameters, double* residual,
                double** jacobians) const override {
    const auto* pose = parameters[0];
    const Eigen::Map<const Eigen::Vector3d> point(parameters[1]), w(pose + 7), v_cam(pose + 10);
    const double readout = parameters[2][8];
    Eigen::Quaterniond rotation(pose[3], pose[0], pose[1], pose[2]);
    const double norm = rotation.norm();
    rotation.coeffs() /= norm;
    const Eigen::Matrix3d R = rotation.toRotationMatrix();
    const Eigen::Vector3d rotated = R * point;
    if (rotated.z() + pose[6] <= 1e-6)
      return false;
    const Eigen::Vector3d b =
        rotated + Eigen::Map<const Eigen::Vector3d>(pose + 4) - s * readout * v_cam;
    const Eigen::Vector3d phi = s * w;
    const Eigen::Matrix3d r_rs = RodriguesMatrix(phi);
    const Eigen::Vector3d v = r_rs * b;
    if (v.z() <= 1e-6)
      return false;
    Eigen::Map<Eigen::Vector2d> output(residual);
    if (!jacobians) {
      ProjectAndJacobians(parameters[2], v, output, nullptr, nullptr);
      output -= pixel;
      return true;
    }
    Eigen::Matrix<double, 2, 3> j;
    Eigen::Matrix<double, 2, 8> cam_local;
    ProjectAndJacobians(parameters[2], v, output, &j, jacobians[2] ? &cam_local : nullptr);
    output -= pixel;
    const Eigen::Matrix<double, 2, 3> ja = j * r_rs;
    if (jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 2, 13, Eigen::RowMajor>> pose_j(jacobians[0]);
      pose_j.leftCols<4>() = ja * RotationJacobian(rotation, point, rotated, norm);
      pose_j.middleCols<3>(4) = ja;
      pose_j.middleCols<3>(7) = -s * j * SkewSymmetric(v) * LeftJacobianSO3(phi);
      pose_j.rightCols<3>() = (-s * readout) * ja;
    }
    if (jacobians[1]) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> point_j(jacobians[1]);
      point_j = ja * R;
    }
    if (jacobians[2]) {
      Eigen::Map<Eigen::Matrix<double, 2, 9, Eigen::RowMajor>> cam_j(jacobians[2]);
      cam_j.leftCols<8>() = cam_local;
      cam_j.col(8) = -s * ja * v_cam;
    }
    return true;
  }
};
template <int PoseDim>
struct Depth : ceres::SizedCostFunction<2, PoseDim, 3> {
  double minimum, gain;
  Depth(double minimum_depth, double weight) : minimum(minimum_depth), gain(weight) {}
  bool Evaluate(double const* const* parameters, double* residual,
                double** jacobians) const override {
    const auto* pose = parameters[0];
    const Eigen::Map<const Eigen::Vector3d> point(parameters[1]);
    Eigen::Quaterniond rotation(pose[3], pose[0], pose[1], pose[2]);
    const double norm = rotation.norm();
    rotation.coeffs() /= norm;
    const Eigen::Vector3d rotated = rotation * point;
    const bool active = rotated.z() + pose[6] < minimum;
    residual[0] = active ? gain * (minimum - rotated.z() - pose[6]) : 0;
    residual[1] = 0;
    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<double, 2, PoseDim, Eigen::RowMajor>> pose_j(jacobians[0]);
        pose_j.setZero();
        if (active) {
          pose_j.template block<1, 4>(0, 0) =
              -gain * RotationJacobian(rotation, point, rotated, norm).row(2);
          pose_j(0, 6) = -gain;
        }
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> point_j(jacobians[1]);
        point_j.setZero();
        if (active)
          point_j.row(0) = -gain * rotation.toRotationMatrix().row(2);
      }
    }
    return true;
  }
};
struct PlaneCost : ceres::SizedCostFunction<2, 3> {
  Eigen::Vector3d unit, center;
  PlaneCost(const Eigen::Vector3d& c, const Eigen::Vector3d& normal, double sigma)
      : unit(normal / sigma), center(c) {}
  bool Evaluate(double const* const* parameters, double* residual,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> point(parameters[0]);
    residual[0] = unit.dot(point - center);
    residual[1] = 0;
    if (jacobians && jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> point_j(jacobians[0]);
      point_j.row(0) = unit.transpose();
      point_j.row(1).setZero();
    }
    return true;
  }
};
class Progress : public ceres::IterationCallback {
  Clock::time_point last = Clock::now();

 public:
  int max_invalid_steps = 0;
  int invalid_steps = 0;
  bool early_fp64_promote = false;
  ceres::CallbackReturnType operator()(const ceres::IterationSummary& s) override {
    if (s.iteration > 0 && !s.step_is_valid)
      ++invalid_steps;
    if (Seconds(last) >= 25) {
      Log("BA iteration " + std::to_string(s.iteration) + ", cost " + std::to_string(s.cost));
      last = Clock::now();
    }
    if (max_invalid_steps > 0 && invalid_steps >= max_invalid_steps) {
      early_fp64_promote = true;
      return ceres::SOLVER_TERMINATE_SUCCESSFULLY;
    }
    return ceres::SOLVER_CONTINUE;
  }
};
}  // namespace
double PointCost(const Reconstruction& model, const std::vector<Observation>& track,
                 const Eigen::Vector3d& point) {
  double cost = 0;
  for (const auto& o : track) {
    const auto& image = model.images[o.image];
    const Eigen::Vector3d v = image.pose.Apply(point);
    if (v.z() <= 1e-4)
      return INFINITY;
    const double error = (model.cameras[image.camera].Project(v) - image.pixels[o.feature]).norm();
    cost += TrackCost(error);
  }
  return cost;
}
void RefinePoint(const Reconstruction& model, const std::vector<Observation>& track,
                 Eigen::Vector3d& point) {
  RefineTrackPoint(
      track, point, [&](const Eigen::Vector3d& p) { return PointCost(model, track, p); },
      [&](const Observation& o, const Eigen::Vector3d& p, Eigen::Vector2d& residual,
          Eigen::Matrix<double, 2, 3>& j) {
        const auto& image = model.images[o.image];
        const auto& camera = model.cameras[image.camera];
        const Eigen::Vector3d v = image.pose.Apply(p);
        residual = camera.Project(v) - image.pixels[o.feature];
        j = camera.ProjectionJacobian(v) * image.pose.Rotation().toRotationMatrix();
      },
      "Nonfinite triangulation refinement");
}
void RefineShutterPoint(const Reconstruction& model, const ShutterMotion& motion,
                        const std::vector<Observation>& track, Eigen::Vector3d& point) {
  auto cost_of = [&](const Eigen::Vector3d& p) -> double {
    double cost = 0;
    for (const auto& o : track) {
      const double error = ShutterError(model, motion, o, p);
      if (!std::isfinite(error))
        return INFINITY;
      cost += TrackCost(error);
    }
    return cost;
  };
  RefineTrackPoint(
      track, point, cost_of,
      [&](const Observation& o, const Eigen::Vector3d& p, Eigen::Vector2d& residual,
          Eigen::Matrix<double, 2, 3>& j) {
        const auto& image = model.images[o.image];
        const auto& camera = model.cameras[image.camera];
        const auto& pixel = image.pixels[o.feature];
        const double s = motion.Fraction(camera, pixel);
        const Eigen::Vector3d v = motion.Apply(o.image, image.camera, s, image.pose.Apply(p));
        residual = camera.Project(v) - pixel;
        j = camera.ProjectionJacobian(v) * Readout(motion, o.image, s) *
            image.pose.Rotation().toRotationMatrix();
      },
      "Nonfinite rolling-shutter triangulation refinement");
}
void RefinePose(const Camera& camera, Pose& pose, const std::vector<Eigen::Vector3d>& points,
                const std::vector<Eigen::Vector2d>& pixels) {
  auto calibration = camera.params;
  auto fixed_points = points;
  ceres::Problem problem;
  auto* loss = new ceres::HuberLoss(2.);
  for (size_t i = 0; i < points.size(); ++i) {
    problem.AddResidualBlock(new Reprojection(pixels[i]), loss, pose.params.data(),
                             fixed_points[i].data(), calibration.data());
    problem.SetParameterBlockConstant(fixed_points[i].data());
  }
  problem.SetParameterBlockConstant(calibration.data());
  problem.SetManifold(
      pose.params.data(),
      new ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::EuclideanManifold<3>>());
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;
  options.max_num_iterations = 40;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  if (!summary.IsSolutionUsable())
    throw std::runtime_error("Pose refinement failed: " + summary.BriefReport());
}
std::vector<RelativePositionPrior> BuildRelativePositionPriors(
    const Scene& scene, const Reconstruction& model,
    const std::vector<Eigen::Vector3d>& navigation, std::array<bool, 2> skip_cameras) {
  std::vector<RelativePositionPrior> priors;
  if (navigation.size() != model.images.size() || scene.images.size() != model.images.size())
    return priors;
  constexpr double kMaxDtS = 5.0;
  constexpr double kMaxStepM = 8.0;
  std::array<std::vector<std::pair<double, uint32_t>>, 2> by_lens;
  for (uint32_t id = 0; id < model.images.size(); ++id) {
    if (!model.images[id].registered || !navigation[id].allFinite())
      continue;
    const uint32_t cam = model.images[id].camera;
    if (cam < 2 && !skip_cameras[cam])
      by_lens[cam].emplace_back(ExposureTime(scene.images[id]), id);
  }
  for (uint32_t cam = 0; cam < 2; ++cam) {
    auto& seq = by_lens[cam];
    std::sort(seq.begin(), seq.end());
    for (size_t i = 1; i < seq.size(); ++i) {
      const double dt = seq[i].first - seq[i - 1].first;
      if (!(dt > 0.0) || dt > kMaxDtS)
        continue;
      const uint32_t a = seq[i - 1].second, b = seq[i].second;
      const Eigen::Vector3d delta = navigation[b] - navigation[a];
      if (!delta.allFinite() || delta.norm() > kMaxStepM)
        continue;
      priors.push_back({a, b, delta, NavigationRelativeSigma});
    }
  }
  return priors;
}
Json Optimize(Reconstruction& m, const std::array<Camera, 2>& initial, const std::string& stage,
              const OptimizationOptions& opt) {
  const int workers = opt.workers;
  const int iterations = opt.iterations;
  const auto& variable_images = opt.variable_images;
  const auto& planes = opt.planes;
  const auto& nav = opt.navigation;
  const auto& selected_points = opt.selected_points;
  ShutterMotion* shutter = opt.shutter;
  const auto& frames = opt.frames;
  const auto& fixed_points = opt.fixed_points;
  const bool fixed_rig_and_readout = opt.fixed_rig_and_readout;
  const double function_tolerance = opt.function_tolerance;
  const auto& shutter_velocities = opt.shutter_velocities;
  const auto& kinematic_pairs = opt.kinematic_pairs;
  const auto started = Clock::now();
  // Declared before `problem` so C++ reverse destruction destroys all ScaledLoss wrappers first.
  ceres::CauchyLoss plane_loss(PlaneGate / PlaneBaseSigma);
  optimization_detail::CameraPriorLossPool prior_loss_pool;
  ceres::Problem problem;
  auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
  auto* loss = new ceres::HuberLoss(2.);
  std::set<uint32_t> used_images, used_cameras;
  std::vector<size_t> image_obs_counts(m.images.size(), 0);
  size_t observations = 0;
  const bool metric = !nav.empty();
  size_t variable_count = 0;
  bool has_variable_points = false;
  const bool prob_velocity_requested = shutter != nullptr && !shutter_velocities.empty();
  std::vector<uint8_t> vel_constrained(m.images.size(), 0);
  if (prob_velocity_requested) {
    for (const auto& vp : shutter_velocities)
      if (vp.image < vel_constrained.size() && vp.sigma > 0.0 && vp.velocity_world.allFinite())
        vel_constrained[vp.image] = 1;
    for (const auto& kp : kinematic_pairs)
      if (kp.a < vel_constrained.size() && kp.b < vel_constrained.size() && kp.dt_seconds >= 0.05 &&
          kp.dt_seconds <= 2.5) {
        vel_constrained[kp.a] = 1;
        vel_constrained[kp.b] = 1;
      }
  }
  std::vector<std::array<double, 13>> shutter_images;
  std::array<std::array<double, 9>, 2> shutter_cameras{};
  if (shutter) {
    shutter_images.resize(m.images.size());
    for (size_t id = 0; id < m.images.size(); ++id) {
      std::copy_n(m.images[id].pose.params.data(), 7, shutter_images[id].data());
      std::copy_n(shutter->rotation[id].data(), 3, shutter_images[id].data() + 7);
      const Eigen::Vector3d v0 =
          shutter->velocity[id].allFinite() ? shutter->velocity[id] : Eigen::Vector3d::Zero();
      std::copy_n(v0.data(), 3, shutter_images[id].data() + 10);
    }
    for (size_t cid = 0; cid < m.cameras.size(); ++cid) {
      std::copy_n(m.cameras[cid].params.data(), 8, shutter_cameras[cid].data());
      shutter_cameras[cid][8] = shutter->readout[cid];
    }
  }
  std::vector<uint64_t> candidate_points;
  const std::vector<uint64_t>* active_points = nullptr;
  if (!selected_points.empty()) {
    candidate_points.reserve(selected_points.size());
    for (const uint64_t pid : selected_points)
      if (pid < m.points.size())
        candidate_points.push_back(pid);
    active_points = &candidate_points;
  } else if (!variable_images.empty()) {
    bool refs_ready = true;
    for (const uint32_t id : variable_images) {
      if (id >= m.images.size() || m.images[id].points.size() != m.images[id].pixels.size()) {
        refs_ready = false;
        break;
      }
    }
    if (refs_ready) {
      for (const uint32_t id : variable_images)
        for (const uint64_t pid : m.images[id].points)
          if (pid != NoPoint && pid < m.points.size())
            candidate_points.push_back(pid);
      std::sort(candidate_points.begin(), candidate_points.end());
      candidate_points.erase(std::unique(candidate_points.begin(), candidate_points.end()),
                             candidate_points.end());
      active_points = &candidate_points;
    }
  }
  std::vector<uint8_t> has_plane(m.points.size(), 0);
  for (const auto& pl : planes)
    if (pl.point < has_plane.size() && pl.sigma > 0.)
      has_plane[pl.point] = 1;
  auto add_point = [&](uint64_t pid) {
    if (pid >= m.points.size())
      return;
    auto& p = m.points[pid];
    if (p.track.size() < 2)
      return;
    if (!variable_images.empty() &&
        std::none_of(p.track.begin(), p.track.end(),
                     [&](const auto& o) { return variable_images.count(o.image) != 0; }))
      return;
    const bool point_fixed = fixed_points.count(pid) != 0;
    for (const auto& o : p.track) {
      ++observations;
      ++image_obs_counts[o.image];
      auto& image = m.images[o.image];
      const Eigen::Vector3d p_cam = image.pose.Apply(p.xyz);
      const double depth = p_cam.z();
      if (depth <= 1e-6)
        throw std::runtime_error("BA requires initial depth > 1e-6 (point " + std::to_string(pid) +
                                 ", image " + std::to_string(o.image) + ")");
      const bool need_depth_guard =
          !point_fixed && (!metric || (p.track.size() == 2 && depth < 1.0) || has_plane[pid]);
      const Eigen::Vector2d pixel = image.pixels[o.feature];
      if (shutter) {
        const double s = shutter->Fraction(m.cameras[image.camera], pixel);
        const double exposed_depth = shutter->Apply(o.image, image.camera, s, p_cam).z();
        if (exposed_depth <= 1e-6)
          throw std::runtime_error("Shutter BA requires initial exposed depth > 1e-6 (point " +
                                   std::to_string(pid) + ", image " + std::to_string(o.image) +
                                   ")");
        problem.AddResidualBlock(new ShutterReprojection(pixel, s), loss,
                                 shutter_images[o.image].data(), p.xyz.data(),
                                 shutter_cameras[image.camera].data());
        if (need_depth_guard)
          problem.AddResidualBlock(new Depth<13>(.05 * depth, 1000 / depth), nullptr,
                                   shutter_images[o.image].data(), p.xyz.data());
      } else {
        problem.AddResidualBlock(new Reprojection(pixel), loss, image.pose.params.data(),
                                 p.xyz.data(), m.cameras[image.camera].params.data());
        if (need_depth_guard)
          problem.AddResidualBlock(new Depth<7>(.05 * depth, 1000 / depth), nullptr,
                                   image.pose.params.data(), p.xyz.data());
      }
      used_images.insert(o.image);
      used_cameras.insert(image.camera);
    }
    if (point_fixed) {
      problem.SetParameterBlockConstant(p.xyz.data());
    } else {
      ordering->AddElementToGroup(p.xyz.data(), 0);
      has_variable_points = true;
    }
  };
  if (active_points) {
    for (const uint64_t pid : *active_points)
      add_point(pid);
  } else {
    for (uint64_t pid = 0; pid < m.points.size(); ++pid)
      add_point(pid);
  }
  if (fixed_rig_and_readout && !frames.empty()) {
    for (const auto& f : frames) {
      if (!m.images[f.left].registered || !m.images[f.right].registered)
        continue;
      if (variable_images.count(f.left) || variable_images.count(f.right)) {
        used_images.insert(f.left);
        used_images.insert(f.right);
        used_cameras.insert(m.images[f.left].camera);
        used_cameras.insert(m.images[f.right].camera);
      }
    }
  }
  if (prob_velocity_requested && !variable_images.empty()) {
    for (const auto& kp : kinematic_pairs) {
      if (kp.a >= m.images.size() || kp.b >= m.images.size() || kp.dt_seconds < 0.05 ||
          kp.dt_seconds > 2.5)
        continue;
      if (!m.images[kp.a].registered || !m.images[kp.b].registered)
        continue;
      if (variable_images.count(kp.a) || variable_images.count(kp.b)) {
        used_images.insert(kp.a);
        used_images.insert(kp.b);
      }
    }
  }
  const double observation_build_seconds = Seconds(started);
  if (used_images.size() < 2)
    throw std::runtime_error("Insufficient BA observations");
  size_t variable_velocity_count = 0;
  for (uint32_t id : used_images) {
    const bool fixed_pose =
        (!metric && id == m.gauge_image) || (!variable_images.empty() && !variable_images.count(id));
    if (shutter) {
      auto* block = shutter_images[id].data();
      if (!problem.HasParameterBlock(block))
        problem.AddParameterBlock(block, 13);
      ordering->AddElementToGroup(block, 1);
      const bool v_var = prob_velocity_requested && vel_constrained[id] != 0 &&
                         !(fixed_pose && fixed_rig_and_readout);
      if (fixed_pose && fixed_rig_and_readout) {
        problem.SetParameterBlockConstant(block);
      } else if (fixed_pose) {
        if (v_var) {
          problem.SetManifold(block, new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6}));
          ++variable_velocity_count;
        } else {
          problem.SetManifold(block,
                              new ceres::SubsetManifold(13, {0, 1, 2, 3, 4, 5, 6, 10, 11, 12}));
        }
      } else {
        if (v_var) {
          problem.SetManifold(
              block, new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                                ceres::EuclideanManifold<9>>());
          ++variable_velocity_count;
        } else {
          problem.SetManifold(
              block,
              new ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::SubsetManifold>(
                  ceres::EigenQuaternionManifold(), ceres::SubsetManifold(9, {6, 7, 8})));
        }
        ++variable_count;
      }
      if (!(fixed_pose && fixed_rig_and_readout)) {
        for (int i = 7; i < 10; ++i) {
          problem.SetParameterLowerBound(block, i, -ShutterRotationBound);
          problem.SetParameterUpperBound(block, i, ShutterRotationBound);
        }
        if (v_var) {
          for (int i = 10; i < 13; ++i) {
            problem.SetParameterLowerBound(block, i, -20.0);
            problem.SetParameterUpperBound(block, i, 20.0);
          }
        }
      }
    } else {
      auto* pose = m.images[id].pose.params.data();
      if (!problem.HasParameterBlock(pose))
        problem.AddParameterBlock(pose, 7);
      problem.SetManifold(
          pose,
          new ceres::ProductManifold<ceres::EigenQuaternionManifold, ceres::EuclideanManifold<3>>());
      ordering->AddElementToGroup(pose, 1);
      if (fixed_pose)
        problem.SetParameterBlockConstant(pose);
      else
        ++variable_count;
    }
  }
  for (uint32_t cid : used_cameras) {
    double* params = shutter ? shutter_cameras[cid].data() : m.cameras[cid].params.data();
    const int dim = shutter ? 9 : 8;
    if (!problem.HasParameterBlock(params))
      problem.AddParameterBlock(params, dim);
    ordering->AddElementToGroup(params, 1);
    if (fixed_rig_and_readout) {
      problem.SetParameterBlockConstant(params);
    } else if (stage == "fixed") {
      if (shutter)
        problem.SetManifold(params, new ceres::SubsetManifold(9, {0, 1, 2, 3, 4, 5, 6, 7}));
      else
        problem.SetParameterBlockConstant(params);
    } else {
      std::vector<int> fixed;
      if (stage == "focal")
        fixed = {2, 3, 6, 7};
      else if (stage == "radial")
        fixed = {2, 3};
      else if (stage != "principal")
        throw std::runtime_error("Unknown calibration stage: " + stage);
      if (!fixed.empty())
        problem.SetManifold(params, new ceres::SubsetManifold(dim, fixed));
      const auto delta = initial[cid].CalibrationBounds();
      for (int i = 0; i < 8; ++i) {
        problem.SetParameterLowerBound(params, i, initial[cid].params[i] - delta[i]);
        problem.SetParameterUpperBound(params, i, initial[cid].params[i] + delta[i]);
      }
    }
    if (shutter && !fixed_rig_and_readout) {
      problem.SetParameterLowerBound(params, 8, -.05);
      problem.SetParameterUpperBound(params, 8, .05);
    }
  }
  for (const auto& p : planes)
    if (problem.HasParameterBlock(m.points.at(p.point).xyz.data()) && p.sigma > 0.) {
      const double scale = PlaneBaseSigma / p.sigma;
      problem.AddResidualBlock(
          new PlaneCost(p.center, p.normal, PlaneBaseSigma),
          new ceres::ScaledLoss(&plane_loss, scale * scale, ceres::DO_NOT_TAKE_OWNERSHIP),
          m.points[p.point].xyz.data());
    }
  Pose rig;
  const auto prior_stats = optimization_detail::AddCameraPriorsToCeresProblem(
      problem, ordering.get(), prior_loss_pool, m, opt, used_images, used_cameras, image_obs_counts,
      metric, prob_velocity_requested,
      [&](uint32_t id) { return shutter ? shutter_images[id].data() : m.images[id].pose.params.data(); },
      [&](uint32_t cid) { return shutter ? shutter_cameras[cid].data() : m.cameras[cid].params.data(); },
      rig);
  const size_t relative_position_count = prior_stats.relative_position_count;
  const size_t body_relative_position_count = prior_stats.body_relative_position_count;
  const size_t shutter_velocity_prior_count = prior_stats.shutter_velocity_prior_count;
  const size_t kinematic_pair_count = prior_stats.kinematic_pair_count;
  const size_t relative_rotation_count = prior_stats.relative_rotation_count;
  const size_t rig_frames = prior_stats.rig_frames;
  ceres::Solver::Options options;
  options.num_threads =
      std::clamp(workers, 1, std::max(1, int(std::thread::hardware_concurrency())));
  options.max_num_iterations = iterations;
  options.logging_type = ceres::SILENT;
  const bool global_large =
      has_variable_points && variable_images.empty() && used_images.size() >= 64;
  size_t schur_cols = 0;
  bool use_cuda_dense = false;
  if (global_large) {
    const size_t img_tangent = shutter ? (variable_velocity_count ? 12 : 9) : 6;
    schur_cols = used_images.size() * img_tangent +
                 used_cameras.size() * (shutter ? 9 : 8) + (rig_frames ? 6 : 0);
    // Mixed-precision CUDA Cholesky holds ~12 B/entry on GPU (FP64 + FP32 lhs plus workspace).
    const size_t dense_bytes = size_t(12) * schur_cols * schur_cols;
    DeviceMemoryInfo mem;
    if (schur_cols <= 12000 && TryQueryDeviceMemory(mem) &&
        mem.free_bytes >= 2 * dense_bytes + (size_t(512) << 20))
      use_cuda_dense = true;
  }
  const bool iterative = global_large && !use_cuda_dense;
  options.linear_solver_type = !has_variable_points
                                   ? ceres::DENSE_QR
                                   : (use_cuda_dense
                                          ? ceres::DENSE_SCHUR
                                          : (iterative ? ceres::ITERATIVE_SCHUR : ceres::SPARSE_SCHUR));
  if (use_cuda_dense) {
    options.dense_linear_algebra_library_type = ceres::CUDA;
    options.use_mixed_precision_solves = (schur_cols > 6000);
  } else if (iterative) {
    options.preconditioner_type = ceres::SCHUR_JACOBI;
    // Explicit Schur CG uses our Bordered Cluster-Jacobi preconditioner (dependencies/ceres-schur.cmake);
    // cap generously above real-scene convergence (< 600 iters) so low-frequency modes never truncate.
    options.max_linear_solver_iterations =
        std::clamp(int(used_images.size() / 2), 1000, 1500);
  }
  options.use_explicit_schur_complement = iterative;
  options.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
  options.linear_solver_ordering = has_variable_points ? ordering : nullptr;
  // Below 1e-6 the final refinements only creep: in the shutter BA the last half of the
  // iterations moved camera centres by under 5 um and changed held-out error by 3e-5 px.
  options.function_tolerance =
      function_tolerance > 0
          ? function_tolerance
          : (iterations <= 100 && planes.empty() && !prob_velocity_requested ? 1e-5 : 1e-6);
  options.parameter_tolerance = 0.0;
  Progress progress;
  if (use_cuda_dense && options.use_mixed_precision_solves)
    progress.max_invalid_steps = 4;
  options.callbacks.push_back(&progress);
  ceres::Solver::Summary summary;
  Log("BA " + stage + ": " + std::to_string(used_images.size()) + " images, " +
      std::to_string(observations) + " observations");
  struct BaSnapshot {
    std::vector<Eigen::Vector3d> points;
    std::vector<std::array<double, 7>> poses;
    std::array<std::array<double, 8>, 2> cameras{};
    std::vector<std::array<double, 13>> shutter_images;
    std::array<std::array<double, 9>, 2> shutter_cameras{};
    std::array<double, 7> rig{};
  };
  std::optional<BaSnapshot> snapshot;
  if (use_cuda_dense) {
    BaSnapshot snap;
    snap.points.resize(m.points.size());
    for (size_t i = 0; i < m.points.size(); ++i)
      snap.points[i] = m.points[i].xyz;
    snap.poses.resize(m.images.size());
    for (size_t i = 0; i < m.images.size(); ++i)
      snap.poses[i] = m.images[i].pose.params;
    for (size_t c = 0; c < 2; ++c)
      snap.cameras[c] = m.cameras[c].params;
    snap.shutter_images = shutter_images;
    snap.shutter_cameras = shutter_cameras;
    snap.rig = rig.params;
    snapshot = std::move(snap);
  }
  auto restore_snapshot = [&] {
    if (!snapshot)
      return;
    for (size_t i = 0; i < m.points.size(); ++i)
      m.points[i].xyz = snapshot->points[i];
    for (size_t i = 0; i < m.images.size(); ++i)
      m.images[i].pose.params = snapshot->poses[i];
    for (size_t c = 0; c < 2; ++c)
      m.cameras[c].params = snapshot->cameras[c];
    shutter_images = snapshot->shutter_images;
    shutter_cameras = snapshot->shutter_cameras;
    rig.params = snapshot->rig;
  };
  const double build_seconds = Seconds(started);
  ceres::Solve(options, &problem, &summary);
  bool mixed_precision_fallback = false;
  bool cuda_fallback_iterative = false;
  if (progress.early_fp64_promote && summary.IsSolutionUsable() && use_cuda_dense &&
      options.use_mixed_precision_solves) {
    const int used_iters = std::max(1, int(summary.iterations.size()) - 1);
    const int remaining = iterations - used_iters;
    if (remaining > 0) {
      Log("BA CUDA mixed-precision hit " + std::to_string(progress.invalid_steps) +
          " invalid steps; promoting hot state to CUDA FP64 (" + std::to_string(remaining) +
          " iters left)");
      const ceres::Solver::Summary first_summary = summary;
      options.use_mixed_precision_solves = false;
      options.max_num_iterations = remaining;
      progress.max_invalid_steps = 0;
      progress.early_fp64_promote = false;
      mixed_precision_fallback = true;
      ceres::Solver::Summary fp64_summary;
      ceres::Solve(options, &problem, &fp64_summary);
      if (fp64_summary.IsSolutionUsable()) {
        summary = std::move(fp64_summary);
        summary.initial_cost = first_summary.initial_cost;
        summary.total_time_in_seconds += first_summary.total_time_in_seconds;
        summary.preprocessor_time_in_seconds += first_summary.preprocessor_time_in_seconds;
        summary.minimizer_time_in_seconds += first_summary.minimizer_time_in_seconds;
        summary.postprocessor_time_in_seconds += first_summary.postprocessor_time_in_seconds;
        summary.linear_solver_time_in_seconds += first_summary.linear_solver_time_in_seconds;
        summary.jacobian_evaluation_time_in_seconds +=
            first_summary.jacobian_evaluation_time_in_seconds;
        summary.residual_evaluation_time_in_seconds +=
            first_summary.residual_evaluation_time_in_seconds;
        summary.num_successful_steps += first_summary.num_successful_steps;
        summary.num_unsuccessful_steps += first_summary.num_unsuccessful_steps;
        summary.num_linear_solves += first_summary.num_linear_solves;
        summary.num_residual_evaluations += first_summary.num_residual_evaluations;
        summary.num_jacobian_evaluations += first_summary.num_jacobian_evaluations;
        auto merged_iters = first_summary.iterations;
        int next_iter = merged_iters.empty() ? 0 : merged_iters.back().iteration + 1;
        for (const auto& it : summary.iterations) {
          if (it.iteration == 0 && !merged_iters.empty())
            continue;
          auto shifted = it;
          shifted.iteration = next_iter++;
          merged_iters.push_back(std::move(shifted));
        }
        summary.iterations = std::move(merged_iters);
      } else {
        summary = std::move(fp64_summary);
      }
    }
  }
  if (!summary.IsSolutionUsable() && use_cuda_dense && options.use_mixed_precision_solves) {
    Log("BA CUDA mixed-precision failed (" + summary.message + "); retrying CUDA FP64");
    restore_snapshot();
    options.use_mixed_precision_solves = false;
    options.max_num_iterations = iterations;
    progress.max_invalid_steps = 0;
    progress.early_fp64_promote = false;
    mixed_precision_fallback = true;
    summary = ceres::Solver::Summary();
    ceres::Solve(options, &problem, &summary);
  }
  if (!summary.IsSolutionUsable() && use_cuda_dense) {
    Log("BA CUDA DENSE_SCHUR failed (" + summary.message + "); falling back to ITERATIVE_SCHUR");
    restore_snapshot();
    use_cuda_dense = false;
    cuda_fallback_iterative = true;
    options.max_num_iterations = iterations;
    progress.max_invalid_steps = 0;
    progress.early_fp64_promote = false;
    options.linear_solver_type = ceres::ITERATIVE_SCHUR;
    options.preconditioner_type = ceres::SCHUR_JACOBI;
    options.use_explicit_schur_complement = true;
    options.max_linear_solver_iterations =
        std::clamp(int(used_images.size() / 2), 1000, 1500);
    summary = ceres::Solver::Summary();
    ceres::Solve(options, &problem, &summary);
  }
  if (!summary.IsSolutionUsable())
    throw std::runtime_error("BA failed: " + summary.BriefReport());
  if (shutter) {
    for (uint32_t id : used_images) {
      std::copy_n(shutter_images[id].data(), 7, m.images[id].pose.params.data());
      std::copy_n(shutter_images[id].data() + 7, 3, shutter->rotation[id].data());
      if (prob_velocity_requested && vel_constrained[id] != 0)
        std::copy_n(shutter_images[id].data() + 10, 3, shutter->velocity[id].data());
    }
    for (uint32_t cid : used_cameras) {
      std::copy_n(shutter_cameras[cid].data(), 8, m.cameras[cid].params.data());
      shutter->readout[cid] = shutter_cameras[cid][8];
    }
  }
  if (metric)
    m.gauge_baseline =
        (m.images[m.gauge_image].pose.Center() - m.images[m.scale_image].pose.Center()).norm();
  for (const auto& c : m.cameras)
    c.Radius();
  Log(summary.BriefReport());
  const double elapsed = Seconds(started);
  int linear_iterations = 0, maximum_linear_iterations = 0, linear_limit_hits = 0;
  Json iteration_profile = Json::array();
  for (const auto& iteration : summary.iterations) {
    linear_iterations += iteration.linear_solver_iterations;
    maximum_linear_iterations =
        std::max(maximum_linear_iterations, iteration.linear_solver_iterations);
    linear_limit_hits += iteration.linear_solver_iterations >= options.max_linear_solver_iterations;
    iteration_profile.push_back({{"iteration", iteration.iteration},
                                 {"seconds", iteration.iteration_time_in_seconds},
                                 {"step_solver_seconds", iteration.step_solver_time_in_seconds},
                                 {"linear_iterations", iteration.linear_solver_iterations},
                                 {"cost", iteration.cost},
                                 {"cost_change", iteration.cost_change},
                                 {"gradient_max_norm", iteration.gradient_max_norm},
                                 {"trust_region_radius", iteration.trust_region_radius},
                                 {"valid", iteration.step_is_valid},
                                 {"accepted", iteration.step_is_successful}});
  }
  if (elapsed >= 5)
    Log("BA timing: build " + std::to_string(build_seconds) + " s, linear " +
        std::to_string(summary.linear_solver_time_in_seconds) + " s, Jacobian " +
        std::to_string(summary.jacobian_evaluation_time_in_seconds) + " s, residual " +
        std::to_string(summary.residual_evaluation_time_in_seconds) + " s, linear iterations " +
        std::to_string(linear_iterations));
  bool cg_truncated_termination = false;
  if ((iterative || cuda_fallback_iterative) && summary.termination_type == ceres::CONVERGENCE &&
      !summary.iterations.empty()) {
    const auto& last_it = summary.iterations.back();
    if (last_it.linear_solver_iterations >= options.max_linear_solver_iterations &&
        last_it.gradient_max_norm > 1e4) {
      cg_truncated_termination = true;
      Log("BA warning: terminated at CG limit (" +
          std::to_string(last_it.linear_solver_iterations) + ") with gradient_max_norm=" +
          std::to_string(last_it.gradient_max_norm));
    }
  }
  return {{"stage", stage},
          {"seconds", elapsed},
          {"iterations", summary.iterations.size()},
          {"initial_cost", summary.initial_cost},
          {"final_cost", summary.final_cost},
          {"images", used_images.size()},
          {"variable_images", variable_count},
          {"metric_constraints", metric},
          {"rig_frames", rig_frames},
          {"relative_rotation_priors", relative_rotation_count},
          {"relative_position_priors", relative_position_count},
          {"body_relative_position_priors", body_relative_position_count},
          {"shutter_velocity_priors", shutter_velocity_prior_count},
          {"kinematic_velocity_pairs", kinematic_pair_count},
          {"rolling_shutter", shutter != nullptr},
          {"observations", observations},
          {"solver", ceres::LinearSolverTypeToString(summary.linear_solver_type_used)},
          {"cuda_dense", use_cuda_dense},
          {"mixed_precision", summary.mixed_precision_solves_used},
          {"mixed_precision_fallback", mixed_precision_fallback},
          {"cuda_fallback_iterative", cuda_fallback_iterative},
          {"explicit_schur", options.use_explicit_schur_complement},
          {"build_seconds", build_seconds},
          {"linear_solver_seconds", summary.linear_solver_time_in_seconds},
          {"jacobian_seconds", summary.jacobian_evaluation_time_in_seconds},
          {"timing",
           {{"observation_build_seconds", observation_build_seconds},
            {"parameter_build_seconds", build_seconds - observation_build_seconds},
            {"ceres_seconds", summary.total_time_in_seconds},
            {"preprocessor_seconds", summary.preprocessor_time_in_seconds},
            {"minimizer_seconds", summary.minimizer_time_in_seconds},
            {"postprocessor_seconds", summary.postprocessor_time_in_seconds},
            {"residual_seconds", summary.residual_evaluation_time_in_seconds}}},
          {"threads", summary.num_threads_used},
          {"preconditioner", ceres::PreconditionerTypeToString(summary.preconditioner_type_used)},
          {"termination", ceres::TerminationTypeToString(summary.termination_type)},
          {"termination_message", summary.message},
          {"successful_steps", summary.num_successful_steps},
          {"unsuccessful_steps", summary.num_unsuccessful_steps},
          {"residual_evaluations", summary.num_residual_evaluations},
          {"jacobian_evaluations", summary.num_jacobian_evaluations},
          {"linear_solves", summary.num_linear_solves},
          {"linear_iterations", linear_iterations},
          {"maximum_linear_iterations", maximum_linear_iterations},
          {"linear_iteration_limit_hits", linear_limit_hits},
          {"max_linear_solver_iterations", options.max_linear_solver_iterations},
          {"cg_truncated_termination", cg_truncated_termination},
          {"function_tolerance", options.function_tolerance},
          {"iteration_profile", iteration_profile},
          {"converged", summary.termination_type == ceres::CONVERGENCE && !cg_truncated_termination}};
}
}  // namespace geosun
