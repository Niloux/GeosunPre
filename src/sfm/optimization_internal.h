#pragma once
#include "io/scene.h"
#include "sfm/optimization.h"
#ifdef ERROR
#undef ERROR
#endif
#include <ceres/ceres.h>
#include <ceres/product_manifold.h>
#include <ceres/rotation.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <vector>

namespace geosun {
namespace optimization_detail {

template <class T>
void Center(const T* pose, T* out) {
  const T q[] = {pose[3], -pose[0], -pose[1], -pose[2]}, t[] = {-pose[4], -pose[5], -pose[6]};
  ceres::QuaternionRotatePoint(q, t, out);
}

inline Eigen::Matrix<double, 3, 4> RotationJacobian(const Eigen::Quaterniond& unit,
                                                    const Eigen::Vector3d& point,
                                                    const Eigen::Vector3d& rotated, double norm) {
  const Eigen::Vector3d u = unit.vec();
  Eigen::Matrix3d cross;
  cross << 0, -point.z(), point.y(), point.z(), 0, -point.x(), -point.y(), point.x(), 0;
  Eigen::Matrix<double, 3, 4> j;
  j.leftCols<3>() = 2 * (u.dot(point) * Eigen::Matrix3d::Identity() + u * point.transpose() -
                         point * u.transpose() - unit.w() * cross);
  j.col(3) = 2 * (unit.w() * point + u.cross(point));
  j -= 2 * rotated * unit.coeffs().transpose();
  return j / norm;
}

inline void ProjectAndJacobians(const double* cam, const Eigen::Vector3d& v,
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

struct Baseline {
  double length;
  template <class T>
  bool operator()(const T* a, const T* b, T* r) const {
    T ca[3], cb[3];
    Center(a, ca);
    Center(b, cb);
    T d = T(0);
    for (int i = 0; i < 3; ++i)
      d += (ca[i] - cb[i]) * (ca[i] - cb[i]);
    r[0] = T(1000) * (ceres::sqrt(d + T(1e-24)) / T(length) - T(1));
    return true;
  }
};

struct Position {
  Eigen::Vector3d target;
  template <class T>
  bool operator()(const T* pose, T* r) const {
    T c[3];
    Center(pose, c);
    for (int i = 0; i < 3; ++i)
      r[i] = (c[i] - T(target[i])) / T(NavigationGlobalSigma);
    return true;
  }
};

// Short-window consecutive same-lens camera-center displacement prior: C_b - C_a ≈ delta.
struct RelativePositionCost {
  Eigen::Vector3d delta;
  double sigma = NavigationRelativeSigma;
  template <class T>
  bool operator()(const T* pose_a, const T* pose_b, T* r) const {
    T ca[3], cb[3];
    Center(pose_a, ca);
    Center(pose_b, cb);
    for (int i = 0; i < 3; ++i)
      r[i] = ((cb[i] - ca[i]) - T(delta[i])) / T(sigma);
    return true;
  }
};

// Camera-a local-frame displacement prior: R_a * (C_b - C_a) ≈ delta_cam_a.
struct BodyRelativePositionCost {
  Eigen::Vector3d delta_cam_a;
  double sigma = NavigationRelativeSigma;
  template <class T>
  bool operator()(const T* pose_a, const T* pose_b, T* r) const {
    T ca[3], cb[3], diff_w[3], diff_a[3];
    Center(pose_a, ca);
    Center(pose_b, cb);
    for (int i = 0; i < 3; ++i)
      diff_w[i] = cb[i] - ca[i];
    const T qa[] = {pose_a[3], pose_a[0], pose_a[1], pose_a[2]};
    ceres::QuaternionRotatePoint(qa, diff_w, diff_a);
    for (int i = 0; i < 3; ++i)
      r[i] = (diff_a[i] - T(delta_cam_a[i])) / T(sigma);
    return true;
  }
};

// A rig frame: the R pose is the rig extrinsic applied to the virtual L pose at t_right.
struct RigLink {
  Eigen::Quaterniond delta_q = Eigen::Quaterniond::Identity();
  Eigen::Vector3d delta_t = Eigen::Vector3d::Zero();
  double rot_sigma = RigRotationSigma;
  double pos_sigma = RigPositionSigma;
  template <class T>
  bool operator()(const T* left, const T* right, const T* rig, T* r) const {
    const T ql[] = {left[3], left[0], left[1], left[2]},
            qr[] = {right[3], right[0], right[1], right[2]},
            qe[] = {rig[3], rig[0], rig[1], rig[2]},
            dq[] = {T(delta_q.w()), T(delta_q.x()), T(delta_q.y()), T(delta_q.z())};
    T ql_tilde[4], predicted[4], difference[4];
    ceres::QuaternionProduct(ql, dq, ql_tilde);
    ceres::QuaternionProduct(qe, ql_tilde, predicted);
    const T inverse[] = {predicted[0], -predicted[1], -predicted[2], -predicted[3]};
    ceres::QuaternionProduct(qr, inverse, difference);
    const T sign = difference[0] < T(0) ? T(-2) : T(2);
    T cl[3], cr[3], baseline_w[3], baseline_r[3];
    Center(left, cl);
    Center(right, cr);
    baseline_w[0] = (cl[0] - T(delta_t.x())) - cr[0];
    baseline_w[1] = (cl[1] - T(delta_t.y())) - cr[1];
    baseline_w[2] = (cl[2] - T(delta_t.z())) - cr[2];
    ceres::QuaternionRotatePoint(qr, baseline_w, baseline_r);
    for (int i = 0; i < 3; ++i) {
      r[i] = sign * difference[i + 1] / T(rot_sigma);
      r[i + 3] = (baseline_r[i] - rig[4 + i]) / T(pos_sigma);
    }
    return true;
  }
};

// Synchronous frame readout-rotation coupling: wr / tr = R_ext * (wl / tl).
struct RigShutterRotation {
  template <class T>
  bool operator()(const T* left, const T* right, const T* cam_l, const T* cam_r, const T* rig,
                  T* r) const {
    const T* wl = left + 7;
    const T* wr = right + 7;
    const T tl = cam_l[8], tr = cam_r[8];
    const T qe[] = {rig[3], rig[0], rig[1], rig[2]};
    T predicted[3];
    ceres::QuaternionRotatePoint(qe, wl, predicted);
    const T scale = ceres::sqrt(tl * tl + tr * tr + T(1e-6));
    for (int i = 0; i < 3; ++i)
      r[i] = (tl * wr[i] - tr * predicted[i]) / (scale * T(RigShutterRotationSigma));
    return true;
  }
};

// Weak IMU angular-rate prior tying per-image readout rotation to tau * R_w2c * omega_world.
struct ImuShutterRotation {
  Eigen::Vector3d omega_world;
  double sigma = ImuShutterRotationSigma;
  template <class T>
  bool operator()(const T* image, const T* cam, T* r) const {
    const T q[] = {image[3], image[0], image[1], image[2]};
    const T w_world[] = {T(omega_world.x()), T(omega_world.y()), T(omega_world.z())};
    T w_cam[3];
    ceres::QuaternionRotatePoint(q, w_world, w_cam);
    const T tau = cam[8];
    for (int i = 0; i < 3; ++i)
      r[i] = (image[7 + i] - tau * w_cam[i]) / T(sigma);
    return true;
  }
};

// Probabilistic ENH/INS velocity prior rotated by live camera orientation R(q_i).
struct ShutterVelocityPriorCost {
  Eigen::Vector3d velocity_world;
  double sigma = 0.035;
  template <class T>
  bool operator()(const T* image, T* r) const {
    const T q[] = {image[3], image[0], image[1], image[2]};
    const T vw[] = {T(velocity_world.x()), T(velocity_world.y()), T(velocity_world.z())};
    T v_pred[3];
    ceres::QuaternionRotatePoint(q, vw, v_pred);
    for (int i = 0; i < 3; ++i)
      r[i] = (image[10 + i] - v_pred[i]) / T(sigma);
    return true;
  }
};

// Trapezoidal kinematic consistency between consecutive same-lens camera-frame velocities and
// the visual displacement chord velocity v_chord = (C_b - C_a) / dt.
struct KinematicTrapezoidCost {
  Eigen::Vector3d v_chord_world;
  double sigma;
  template <class T>
  bool operator()(const T* a, const T* b, T* r) const {
    T va_w[3], vb_w[3];
    const T qa_inv[] = {a[3], -a[0], -a[1], -a[2]};
    const T qb_inv[] = {b[3], -b[0], -b[1], -b[2]};
    ceres::QuaternionRotatePoint(qa_inv, a + 10, va_w);
    ceres::QuaternionRotatePoint(qb_inv, b + 10, vb_w);
    for (int i = 0; i < 3; ++i)
      r[i] = (T(0.5) * (va_w[i] + vb_w[i]) - T(v_chord_world[i])) / T(sigma);
    return true;
  }
};

// Zero-jerk 3-frame world-velocity smoothness.
struct KinematicJerkCost {
  double wa, wc, sigma;
  template <class T>
  bool operator()(const T* a, const T* b, const T* c, T* r) const {
    T va_w[3], vb_w[3], vc_w[3];
    const T qa_inv[] = {a[3], -a[0], -a[1], -a[2]};
    const T qb_inv[] = {b[3], -b[0], -b[1], -b[2]};
    const T qc_inv[] = {c[3], -c[0], -c[1], -c[2]};
    ceres::QuaternionRotatePoint(qa_inv, a + 10, va_w);
    ceres::QuaternionRotatePoint(qb_inv, b + 10, vb_w);
    ceres::QuaternionRotatePoint(qc_inv, c + 10, vc_w);
    for (int i = 0; i < 3; ++i)
      r[i] = T(2.0) * (T(wa) * va_w[i] - vb_w[i] + T(wc) * vc_w[i]) / T(sigma);
    return true;
  }
};

struct EqualReadoutDuration {
  double sigma = EqualReadoutSigma;
  template <class T>
  bool operator()(const T* cam_l, const T* cam_r, T* r) const {
    const T tl = cam_l[8], tr = cam_r[8];
    const T scale = ceres::sqrt(tl * tl + T(1e-8)) + ceres::sqrt(tr * tr + T(1e-8));
    r[0] = (tl * tl - tr * tr) / (scale * T(sigma));
    return true;
  }
};

// Consecutive exposure relative rotation prior: R_b ≈ relative * R_a.
struct RelativeRotationCost {
  Eigen::Quaterniond relative;
  double sigma;
  template <class T>
  bool operator()(const T* pose_a, const T* pose_b, T* r) const {
    const T qa[] = {pose_a[3], pose_a[0], pose_a[1], pose_a[2]},
            qb[] = {pose_b[3], pose_b[0], pose_b[1], pose_b[2]},
            qrel[] = {T(relative.w()), T(relative.x()), T(relative.y()), T(relative.z())};
    T predicted[4], difference[4];
    ceres::QuaternionProduct(qrel, qa, predicted);
    const T inv_pred[] = {predicted[0], -predicted[1], -predicted[2], -predicted[3]};
    ceres::QuaternionProduct(qb, inv_pred, difference);
    const T sign = difference[0] < T(0) ? T(-2) : T(2);
    for (int i = 0; i < 3; ++i)
      r[i] = sign * difference[i + 1] / T(sigma);
    return true;
  }
};

// Must be declared BEFORE ceres::Problem so reverse destruction frees ScaledLoss wrappers first.
struct CameraPriorLossPool {
  ceres::CauchyLoss vel_prior_cauchy{2.5};
  ceres::HuberLoss trap_huber{3.0};
  ceres::HuberLoss vel_diff_huber{2.0};
};

struct CameraPriorStats {
  size_t relative_position_count = 0;
  size_t body_relative_position_count = 0;
  size_t shutter_velocity_prior_count = 0;
  size_t kinematic_pair_count = 0;
  size_t relative_rotation_count = 0;
  size_t rig_frames = 0;
  bool have_rig = false;
};

// Registers all 12 camera-only priors onto `problem` (shared by optimization.cpp and gpu_ba.cpp).
// Caller must already have added image and camera parameter blocks (with manifolds/constants).
// `image_ptr(id)` returns double* (size 13 if shutter else 7), `camera_ptr(cid)` returns double*
// (size 9 if shutter else 8).
template <class ImagePtrFn, class CameraPtrFn>
CameraPriorStats AddCameraPriorsToCeresProblem(
    ceres::Problem& problem, ceres::ParameterBlockOrdering* ordering,
    CameraPriorLossPool& loss_pool, const Reconstruction& m, const OptimizationOptions& opt,
    const std::set<uint32_t>& used_images, const std::set<uint32_t>& used_cameras,
    const std::vector<size_t>& image_obs_counts, bool metric, bool prob_velocity_requested,
    ImagePtrFn&& image_ptr, CameraPtrFn&& camera_ptr, Pose& rig) {
  const bool shutter = opt.shutter != nullptr;
  const auto& variable_images = opt.variable_images;
  const auto& nav = opt.navigation;
  const auto& frames = opt.frames;
  const bool fixed_rig_and_readout = opt.fixed_rig_and_readout;
  const auto& imu_omega = opt.imu_omega;
  const auto& relative_rotations = opt.relative_rotations;
  const auto& imu_shutter_sigma = opt.imu_shutter_sigma;
  const auto& relative_positions = opt.relative_positions;
  const auto& body_relative_positions = opt.body_relative_positions;
  const auto& rig_cfg = opt.rig_config;
  const auto& shutter_velocities = opt.shutter_velocities;
  const auto& kinematic_pairs = opt.kinematic_pairs;

  CameraPriorStats stats;
  if (!metric && m.gauge_image != m.scale_image && m.gauge_baseline > 1e-6 &&
      used_images.count(m.gauge_image) && used_images.count(m.scale_image)) {
    if (shutter)
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<Baseline, 1, 13, 13>(new Baseline{m.gauge_baseline}),
          nullptr, image_ptr(m.gauge_image), image_ptr(m.scale_image));
    else
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<Baseline, 1, 7, 7>(new Baseline{m.gauge_baseline}),
          nullptr, image_ptr(m.gauge_image), image_ptr(m.scale_image));
  }
  if (!nav.empty()) {
    auto* nav_loss = new ceres::CauchyLoss(NavigationGlobalGate / NavigationGlobalSigma);
    for (uint32_t id : used_images) {
      if (shutter)
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<Position, 3, 13>(new Position{nav.at(id)}), nav_loss,
            image_ptr(id));
      else
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<Position, 3, 7>(new Position{nav.at(id)}), nav_loss,
            image_ptr(id));
    }
  }
  if (!relative_positions.empty()) {
    ceres::LossFunction* rel_pos_loss = nullptr;
    for (const auto& rp : relative_positions) {
      if (!used_images.count(rp.a) || !used_images.count(rp.b) || !(rp.sigma > 0.0) ||
          !rp.delta.allFinite())
        continue;
      const bool fixed_a = (!metric && rp.a == m.gauge_image) ||
                           (!variable_images.empty() && !variable_images.count(rp.a));
      const bool fixed_b = (!metric && rp.b == m.gauge_image) ||
                           (!variable_images.empty() && !variable_images.count(rp.b));
      if (fixed_a && fixed_b)
        continue;
      if (!rel_pos_loss)
        rel_pos_loss = new ceres::CauchyLoss(NavigationRelativeGate / NavigationRelativeSigma);
      if (shutter)
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<RelativePositionCost, 3, 13, 13>(
                new RelativePositionCost{rp.delta, rp.sigma}),
            rel_pos_loss, image_ptr(rp.a), image_ptr(rp.b));
      else
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<RelativePositionCost, 3, 7, 7>(
                new RelativePositionCost{rp.delta, rp.sigma}),
            rel_pos_loss, image_ptr(rp.a), image_ptr(rp.b));
      ++stats.relative_position_count;
    }
  }
  if (!body_relative_positions.empty()) {
    ceres::LossFunction* body_rel_loss = nullptr;
    for (const auto& bp : body_relative_positions) {
      if (!used_images.count(bp.a) || !used_images.count(bp.b) || !(bp.sigma > 0.0) ||
          !bp.delta_cam_a.allFinite())
        continue;
      const bool fixed_a = (!metric && bp.a == m.gauge_image) ||
                           (!variable_images.empty() && !variable_images.count(bp.a));
      const bool fixed_b = (!metric && bp.b == m.gauge_image) ||
                           (!variable_images.empty() && !variable_images.count(bp.b));
      if (fixed_a && fixed_b)
        continue;
      if (!body_rel_loss)
        body_rel_loss = new ceres::CauchyLoss(NavigationRelativeGate / NavigationRelativeSigma);
      if (shutter)
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<BodyRelativePositionCost, 3, 13, 13>(
                new BodyRelativePositionCost{bp.delta_cam_a, bp.sigma}),
            body_rel_loss, image_ptr(bp.a), image_ptr(bp.b));
      else
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<BodyRelativePositionCost, 3, 7, 7>(
                new BodyRelativePositionCost{bp.delta_cam_a, bp.sigma}),
            body_rel_loss, image_ptr(bp.a), image_ptr(bp.b));
      ++stats.body_relative_position_count;
    }
  }
  if (prob_velocity_requested) {
    auto obs_weight = [&](uint32_t id) {
      return std::clamp(double(image_obs_counts[id]) / 100.0, 1.0, 8.0);
    };
    for (const auto& vp : shutter_velocities) {
      if (!used_images.count(vp.image) || !(vp.sigma > 0.0) || !vp.velocity_world.allFinite())
        continue;
      const bool fixed_pose = (!metric && vp.image == m.gauge_image) ||
                              (!variable_images.empty() && !variable_images.count(vp.image));
      if (fixed_pose && fixed_rig_and_readout)
        continue;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<ShutterVelocityPriorCost, 3, 13>(
              new ShutterVelocityPriorCost{vp.velocity_world, vp.sigma}),
          new ceres::ScaledLoss(&loss_pool.vel_prior_cauchy, obs_weight(vp.image),
                                ceres::DO_NOT_TAKE_OWNERSHIP),
          image_ptr(vp.image));
      ++stats.shutter_velocity_prior_count;
    }
    struct ActiveKinPair {
      uint32_t a, b;
      double dt, chord_speed;
    };
    std::vector<ActiveKinPair> active_kin;
    active_kin.reserve(kinematic_pairs.size());
    for (const auto& kp : kinematic_pairs) {
      if (kp.a == kp.b || !used_images.count(kp.a) || !used_images.count(kp.b) ||
          kp.dt_seconds < 0.05 || kp.dt_seconds > 2.5)
        continue;
      const bool const_a = ((!metric && kp.a == m.gauge_image) ||
                            (!variable_images.empty() && !variable_images.count(kp.a))) &&
                           fixed_rig_and_readout;
      const bool const_b = ((!metric && kp.b == m.gauge_image) ||
                            (!variable_images.empty() && !variable_images.count(kp.b))) &&
                           fixed_rig_and_readout;
      if (const_a && const_b)
        continue;
      const Eigen::Vector3d v_chord =
          (m.images[kp.b].pose.Center() - m.images[kp.a].pose.Center()) / kp.dt_seconds;
      if (!v_chord.allFinite())
        continue;
      const double chord_speed = v_chord.norm();
      const double sigma_trap = std::hypot(0.010, 0.35 * chord_speed * kp.dt_seconds);
      const double pair_weight = 0.5 * (obs_weight(kp.a) + obs_weight(kp.b));
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<KinematicTrapezoidCost, 3, 13, 13>(
              new KinematicTrapezoidCost{v_chord, sigma_trap}),
          new ceres::ScaledLoss(&loss_pool.trap_huber, pair_weight, ceres::DO_NOT_TAKE_OWNERSHIP),
          image_ptr(kp.a), image_ptr(kp.b));
      active_kin.push_back({kp.a, kp.b, kp.dt_seconds, chord_speed});
      ++stats.kinematic_pair_count;
    }
    std::map<uint32_t, size_t> next_pair_by_a;
    for (size_t i = 0; i < active_kin.size(); ++i)
      next_pair_by_a[active_kin[i].a] = i;
    for (const auto& p1 : active_kin) {
      const auto it = next_pair_by_a.find(p1.b);
      if (it == next_pair_by_a.end())
        continue;
      const auto& p2 = active_kin[it->second];
      if (p2.b == p1.a)
        continue;
      const double dt_sum = p1.dt + p2.dt;
      const double wa = p2.dt / dt_sum;
      const double wc = p1.dt / dt_sum;
      const double step_m = std::max(p1.chord_speed * p1.dt, p2.chord_speed * p2.dt);
      const double sigma_jerk = std::hypot(0.08, 0.50 * step_m);
      const double triple_weight = (obs_weight(p1.a) + obs_weight(p1.b) + obs_weight(p2.b)) / 3.0;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<KinematicJerkCost, 3, 13, 13, 13>(
              new KinematicJerkCost{wa, wc, sigma_jerk}),
          new ceres::ScaledLoss(&loss_pool.vel_diff_huber, triple_weight,
                                ceres::DO_NOT_TAKE_OWNERSHIP),
          image_ptr(p1.a), image_ptr(p1.b), image_ptr(p2.b));
    }
  }
  if (shutter && !imu_omega.empty()) {
    if (imu_omega.size() != m.images.size())
      throw std::runtime_error("IMU angular velocity count differs from image count");
    ceres::LossFunction* imu_shutter_loss = nullptr;
    for (uint32_t id : used_images) {
      const bool fixed_pose = (!metric && id == m.gauge_image) ||
                              (!variable_images.empty() && !variable_images.count(id));
      if ((fixed_pose && fixed_rig_and_readout) || !imu_omega[id].allFinite())
        continue;
      if (!imu_shutter_loss)
        imu_shutter_loss = new ceres::HuberLoss(3.);
      const uint32_t cid = m.images[id].camera;
      const double sigma = (cid < 2 && imu_shutter_sigma[cid] > 0.0) ? imu_shutter_sigma[cid]
                                                                     : ImuShutterRotationSigma;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<ImuShutterRotation, 3, 13, 9>(
              new ImuShutterRotation{imu_omega[id], sigma}),
          imu_shutter_loss, image_ptr(id), camera_ptr(cid));
    }
  }
  if (shutter && !fixed_rig_and_readout && used_cameras.size() == 2 &&
      m.cameras[0].width == m.cameras[1].width && m.cameras[0].height == m.cameras[1].height) {
    const double equal_sigma =
        EqualReadoutSigma / std::sqrt(double(std::max<size_t>(1, used_images.size())));
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<EqualReadoutDuration, 1, 9, 9>(
            new EqualReadoutDuration{equal_sigma}),
        nullptr, camera_ptr(0), camera_ptr(1));
  }
  if (!shutter && !relative_rotations.empty()) {
    ceres::LossFunction* rel_rot_loss = nullptr;
    for (const auto& rr : relative_rotations) {
      if (!used_images.count(rr.a) || !used_images.count(rr.b) || !(rr.sigma > 0))
        continue;
      const bool fixed_a = (!metric && rr.a == m.gauge_image) ||
                           (!variable_images.empty() && !variable_images.count(rr.a));
      const bool fixed_b = (!metric && rr.b == m.gauge_image) ||
                           (!variable_images.empty() && !variable_images.count(rr.b));
      if (fixed_a && fixed_b)
        continue;
      if (!rel_rot_loss)
        rel_rot_loss = new ceres::HuberLoss(2.);
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<RelativeRotationCost, 3, 7, 7>(
              new RelativeRotationCost{rr.relative.normalized(), rr.sigma}),
          rel_rot_loss, image_ptr(rr.a), image_ptr(rr.b));
      ++stats.relative_rotation_count;
    }
  }
  ceres::LossFunction* rig_shutter_loss = nullptr;
  ceres::LossFunction* sync_rig_loss = nullptr;
  ceres::LossFunction* async_rig_loss = nullptr;
  if (!frames.empty()) {
    if (fixed_rig_and_readout && !variable_images.empty()) {
      std::vector<RigFrame> anchor_frames;
      anchor_frames.reserve(frames.size());
      for (const auto& f : frames)
        if (!variable_images.count(f.left) && !variable_images.count(f.right))
          anchor_frames.push_back(f);
      stats.have_rig = RigExtrinsic(m, anchor_frames, rig) || RigExtrinsic(m, frames, rig);
    } else {
      stats.have_rig = RigExtrinsic(m, frames, rig);
    }
  }
  if (stats.have_rig) {
    for (const auto& f : frames)
      if (used_images.count(f.left) && used_images.count(f.right)) {
        const double rot_sigma = f.synchronous ? rig_cfg.sync_rot_sigma : rig_cfg.async_rot_sigma;
        const double pos_sigma = f.synchronous ? rig_cfg.sync_pos_sigma : rig_cfg.async_pos_sigma;
        ceres::LossFunction* rig_loss = nullptr;
        if (f.synchronous) {
          if (rig_cfg.sync_huber_scale > 0.0) {
            if (!sync_rig_loss)
              sync_rig_loss = new ceres::HuberLoss(rig_cfg.sync_huber_scale);
            rig_loss = sync_rig_loss;
          }
        } else if (rig_cfg.async_huber_scale > 0.0) {
          if (!async_rig_loss)
            async_rig_loss = new ceres::HuberLoss(rig_cfg.async_huber_scale);
          rig_loss = async_rig_loss;
        }
        if (shutter) {
          problem.AddResidualBlock(
              new ceres::AutoDiffCostFunction<RigLink, 6, 13, 13, 7>(
                  new RigLink{f.delta_rotation.normalized(), f.delta_translation, rot_sigma,
                              pos_sigma}),
              rig_loss, image_ptr(f.left), image_ptr(f.right), rig.params.data());
          if (f.synchronous && m.images[f.left].camera != m.images[f.right].camera) {
            if (!rig_shutter_loss)
              rig_shutter_loss = new ceres::HuberLoss(10);
            problem.AddResidualBlock(
                new ceres::AutoDiffCostFunction<RigShutterRotation, 3, 13, 13, 9, 9, 7>(
                    new RigShutterRotation),
                rig_shutter_loss, image_ptr(f.left), image_ptr(f.right),
                camera_ptr(m.images[f.left].camera), camera_ptr(m.images[f.right].camera),
                rig.params.data());
          }
        } else {
          problem.AddResidualBlock(
              new ceres::AutoDiffCostFunction<RigLink, 6, 7, 7, 7>(
                  new RigLink{f.delta_rotation.normalized(), f.delta_translation, rot_sigma,
                              pos_sigma}),
              rig_loss, image_ptr(f.left), image_ptr(f.right), rig.params.data());
        }
        if (!stats.rig_frames++) {
          problem.SetManifold(rig.params.data(),
                              new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                                         ceres::EuclideanManifold<3>>());
          if (ordering)
            ordering->AddElementToGroup(rig.params.data(), 1);
        }
      }
    if (stats.rig_frames && fixed_rig_and_readout)
      problem.SetParameterBlockConstant(rig.params.data());
  }
  return stats;
}

}  // namespace optimization_detail
}  // namespace geosun
